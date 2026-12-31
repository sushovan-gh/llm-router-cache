"""Resumable collection and offline comparison of routing and caching policies."""

from __future__ import annotations

import csv
import fcntl
import json
import os
import platform
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llm_router_cache.calibration import calibrate
from llm_router_cache.config import CACHE_THRESHOLDS, SEED, DatasetSize
from llm_router_cache.dataset import cache_workload, load_dataset, originals
from llm_router_cache.metrics import Evaluation, evaluate, make_service, outcome_correct
from llm_router_cache.models import Backend, ChatResult, Item, digest, write_csv, write_json
from llm_router_cache.ollama import OllamaClient, RecordedBackend, Recorder
from llm_router_cache.routers import ROUTERS, FittedRouters, RouterConfig
from llm_router_cache.scoring import is_correct, usable


@contextmanager
def benchmark_lock() -> Iterator[None]:
    """Serialize CPU benchmarks on the shared host to avoid distorted timings."""
    default = Path(tempfile.gettempdir()) / "llm-router-cache.lock"
    path = Path(os.environ.get("BENCH_LOCK_FILE", str(default)))
    inherited = os.environ.get("BENCH_LOCK_FD")
    if inherited is not None:
        # The outer launcher holds this lock across both the pilot and the full run.
        fd = int(inherited)
        opened, expected = os.fstat(fd), path.stat()
        if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            raise RuntimeError("Inherited benchmark lock descriptor refers to another file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
        return
    with path.open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def union_items(*groups: list[Item]) -> list[Item]:
    """Collect unique questions while preserving a deterministic order."""
    unique: dict[str, Item] = {}
    for group in groups:
        for item in group:
            unique.setdefault(item.id, item)
    return list(unique.values())


def required_items(items: list[Item], size: DatasetSize) -> list[Item]:
    """Find every question that any router/cache combination may need to answer."""
    return union_items(
        originals(items, "calibration"),
        originals(items, "test"),
        cache_workload(items, "calibration", size),
        cache_workload(items, "test", size),
    )


def collect(backend: Backend, items: list[Item], small_model: str, big_model: str) -> None:
    """Group calls by model to reduce model loading during the initial collection.

    Stop on transport errors so incomplete measurements cannot silently become
    published results. Successful calls remain available for a resumed run.
    """
    failures: list[str] = []

    def check(result: ChatResult, item: Item, stage: str) -> None:
        """Remember failures and let the remaining calls still be saved."""
        if result.error:
            failures.append(f"{item.id}/{stage}: {result.error}")

    total = len(items)
    for n, item in enumerate(items, 1):
        backend.embed(item.question)
        if n % 20 == 0 or n == total:
            print(f"Embeddings: {n}/{total}", flush=True)

    for n, item in enumerate(items, 1):
        small = backend.answer(small_model, item.question)
        check(small, item, "small")
        if usable(small):
            check(backend.verify(item.question, small.content), item, "verify")
        print(f"Small model: {n}/{total} {item.id}", flush=True)

    for n, item in enumerate(items, 1):
        check(backend.answer(big_model, item.question), item, "big")
        print(f"Big model: {n}/{total} {item.id}", flush=True)

    if failures:
        raise RuntimeError(
            f"{len(failures)} model calls failed; rerun to retry them. First: {failures[0]}"
        )


def calibrate_and_save(
    backend: Backend,
    items: list[Item],
    size: DatasetSize,
    output: Path,
    small_model: str,
    big_model: str,
) -> FittedRouters:
    """Fit policies and persist them before evaluating the held-out split."""
    fitted, log = calibrate(
        backend,
        originals(items, "calibration"),
        cache_workload(items, "calibration", size),
        small_model=small_model,
        big_model=big_model,
    )
    write_json(output / "calibration.json", fitted.to_dict())
    write_csv(output / "calibration_search.csv", log)
    return fitted


def run_evaluations(
    backend: Backend, items: list[Item], size: DatasetSize, fitted: FittedRouters, output: Path
) -> None:
    """Evaluate the fixed policies on held-out questions and write CSV results."""
    test = originals(items, "test")
    stream = cache_workload(items, "test", size)
    evaluations: list[Evaluation] = []

    def run(
        workload: list[Item],
        router: RouterConfig,
        cache_mode: str = "disabled",
        threshold: float = 0.94,
        experiment: str = "routing",
    ) -> Evaluation:
        """Use the same model identities and fitted classifier for every comparison."""
        return evaluate(
            backend,
            workload,
            router,
            knn=fitted.knn,
            cache_mode=cache_mode,
            cache_threshold=threshold,
            small_model=fitted.small_model,
            big_model=fitted.big_model,
            experiment=experiment,
        )

    for name in ROUTERS:
        evaluations.append(run(test, fitted.router(name)))

    # Additional random rates show the full random cost/accuracy trade-off.
    random_rows: list[dict[str, Any]] = []
    for probability in (0.25, 0.5, 0.75):
        for seed in range(SEED, SEED + 5):
            result = run(
                test,
                RouterConfig("random", probability, seed),
                experiment="random_sweep",
            )
            random_rows.append({"probability": probability, "seed": seed, **result.summary})

    for mode in ("disabled", "exact"):
        evaluations.append(run(stream, fitted.router("always_big"), mode, experiment="cache"))
    for mode in ("semantic", "guarded"):
        for threshold in CACHE_THRESHOLDS:
            evaluations.append(
                run(stream, fitted.router("always_big"), mode, threshold, experiment="cache")
            )

    for name in ROUTERS:
        evaluations.append(run(stream, fitted.router(name), experiment="combined_no_cache"))
        evaluations.append(
            run(
                stream,
                fitted.router(name),
                fitted.cache_mode,
                fitted.cache_threshold if fitted.cache_threshold is not None else 0.94,
                experiment="combined",
            )
        )

    write_csv(output / "summary.csv", [e.summary for e in evaluations])
    write_csv(output / "requests.csv", [row for e in evaluations for row in e.rows])
    write_csv(output / "random_sweep.csv", random_rows)


def live_audit(
    client: OllamaClient,
    items: list[Item],
    size: DatasetSize,
    fitted: FittedRouters,
    output: Path,
    count: int = 8,
) -> None:
    """Measure a short real sequence, including model switches omitted by grouped collection."""
    if count <= 0:
        return
    stream = cache_workload(items, "test", size)
    # Select each family's original before its probes, preserving their relative order.
    families = list(dict.fromkeys(it.family for it in stream))
    chosen: set[str] = set()
    for family in families:
        for variant in ("original", "paraphrase", "trap"):
            chosen.add(f"{family}_{variant}")
        if len(chosen) >= count:
            break
    selected: list[Item] = []
    for family in families:
        for item in stream:
            if item.family == family and item.id in chosen and item not in selected:
                selected.append(item)
    selected = selected[:count]
    service = make_service(client, fitted)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for item in selected:
        out = service.serve(item.public().question, request_key=item.id)
        rows.append(
            {
                "id": item.id,
                "router": fitted.selected_router,
                "correct": outcome_correct(out, item),
                "used_big": out.used_big,
                "cache_hit": out.cache_hit,
                "latency_s": out.latency_s,
                "output": out.content,
                "error": out.error or "",
                "trace": "+".join(out.trace),
                "done_reason": "stop" if out.cache_hit or out.cacheable else "length",
            }
        )
    write_csv(output / "live_audit.csv", rows)
    write_json(
        output / "live_audit.json",
        {"requests": len(rows), "wall_time_s": time.perf_counter() - started},
    )


def execute(
    *,
    data_path: Path,
    output: Path,
    size: DatasetSize,
    small_model: str,
    big_model: str,
    base_url: str,
    offline: bool = False,
    audit_count: int = 8,
    pilot: bool = False,
    report: Callable[[Path], None] | None = None,
) -> None:
    """Run collection, calibration and reporting under one reproducibility manifest."""
    items = load_dataset(data_path)
    output.mkdir(parents=True, exist_ok=True)
    client = (
        None if offline else OllamaClient(base_url, small_model=small_model, big_model=big_model)
    )
    recorder: Recorder | None = None
    backend: RecordedBackend | None = None
    try:
        wanted = required_items(items, size)
        if pilot:
            # Pilot only on calibration data, covering every category and both tiers.
            wanted = originals(items, "calibration")[:8]
        manifest: dict[str, Any] = {
            "dataset_hash": digest([asdict(it) for it in items]),
            "size": asdict(size),
            "small_model": small_model,
            "big_model": big_model,
            "pilot": pilot,
        }
        if client is not None:
            manifest["model_digests"] = client.model_digests()
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key, value in manifest.items():
                if previous.get(key) != value:
                    raise RuntimeError(
                        f"Existing output differs in {key}; choose another --output directory"
                    )
        elif offline:
            raise RuntimeError(f"No saved manifest in {output}")

        if client is None:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = previous
        else:
            manifest["platform"] = platform.platform()
            manifest["processor"] = platform.processor()
            manifest["cpu_count"] = os.cpu_count()
            write_json(manifest_path, manifest)

        recorder = Recorder(output / "calls.jsonl", client)
        backend = RecordedBackend(recorder, small_model=small_model, big_model=big_model)
        if client is not None:
            recorder.warmup()
            collect(backend, wanted, small_model, big_model)

        if pilot:
            rows: list[dict[str, Any]] = []
            for item in wanted:
                small = backend.answer(small_model, item.question)
                big = backend.answer(big_model, item.question)
                check = (
                    backend.verify(item.question, small.content)
                    if usable(small)
                    else ChatResult(content="", latency_s=0.0)
                )
                emb = backend.embed(item.question)
                rows.append(
                    {
                        "id": item.id,
                        "category": item.category,
                        "tier": item.tier,
                        "small_s": small.latency_s,
                        "verify_s": check.latency_s,
                        "big_s": big.latency_s,
                        "embed_s": emb.latency_s,
                        "small_confidence": "" if small.confidence is None else small.confidence,
                        "small_output": small.content,
                        "big_output": big.content,
                    }
                )
            write_csv(output / "pilot.csv", rows)
            count = len(required_items(items, size))
            average = sum(
                float(r["small_s"]) + float(r["verify_s"]) + float(r["big_s"]) + float(r["embed_s"])
                for r in rows
            ) / len(rows)
            print(f"Pilot projection for {count} questions: {count * average / 3600:.2f} hours")
            return

        # Offline mode must fail if any required recording is absent.
        if offline:
            collect_check(backend, wanted, small_model, big_model)
        fitted = calibrate_and_save(backend, items, size, output, small_model, big_model)
        run_evaluations(backend, items, size, fitted, output)
        if client is not None and audit_count > 0 and not (output / "live_audit.csv").exists():
            live_audit(client, items, size, fitted, output, audit_count)
        if report is not None:
            report(output)
        if offline and (output / "live_audit.csv").exists():
            rescore_live_audit(items, output / "live_audit.csv")
    finally:
        if backend is not None:
            backend.close()
        if client is not None:
            client.close()


def rescore_live_audit(items: list[Item], path: Path) -> None:
    """Rescore saved live answers without changing their outputs, routes or timings."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    by_id = {item.id: item for item in items}
    changed = False
    for row in rows:
        result = ChatResult(
            content=row["output"],
            latency_s=float(row["latency_s"]),
            error=row["error"] or None,
            done_reason=row.get("done_reason", "stop"),
        )
        correct = str(is_correct(result, by_id[row["id"]]))
        if row["correct"] != correct:
            row["correct"] = correct
            changed = True
    if changed:
        write_csv(path, rows)


def collect_check(backend: Backend, items: list[Item], small_model: str, big_model: str) -> None:
    """Validate offline recordings without printing progress for a read-only replay."""
    for item in items:
        backend.embed(item.question)
        small = backend.answer(small_model, item.question)
        if usable(small):
            backend.verify(item.question, small.content)
        backend.answer(big_model, item.question)
