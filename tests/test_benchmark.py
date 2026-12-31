"""Exercise recording, calibration, evaluation and reporting end to end with mocks."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pytest

from llm_router_cache.benchmark import (
    calibrate_and_save,
    collect,
    execute,
    live_audit,
    required_items,
    run_evaluations,
)
from llm_router_cache.calibration import fit_knn
from llm_router_cache.config import BIG_MODEL, EMBED_MODEL, SMALL_MODEL, DatasetSize
from llm_router_cache.dataset import originals, save_dataset
from llm_router_cache.metrics import cost_per_1m_requests, evaluate, pareto_flags
from llm_router_cache.models import Item
from llm_router_cache.ollama import OllamaClient, RecordedBackend, Recorder
from llm_router_cache.report import make_report
from llm_router_cache.routers import FittedRouters, RouterConfig
from tests.conftest import FakeBackend


def test_offline_benchmark_and_report(
    tmp_path: Path, items: list[Item], backend: FakeBackend, small_size: DatasetSize
) -> None:
    """Produce all result artifacts from recorded fixtures without live calls."""
    wanted = required_items(items, small_size)
    collect(backend, wanted, SMALL_MODEL, BIG_MODEL)
    output = tmp_path / "out"
    fitted = calibrate_and_save(backend, items, small_size, output, SMALL_MODEL, BIG_MODEL)
    restored = FittedRouters.from_dict(json.loads((output / "calibration.json").read_text()))
    assert restored == fitted
    run_evaluations(backend, items, small_size, fitted, output)
    make_report(output)

    with (output / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert sum(r["experiment"] == "routing" for r in rows) == 7
    assert sum(r["experiment"] == "cache" for r in rows) == 16
    by_router = {r["router"]: r for r in rows if r["experiment"] == "routing"}
    assert float(by_router["always_small"]["accuracy"]) == 0.5
    assert float(by_router["always_big"]["accuracy"]) == 1.0
    assert float(by_router["cascade"]["accuracy"]) == 1.0
    for name in ("accuracy_vs_latency.png", "cache_thresholds.png"):
        assert (output / name).read_bytes().startswith(b"\x89PNG")
    assert "Cost / 1M requests" in (output / "summary.md").read_text()

    live_audit(backend, items, small_size, fitted, output, count=3)  # type: ignore[arg-type]
    assert (output / "live_audit.csv").exists()


def test_false_cache_hits_are_counted(items: list[Item], backend: FakeBackend) -> None:
    """Distinguish reuse for a different question from reuse of an equivalent answer."""
    base, para, trap = items[:3]
    # A threshold of -1 accepts even unrelated vectors, deliberately forcing a false hit.
    result = evaluate(
        backend,
        [base, para, trap],
        RouterConfig("always_big"),
        cache_mode="semantic",
        cache_threshold=-1.0,
        small_model=SMALL_MODEL,
        big_model=BIG_MODEL,
    )
    assert result.summary["cache_hits"] == 2
    assert result.summary["false_hits"] == 1
    assert result.summary["false_hit_rate"] == 0.5


def test_training_rejects_test_data(items: list[Item], backend: FakeBackend) -> None:
    """Prevent accidental training on held-out questions."""
    with pytest.raises(ValueError, match="calibration"):
        fit_knn(backend, originals(items, "test"), 3, SMALL_MODEL, BIG_MODEL)


def test_cost_and_pareto() -> None:
    """Match the serving benchmark's cost formula and identify dominated policies."""
    assert cost_per_1m_requests(1.0) == pytest.approx(0.74 / 3600 * 1_000_000)
    assert cost_per_1m_requests(0.0) is None
    assert pareto_flags(
        [
            {"latency_mean_s": 1.0, "accuracy": 0.5},
            {"latency_mean_s": 2.0, "accuracy": 0.9},
            {"latency_mean_s": 3.0, "accuracy": 0.8},
        ]
    ) == [True, True, False]


class MockOllama:
    """Simulate Ollama's HTTP API to test recording and resume behavior."""

    def __init__(self, items: list[Item]) -> None:
        """Wrap fixture behavior in HTTP responses."""
        self.fake = FakeBackend(items)
        self.calls = 0
        self.fail_once = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Handle only the local endpoints used by the client."""
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": SMALL_MODEL, "digest": "small"},
                        {"name": BIG_MODEL, "digest": "big"},
                        {"name": EMBED_MODEL + ":latest", "digest": "embed"},
                    ]
                },
            )
        self.calls += 1
        payload: dict[str, Any] = json.loads(request.content)
        if self.fail_once:
            self.fail_once = False
            return httpx.Response(500, json={"error": "simulated failure"})
        if request.url.path == "/api/embed":
            question = payload["input"].removeprefix("search_query: ")
            vector = (
                self.fake.embed(question).vector
                if question in self.fake.items
                else [1.0] + [0.0] * 255
            )
            return httpx.Response(200, json={"embeddings": [vector], "prompt_eval_count": 10})
        user = payload["messages"][1]["content"]
        model = payload["model"]
        if user == "What is 1 + 1?":
            text = "FINAL: 2"
        elif user.startswith("Question:\n") and "\n\nCandidate answer:\n" in user:
            question, candidate = user[len("Question:\n") :].split("\n\nCandidate answer:\n", 1)
            text = self.fake.verify(question, candidate).content
        else:
            text = self.fake.answer(model, user).content
        return httpx.Response(
            200,
            json={
                "message": {"content": text},
                "prompt_eval_count": 20,
                "eval_count": 4,
                "done_reason": "stop",
                "logprobs": [{"token": "x", "logprob": -0.1}],
            },
        )


def test_recording_resume_and_offline_replay(
    tmp_path: Path,
    items: list[Item],
    small_size: DatasetSize,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain successful calls across failures and replay without opening Ollama."""
    mock = MockOllama(items)

    def factory(base_url: str, **kwargs: Any) -> OllamaClient:
        """Inject an in-memory HTTP transport into every client."""
        return OllamaClient(base_url, transport=httpx.MockTransport(mock), **kwargs)

    monkeypatch.setattr("llm_router_cache.benchmark.OllamaClient", factory)
    data = tmp_path / "data.jsonl"
    save_dataset(data, items)
    output = tmp_path / "run"
    kwargs: dict[str, Any] = dict(
        data_path=data,
        output=output,
        size=small_size,
        small_model=SMALL_MODEL,
        big_model=BIG_MODEL,
        base_url="http://127.0.0.1:11434",
        audit_count=0,
    )
    execute(**kwargs)
    saved = (output / "summary.csv").read_text()
    assert saved

    path = output / "calls.jsonl"
    recorder = Recorder(path)
    recorded = RecordedBackend(recorder)
    original = recorder.records.copy()
    try:
        first = recorded.answer(SMALL_MODEL, items[0].question)
        assert first.confidence == pytest.approx(0.9048374)
        with path.open("ab") as handle:
            handle.write(b'{"partial":')
        client = factory("http://127.0.0.1:11434")
        try:
            repaired = Recorder(path, client)
            assert repaired.records == original
            assert path.read_bytes().endswith(b"\n")
            mock.fail_once = True
            failed = client.answer(SMALL_MODEL, items[0].question)
            assert failed.error
            repaired_before = len(repaired.records)
            repaired._save("failed-key", "chat", {}, asdict(failed))
            assert len(repaired.records) == repaired_before
        finally:
            client.close()
    finally:
        recorded.close()

    def no_live(*args: Any, **kwargs: Any) -> Any:
        """Offline replay must not construct a live client."""
        raise AssertionError("live client created")

    monkeypatch.setattr("llm_router_cache.benchmark.OllamaClient", no_live)
    execute(**kwargs, offline=True)
    with (output / "summary.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 37

    with pytest.raises(RuntimeError, match="differs"):
        execute(**{**kwargs, "small_model": "different"}, offline=True)


@pytest.mark.parametrize(
    "url",
    ["https://example.com", "http://example.com", "http://127.0.0.1:11434/path"],
)
def test_client_rejects_nonlocal_urls(url: str) -> None:
    """Keep requests restricted to the local Ollama server."""
    with pytest.raises(ValueError):
        OllamaClient(url)
