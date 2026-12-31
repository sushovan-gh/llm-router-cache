"""Fit routing policies and choose thresholds exclusively on the calibration split."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

from llm_router_cache.config import CACHE_THRESHOLDS
from llm_router_cache.metrics import Evaluation, evaluate
from llm_router_cache.models import Backend, Item
from llm_router_cache.routers import (
    FittedRouters,
    KNNModel,
    RouterConfig,
    candidate_thresholds,
    heuristic_score,
)
from llm_router_cache.scoring import is_correct


def fit_knn(
    backend: Backend, items: list[Item], k: int, small_model: str, big_model: str
) -> KNNModel:
    """Label a question for escalation only when the big model fixes a small-model error."""
    if not items:
        raise ValueError("Calibration data is empty")
    if any(item.split != "calibration" for item in items):
        raise ValueError("kNN training accepts calibration data only")
    vectors: list[list[float]] = []
    labels: list[int] = []
    for item in items:
        small = backend.answer(small_model, item.question)
        big = backend.answer(big_model, item.question)
        vectors.append(backend.embed(item.question).vector)
        labels.append(int(not is_correct(small, item) and is_correct(big, item)))
    return KNNModel(vectors=vectors, labels=labels, k=k)


def choose(
    candidates: list[tuple[RouterConfig, Evaluation]], target_accuracy: float
) -> tuple[RouterConfig, Evaluation]:
    """Pick the fastest candidate meeting the accuracy target, else the most accurate."""
    eligible = [
        pair for pair in candidates if float(pair[1].summary["accuracy"]) + 1e-12 >= target_accuracy
    ]
    if eligible:
        return min(
            eligible,
            key=lambda p: (
                float(p[1].summary["latency_mean_s"]),
                -float(p[1].summary["accuracy"]),
            ),
        )
    return min(
        candidates,
        key=lambda p: (
            -float(p[1].summary["accuracy"]),
            float(p[1].summary["latency_mean_s"]),
        ),
    )


def calibrate(
    backend: Backend,
    items: list[Item],
    cache_items: list[Item],
    *,
    small_model: str,
    big_model: str,
    tolerance: float = 0.05,
    max_false_hit_per_request: float = 0.05,
) -> tuple[FittedRouters, list[dict[str, Any]]]:
    """Tune all policies without reading held-out test questions or answers."""
    if not items or any(it.split != "calibration" for it in [*items, *cache_items]):
        raise ValueError("Calibration must use only the calibration split")
    run: Callable[..., Evaluation] = partial(
        evaluate,
        backend,
        items,
        small_model=small_model,
        big_model=big_model,
        experiment="calibration",
    )
    small = run(RouterConfig("always_small"))
    big = run(RouterConfig("always_big"))
    target = float(big.summary["accuracy"]) - tolerance
    configs: dict[str, RouterConfig] = {
        "always_small": RouterConfig("always_small"),
        "always_big": RouterConfig("always_big"),
        # Fixed probability provides an untuned, reproducible control.
        "random": RouterConfig("random", 0.5),
        "cascade": RouterConfig("cascade"),
    }
    log: list[dict[str, Any]] = []

    def record(config: RouterConfig, result: Evaluation, k: int | str = "") -> None:
        """Keep the calibration search auditable."""
        log.append(
            {
                "stage": "routing",
                "policy": config.name,
                "threshold": config.threshold,
                "k": k,
                "accuracy": result.summary["accuracy"],
                "latency_mean_s": result.summary["latency_mean_s"],
                "routed_to_big_pct": result.summary["routed_to_big_pct"],
                "false_hit_per_request": result.summary["false_hit_per_request"],
            }
        )

    heuristics = [heuristic_score(it.question) for it in items]
    candidates: list[tuple[RouterConfig, Evaluation]] = []
    for threshold in candidate_thresholds(heuristics):
        cfg = RouterConfig("heuristic", threshold)
        result = run(cfg)
        candidates.append((cfg, result))
        record(cfg, result)
    configs["heuristic"] = choose(candidates, target)[0]

    confidences = [
        c if (c := backend.answer(small_model, it.question).confidence) is not None else 0.0
        for it in items
    ]
    # Confidence escalates below the threshold; include values that never or always escalate.
    confidence_thresholds = sorted({0.0, *[max(0.0, c) for c in confidences], 1.000001})
    candidates = []
    for threshold in confidence_thresholds:
        cfg = RouterConfig("self_confidence", threshold)
        result = run(cfg)
        candidates.append((cfg, result))
        record(cfg, result)
    configs["self_confidence"] = choose(candidates, target)[0]

    best_knn: tuple[RouterConfig, Evaluation, int] | None = None
    knn_candidates: list[tuple[RouterConfig, Evaluation]] = []
    knn_details: list[tuple[RouterConfig, Evaluation, int]] = []
    folds = min(4, len(items))
    for k in sorted({min(len(items), value) for value in (3, 5, 7)}):
        fold_models: dict[str, KNNModel] = {}
        # Balance folds by rotating families within the eight category/tier strata.
        if folds < 2:
            raise ValueError("At least two calibration questions are required")
        for fold in range(folds):
            train = [it for i, it in enumerate(items) if fold_of(i, folds) != fold]
            held = [it for i, it in enumerate(items) if fold_of(i, folds) == fold]
            if not train:
                continue
            model = fit_knn(backend, train, min(k, len(train)), small_model, big_model)
            for it in held:
                fold_models[it.family] = model
        scores = [fold_models[it.family].predict(backend.embed(it.question).vector) for it in items]
        for threshold in candidate_thresholds(scores):
            cfg = RouterConfig("knn", threshold)
            result = run(cfg, knn=next(iter(fold_models.values())), fold_models=fold_models)
            knn_details.append((cfg, result, k))
            knn_candidates.append((cfg, result))
            record(cfg, result, k)
    selected_cfg, selected_eval = choose(knn_candidates, target)
    for detail in knn_details:
        if detail[0] is selected_cfg and detail[1] is selected_eval:
            best_knn = detail
            break
    assert best_knn is not None
    configs["knn"] = selected_cfg
    fitted_knn = fit_knn(backend, items, best_knn[2], small_model, big_model)

    calibration_results: list[tuple[RouterConfig, Evaluation]] = [
        (configs["always_small"], small),
        (configs["always_big"], big),
        (configs["knn"], selected_eval),
    ]
    for name in ("random", "heuristic", "self_confidence", "cascade"):
        calibration_results.append((configs[name], run(configs[name])))
    selected_router = choose(calibration_results, target)[0].name

    # Disable an unusable semantic cache rather than deploy a threshold that failed calibration.
    cache_options: list[tuple[int, float, float]] = []
    for threshold in CACHE_THRESHOLDS:
        result = evaluate(
            backend,
            cache_items,
            RouterConfig("always_big"),
            cache_mode="semantic",
            cache_threshold=threshold,
            small_model=small_model,
            big_model=big_model,
            experiment="calibration_cache",
        )
        s = result.summary
        log.append(
            {
                "stage": "cache",
                "policy": "always_big",
                "threshold": threshold,
                "k": "",
                "accuracy": s["accuracy"],
                "latency_mean_s": s["latency_mean_s"],
                "routed_to_big_pct": s["routed_to_big_pct"],
                "false_hit_per_request": s["false_hit_per_request"],
            }
        )
        if float(s["false_hit_per_request"]) <= max_false_hit_per_request:
            cache_options.append((int(s["valid_hits"]), -float(s["latency_mean_s"]), threshold))

    cache_mode = "semantic"
    cache_threshold: float | None
    if cache_options:
        cache_threshold = max(cache_options)[2]
    else:
        cache_mode = "exact"
        cache_threshold = None

    fitted = FittedRouters(
        configs={name: replace(cfg) for name, cfg in configs.items()},
        knn=fitted_knn,
        cache_threshold=cache_threshold,
        selected_router=selected_router,
        cache_mode=cache_mode,
        small_model=small_model,
        big_model=big_model,
    )
    return fitted, log


def fold_of(index: int, folds: int) -> int:
    """Rotate fold assignments so repeated category cycles do not isolate whole categories."""
    if folds == 4:
        return (index + index // 8) % 4
    return index % folds
