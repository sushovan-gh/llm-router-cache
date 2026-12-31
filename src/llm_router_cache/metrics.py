"""Aggregate measured or trace-replayed requests into accuracy, latency and cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from llm_router_cache.cache import SemanticCache
from llm_router_cache.config import RTX_4090_HOURLY_USD
from llm_router_cache.models import Backend, ChatResult, Item, Outcome, Request
from llm_router_cache.routers import FittedRouters, KNNModel, RouterConfig, Service
from llm_router_cache.scoring import is_correct


def cost_per_1m_requests(
    throughput_requests_per_sec: float, hourly_rate_usd: float = RTX_4090_HOURLY_USD
) -> float | None:
    """Use the serving benchmark's hourly-rate formula with requests instead of tokens."""
    if throughput_requests_per_sec <= 0:
        return None
    return (hourly_rate_usd / 3600.0) * (1_000_000.0 / throughput_requests_per_sec)


def cost_per_1m_tokens(
    throughput_tokens_per_sec: float, hourly_rate_usd: float = RTX_4090_HOURLY_USD
) -> float | None:
    """Retain the original per-token estimate for comparison with the serving benchmark."""
    if throughput_tokens_per_sec <= 0:
        return None
    return (hourly_rate_usd / 3600.0) * (1_000_000.0 / throughput_tokens_per_sec)


@dataclass
class Evaluation:
    """Summary and per-request rows from one experiment."""

    summary: dict[str, Any]
    rows: list[dict[str, Any]]


def outcome_correct(out: Outcome, item: Item) -> bool:
    """Apply identical scoring to generated and cached answers."""
    return is_correct(
        ChatResult(
            content=out.content,
            latency_s=out.latency_s,
            error=out.error,
            done_reason="stop" if out.cache_hit or out.cacheable else "length",
        ),
        item,
    )


def evaluate(
    backend: Backend,
    items: list[Item],
    router: RouterConfig,
    *,
    knn: KNNModel | None = None,
    fold_models: dict[str, KNNModel] | None = None,
    cache_mode: str = "disabled",
    cache_threshold: float = 0.94,
    small_model: str,
    big_model: str,
    experiment: str = "routing",
) -> Evaluation:
    """Run a fresh service over an ordered workload and score it only afterwards."""
    if not items:
        raise ValueError("Cannot evaluate an empty workload")
    cache = None if cache_mode == "disabled" else SemanticCache(cache_mode, cache_threshold)
    service = Service(
        backend,
        router,
        cache=cache,
        knn=knn,
        small_model=small_model,
        big_model=big_model,
    )
    sources: dict[int, Item] = {}
    rows: list[dict[str, Any]] = []

    for position, item in enumerate(items):
        if fold_models is not None:
            service.knn = fold_models[item.family]
        request: Request = item.public()
        before = cache.next_id if cache is not None else 0
        out = service.serve(request.question, request_key=item.id)
        if cache is not None and cache.next_id != before:
            sources[before] = item
        source = sources.get(out.cache_source) if out.cache_source is not None else None
        false_hit = bool(source is not None and source.equivalence != item.equivalence)
        rows.append(
            {
                "experiment": experiment,
                "router": router.name,
                "cache_mode": cache_mode,
                "cache_threshold": cache_threshold if cache_mode in {"semantic", "guarded"} else "",
                "position": position,
                "id": item.id,
                "category": item.category,
                "tier": item.tier,
                "variant": item.variant,
                "expected": item.answer,
                "output": out.content,
                "correct": outcome_correct(out, item),
                "used_big": out.used_big,
                "latency_s": out.latency_s,
                "prompt_tokens": out.prompt_tokens,
                "output_tokens": out.output_tokens,
                "embed_tokens": out.embed_tokens,
                "llm_calls": out.llm_calls,
                "cache_hit": out.cache_hit,
                "false_hit": false_hit,
                "cache_source": source.id if source is not None else "",
                "similarity": "" if out.similarity is None else out.similarity,
                "error": out.error or "",
                "trace": "+".join(out.trace),
            }
        )
    return Evaluation(summarize(rows), rows)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute sequential throughput from the sum of charged request latencies."""
    n = len(rows)
    first = rows[0]
    latency = [float(r["latency_s"]) for r in rows]
    total = sum(latency)
    hits = sum(bool(r["cache_hit"]) for r in rows)
    false_hits = sum(bool(r["false_hit"]) for r in rows)
    output_tokens = sum(int(r["output_tokens"]) for r in rows)
    request_rate = n / total if total > 0 else 0.0
    token_rate = output_tokens / total if total > 0 else 0.0

    def accuracy(tier: str | None = None) -> float | str:
        """Leave a tier blank if the workload contains no examples of it."""
        subset = rows if tier is None else [r for r in rows if r["tier"] == tier]
        return sum(bool(r["correct"]) for r in subset) / len(subset) if subset else ""

    return {
        "experiment": first["experiment"],
        "router": first["router"],
        "cache_mode": first["cache_mode"],
        "cache_threshold": first["cache_threshold"],
        "requests": n,
        "accuracy": accuracy(),
        "easy_accuracy": accuracy("easy"),
        "hard_accuracy": accuracy("hard"),
        "routed_to_big_pct": 100.0 * sum(bool(r["used_big"]) for r in rows) / n,
        "latency_mean_s": total / n,
        "latency_p50_s": float(np.percentile(latency, 50)),
        "latency_p95_s": float(np.percentile(latency, 95)),
        "total_latency_s": total,
        "throughput_requests_s": request_rate,
        "throughput_output_tokens_s": token_rate,
        "prompt_tokens": sum(int(r["prompt_tokens"]) for r in rows),
        "output_tokens": output_tokens,
        "embed_tokens": sum(int(r["embed_tokens"]) for r in rows),
        "llm_calls": sum(int(r["llm_calls"]) for r in rows),
        "cache_hits": hits,
        "cache_hit_rate": hits / n,
        "false_hits": false_hits,
        "false_hit_rate": false_hits / hits if hits else "",
        "false_hit_per_request": false_hits / n,
        "valid_hits": hits - false_hits,
        "errors": sum(bool(r["error"]) for r in rows),
        "cost_per_1m_requests_usd": cost_per_1m_requests(request_rate),
        "cost_per_1m_output_tokens_usd": cost_per_1m_tokens(token_rate),
    }


def pareto_flags(rows: list[dict[str, Any]]) -> list[bool]:
    """Mark points not dominated by another point with equal or lower mean latency."""
    flags: list[bool] = []
    for i, point in enumerate(rows):
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            better_or_equal = (
                other["latency_mean_s"] <= point["latency_mean_s"]
                and other["accuracy"] >= point["accuracy"]
            )
            strictly_better = (
                other["latency_mean_s"] < point["latency_mean_s"]
                or other["accuracy"] > point["accuracy"]
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        flags.append(not dominated)
    return flags


def make_service(backend: Backend, fitted: FittedRouters, router: str | None = None) -> Service:
    """Construct a live service from calibrated settings."""
    name = router or fitted.selected_router
    cache: SemanticCache | None = None
    if fitted.cache_mode != "disabled":
        threshold = fitted.cache_threshold if fitted.cache_threshold is not None else 0.94
        cache = SemanticCache(fitted.cache_mode, threshold)
    return Service(
        backend,
        fitted.router(name),
        cache=cache,
        knn=fitted.knn,
        small_model=fitted.small_model,
        big_model=fitted.big_model,
    )
