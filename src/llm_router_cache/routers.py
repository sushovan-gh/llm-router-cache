"""Routing policies and the shared cache-plus-router serving service."""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from llm_router_cache.cache import SemanticCache, normalize
from llm_router_cache.config import BIG_MODEL, SEED, SMALL_MODEL
from llm_router_cache.models import Backend, ChatResult, EmbedResult, Outcome, digest
from llm_router_cache.scoring import usable

ROUTERS = (
    "always_small",
    "always_big",
    "random",
    "heuristic",
    "knn",
    "self_confidence",
    "cascade",
)

HARD_WORDS = (
    "multiply",
    "divide",
    "remainder",
    "then",
    "after",
    "mentor",
    "sort",
    "alphabetical",
    "total",
    "remaining",
    "third",
    "second",
    "per day",
    "each",
    "percent",
    "average",
    "calculate",
)


def heuristic_score(question: str) -> float:
    """Estimate difficulty from surface features without knowing dataset categories."""
    text = question.casefold()
    words = re.findall(r"[a-z]+", text)
    numbers = re.findall(r"\d+", text)
    keyword_hits = sum(text.count(word) for word in HARD_WORDS)
    operators = len(re.findall(r"[*/×÷]", text))
    long_numbers = sum(len(n) >= 2 for n in numbers)
    return len(words) / 40.0 + 0.6 * keyword_hits + 1.0 * operators + 0.15 * long_numbers


@dataclass
class KNNModel:
    """Serializable embedding classifier trained only on calibration labels."""

    vectors: list[list[float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    k: int = 5

    def predict(self, vector: list[float]) -> float:
        """Return a distance-weighted fraction of neighbors that benefited from the big model."""
        if not self.vectors:
            raise ValueError("kNN router has no training examples")
        matrix = np.asarray([normalize(v) for v in self.vectors])
        similarities = matrix @ normalize(vector)
        indices = np.argsort(-similarities, kind="stable")[: min(self.k, len(self.vectors))]
        weights = [1.0 / (max(0.0, 1.0 - float(similarities[i])) + 0.05) for i in indices]
        return float(
            sum(w * self.labels[int(i)] for w, i in zip(weights, indices, strict=True))
            / sum(weights)
        )


@dataclass
class RouterConfig:
    """Tunable policy parameters, selected using calibration data only."""

    name: str
    threshold: float = 0.5
    seed: int = SEED

    def __post_init__(self) -> None:
        """Fail early on misspelled policies."""
        if self.name not in ROUTERS:
            raise ValueError(f"Unknown router: {self.name}")


class Service:
    """Apply the answer cache first and route misses to a local model."""

    def __init__(
        self,
        backend: Backend,
        router: RouterConfig,
        *,
        cache: SemanticCache | None = None,
        knn: KNNModel | None = None,
        small_model: str = SMALL_MODEL,
        big_model: str = BIG_MODEL,
    ) -> None:
        """Keep serving independent of benchmark labels and ground-truth answers."""
        if router.name == "knn" and knn is None:
            raise ValueError("The kNN router requires a fitted model")
        self.backend = backend
        self.router = router
        self.cache = cache
        self.knn = knn
        self.small_model = small_model
        self.big_model = big_model

    def serve(
        self, question: str, *, namespace: str = "", request_key: str | None = None
    ) -> Outcome:
        """Serve one request and accumulate all costs along the selected path."""
        if not question.strip():
            raise ValueError("Question must not be empty")
        out = Outcome()
        embedding: EmbedResult | None = None

        def get_embedding() -> list[float]:
            """Charge and compute each request's embedding at most once."""
            nonlocal embedding
            if embedding is None:
                embedding = self.backend.embed(question)
                out.latency_s += embedding.latency_s
                out.embed_tokens += embedding.tokens
            return embedding.vector

        if self.cache is not None and self.cache.mode != "disabled":
            vector = get_embedding() if self.cache.needs_embedding else None
            start = time.perf_counter()
            found = self.cache.lookup(question, vector, namespace)
            out.latency_s += time.perf_counter() - start
            out.similarity = found.similarity
            if found.entry is not None:
                stored = found.entry.outcome
                out.content = stored.content
                out.model = stored.model
                out.cache_hit = True
                out.cache_source = found.entry.id
                out.cacheable = False
                out.trace.append("cache")
                return out

        name = self.router.name
        route_big = False
        small: ChatResult | None = None

        def run_small() -> ChatResult:
            """Reuse the first small answer when a later check decides to keep it."""
            nonlocal small
            small = self.backend.answer(self.small_model, question)
            out.add("small", small)
            return small

        if name == "always_big":
            route_big = True
        elif name == "always_small":
            route_big = False
        elif name == "random":
            # Hashing makes the baseline independent of evaluation order.
            key = request_key if request_key is not None else question
            fraction = int(digest([self.router.seed, key])[:13], 16) / float(16**13)
            route_big = fraction < self.router.threshold
        elif name == "heuristic":
            route_big = heuristic_score(question) >= self.router.threshold
        elif name == "knn":
            assert self.knn is not None
            vector = get_embedding()
            start = time.perf_counter()
            route_big = self.knn.predict(vector) >= self.router.threshold
            out.latency_s += time.perf_counter() - start
        elif name == "self_confidence":
            result = run_small()
            route_big = (
                not usable(result)
                or result.confidence is None
                or result.confidence < self.router.threshold
            )
        elif name == "cascade":
            result = run_small()
            if not usable(result):
                route_big = True
            else:
                check = self.backend.verify(question, result.content)
                out.add("verify", check)
                route_big = (
                    check.error is not None or check.content.strip().upper().rstrip(".") != "YES"
                )

        if route_big:
            result = self.backend.answer(self.big_model, question)
            out.add("big", result)
            out.model = self.big_model
            out.used_big = True
        else:
            result = small if small is not None else run_small()
            out.model = self.small_model

        out.content = result.content
        out.error = result.error
        out.cacheable = usable(result)
        if self.cache is not None and self.cache.mode != "disabled":
            vector = embedding.vector if embedding is not None else None
            self.cache.put(question, out, vector, namespace)
        return out


@dataclass
class FittedRouters:
    """All calibrated state needed to reproduce or serve the selected policies."""

    configs: dict[str, RouterConfig]
    knn: KNNModel
    cache_threshold: float | None = 0.94
    selected_router: str = "heuristic"
    cache_mode: str = "semantic"
    small_model: str = SMALL_MODEL
    big_model: str = BIG_MODEL

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-compatible data."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FittedRouters:
        """Restore calibrated state for the API without retraining."""
        values = dict(data)
        values["configs"] = {k: RouterConfig(**v) for k, v in data["configs"].items()}
        values["knn"] = KNNModel(**data["knn"])
        return cls(**values)

    def router(self, name: str) -> RouterConfig:
        """Return a copy so callers cannot accidentally change calibrated settings."""
        return replace(self.configs[name])


def candidate_thresholds(scores: list[float]) -> list[float]:
    """Enumerate distinct routing cutoffs from observed calibration scores."""
    finite = sorted({float(s) for s in scores if math.isfinite(s)})
    if not finite:
        return [0.0]
    return [finite[0], *finite[1:], finite[-1] + 1e-9]
