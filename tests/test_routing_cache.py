"""Test routing decisions, accounting and cache matching without a model."""

from __future__ import annotations

from dataclasses import replace

import pytest

from llm_router_cache.cache import SemanticCache
from llm_router_cache.config import SMALL_MODEL
from llm_router_cache.models import Item, Outcome
from llm_router_cache.routers import ROUTERS, KNNModel, RouterConfig, Service
from tests.conftest import FakeBackend


@pytest.mark.parametrize("name", ROUTERS)
def test_every_router_serves_requests(name: str, items: list[Item], backend: FakeBackend) -> None:
    """Check that all policies return an answer and charge every model call."""
    knn = KNNModel(
        vectors=[backend.embed(it.question).vector for it in items[:4]],
        labels=[0, 1, 0, 1],
        k=3,
    )
    backend.calls.clear()
    service = Service(
        backend, RouterConfig(name, 0.8 if name == "self_confidence" else 0.5), knn=knn
    )
    item = items[1]
    out = service.serve(item.question)
    assert out.content
    assert out.llm_calls == sum(call != "embed" for call, _ in backend.calls)


def test_cascade_charges_discarded_small_answer(items: list[Item], backend: FakeBackend) -> None:
    """Escalation must include the time and tokens spent on rejected answers."""
    hard = next(it for it in items if it.tier == "hard")
    out = Service(backend, RouterConfig("cascade")).serve(hard.question)
    assert out.used_big
    assert out.trace == ["small", "verify", "big"]
    assert out.latency_s == pytest.approx(6.5)
    assert out.output_tokens == 13


@pytest.mark.parametrize("error_kind", ["missing_confidence", "truncated"])
def test_confidence_escalates_when_uncertain(
    error_kind: str, items: list[Item], backend: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not accept a small answer when confidence is absent or generation was cut off."""
    original = backend.answer

    def changed(model: str, question: str):  # type: ignore[no-untyped-def]
        """Alter only the small model's response."""
        result = original(model, question)
        if model == SMALL_MODEL:
            if error_kind == "missing_confidence":
                return replace(result, confidence=None)
            return replace(result, done_reason="length")
        return result

    monkeypatch.setattr(backend, "answer", changed)
    out = Service(backend, RouterConfig("self_confidence", 0.8)).serve(items[0].question)
    assert out.used_big


def test_cache_hit_reuses_embedding_and_skips_generation(
    items: list[Item], backend: FakeBackend
) -> None:
    """A semantic hit should cost only an embedding and cache lookup."""
    cache = SemanticCache("semantic", 0.94)
    service = Service(
        backend,
        RouterConfig("knn", 0.5),
        cache=cache,
        knn=KNNModel([backend.embed(items[0].question).vector], [0]),
    )
    base, para, trap = items[:3]
    backend.calls.clear()
    first = service.serve(base.question)
    assert not first.cache_hit
    assert sum(c == "embed" for c, _ in backend.calls) == 1
    second = service.serve(para.question)
    assert second.cache_hit and second.llm_calls == 0
    assert second.content == first.content
    third = service.serve(trap.question)
    assert not third.cache_hit
    isolated = service.serve(base.question, namespace="another-user")
    assert not isolated.cache_hit


def test_threshold_guard_eviction_and_failures() -> None:
    """Verify cache boundaries, numeric filtering and bounded storage."""
    good = Outcome(content="FINAL: 5", model=SMALL_MODEL)
    cache = SemanticCache("guarded", 0.9, capacity=2)
    cache.put("What is 2 + 3?", good, [1.0, 0.0])
    assert cache.lookup("Add 2 and 3", [1.0, 0.0]).entry is not None
    assert cache.lookup("What is 3 + 2?", [1.0, 0.0]).entry is None
    assert cache.lookup("Different", [0.0, 1.0]).entry is None
    assert cache.put("bad", replace(good, error="failed"), [1.0, 0.0]) is None
    cache.put("What is 4 + 1?", good, [0.0, 1.0])
    cache.lookup("What is 2 + 3?", [1.0, 0.0])
    cache.put("What is 6 + 1?", good, [0.5, 0.5])
    assert len(cache) == 2
    assert cache.lookup("What is 4 + 1?", [0.0, 1.0]).entry is None

    exact = SemanticCache("exact")
    exact.put("Hello  world", good)
    assert exact.lookup("Hello world").entry is not None
    assert exact.lookup("hello world").entry is None


def test_random_routing_is_reproducible(items: list[Item], backend: FakeBackend) -> None:
    """Keep the random baseline stable across repeated evaluations."""
    service = Service(backend, RouterConfig("random", 0.5))
    first = [service.serve(it.question).used_big for it in items]
    second = [service.serve(it.question).used_big for it in items]
    assert first == second
    assert any(first) and not all(first)
