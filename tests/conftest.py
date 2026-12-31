"""Offline fixtures shared by all tests."""

from __future__ import annotations

import hashlib
import socket
from typing import Any

import pytest

from llm_router_cache.config import BIG_MODEL, SMALL_MODEL, DatasetSize
from llm_router_cache.dataset import generate
from llm_router_cache.models import ChatResult, EmbedResult, Item


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an accidental live model call fail immediately."""

    def denied(*args: Any, **kwargs: Any) -> Any:
        """Reject network access during offline tests."""
        raise AssertionError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


class FakeBackend:
    """Deterministic backend; small-model errors depend on synthetic fixture labels."""

    def __init__(self, items: list[Item]) -> None:
        """Index fixture questions to produce known answers."""
        self.items = {it.question: it for it in items}
        self.calls: list[tuple[str, str]] = []

    def answer(self, model: str, question: str) -> ChatResult:
        """Return a wrong answer for some small-model hard questions."""
        self.calls.append((model, question))
        item = self.items[question]
        if model == SMALL_MODEL:
            wrong = item.tier == "hard"
            return ChatResult(
                content="FINAL: 999999" if wrong else f"FINAL: {item.answer}",
                latency_s=1.0,
                prompt_tokens=20,
                output_tokens=4,
                confidence=0.6 if wrong else 0.98,
            )
        assert model == BIG_MODEL
        return ChatResult(
            content=f"FINAL: {item.answer}",
            latency_s=5.0,
            prompt_tokens=20,
            output_tokens=8,
        )

    def verify(self, question: str, answer: str) -> ChatResult:
        """Reject fixture answers marked as wrong."""
        self.calls.append(("verify", question))
        text = "NO" if answer == "FINAL: 999999" else "YES"
        return ChatResult(content=text, latency_s=0.5, prompt_tokens=30, output_tokens=1)

    def embed(self, question: str) -> EmbedResult:
        """Map paraphrases to identical vectors while distinguishing other questions."""
        self.calls.append(("embed", question))
        item = self.items[question]
        vector = [0.0] * 256
        value = hashlib.sha256(f"{item.family}:{item.equivalence}".encode()).digest()
        vector[int.from_bytes(value[:2], "big") % 256] = 1.0
        return EmbedResult(vector=vector, latency_s=0.1, tokens=10)


@pytest.fixture
def small_size() -> DatasetSize:
    """Use a reduced balanced workload to keep end-to-end tests fast."""
    return DatasetSize(calibration=16, test=8, cache_calibration=8, cache_test=8)


@pytest.fixture
def items(small_size: DatasetSize) -> list[Item]:
    """Generate the reduced workload."""
    return generate(small_size)


@pytest.fixture
def backend(items: list[Item]) -> FakeBackend:
    """Create a fresh mock for each test."""
    return FakeBackend(items)
