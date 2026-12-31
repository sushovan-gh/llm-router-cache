"""Bounded in-process exact and semantic cache using an exhaustive NumPy index."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from llm_router_cache.models import Outcome


def normalize(vector: list[float]) -> NDArray[np.float64]:
    """Normalize once so cosine similarity reduces to a dot product."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Embedding must be a finite, non-empty vector")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Embedding must have a non-zero norm")
    return arr / norm


def normalize_text(text: str) -> str:
    """Ignore only whitespace differences; casing and numbers can change an answer."""
    return " ".join(text.split())


def number_signature(text: str) -> tuple[str, ...]:
    """Preserve numeric order because reversing operands can change the result."""
    return tuple(re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?|(?<=\w)\d+(?:\.\d+)?", text))


@dataclass
class Entry:
    """Stored answer together with the evidence used to decide reuse."""

    id: int
    question: str
    outcome: Outcome
    vector: NDArray[np.float64] | None


@dataclass(frozen=True)
class Lookup:
    """Cache lookup result; a miss may still report the nearest similarity."""

    entry: Entry | None
    similarity: float | None = None


class SemanticCache:
    """LRU cache that searches only identical namespaces.

    An in-process exact scan avoids extra dependencies and is sufficient for a
    few thousand entries. The benchmark recreates it for every configuration.
    """

    def __init__(
        self,
        mode: str = "semantic",
        threshold: float = 0.94,
        capacity: int = 1000,
    ) -> None:
        """Select disabled, exact, semantic or number-guarded semantic matching."""
        if mode not in {"disabled", "exact", "semantic", "guarded"}:
            raise ValueError(f"Unknown cache mode: {mode}")
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("Cosine threshold must be between -1 and 1")
        if capacity <= 0:
            raise ValueError("Cache capacity must be positive")
        self.mode = mode
        self.threshold = threshold
        self.capacity = capacity
        self._entries: OrderedDict[int, tuple[str, Entry]] = OrderedDict()
        self._next_id = 0

    @property
    def needs_embedding(self) -> bool:
        """Avoid embedding calls when exact matching is sufficient."""
        return self.mode in {"semantic", "guarded"}

    def lookup(
        self, question: str, vector: list[float] | None = None, namespace: str = ""
    ) -> Lookup:
        """Prefer an exact match, then use the nearest eligible semantic candidate."""
        if self.mode == "disabled":
            return Lookup(None)
        normalized = normalize_text(question)
        candidates = [e for ns, e in self._entries.values() if ns == namespace]
        for entry in candidates:
            if normalize_text(entry.question) == normalized:
                self._touch(entry.id)
                return Lookup(entry, 1.0)
        if not self.needs_embedding or vector is None:
            return Lookup(None)
        query = normalize(vector)
        best: Entry | None = None
        best_score: float | None = None
        signature = number_signature(question)
        for entry in candidates:
            if entry.vector is None:
                continue
            if self.mode == "guarded" and number_signature(entry.question) != signature:
                continue
            score = float(np.dot(query, entry.vector))
            if best_score is None or score > best_score:
                best, best_score = entry, score
        if best is not None and best_score is not None and best_score >= self.threshold:
            self._touch(best.id)
            return Lookup(best, best_score)
        return Lookup(None, best_score)

    def _touch(self, entry_id: int) -> None:
        """Mark an entry as recently used for LRU eviction."""
        self._entries.move_to_end(entry_id)

    def put(
        self,
        question: str,
        outcome: Outcome,
        vector: list[float] | None = None,
        namespace: str = "",
    ) -> int | None:
        """Store usable generated answers; failed responses must not persist."""
        if self.mode == "disabled" or not outcome.cacheable or outcome.error:
            return None
        entry_id = self._next_id
        self._next_id += 1
        stored = replace(outcome, trace=list(outcome.trace))
        vec = normalize(vector) if vector is not None and self.needs_embedding else None
        self._entries[entry_id] = (namespace, Entry(entry_id, question, stored, vec))
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return entry_id

    @property
    def next_id(self) -> int:
        """Identify insertions so offline evaluation can trace cached answers to their source."""
        return self._next_id

    def __len__(self) -> int:
        """Return the current number of stored entries."""
        return len(self._entries)
