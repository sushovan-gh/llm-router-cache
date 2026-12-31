"""Shared data types and small persistence helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Item:
    """One question; only `question` and `format_hint` are visible to the serving path."""

    id: str
    family: str
    split: str
    category: str
    tier: str
    variant: str
    question: str
    answer: str
    kind: str
    equivalence: str

    def public(self) -> Request:
        """Hide labels so routing cannot exploit the dataset's difficulty metadata."""
        return Request(question=self.question)


@dataclass(frozen=True)
class Request:
    """A user request without benchmark ground truth."""

    question: str


@dataclass(frozen=True)
class ChatResult:
    """Model output and the measurements needed to charge each routed request."""

    content: str
    latency_s: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    confidence: float | None = None
    done_reason: str = "stop"
    error: str | None = None


@dataclass(frozen=True)
class EmbedResult:
    """Embedding vector with its own measured serving cost."""

    vector: list[float]
    latency_s: float
    tokens: int = 0


class Backend(Protocol):
    """Common interface for live Ollama and recorded benchmark calls."""

    def answer(self, model: str, question: str) -> ChatResult:
        """Generate an answer with the specified model."""
        ...

    def verify(self, question: str, answer: str) -> ChatResult:
        """Ask the small model whether a candidate answer is correct."""
        ...

    def embed(self, question: str) -> EmbedResult:
        """Embed a complete request."""
        ...


@dataclass
class Outcome:
    """Result of serving one request, including every call that contributed to it."""

    content: str = ""
    model: str = ""
    used_big: bool = False
    cache_hit: bool = False
    cache_source: int | None = None
    similarity: float | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    embed_tokens: int = 0
    llm_calls: int = 0
    error: str | None = None
    cacheable: bool = True
    trace: list[str] = field(default_factory=list)

    def add(self, label: str, result: ChatResult) -> None:
        """Account for discarded attempts too, because escalations pay for both models."""
        self.latency_s += result.latency_s
        self.prompt_tokens += result.prompt_tokens
        self.output_tokens += result.output_tokens
        self.llm_calls += 1
        self.trace.append(label)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for cache storage and result files."""
        return asdict(self)


def digest(value: Any) -> str:
    """Create a stable key that changes whenever recorded inputs or settings change."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace a file atomically so an interrupted run cannot corrupt saved progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write tabular results, rejecting empty output that would hide a failed experiment."""
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
