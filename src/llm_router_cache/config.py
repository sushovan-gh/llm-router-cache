"""Fixed experiment settings shared by collection, calibration and serving."""

from __future__ import annotations

from dataclasses import dataclass

SMALL_MODEL = "qwen2.5:1.5b-instruct"
BIG_MODEL = "qwen2.5:7b-instruct"
EMBED_MODEL = "nomic-embed-text"
SEED = 42
CACHE_THRESHOLDS = (0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98)
RTX_4090_HOURLY_USD = 0.74

ANSWER_SYSTEM = (
    "Answer the user's question. If the answer is immediate, reply with one line only: "
    "FINAL: <answer>. If it needs calculation or several steps, write at most two short lines "
    "of reasoning, then end with a separate line: FINAL: <answer>. "
    "Preserve any capitalization, punctuation and spacing requested by the user."
)
VERIFY_SYSTEM = (
    "Check the candidate answer to the question by solving the question yourself. "
    "Reply with exactly YES if the candidate is fully correct, including any requested format. "
    "Otherwise reply with exactly NO."
)


@dataclass(frozen=True)
class DatasetSize:
    """Number of independent question families, balanced across categories and tiers."""

    calibration: int = 32
    test: int = 40
    cache_calibration: int = 8
    cache_test: int = 16
