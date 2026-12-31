"""Check workload reproducibility, split isolation and scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from llm_router_cache.dataset import cache_workload, generate, load_dataset, originals, save_dataset
from llm_router_cache.models import ChatResult
from llm_router_cache.scoring import final_answer, is_correct


def test_default_workload_is_balanced_and_reproducible(tmp_path: Path) -> None:
    """Keep generated data stable and prevent related questions from crossing splits."""
    items = generate()
    assert items == generate()
    assert len(items) == 72 * 3
    assert len({it.question for it in items}) == len(items)
    for split, count in (("calibration", 32), ("test", 40)):
        base = originals(items, split)
        counts = Counter((it.category, it.tier) for it in base)
        assert len(counts) == 8
        assert set(counts.values()) == {count // 8}
    calibration = {it.family for it in items if it.split == "calibration"}
    test = {it.family for it in items if it.split == "test"}
    assert not calibration & test
    grouped = {(it.family, it.variant): it for it in items}
    for family in calibration | test:
        base = grouped[(family, "original")]
        para = grouped[(family, "paraphrase")]
        trap = grouped[(family, "trap")]
        assert (base.answer, base.equivalence) == (para.answer, para.equivalence)
        assert base.answer != trap.answer
        assert base.equivalence != trap.equivalence
    path = tmp_path / "data.jsonl"
    save_dataset(path, items)
    assert load_dataset(path) == items


def test_cache_stream_starts_with_unique_originals() -> None:
    """Ensure probes occur after their family's original question."""
    stream = cache_workload(generate(), "test")
    assert len(stream) == 56
    seen: set[str] = set()
    for i, item in enumerate(stream):
        if i >= 16 and item.variant != "original":
            assert item.family in seen
        seen.add(item.family)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("FINAL: 12.0", True),
        ("12", True),
        ("work\nFINAL: 12", True),
        ("FINAL: 13", False),
        ("The answer could be 12 or 13", False),
        ("FINAL: 12\nFINAL: 13", False),
        ("", False),
    ],
)
def test_numeric_scoring(content: str, expected: bool) -> None:
    """Avoid giving credit when a correct number merely appears in an explanation."""
    item = next(it for it in generate() if it.kind == "numeric")
    item = replace(item, answer="12")
    assert is_correct(ChatResult(content=content, latency_s=1), item) is expected


def test_format_and_failure_scoring() -> None:
    """Require exact formatting and reject truncated or failed calls."""
    item = next(it for it in generate() if it.kind == "format")
    assert is_correct(ChatResult("FINAL: " + item.answer, 1), item)
    assert not is_correct(ChatResult("FINAL: " + item.answer.swapcase(), 1), item)
    assert not is_correct(ChatResult("FINAL: " + item.answer, 1, done_reason="length"), item)
    assert not is_correct(ChatResult("FINAL: " + item.answer, 1, error="timeout"), item)
    assert final_answer("one\ntwo") is None


@pytest.mark.parametrize(
    ("question", "kind", "answer", "content", "expected"),
    [
        ("Who finished first?", "text", "Nadia", "Reasoning. FINAL: Nadia", True),
        ("Who finished first?", "text", "Nadia", "Nadia finished first.", True),
        ("Who finished first?", "text", "Nadia", "Nadia finished last.", False),
        ("Who finished first?", "text", "Nadia", "Nadia did not finish first.", False),
        ("Who finished first?", "text", "Nadia", "Sofia finished first.", False),
        ("What is the locker number?", "numeric", "678", "Omar's locker number is 678.", True),
        ("What is the locker number?", "numeric", "678", "Omar's locker number is not 678.", False),
        ("What is the locker number?", "numeric", "678", "It is 678 or 679.", False),
        ("Sort the words.", "format", "A,B", "FINAL: A, B", False),
        ("Compute 75 * 19 - 45.", "numeric", "1380", "FINAL: 1380.", True),
        ("What is 26 - 9?", "numeric", "17", "Final: 17", True),
        ("What is 26 - 9?", "numeric", "17", "work\nfinal: 17", True),
        ("What is 26 - 9?", "numeric", "17", "Final: 17\nActually, 18.", False),
        ("What is 26 - 9?", "numeric", "17", "FINAL: 17..", False),
        ("What is 26 - 9?", "numeric", "17", "FINAL: 18.", False),
        ("Which locker number belongs to Omar?", "numeric", "678", "Omar has locker 678.", True),
        ("Context: Tessa has locker 678.\nQuestion: What is Omar's locker number?",
         "numeric", "678", "Tessa has locker 678.", False),
        ("Which of the two crossed the line earlier?", "text", "Nadia",
         "Nadia crossed the line earlier.", True),
        ("Who finished first?", "text", "Nadia", "Nadia finished the race earlier.", True),
        ("Who finished last?", "text", "Nadia", "Nadia crossed the line earlier.", False),
        ("Return RIVER-SILVER.", "format", "RIVER-SILVER", "Final: RIVER-SILVER.", False),
    ],
)
def test_sentence_answers(
    question: str, kind: str, answer: str, content: str, expected: bool
) -> None:
    """Accept clear equivalent sentences found in the pilot without accepting contradictions."""
    item = replace(generate()[0], question=question, kind=kind, answer=answer)
    assert is_correct(ChatResult(content, 1), item) is expected
