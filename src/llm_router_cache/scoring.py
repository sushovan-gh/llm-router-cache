"""Deterministic answer extraction and scoring; no LLM judge is needed."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from llm_router_cache.models import ChatResult, Item

_FINAL = re.compile(r"FINAL:", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def final_answer(content: str) -> str | None:
    """Extract the answer after the final marker, including a marker within a sentence.

    Ambiguous multi-line explanations are rejected rather than searched for a
    substring that happens to match the expected answer.
    """
    lines = [line.strip() for line in content.strip().splitlines() if line.strip()]
    if not lines:
        return None
    if any(_FINAL.search(line) for line in lines):
        # The final answer must be on the last line; trailing contradictions are invalid.
        markers = list(_FINAL.finditer(lines[-1]))
        if not markers:
            return None
        return lines[-1][markers[-1].end() :].strip() or None
    return lines[0] if len(lines) == 1 else None


def _sentence_answer(answer: str, item: Item) -> str:
    """Extract simple affirmative answers without relying on the expected value."""
    sentence = answer.strip().removesuffix(".")
    if re.search(
        r"\b(not|never|no|neither|could|might|may|maybe|or|if|incorrect)\b|n't", sentence, re.I
    ):
        return answer
    if item.kind == "numeric":
        match = re.fullmatch(
            r"(.+?)(?:\s+(?:is|equals)|\s*=)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
            sentence,
            flags=re.I,
        )
        if match:
            return match.group(2)
        locker = re.fullmatch(r"([A-Z][a-z]+) has locker (\d+)", sentence)
        if locker:
            person, number = locker.groups()
            asked = item.question.strip().splitlines()[-1] if item.question.strip() else ""
            owner = re.search(
                r"(?:([A-Z][a-z]+)'s locker number\?|locker number belongs to ([A-Z][a-z]+)\?)",
                asked,
            )
            if owner and person == (owner.group(1) or owner.group(2)):
                return number
    if item.kind == "text":
        # Accept a direct statement only when its relation matches the question.
        race = re.fullmatch(
            r"([A-Z][a-z]+) (?:finished (first|last)|(?:crossed the line|finished the race) (earlier))",
            sentence,
        )
        question = item.question.casefold()
        if race:
            name = race.group(1)
            order = race.group(2) or race.group(3)
            if (
                order in {"first", "earlier"} and ("first" in question or "earlier" in question)
            ) or (order == "last" and "last" in question):
                return name
        lives = re.fullmatch(r"(?:.+?\s+)?lives in ([A-Z][a-z]+)", sentence)
        if lives and ("where" in question or "which city" in question):
            return lives.group(1)
    return answer


def usable(result: ChatResult) -> bool:
    """Reject transport failures, empty answers and truncated generations."""
    return (
        result.error is None
        and result.done_reason != "length"
        and final_answer(result.content) is not None
    )


def numeric_equal(left: str, right: str) -> bool:
    """Compare decimal values exactly, allowing thousands separators."""
    left, right = left.strip(), right.strip()
    if not _NUMBER.fullmatch(left) or not _NUMBER.fullmatch(right):
        return False
    try:
        return Decimal(left.replace(",", "")) == Decimal(right.replace(",", ""))
    except InvalidOperation:
        return False


def is_correct(result: ChatResult | None, item: Item) -> bool:
    """Score against ground truth, keeping formatting tasks case-sensitive."""
    if result is None or not usable(result):
        return False
    got = final_answer(result.content)
    if got is None:
        return False
    if item.kind == "format":
        return got == item.answer
    got = _sentence_answer(got, item)
    if item.kind == "numeric":
        # A final period ends the sentence; it does not change the numeric value.
        return numeric_equal(got.removesuffix("."), item.answer)
    return got.casefold().removesuffix(".") == item.answer.casefold()
