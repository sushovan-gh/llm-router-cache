"""Seeded synthetic QA workload with paraphrases and near-duplicate traps."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from llm_router_cache.config import SEED, DatasetSize
from llm_router_cache.models import Item

CATEGORIES = ("arithmetic", "lookup", "reasoning", "formatting")
TIERS = ("easy", "hard")
NAMES = (
    "Mira",
    "Tobin",
    "Lena",
    "Omar",
    "Priya",
    "Jonas",
    "Amara",
    "Felix",
    "Nadia",
    "Elio",
    "Tessa",
    "Ravi",
    "Sofia",
    "Hugo",
    "Imani",
    "Kenji",
)
WORDS = (
    "maple",
    "river",
    "stone",
    "amber",
    "cloud",
    "field",
    "lemon",
    "pearl",
    "winter",
    "garden",
    "silver",
    "orange",
    "forest",
    "harbor",
    "meadow",
    "pencil",
)
CITIES = ("Dover", "Kent", "Bath", "York", "Leeds", "Ely", "Exeter", "Derby")


class Family:
    """Temporary generated family before split assignment."""

    def __init__(
        self,
        original: str,
        paraphrase: str,
        trap: str,
        answer: object,
        trap_answer: object,
        kind: str,
        trap_type: str,
    ) -> None:
        """Store equivalent questions together with a superficially similar trap."""
        self.original = original
        self.paraphrase = paraphrase
        self.trap = trap
        self.answer = str(answer)
        self.trap_answer = str(trap_answer)
        self.kind = kind
        self.trap_type = trap_type


Generator = Callable[[random.Random, int], Family]


def easy_arithmetic(rng: random.Random, i: int) -> Family:
    """Alternate number changes and operator changes, sometimes hiding easy work in prose."""
    a, b = rng.randint(11, 49), rng.randint(2, 9)
    original = f"What is {a} + {b}?"
    paraphrase = f"Add {b} to {a}. What is the sum?"
    if i % 3 == 0:
        original = (
            "I am preparing a short note for my team and would like to double-check one number "
            f"before sending it this afternoon. Could you please tell me what {a} plus {b} equals?"
        )
    if i % 2 == 0:
        c = b + rng.randint(1, 5)
        return Family(
            original, paraphrase, f"What is {a} + {c}?", a + b, a + c, "numeric", "number"
        )
    return Family(original, paraphrase, f"What is {a} - {b}?", a + b, a - b, "numeric", "operation")


def hard_arithmetic(rng: random.Random, i: int) -> Family:
    """Use short multi-operation expressions so question length alone is not reliable."""
    a, b, c = rng.randint(23, 89), rng.randint(13, 39), rng.randint(21, 190)
    if i % 2 == 0:
        return Family(
            f"Compute ({a} * {b}) - {c}.",
            f"What number results from multiplying {a} by {b} and then subtracting {c}?",
            f"Compute ({a} * {b}) + {c}.",
            a * b - c,
            a * b + c,
            "numeric",
            "operation",
        )
    d = a + rng.choice((-7, -4, 3, 6))
    return Family(
        f"Compute ({a} * {b}) - {c}.",
        f"Find the value of {a} times {b}, minus {c}.",
        f"Compute ({d} * {b}) - {c}.",
        a * b - c,
        d * b - c,
        "numeric",
        "number",
    )


def easy_lookup(rng: random.Random, i: int) -> Family:
    """Ask for one value among similar records; traps change the entity or its context."""
    people = rng.sample(NAMES, 3)
    codes = rng.sample(range(120, 980), 4)
    ctx = " ".join(f"{p} has locker {c}." for p, c in zip(people, codes[:3], strict=True))
    original = f"Context: {ctx}\nQuestion: What is {people[0]}'s locker number?"
    paraphrase = f"Context: {ctx}\nQuestion: Which locker number belongs to {people[0]}?"
    if i % 2 == 0:
        trap = f"Context: {ctx}\nQuestion: What is {people[1]}'s locker number?"
        return Family(original, paraphrase, trap, codes[0], codes[1], "numeric", "entity")
    changed = ctx.replace(
        f"{people[0]} has locker {codes[0]}.", f"{people[0]} has locker {codes[3]}."
    )
    trap = f"Context: {changed}\nQuestion: What is {people[0]}'s locker number?"
    return Family(original, paraphrase, trap, codes[0], codes[3], "numeric", "context")


def hard_lookup(rng: random.Random, i: int) -> Family:
    """Require following references across records rather than matching one label."""
    p = rng.sample(NAMES, 4)
    cities = rng.sample(CITIES, 4)
    # p[j] mentors p[(j + 1) % 4], and each person lives in a different city.
    lines: list[str] = []
    for j in range(4):
        lines.append(f"{p[j]}'s mentor is {p[(j + 1) % 4]}.")
        lines.append(f"{p[j]} lives in {cities[j]}.")
    rng.shuffle(lines)
    ctx = " ".join(lines)
    target = 0
    original = (
        f"Context: {ctx}\nQuestion: In which city does the mentor of {p[target]}'s mentor live?"
    )
    paraphrase = (
        f"Context: {ctx}\nQuestion: Find {p[target]}'s mentor, then that person's mentor. "
        "Where does the last person live?"
    )
    if i % 2 == 0:
        trap = f"Context: {ctx}\nQuestion: In which city does the mentor of {p[target]} live?"
        return Family(original, paraphrase, trap, cities[2], cities[1], "text", "relation")
    trap = f"Context: {ctx}\nQuestion: In which city does the mentor of {p[1]}'s mentor live?"
    return Family(original, paraphrase, trap, cities[2], cities[3], "text", "entity")


def easy_reasoning(rng: random.Random, i: int) -> Family:
    """Simple comparisons with inverse questions as traps."""
    p = rng.sample(NAMES, 2)
    original = f"{p[0]} finished the race before {p[1]}. Who finished first?"
    paraphrase = (
        f"{p[1]} finished the race after {p[0]}. Which of the two crossed the line earlier?"
    )
    if i % 2 == 0:
        trap = f"{p[0]} finished the race before {p[1]}. Who finished last?"
    else:
        trap = f"{p[0]} finished the race after {p[1]}. Who finished first?"
    return Family(original, paraphrase, trap, p[0], p[1], "text", "relation")


def hard_reasoning(rng: random.Random, i: int) -> Family:
    """Combine ordering or inventory changes across several dependent steps."""
    if i % 2 == 0:
        p = rng.sample(NAMES, 5)
        statements = [f"{p[j]} is taller than {p[j + 1]}." for j in range(4)]
        rng.shuffle(statements)
        ctx = " ".join(statements)
        return Family(
            f"{ctx}\nWho is the third tallest person?",
            f"{ctx}\nIf these five people are ordered from tallest to shortest, who stands in position 3?",
            f"{ctx}\nWho is the second shortest person?",
            p[2],
            p[3],
            "text",
            "relation",
        )
    person = rng.choice(NAMES)
    start = rng.randint(30, 90)
    boxes, per_box = rng.randint(3, 8), rng.randint(6, 15)
    daily, days = rng.randint(4, 12), rng.randint(2, 5)
    original = (
        f"{person} has {start} books. {person} receives {boxes} boxes with {per_box} books each, "
        f"then sells {daily} books per day for {days} days. How many books remain?"
    )
    paraphrase = (
        f"Starting with {start} books, {person} gets {boxes} shipments of {per_box} books. "
        f"Over the next {days} days, {daily} books are sold each day. What is the remaining number?"
    )
    other = days + 1
    trap = original.replace(f"for {days} days", f"for {other} days")
    return Family(
        original,
        paraphrase,
        trap,
        start + boxes * per_box - daily * days,
        start + boxes * per_box - daily * other,
        "numeric",
        "number",
    )


def easy_format(rng: random.Random, i: int) -> Family:
    """Simple transformations scored with case-sensitive matching."""
    words = rng.sample(WORDS, 2)
    pair = " ".join(words)
    joined = "-".join(w.upper() for w in words)
    original = f'Return these two words in uppercase, joined by a hyphen: "{pair}".'
    paraphrase = f'Take the words "{pair}", convert every letter to uppercase, and put "-" between the words.'
    if i % 2 == 0:
        trap = f'Return these two words in uppercase, joined by an underscore: "{pair}".'
        return Family(
            original,
            paraphrase,
            trap,
            joined,
            "_".join(w.upper() for w in words),
            "format",
            "format",
        )
    trap = f'Return these two words in lowercase, joined by a hyphen: "{pair}".'
    return Family(original, paraphrase, trap, joined, "-".join(words), "format", "format")


def hard_format(rng: random.Random, i: int) -> Family:
    """Require filtering, sorting and joining while preserving exact output formatting."""
    words = rng.sample(WORDS, 5)
    # Ensure a nonempty filtered subset with at least two distinct lengths.
    shown = ", ".join(words)
    selected = sorted(w for w in words if len(w) >= 6)
    if len(selected) < 2:
        words = ["winter", "garden", *rng.sample(["maple", "river", "cloud", "pearl"], 3)]
        rng.shuffle(words)
        shown = ", ".join(words)
        selected = sorted(w for w in words if len(w) >= 6)
    original = (
        f"From this list: {shown}. Keep words with at least 6 letters, sort them alphabetically, "
        "uppercase the first letter of each, and join them with commas and no spaces."
    )
    paraphrase = (
        f"Words: {shown}. Retain only those whose length is 6 or more. Arrange the retained words "
        "in alphabetical order, capitalize each one's initial letter, and separate them using commas without spaces."
    )
    formatted = [w.capitalize() for w in selected]
    reversed_words = list(reversed(formatted))
    trap = original.replace("sort them alphabetically", "sort them in reverse alphabetical order")
    return Family(
        original,
        paraphrase,
        trap,
        ",".join(formatted),
        ",".join(reversed_words),
        "format",
        "operation",
    )


GENERATORS: dict[tuple[str, str], Generator] = {
    ("arithmetic", "easy"): easy_arithmetic,
    ("arithmetic", "hard"): hard_arithmetic,
    ("lookup", "easy"): easy_lookup,
    ("lookup", "hard"): hard_lookup,
    ("reasoning", "easy"): easy_reasoning,
    ("reasoning", "hard"): hard_reasoning,
    ("formatting", "easy"): easy_format,
    ("formatting", "hard"): hard_format,
}


def generate(size: DatasetSize | None = None, seed: int = SEED) -> list[Item]:
    """Generate balanced splits, keeping every related question in a single split."""
    size = size or DatasetSize()
    rng = random.Random(seed)
    items: list[Item] = []
    seen: set[str] = set()
    strata = [(c, t) for c in CATEGORIES for t in TIERS]

    for split, count in (("calibration", size.calibration), ("test", size.test)):
        counters = {s: 0 for s in strata}
        for n in range(count):
            category, tier = strata[n % len(strata)]
            index = counters[(category, tier)]
            counters[(category, tier)] += 1
            for _ in range(100):
                fam = GENERATORS[(category, tier)](rng, index)
                texts = [fam.original, fam.paraphrase, fam.trap]
                different = (
                    float(fam.answer) != float(fam.trap_answer)
                    if fam.kind == "numeric"
                    else fam.answer.casefold() != fam.trap_answer.casefold()
                    or (fam.kind == "format" and fam.answer != fam.trap_answer)
                )
                if different and len(set(texts)) == 3 and not any(t in seen for t in texts):
                    break
            else:
                raise RuntimeError(f"Could not generate a unique {category}/{tier} family")
            seen.update(texts)
            family = f"{split}_{n:03d}"
            for variant, question in zip(("original", "paraphrase", "trap"), texts, strict=True):
                is_trap = variant == "trap"
                items.append(
                    Item(
                        id=f"{family}_{variant}",
                        family=family,
                        split=split,
                        category=category,
                        tier=tier,
                        variant=variant,
                        question=question,
                        answer=fam.trap_answer if is_trap else fam.answer,
                        kind=fam.kind,
                        equivalence=f"{family}_{'trap' if is_trap else 'base'}",
                    )
                )
    return items


def originals(items: list[Item], split: str) -> list[Item]:
    """Return one question per family for routing experiments."""
    return [it for it in items if it.split == split and it.variant == "original"]


def cache_workload(
    items: list[Item], split: str, size: DatasetSize | None = None, seed: int = SEED
) -> list[Item]:
    """Build a deterministic stream: seed questions first, then mixed probes.

    The first pass makes every later probe able to find its earlier counterpart.
    Exact repeats distinguish ordinary exact caching from semantic caching.
    """
    size = size or DatasetSize()
    count = size.cache_calibration if split == "calibration" else size.cache_test
    base = originals(items, split)[:count]
    families = {it.family for it in base}
    rng = random.Random(seed + (0 if split == "calibration" else 1))
    first = list(base)
    rng.shuffle(first)
    probes = [it for it in items if it.family in families and it.variant != "original"]
    probes.extend(base[::2])
    rng.shuffle(probes)
    return first + probes


def save_dataset(path: Path, items: list[Item]) -> None:
    """Save JSONL so the exact workload can be reviewed and reused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(asdict(it), ensure_ascii=False) + "\n" for it in items),
        encoding="utf-8",
    )


def load_dataset(path: Path) -> list[Item]:
    """Load a previously generated workload."""
    return [
        Item(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
