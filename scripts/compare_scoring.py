"""Compare accuracy before and after the offline scoring correction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router_cache.models import write_csv  # noqa: E402
from llm_router_cache.report import label, read_rows  # noqa: E402


def counts(path: Path) -> list[int]:
    """Return correct and total counts for the saved live audit."""
    rows = read_rows(path)
    return [sum(row["correct"] == "True" for row in rows), len(rows)]


def main() -> None:
    """Build a per-configuration comparison from two saved evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "results" / "v1-before-scoring-fix")
    parser.add_argument("--after", type=Path, default=ROOT / "results" / "v1")
    args = parser.parse_args()
    before = read_rows(args.before / "summary.csv")
    after = read_rows(args.after / "summary.csv")
    if len(before) != len(after):
        raise RuntimeError("The two evaluations contain different numbers of configurations")
    output = []
    for old, new in zip(before, after, strict=True):
        if (old["experiment"], label(old)) != (new["experiment"], label(new)):
            raise RuntimeError("Configuration order differs between evaluations")
        output.append(
            {
                "experiment": new["experiment"],
                "configuration": label(new),
                "requests": new["requests"],
                "correct_before": round(old["accuracy"] * int(old["requests"])),
                "correct_after": round(new["accuracy"] * int(new["requests"])),
                "accuracy_before": old["accuracy"],
                "accuracy_after": new["accuracy"],
            }
        )
    old_live = counts(args.before / "live_audit.csv")
    new_live = counts(args.after / "live_audit.csv")
    output.append(
        {
            "experiment": "live_audit",
            "configuration": "live audit",
            "requests": new_live[1],
            "correct_before": old_live[0],
            "correct_after": new_live[0],
            "accuracy_before": old_live[0] / old_live[1],
            "accuracy_after": new_live[0] / new_live[1],
        }
    )
    write_csv(args.after / "scoring_comparison.csv", output)


if __name__ == "__main__":
    main()
