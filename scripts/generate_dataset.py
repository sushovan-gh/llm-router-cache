"""Generate the deterministic local workload without downloading a dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router_cache.config import SEED  # noqa: E402
from llm_router_cache.dataset import generate, save_dataset  # noqa: E402


def main() -> None:
    """Write the default workload to JSONL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "workload.jsonl")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    items = generate(seed=args.seed)
    save_dataset(args.output, items)
    print(f"Wrote {len(items)} questions to {args.output}")


if __name__ == "__main__":
    main()
