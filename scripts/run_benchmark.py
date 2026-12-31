"""Collect real measurements, resume interrupted runs, or reevaluate saved calls offline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router_cache.benchmark import benchmark_lock, execute  # noqa: E402
from llm_router_cache.config import BIG_MODEL, SMALL_MODEL, DatasetSize  # noqa: E402
from llm_router_cache.ollama import DEFAULT_URL  # noqa: E402
from llm_router_cache.report import make_report  # noqa: E402


def main() -> None:
    """Parse command-line options; rerunning the same output directory resumes it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "workload.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "fresh")
    parser.add_argument("--small-model", default=SMALL_MODEL)
    parser.add_argument("--big-model", default=BIG_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_URL)
    parser.add_argument("--offline", action="store_true", help="Use saved calls only")
    parser.add_argument("--pilot", action="store_true", help="Measure eight calibration questions")
    parser.add_argument(
        "--live-audit", type=int, default=8, help="Number of live end-to-end requests"
    )
    args = parser.parse_args()
    if args.pilot and args.offline:
        parser.error("--pilot and --offline cannot be combined")
    options = dict(
        data_path=args.data,
        output=args.output,
        size=DatasetSize(),
        small_model=args.small_model,
        big_model=args.big_model,
        base_url=args.ollama_url,
        offline=args.offline,
        audit_count=args.live_audit,
        pilot=args.pilot,
        report=make_report,
    )
    if args.offline:
        execute(**options)  # type: ignore[arg-type]
    else:
        with benchmark_lock():
            execute(**options)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
