"""Regenerate Markdown tables and PNG charts without contacting a model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router_cache.report import make_report  # noqa: E402


def main() -> None:
    """Read the requested results directory and rebuild its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "results" / "v1")
    make_report(parser.parse_args().output)


if __name__ == "__main__":
    main()
