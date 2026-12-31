"""Protect the published recordings and their corrected scores."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from llm_router_cache.benchmark import execute
from llm_router_cache.config import DatasetSize
from llm_router_cache.report import read_rows

ROOT = Path(__file__).resolve().parents[1]


def test_published_results_replay_offline(tmp_path: Path) -> None:
    """Recalibrate and rescore the published CPU recordings without contacting Ollama."""
    published = ROOT / "results" / "v1"
    for name in ("calls.jsonl", "manifest.json", "live_audit.csv", "live_audit.json"):
        shutil.copyfile(published / name, tmp_path / name)
    manifest = (published / "manifest.json").read_text()
    import json

    meta = json.loads(manifest)
    execute(
        data_path=ROOT / "data" / "workload.jsonl",
        output=tmp_path,
        size=DatasetSize(**meta["size"]),
        small_model=meta["small_model"],
        big_model=meta["big_model"],
        base_url="http://127.0.0.1:11434",
        offline=True,
    )
    expected = read_rows(published / "requests.csv")
    actual = read_rows(tmp_path / "requests.csv")
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert {k: v for k, v in a.items() if k != "latency_s"} == {
            k: v for k, v in e.items() if k != "latency_s"
        }
    before = json.loads((published / "calibration.json").read_text())
    after = json.loads((tmp_path / "calibration.json").read_text())
    assert before == after
    with (tmp_path / "live_audit.csv").open() as a, (published / "live_audit.csv").open() as e:
        assert list(csv.DictReader(a)) == list(csv.DictReader(e))
