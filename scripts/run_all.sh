#!/usr/bin/env bash
# Run the pilot and full benchmark while holding the shared CPU benchmark lock.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOCK="${BENCH_LOCK_FILE:-${TMPDIR:-/tmp}/llm-router-cache.lock}"
PILOT="$ROOT/results/fresh/pilot"
FULL="$ROOT/results/fresh/full"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*"
}

if [ -n "$ROUTER_INHERITED_LOCK" ]; then
    # A controlled restart passes its existing lock as descriptor 8.
    exec 9>&8 8>&-
else
    log "Waiting for benchmark lock $LOCK"
    exec 9>>"$LOCK"
    flock 9
fi
unset ROUTER_INHERITED_LOCK
export BENCH_LOCK_FD=9
export BENCH_LOCK_FILE="$LOCK"

stage=pilot
trap 'code=$?; if [ "$code" -ne 0 ]; then echo "[$(date "+%Y-%m-%d %H:%M:%S %Z")] ROUTER RUN FAILED during $stage (exit $code). Rerun to resume from saved calls."; fi' EXIT

log "Starting eight-question CPU pilot"
if ! "$ROOT/.venv/bin/python" -u scripts/run_benchmark.py --pilot --output "$PILOT"; then
    log "PILOT FAILED: aborting; full benchmark will not start."
    exit 1
fi

if ! PYTHONPATH="$ROOT/src" "$ROOT/.venv/bin/python" - "$PILOT" "$FULL" <<'PY'
import csv
import json
import os
import shutil
import sys
from pathlib import Path

from llm_router_cache.dataset import load_dataset, originals
from llm_router_cache.models import ChatResult, write_json
from llm_router_cache.scoring import is_correct

pilot, full = map(Path, sys.argv[1:])
with (pilot / "pilot.csv").open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
items = {
    item.id: item
    for item in originals(load_dataset(Path("data/workload.jsonl")), "calibration")
}
if len(rows) != 8:
    raise SystemExit("Pilot did not produce eight questions")

correct = {"small": 0, "big": 0}
seconds = 0.0
for row in rows:
    for model in ("small", "big"):
        result = ChatResult(content=row[f"{model}_output"], latency_s=float(row[f"{model}_s"]))
        correct[model] += int(is_correct(result, items[row["id"]]))
    seconds += sum(float(row[key]) for key in ("small_s", "verify_s", "big_s", "embed_s"))

print(f"Pilot CPU accuracy: small {correct['small']}/8, big {correct['big']}/8", flush=True)
print(
    f"Projected full CPU runtime including live audit: {(seconds / 8 * 124 + 60) / 3600:.2f} hours",
    flush=True,
)
if all(row["small_confidence"] == "" for row in rows):
    raise SystemExit("Pilot returned no confidence values from the small model")
if correct["small"] == 0 and correct["big"] == 0:
    raise SystemExit("Neither model answered any pilot question correctly")

# Reuse real pilot measurements, keeping existing full-run progress on resume.
full.mkdir(parents=True, exist_ok=True)
if not (full / "manifest.json").exists() and not (full / "calls.jsonl").exists():
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    manifest["pilot"] = False
    write_json(full / "manifest.json", manifest)
    temporary = full / "calls.jsonl.tmp"
    shutil.copyfile(pilot / "calls.jsonl", temporary)
    os.replace(temporary, full / "calls.jsonl")
PY
then
    log "PILOT VALIDATION FAILED: aborting; full benchmark will not start."
    exit 1
fi

stage=full
log "Starting full CPU benchmark"
"$ROOT/.venv/bin/python" -u scripts/run_benchmark.py --output "$FULL"

stage=verify
for file in summary.csv requests.csv random_sweep.csv calibration_search.csv pareto.csv \
            summary.md calibration.json live_audit.csv accuracy_vs_latency.png cache_thresholds.png; do
    if [ ! -s "$FULL/$file" ]; then
        log "Missing or empty benchmark output: $FULL/$file"
        exit 1
    fi
done

log "Full benchmark finished"
echo "ALL ROUTER RUNS COMPLETE"
