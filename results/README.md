# Results

- [v1/](v1/): published results after the [scoring correction](../README.md#scoring-correction-before-and-after).
- [v1-before-scoring-fix/](v1-before-scoring-fix/): original results, preserved unchanged. This directory uses the same recorded calls stored in `v1/calls.jsonl`.
- `fresh/`: ignored directory for new runs and offline replays.

See [How to Run Locally](../README.md#how-to-run-locally) to replay or rerun the benchmark.

| File | Contents |
|---|---|
| `manifest.json` | Dataset hash, workload sizes, model names and digests, and host information |
| `calls.jsonl` | Recorded model responses, embeddings, token counts and CPU latencies |
| `calibration.json` | Fitted routers, kNN model and cache settings; loaded by the API |
| `calibration_search.csv` | Threshold search on calibration data |
| `summary.csv` | Aggregate metrics, including cost, for all 37 configurations |
| `summary.md` | Generated result tables |
| `requests.csv` | Output, score, route, cache source and latency for each evaluated request |
| `random_sweep.csv` | Random routing at three probabilities and five seeds |
| `pareto.csv` | Accuracy/latency Pareto flags within each experiment |
| `live_audit.csv`, `live_audit.json` | Eight separate live end-to-end requests and total wall time |
| `scoring_comparison.csv` | Accuracy before and after the scoring correction |
| `accuracy_vs_latency.png`, `cache_thresholds.png` | Result charts |

All latency measurements are from a CPU. Except for the live audit, latencies are reconstructed from recorded calls.
