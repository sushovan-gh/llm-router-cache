# LLM Router & Semantic Cache

[![CI](https://github.com/sushovan-gh/llm-router-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/llm-router-cache/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Optional%20API-009688) ![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

![LLM Router and Semantic Cache: on 40 routing questions, accuracy was 77.5% for always using Qwen2.5 7B, 75.0% for the heuristic router and 67.5% for confidence routing, which reduced mean CPU latency by 49.5%. On a separate 56-request cache stream, semantic caching at 0.80 returned 23 false hits out of 41.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

How much time can a local LLM service save by sending easy questions to a small model and reusing previous answers? This benchmark compares **seven policies** for routing between Qwen2.5 1.5B and Qwen2.5 7B, together with **exact, semantic and number-guarded semantic caches**. Everything runs through local Ollama. No API keys or cloud services are needed.

**Main result:** confidence routing, selected on calibration data, cut mean CPU latency by 49.5% compared with always using the 7B model, but held-out accuracy fell from 77.5% to 67.5%. The heuristic router was more accurate on the held-out questions (75.0%). Semantic caching was unsafe on this deliberately adversarial workload: roughly half of its hits returned an answer from a different question. Calibration therefore selected confidence routing with an exact-match cache.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> C{Answer cache}
    C -->|Hit| H[Return cached answer]
    C -->|Miss| R[Router]
    R -->|Direct routing| S[Qwen2.5 1.5B]
    R -->|Direct routing| B[Qwen2.5 7B]
    S -->|Low confidence or verification fails| B
    S -->|Accepted answer| A[Answer]
    B --> A
    A --> W[Store usable answer in LRU cache]
    E[nomic-embed-text] -.-> C
    E -.-> R
    CAL[Calibration questions only] -.->|Fit thresholds| R
    CAL -.->|Select cache| C
```

Embeddings are computed only when the cache or router needs them, and a cache and the kNN router share one embedding within a request. The cache is a bounded in-memory LRU index of up to 1,000 entries. See [docs/DESIGN.md](docs/DESIGN.md) for the full design.

## Workload and Methodology

All questions are **synthetic**, generated deterministically with seed 42. They cover arithmetic, context lookup, multi-step reasoning and exact formatting, with equal numbers of easy and hard questions. Routers see only the question text.

| Workload | Contents | Use |
|---|---|---|
| Routing calibration | 32 original questions | Train kNN and choose routing thresholds |
| Cache calibration | 28 requests from 8 calibration families: 8 originals, 8 paraphrases, 8 near-miss traps, 4 exact repeats | Choose the cache policy |
| **Held-out routing** | **40 original questions**, none used for calibration | Compare the seven routers |
| **Held-out cache stream** | **56 requests from the first 16 of those 40 test families**: 16 originals, then a shuffled mix of 16 paraphrases, 16 near-miss traps and 8 exact repeats | Compare caches and combined policies |

The two held-out workloads overlap but are not the same: the routing workload has one question per family and no repeats, while the cache stream repeats and rewords questions from a smaller subset. Compare policies within a table, not across tables.

**The cache stream is an adversarial stress test.** It deliberately contains many near-miss questions: 16 of 56 test requests (28.6%) are traps that look like an earlier question but have a different answer. A trap changes a number, operator, person, relation or required format. A semantic cache would likely look better on traffic dominated by genuine duplicates. Calibration and test splits use different values but the same question templates.

| Router | Behavior on a cache miss |
|---|---|
| `always_small` | Always use Qwen2.5 1.5B |
| `always_big` | Always use Qwen2.5 7B |
| `random` | Seeded 50% probability of using 7B |
| `heuristic` | Use 7B when question length, keywords, operators and numbers exceed a threshold |
| `knn` | Use nearby calibration embeddings to predict whether 7B fixes a 1.5B error |
| `self_confidence` | Ask 1.5B first; escalate if the geometric mean of its token probabilities is too low |
| `cascade` | Ask 1.5B, then have 1.5B verify its own answer; escalate unless verification says YES |

Generation used temperature 0, seed 42, a 2,048-token context and a limit of 128 output tokens (4 for verification). Answers are scored deterministically against known answers, with no LLM judge. Formatting answers must match exactly, including capitalization.

### Measurement and cost

The benchmark ran on an 8-core Intel Xeon CPU with no GPU. After a warmup, it recorded 480 calls for 120 unique questions: one embedding, one small-model answer, one small-model verification and one big-model answer per question. Calls were grouped by model to reduce loading overhead. There were no recorded call errors and no truncated answers.

**Most reported latencies are reconstructed from these saved CPU calls.** Every policy reuses the same recorded answers and durations, and is charged for every call it would make, including embeddings, discarded small-model answers and verification. This makes the comparison use identical model outputs, but it omits any extra overhead from switching between models during mixed traffic. A separate [live audit](#live-audit) measured eight requests end to end.

Throughput assumes sequential requests: requests divided by total charged time. Costs are **estimates that apply $0.74/hour, a reference RTX 4090 cloud price, to CPU throughput**:

```text
estimated cost per 1M requests = (0.74 / 3600) × (1,000,000 / requests per second)
```

These are not GPU measurements and should only be used as relative comparisons between configurations. Cost per output token is also available in [summary.csv](results/v1/summary.csv).

## Calibration

For each tunable router, calibration chooses the **lowest mean-latency** setting whose accuracy is within 5 percentage points of always using 7B. The same rule then chooses the default router across all seven policies. The 7B model got 23/32 calibration questions right (71.9%), so the minimum was 66.9%. With 32 questions, that meant at least 22 correct answers.

| Router | Calibration accuracy | Calibration mean (s) | Sent to 7B | Calibration threshold settings |
|---|---:|---:|---:|---|
| `always_small` | 19/32 (59.4%) | 2.91 | 0.0% | — |
| `always_big` | 23/32 (71.9%) | 31.23 | 100.0% | — |
| `random` | 21/32 (65.6%) | 13.40 | 46.9% | Fixed 0.50 |
| `heuristic` | 22/32 (68.8%) | 24.33 | 56.2% | Score ≥ 1.25 |
| `knn` | 22/32 (68.8%), cross-validated | 14.17 | 28.1% | k = 5, score ≥ 0.308 |
| **`self_confidence` (selected)** | **22/32 (68.8%)** | **12.82** | **12.5%** | Escalate below 0.7437 |
| `cascade` | 23/32 (71.9%) | 22.21 | 31.2% | Fixed verification |

kNN is shown with its four-fold cross-validated calibration score, which is what calibration used. After refitting on all calibration data, the same kNN gets 25/32 on that training data; that score was not used for selection.

**Why confidence routing won on calibration but lost to the heuristic on the test set:** the rule ranks by speed subject to an accuracy floor, not by maximum accuracy. On calibration, confidence and heuristic routing tied at 22/32, and confidence routing took about half the time (12.82 s vs. 24.33 s). On the 40 held-out routing questions, confidence routing sent 22.5% of questions to 7B and the heuristic sent 55.0%. The heuristic solved four questions that confidence routing missed because the small model was confidently wrong: its confidence ranged from 0.751 to 0.897, above the 0.744 cutoff. Confidence routing solved one question that the heuristic missed. If accuracy matters more than speed, the calibration tolerance should be tightened and the policy recalibrated on new data. The default was **not** changed after looking at the test results.

Cache calibration chooses the unguarded semantic threshold with the most valid hits, provided false hits affect at most 5% of requests. On the 28 calibration requests, every threshold from 0.80 to 0.98 exceeded that limit: false hits ranged from 5/28 (17.9%) to 7/28 (25.0%). The number-guarded variants were evaluated on the test stream for comparison but were not candidates in the calibration rule; a separate check shows that they also produced 5 to 7 false hits per 28 calibration requests. Combined serving therefore falls back to **exact matching**.

## Results (CPU Only)

The tables below use the [corrected scoring](#scoring-correction-before-and-after). Unless noted, latency is reconstructed from saved calls.

### Routing: 40 held-out questions

| Router | Accuracy | Easy / hard | Sent to 7B | Mean (s) | p50 / p95 (s) | Est. cost / 1M requests |
|---|---:|---:|---:|---:|---:|---:|
| `always_small` | 21/40 (52.5%) | 95.0% / 10.0% | 0.0% | 3.05 | 2.37 / 7.95 | $627 |
| `always_big` | 31/40 (77.5%) | 100.0% / 55.0% | 100.0% | 36.96 | 18.46 / 113.36 | $7,598 |
| `random` | 27/40 (67.5%) | 100.0% / 35.0% | 50.0% | 16.10 | 5.77 / 72.64 | $3,309 |
| `heuristic` | 30/40 (75.0%) | 95.0% / 55.0% | 55.0% | 25.64 | 12.49 / 94.12 | $5,271 |
| `knn` | 28/40 (70.0%) | 95.0% / 45.0% | 35.0% | 21.26 | 3.49 / 93.44 | $4,370 |
| `self_confidence` | 27/40 (67.5%) | 100.0% / 35.0% | 22.5% | 18.66 | 2.88 / 96.47 | $3,836 |
| `cascade` | 23/40 (57.5%) | 95.0% / 20.0% | 20.0% | 14.30 | 4.40 / 30.48 | $2,940 |

![Accuracy versus reconstructed mean CPU latency for both workloads](results/v1/accuracy_vs_latency.png)

The dashed line is the Pareto frontier for the routing workload only; points from the cache stream are a different workload. The random router in the table uses one fixed seed. Across five random seeds, accuracy on the routing workload averaged 59.0% with a 25% probability of using 7B, 64.0% at 50%, and 69.5% at 75%. See [random_sweep.csv](results/v1/random_sweep.csv).

Both models did well on easy questions: 1.5B got 19/20 and 7B got 20/20. Hard questions were much more difficult: 2/20 for 1.5B and 11/20 for 7B. Hard formatting questions, which require filtering, sorting and joining words, were missed by both models on all five routing examples of that type.

### Cache: 56-request held-out stream

All rows use 7B when the cache misses. A **false hit** reuses an answer stored for a non-equivalent question, even if that answer happens to be correct. Returning a previous model error for an equivalent question still counts as a valid cache match but lowers accuracy.

| Cache with 7B | Accuracy | Hits / 56 | Valid hits | False hits / hits | Mean (s) | p50 / p95 (s) | Est. cost / 1M requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| No cache | 45/56 (80.4%) | 0 | 0 | — | 35.97 | 15.15 / 114.62 | $7,394 |
| **Exact (selected)** | 45/56 (80.4%) | 8 | 8 | 0/8 (0.0%) | 32.69 | 11.80 / 114.62 | $6,720 |
| Semantic 0.80 | 30/56 (53.6%) | 41 | 18 | 23/41 (56.1%) | 12.84 | 0.22 / 78.76 | $2,639 |
| Semantic 0.85 | 33/56 (58.9%) | 37 | 17 | 20/37 (54.1%) | 14.67 | 0.35 / 78.76 | $3,015 |
| Semantic 0.90 | 33/56 (58.9%) | 35 | 17 | 18/35 (51.4%) | 19.15 | 0.45 / 114.71 | $3,935 |
| Semantic 0.92 | 34/56 (60.7%) | 33 | 16 | 17/33 (51.5%) | 19.76 | 0.54 / 114.71 | $4,063 |
| Semantic 0.94 | 36/56 (64.3%) | 27 | 13 | 14/27 (51.9%) | 25.29 | 5.21 / 114.71 | $5,199 |
| Semantic 0.96 | 36/56 (64.3%) | 24 | 10 | 14/24 (58.3%) | 25.69 | 6.49 / 114.71 | $5,281 |
| Semantic 0.98 | 38/56 (67.9%) | 22 | 10 | 12/22 (54.5%) | 25.89 | 6.90 / 114.71 | $5,321 |
| Number-guarded 0.80 | 34/56 (60.7%) | 35 | 16 | 19/35 (54.3%) | 19.62 | 0.51 / 110.77 | $4,033 |
| Number-guarded 0.85 | 36/56 (64.3%) | 32 | 15 | 17/32 (53.1%) | 20.87 | 0.54 / 110.77 | $4,289 |
| Number-guarded 0.90 | 36/56 (64.3%) | 30 | 15 | 15/30 (50.0%) | 25.34 | 1.09 / 114.71 | $5,209 |
| Number-guarded 0.92 | 36/56 (64.3%) | 29 | 14 | 15/29 (51.7%) | 25.43 | 1.14 / 114.71 | $5,227 |
| Number-guarded 0.94 | 38/56 (67.9%) | 25 | 13 | 12/25 (48.0%) | 27.52 | 6.49 / 114.71 | $5,656 |
| Number-guarded 0.96 | 38/56 (67.9%) | 22 | 10 | 12/22 (54.5%) | 27.91 | 8.49 / 114.71 | $5,737 |
| Number-guarded 0.98 | 40/56 (71.4%) | 20 | 10 | 10/20 (50.0%) | 28.11 | 8.49 / 114.71 | $5,778 |

![Cache hit rate and false hits per request across cosine similarity thresholds](results/v1/cache_thresholds.png)

Exact caching saved 9.1% of total time with no loss of accuracy or false hits. Every semantic configuration was less accurate than no cache.

### Why semantic caching failed

The **number guard works as designed, but it only compares the ordered numbers** in two questions. Of the 16 test traps, **12 contain exactly the same numbers in the same order** as their original. For example:

| Cached question | New question | Cosine similarity |
|---|---|---:|
| `What is 26 + 9?` | `What is 26 - 9?` | 0.927 |
| Where does the mentor of Hugo's mentor live? | Where does the mentor of Hugo live? | 0.999 |
| Return "river amber" in uppercase, joined by a hyphen | Return "river amber" in uppercase, joined by an underscore | 0.965 |
| What is Priya's locker number? | What is Lena's locker number? | 0.987 |

Some questions above are shortened; [data/workload.jsonl](data/workload.jsonl) contains the exact text. In each lookup row, both questions include the same context.

At threshold 0.80, the unguarded cache had 23 false hits. Only **4 of those 23** differed in their numbers. The guard removed those four, leaving **19 guarded false hits, all with identical numeric sequences**. Of these 19, nine matched another question in the same family and ten matched a question from a different family generated by the same template. A false hit is not inserted into the cache as a new entry, so later questions can repeatedly reuse the same wrong entry.

Raising the threshold does not solve the problem, because many traps are more similar to the original than genuine paraphrases are. In **12 of 16** test families, the trap had higher similarity to the original than the paraphrase did. Median similarity was 0.988 for traps and 0.932 for paraphrases. At 0.98, the guarded cache still returned 10 false hits out of 20.

Because the guard preserves order, it also rejects some valid paraphrases that swap operands, such as `What is 26 + 9?` and `Add 9 to 26. What is the sum?`. At 0.80, valid paraphrase hits dropped from 11 to 9 when the guard was enabled. A stronger cache would need to check operators, named entities and requested operations, or use a separate equivalence check.

### Combined routing and the calibrated cache

Each router received the same 56-request stream, first without a cache and then with the exact cache selected during calibration. No router had a false hit with exact caching.

| Router | Accuracy (both) | Exact hits | Mean (s), none → exact | p50 (s), none → exact | p95 (s), exact | Est. cost / 1M requests, none → exact |
|---|---:|---:|---:|---:|---:|---:|
| `always_small` | 35/56 (62.5%) | 8/56 | 3.05 → 2.50 | 2.51 → 2.12 | 5.96 | $627 → $513 |
| `always_big` | 45/56 (80.4%) | 8/56 | 35.97 → 32.69 | 15.15 → 11.80 | 114.62 | $7,394 → $6,720 |
| `random` | 38/56 (67.9%) | 8/56 | 14.16 → 12.95 | 5.56 → 4.85 | 64.81 | $2,910 → $2,662 |
| `heuristic` | 45/56 (80.4%) | 8/56 | 22.24 → 21.42 | 4.93 → 3.79 | 111.99 | $4,572 → $4,403 |
| `knn` | 44/56 (78.6%) | 8/56 | 23.44 → 20.91 | 4.46 → 3.93 | 112.41 | $4,817 → $4,299 |
| `self_confidence` **(selected)** | 42/56 (75.0%) | 8/56 | 16.52 → 15.96 | 3.13 → 2.85 | 93.30 | $3,396 → $3,281 |
| `cascade` | 37/56 (66.1%) | 8/56 | 18.33 → 17.38 | 5.91 → 4.69 | 94.30 | $3,768 → $3,573 |

The selected combination answered 42/56 correctly (75.0%), versus 45/56 (80.4%) for always using 7B, while reducing mean latency from 35.97 s to 15.96 s (55.6%). The heuristic router with exact caching matched the always-7B accuracy on this stream at a mean of 21.42 s.

## Live Audit

Eight additional requests ran end to end through the selected policy, without reusing recorded answers. They covered original questions, paraphrases and traps from three families. **7/8 were correct**, there were no errors, and the total wall time was **514.1 CPU seconds** (median 41.2 s per request).

| # | Request | Calls | Answer | Expected | Correct | CPU time (s) |
|---:|---|---|---:|---:|---|---:|
| 1 | `Compute (75 * 19) - 45.` | small | 1300 | 1380 | No | 9.82 |
| 2 | `Find the value of 75 times 19, minus 45.` | small → big | 1380 | 1380 | Yes | 24.28 |
| 3 | `Compute (68 * 19) - 45.` | small → big | 1247 | 1247 | Yes | 58.18 |
| 4 | `What is 26 + 9?` | small | 35 | 35 | Yes | 0.64 |
| 5 | `What is 26 - 9?` | small | 17 | 17 | Yes | 6.36 |
| 6 | `Add 9 to 26. What is the sum?` | small | 35 | 35 | Yes | 97.37 |
| 7 | Inventory word problem | small → big | 100 | 100 | Yes | 108.74 |
| 8 | Same inventory problem, paraphrased | small → big | 100 | 100 | Yes | 208.70 |

This audit contained no exact repeats, so the selected exact cache had no hits. Timings varied widely: request 6 was a single short answer from the small model but took 97.37 s, whereas that question's recorded small-model call took 2.26 s. The recordings do not identify the cause of that individual delay. Eight requests are too few to estimate service-level latency reliably, but they show that end-to-end CPU time can differ substantially from the reconstructed values. See [live_audit.csv](results/v1/live_audit.csv).

## Scoring Correction: Before and After

The original scorer marked some unambiguous correct answers wrong. Reviewing all 91 initially incorrect answers among the 240 recorded model answers found **8 correct answers** that were rejected:

- A correct number followed by a sentence-ending period, such as `FINAL: 1380.` (2 answers). Text answers already allowed a final period.
- A marker written as `Final:` instead of `FINAL:` (2 answers).
- A direct locker statement, `Omar has locker 678.` (1 answer).
- Direct race statements such as `Nadia crossed the line earlier.` (3 answers).

The scorer now accepts these forms while keeping formatting answers exact and rejecting ambiguous or contradictory answers. The entire benchmark, including calibration, was replayed offline from the saved calls. Across the 37 evaluated configurations, 75 request scores changed from incorrect to correct and none changed in the other direction. Routing decisions and cache matches did not change, and calibration selected the same router, thresholds and cache. The live audit went from 6/8 to 7/8.

| Router | Routing workload, before → after | Cache stream with exact cache, before → after |
|---|---:|---:|
| `always_small` | 52.5% → 52.5% | 62.5% → 62.5% |
| `always_big` | 75.0% → 77.5% | 73.2% → 80.4% |
| `random` | 67.5% → 67.5% | 62.5% → 67.9% |
| `heuristic` | 72.5% → 75.0% | 78.6% → 80.4% |
| `knn` | 67.5% → 70.0% | 71.4% → 78.6% |
| `self_confidence` | 67.5% → 67.5% | 73.2% → 75.0% |
| `cascade` | 57.5% → 57.5% | 60.7% → 66.1% |

The complete comparison for all 37 configurations and the live audit is in [scoring_comparison.csv](results/v1/scoring_comparison.csv). Original results are preserved in [results/v1-before-scoring-fix/](results/v1-before-scoring-fix/).

## Trade-offs and Limitations

- **Speed versus accuracy.** Always using 7B was the most accurate router on the 40-question routing workload. Confidence routing cut latency roughly in half relative to it. The heuristic router offered a middle point, but that observation comes from the held-out data and should be confirmed on fresh questions before changing the default.
- **The small model can be confidently wrong.** Confidence is based on token probabilities, so it cannot guarantee correctness. Sending every request to the small model first also adds that model's time to escalated requests.
- **Self-verification is weak.** On the 72 unique held-out questions, the 1.5B verifier approved 19 of the 33 incorrect 1.5B answers. The cascade reached only 57.5% accuracy on the routing workload.
- **Cache safety depends on traffic.** Exact caching is predictable but only reuses identical text. Semantic caching saved more time here at a large cost in accuracy. Measure false hits on representative traffic before enabling it.
- **Small synthetic dataset.** One routing question changes accuracy by 2.5 percentage points. The questions are short English prompts with known short answers, generated from a few templates shared by both splits. Each model answer was collected once, and only eight requests were repeated in the separate live audit.
- **Deterministic scoring remains rule-based.** It recognizes bare answers and a limited set of direct sentence patterns. Other valid phrasings may still be marked wrong.
- **Hardware and cost.** All timings are CPU measurements, and reconstructed timings exclude possible model-switching overhead. The API and benchmark served requests sequentially. Dollar values are illustrative estimates, not GPU costs.
- **Cache persistence.** The in-memory cache is lost when the process stops and has no time-based expiration.

I would use this service with exact caching and the 7B model when accuracy matters most. For a lower CPU latency budget, I would recalibrate the routers on a larger sample from the target application, and I would not enable the current semantic cache for questions where a small wording change can change the answer.

## How to Run Locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and Ollama. The combined launcher also requires Linux or another system with `flock`.

```bash
git clone https://github.com/sushovan-gh/llm-router-cache.git
cd llm-router-cache

ollama pull qwen2.5:1.5b-instruct    # about 0.99 GB
ollama pull qwen2.5:7b-instruct      # about 4.7 GB
ollama pull nomic-embed-text         # about 274 MB

uv venv --python 3.13
uv pip install -r requirements.txt
source .venv/bin/activate
```

Start Ollama in another terminal, keeping all three models loaded:

```bash
OLLAMA_MAX_LOADED_MODELS=3 OLLAMA_NUM_PARALLEL=1 ollama serve
```

### Replay the published results offline

This rebuilds calibration, scores and charts from the published recordings without running any model. It writes to a separate directory so the published files stay unchanged.

```bash
mkdir -p results/fresh/replay
cp results/v1/calls.jsonl results/v1/manifest.json \
   results/v1/live_audit.csv results/v1/live_audit.json results/fresh/replay/
.venv/bin/python scripts/run_benchmark.py --offline --output results/fresh/replay

# Regenerate the before/after scoring comparison
.venv/bin/python scripts/compare_scoring.py --after results/fresh/replay
```

Replayed latency can differ by a few milliseconds because local cache lookups and kNN prediction are timed again during replay.

### Run a new benchmark

```bash
.venv/bin/python scripts/generate_dataset.py

# Measure eight calibration questions and estimate full runtime
.venv/bin/python scripts/run_benchmark.py --pilot --output results/fresh/pilot

# Full benchmark, writing to a new directory
.venv/bin/python scripts/run_benchmark.py --output results/fresh/full
```

Rerun the same command to resume an interrupted run. The published run took about 96 minutes for the full benchmark on CPU. To run the pilot and full benchmark together under one lock, use `bash scripts/run_all.sh`. Set `BENCH_LOCK_FILE` to coordinate with other benchmarks on the same machine.

### Optional API

The API loads the published calibration by default. Set `ROUTER_CALIBRATION` to use another calibration file.

```bash
PYTHONPATH=src .venv/bin/uvicorn llm_router_cache.api:app_factory --factory \
  --host 127.0.0.1 --port 8000

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is 12 + 7?"}]}'
```

Set `model` to a router name such as `heuristic` to choose a specific policy. The API accepts one text message per request. Streaming is buffered: the complete answer is sent after routing finishes. The `user` field separates cache entries but is not authentication, so keep the server bound to localhost.

### Tests

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
```

Tests and CI run offline, without Ollama. They include a replay of the published recordings.

## Project Layout

```text
data/workload.jsonl                 generated questions and reference answers
src/llm_router_cache/               routing, caching, recording, calibration and API
scripts/                            dataset generation, benchmarking and reporting
tests/                              offline tests
results/
  v1/                               corrected results, recorded calls and live audit
  v1-before-scoring-fix/            original results before the scoring correction
  fresh/                            new runs; ignored by Git
docs/                               design notes and README image
```

See [results/README.md](results/README.md) for a description of each result file.

## License

[MIT](LICENSE)
