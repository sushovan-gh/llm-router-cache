# Design

## Goal

Measure how much latency and estimated cost local LLM serving can save by sending only difficult questions to a larger model and by reusing answers to equivalent questions. All benchmark results come from real local runs. Published results are in [results/v1/](../results/v1/).

## Architecture

```mermaid
flowchart LR
    Q[Request] --> C{Semantic cache}
    C -->|Hit| H[Return cached answer]
    C -->|Miss| R[Router]
    R --> S[Qwen2.5 1.5B]
    R --> B[Qwen2.5 7B]
    S -->|Confidence or verification fails| B
    S --> O[Answer]
    B --> O
    O --> W[Store usable answer]
```

Embeddings use `nomic-embed-text`. The cache and kNN router share one embedding within a request. All inference goes to loopback Ollama; there is no cloud fallback.

## Models

| Role | Model | Reason |
|---|---|---|
| Small | `qwen2.5:1.5b-instruct` | About 0.99 GB. Expected to handle easy tasks better than the 0.5B model while remaining much cheaper than 7B. |
| Big | `qwen2.5:7b-instruct` | Reference model used by the other projects. |
| Embedding | `nomic-embed-text` | Shared by learned routing and the semantic cache. |

The 0.5B alternative, `qwen2.5:0.5b-instruct`, is about 0.40 GB. Only one small model is needed for the initial benchmark.

Memory on the 15 GB host should fit all three models (roughly 4.7 GB, 1 GB and 0.3 GB of weights, plus context memory). Run Ollama with `OLLAMA_MAX_LOADED_MODELS=3` and `OLLAMA_NUM_PARALLEL=1`. If the loaded-model limit is 2, switching between these three models can evict one and add loading time.

## Dataset

`scripts/generate_dataset.py` creates a deterministic synthetic workload with seed 42. There are four categories: arithmetic, context lookup, multi-step reasoning and exact formatting. Each category has easy and hard questions, balanced equally.

- **Calibration:** 32 families, used to train kNN and choose thresholds.
- **Held-out test:** 40 families, evaluated only after calibration.
- Each family contains an original question, an equivalent paraphrase and a near-miss trap. The trap has similar wording but a different answer: changed numbers, operators, entities, context or required formatting.
- The entire family stays in one split. Routers receive only the question text, never its category, tier, family or answer.
- Some easy questions are deliberately verbose and some hard questions are short, so length is an imperfect difficulty signal.
- Cache calibration stream: 8 families, 28 requests. Cache test stream: 16 families, 56 requests. Each stream starts with originals, followed by shuffled paraphrases, traps and exact repeats.
- Numerical answers are compared as decimals, short text answers ignore case, and formatting answers are case-sensitive. The scorer also accepts direct affirmative sentences, such as a number following "is", recognizes a final-answer marker regardless of capitalization, and ignores one sentence-ending period after numeric and text answers. Errors, ambiguous outputs and truncated outputs are incorrect.

The same templates appear in both splits, with different values. This is a controlled synthetic workload; it does not establish performance on unseen task types.

## Routers

| Router | Decision | Calls on a cache miss |
|---|---|---|
| `always_small` | Always use 1.5B | Small |
| `always_big` | Always use 7B | Big |
| `random` | Seeded 50% probability of using 7B | Small or big |
| `heuristic` | Score question length, numbers, operators and keywords | Small or big |
| `knn` | Distance-weighted nearest calibration embeddings | Embedding, then small or big |
| `self_confidence` | Use the small answer if its token confidence meets the threshold | Small, optionally big |
| `cascade` | Small answer, then a separate small-model YES/NO verification | Small and verifier, optionally big |

The kNN label is 1 only if the small model is wrong and the big model is right. If both are wrong, or only the small model is right, escalation does not improve the answer.

Confidence is the exponential of the mean generated-token log probability returned by Ollama. If log probabilities are missing, the confidence router escalates. The pilot should confirm that the installed Ollama version returns them.

The cascade verifier uses the small model to keep checking cheap. It may repeat the small model's mistakes; this is a limitation to report if observed. Invalid, failed or truncated small answers escalate immediately.

## Calibration

- kNN uses k = 3, 5 or 7. Its calibration scores come from four folds, with each family held out from the model that predicts it. The final classifier is refit on all calibration questions.
- For each tunable router, choose the lowest-latency setting whose calibration accuracy is within 5 percentage points of always-big. If none qualifies, choose the highest accuracy, breaking ties by latency.
- Choose the combined-serving router by the same rule across calibrated policies.
- Random routing is not tuned. A separate sweep reports probabilities 0.25, 0.50 and 0.75 over five seeds.
- Choose the semantic cache threshold that gives the most valid hits on the calibration cache stream, subject to false hits in at most 5% of requests. If no threshold qualifies, combined serving falls back to exact caching.

## Cache

The default cache is a bounded in-process NumPy index with LRU eviction (capacity 1,000). Exhaustive search is simple and sufficient for this workload, and avoids a Qdrant client dependency. Qdrant is therefore not required.

| Configuration | Behavior |
|---|---|
| Disabled | Generate every answer |
| Exact | Reuse only identical requests after normalizing whitespace |
| Semantic | Reuse the nearest answer at cosine thresholds 0.80, 0.85, 0.90, 0.92, 0.94, 0.96 and 0.98 |
| Guarded semantic | Apply the same thresholds, but also require identical numeric tokens in the same order |
| Combined | Run each router on the same cache stream, once without a cache and once with the calibrated cache |

Every configuration starts with an empty cache. On a miss, the newly generated usable answer is inserted. Cache entries are partitioned by namespace in the API.

The full question, including supplied context, is embedded with the same `search_query:` prefix for every request, keeping the comparison symmetric.

## Metrics

- Accuracy overall and by easy/hard tier.
- Percentage of requests sent to the big model, including escalations.
- Mean, p50 and p95 latency; requests per second; prompt, generated and embedding tokens; LLM calls.
- Cache hit rate = cache hits / all requests.
- **False-hit rate = false hits / cache hits.** A false hit returns an answer stored for a different question, regardless of whether that answer happens to be correct. The CSV also records false hits / all requests, which remains defined when there are no hits. If there are no hits, false hits / cache hits is blank.
- A cached model mistake on an equivalent question still counts against answer accuracy, but is not counted as a cache-matching error.
- Accuracy versus mean latency chart. Pareto frontiers are calculated separately for each workload because the routing and cache streams contain different requests.

Cost uses the same assumption and formula form as llm-serving-benchmark:

```text
cost_per_1m_requests = (0.74 / 3600) * (1,000,000 / requests_per_second)
cost_per_1m_output_tokens = (0.74 / 3600) * (1,000,000 / output_tokens_per_second)
```

The hourly rate is the reference RTX 4090 price of $0.74. Throughput is measured on CPU, so these dollar values illustrate the calculation and are not RTX 4090 measurements. Cache hits contribute elapsed time but no generated tokens.

## Measurement procedure

1. Run an eight-question pilot on calibration data and project the full runtime.
2. Collect embeddings, small-model answers and verifications, then big-model answers. Grouping by model reduces loading overhead.
3. Save every completed call to `calls.jsonl`. Rerunning the same directory resumes successful calls. A manifest prevents mixing different datasets or models.
4. Calibrate, evaluate all configurations and write CSV, Markdown and PNG files.
5. Run eight live end-to-end test requests with the selected policy to capture actual model switching. These are reported separately.

There are 120 unique questions: 72 routing originals plus 48 cache variants. Each requires up to three generation calls: small answer, small verification and big answer. All routers reuse these same recorded outputs and times. Reconstructed latency includes each call the policy would make, including discarded small answers and verifier calls. It does not include additional model switches that could occur when serving mixed requests.

## Estimated CPU runtime

Based on previous Qwen2.5 7B runs on this 8-core CPU box, assume approximately 10 seconds for an easy 7B answer and 35–45 seconds for a hard one. The 1.5B model has not been measured here.

| Stage | Estimated time |
|---|---:|
| 120 big-model answers | 40–65 min |
| 120 small-model answers | 10–25 min |
| Up to 120 small-model verifications | 5–12 min |
| 120 individual embeddings | 2–5 min |
| Pilot, warmups and live audit | 10–15 min |
| **Total** | **about 1.5–2.5 hours** |

If the pilot projects more than 3 hours, shorten the output limit or reduce the workload before starting the full run. Do not run another CPU benchmark concurrently; the runner takes a local benchmark lock, which can be shared through BENCH_LOCK_FILE.

## API

The optional FastAPI service exposes `POST /v1/chat/completions`, `GET /v1/models` and `GET /health`. It supports a single text message per request. Use model `auto` for the calibrated policy or name a specific router. Streaming is buffered: the complete answer is sent as server-sent events after routing finishes. The `user` field partitions the cache but is not authentication, so bind the server to localhost.

## Pilot findings

The eight-question calibration pilot ran on CPU. After correcting the scorer to recognize inline final-answer markers and simple affirmative sentences, each model answered 5 of 8 questions correctly. The small model returned confidence values, and all three models remained loaded together. Average CPU times were 3.74 seconds for a small answer, 2.56 seconds for verification, 21.70 seconds for a big answer and 0.50 seconds for an embedding. These measurements project to about one hour for the full benchmark.

The full benchmark subsequently finished in about 96 CPU minutes. See the [main README](../README.md#results-cpu-only) for the measured results.
