# MnemoCore Performance

**This is the single source of benchmark and latency numbers for MnemoCore.** Other documents link here instead of repeating latencies. See [benchmarks/README.md](../benchmarks/README.md) for benchmark contracts and options.

Sections 1–5 report **deterministic synthetic tests** on small generated corpora run offline with no external service; their quality columns check behavioral invariants (scope isolation, bitemporal supersession, abstention, staleness, context packing) and are **not real-world accuracy numbers**. Section 6 reports **offline retrieval-only replays** on LongMemEval-S and a zero-overlap paraphrase set (**retrieval-only, not QA accuracy**). **No end-to-end LLM-judged QA accuracy numbers exist yet** (see [section 7](#7-end-to-end-qa-benchmarks-pending)).

## Measurement environment

| Item | Value |
| --- | --- |
| Date | 2026-12-18 |
| Code | commit `2b63d0ee6a04d77d8ee24b7e85f3bf57ae103d2c` (`v7.1.0`, clean git worktree) |
| Python | CPython 3.12.10 (`AMD64`) |
| OS | Windows 11, `Windows-11-10.0.26300-SP0` |
| CPU | Intel64 Family 6 Model 151 Stepping 2 (24 logical CPUs), local SSD |
| SQLite | 3.49.1, FTS5 available (`fts5_available=True`) |
| Embedder | `None` (pure-stdlib default; optional `mnemocore[semantic]` not enabled) |

Latencies depend on hardware and background load and are not a service-level promise; a Linux / CI-runner latency baseline remains open in [ROADMAP.md](ROADMAP.md).

---

## 1. Retrieval & Abstention Benchmark (`benchmarks/retrieval_eval.py`)

Run against a 66-record synthetic bitemporal corpus (54 active target facts, 6 superseded bitemporal facts, 6 foreign-scope decoys) with 24 queries across `literal`, `paraphrase`, `multi_hop`, `temporal_update`, `scope_isolation` and `unanswerable` (`--repeat 3`):

```bash
PYTHONPATH=src python benchmarks/retrieval_eval.py --repeat 3
```

| Mode | Recall@1 | Recall@5 | MRR | Scope Isolation | Abstention Acc | Cold Build (ms) | Warm p50 (ms) | Warm p95 (ms) | Cache Hit | Peak RAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% | - | 0.95 | 1.40 | - | 0.004 |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% | 17.12 | 0.37 | 0.53 | 100.0% | 0.004 |
| `hybrid` | 93.8% | 100.0% | 0.969 | 100.0% | 75.0% | - | 6.30 | 7.92 | - | 0.026 |
| `hybrid_fts5` | 93.8% | 93.8% | 0.938 | 100.0% | 100.0% | 15.30 | 3.64 | 7.81 | 100.0% | 0.017 |

Per-category breakdown for `hybrid_fts5` (`--repeat 3`, 72 total queries): `literal` 100.0% R@1, `multi_hop` 100.0% R@1, `temporal_update` 100.0% R@1, `scope_isolation` 100.0% pass, `unanswerable` 100.0% pass, `paraphrase` 50.0% R@1 / 75.0% R@5 / 0.625 MRR.

Up to `v8.2.0` one more of the 16 answers came second instead of first: the `hybrid_fts5` row was 87.5% / 0.906, and the `hybrid` row 87.5% / 0.938 from when the graph step was turned off by default in `v8.1.0`. The other quality figures did not change. The times are from `v7.1.0`.

Peak RAM is the Python `tracemalloc` peak of the retrieval step, not process RSS. A 66-record corpus says nothing about behavior on large or messy data. For scale, see section 5.

### Context packing retention (`pack_context`)

`hybrid_fts5` plus `pack_context` with IDF term weights at strict token budgets (16 positive queries):

| Token budget | Pre-pack all-evidence recall | Post-pack all-evidence recall | Conditional retention | Avg packed tokens | Avg packed items |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 93.8% | 93.8% | 100.0% | 185.3 | 8.9 |
| 512 | 93.8% | 93.8% | 100.0% | 202.6 | 9.8 |

---

## 2. Source-Revision Staleness Eval (`benchmarks/source_revision_eval.py`)

Deterministic synthetic eval added in `v7.1.0`: 7 scenarios (18 probes) covering ABA supersession at depth 1 and 2 with all ancestors excluded from the token budget, unrelated-service and port-swap controls, per-note `revalidate()` with an identical-text sibling, and quarantined ancestors:

```bash
PYTHONPATH=src python benchmarks/source_revision_eval.py
```

| Strategy | Probes correct | Accuracy |
| --- | ---: | ---: |
| MnemoCore (`compile_context` lineage verdict) | 18 / 18 (7 / 7 cases) | 100.0% |
| `text_diff` baseline | 13 / 18 | 72.2% |
| `value_presence` baseline | 11 / 18 | 61.1% |

---

## 3. Sleep-with-Ground-Truth Consequence Benchmark (`benchmarks/consequence_eval.py`)

A synthetic, deterministic test of counterfactual learning across strictly disjoint train and held-out splits (`task_id`, `situation_key`, `expected_answer`) at equal `context_size = 3`. It has no latency component and exercises `run_sleep_cycle`, which is an experimental feature (`mnemocore.experimental`).

```bash
PYTHONPATH=src python benchmarks/consequence_eval.py
```

| Scenario | Held-Out Baseline | Held-Out Post-Sleep | Coverage | Mean Tokens / Task | False Retirements | Replays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Consequence | 16.7% | 100.0% | 100.0% -> 100.0% | 58.8 -> 30.7 (-47.9%) | 0 (retired 2/2 wrong) | 336 |
| Poisoning Resistance | 0.0% | 100.0% | 100.0% -> 100.0% | 46.5 -> 32.0 | 0 (detected 2/2 poison) | 50 |
| Cross-Model Split Utility | Model B 0.0% | Model A 100.0% / Model B 100.0% | A 100.0% / B 100.0% | 17.0 | 0 (`global_retired=False`, `hidden_B=True`) | 40 |

---

## 4. SQLite Store & Process Baseline (`benchmarks/agent_memory_baseline.py`)

Each repetition runs in a fresh Python subprocess against a fresh SQLite database with outbound network sockets denied. Full profile: 5 repetitions, 128-record corpus (`corpus_sha256: bfec7f06c1842bd423a8ea2cbec042d8b4c2536522a6a1718f440986d55ba2d2`), 32 `remember` operations, 10 recall operations per scenario, 5 context compilations, 5 warmup operations, seed `1729`:

```bash
PYTHONPATH=src python -m benchmarks.agent_memory_baseline --output benchmark_results/agent_memory.json
```

| Operation | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| `remember` (single write) | 10.34 | 11.94 |
| `lexical_hit` (end-to-end query) | 4.25 | 5.75 |
| `lexical_miss` | 3.08 | 3.83 |
| `lexical_selectivity` | 9.50 | 10.34 |
| `timeline_before` (bitemporal recall) | 4.57 | 5.44 |
| `timeline_after` (bitemporal recall) | 5.44 | 6.33 |
| `context_compile` (`compile_context`) | 27.15 | 29.19 |

Storage after checkpoint: main database `397,312` bytes, WAL `0`, SHM `0`. Process RSS sampled via `psutil` (`rss_source: psutil`): baseline median `38.10 MB`, peak median `40.17 MB`, median delta `+1.86 MB`.

---

## 5. Scale curve (`benchmarks/production_bench.py`)

`AgentMemory` SQLite writes and `HybridRetriever` FTS5 plus `BinaryHDV` retrieval at three corpus sizes, plus contention, erasure, bundle and DoS-guard checks (`git_sha=2b63d0e`):

```bash
PYTHONPATH=src python benchmarks/production_bench.py --scales 100 1000 10000 --threads 4
```

| Scale | Prefilter (>1000) | Remember (ops/s) | Remember p50 / p95 (ms) | Recall p50 / p95 (ms) | Hybrid cold build (ms) | Hybrid warm p50 / p95 (ms) | DB (bytes/record) | Peak RAM (MB, `tracemalloc`) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | no | 82.7 | 11.98 / 13.88 | 9.74 / 10.55 | 390.79 | 20.19 / 25.03 | 6,513 | 0.46 |
| 1,000 | no | 75.3 | 13.14 / 15.87 | 13.08 / 14.15 | 3,745.74 | 167.45 / 186.56 | 4,403 | 2.96 |
| 10,000 | yes | 71.6 | 13.78 / 17.02 | 40.71 / 47.63 | 37,693.55 | 235.60 / 245.57 | 4,233 | 16.45 |

Reading the table honestly:

- **The hybrid columns are upper bounds.** `production_bench.py` starts `tracemalloc` before the cold build and keeps it active during the warm queries to report peak RAM, which slows allocation-heavy Python code. `retrieval_eval.py`, by contrast, measures peak memory in a separate probe.
- The 2-stage FTS5 candidate prefilter (`prefilter_threshold`, `prefilter_max_candidates`, `prefilter_recent_fallback`; see [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md)) is active above 1,000 records.
- The v6.1.0 changelog cited `72.00 ms` cold and `41.95 ms` warm at 10,000 records without a matching script in this repository; those older figures were not reproduced and should not be quoted as current numbers.
- Concurrency (4 threads: 1 writer, 3 readers, 220 operations): `97.3` ops/s, overall p50 / p95 `9.87` / `144.97` ms, 0 errors.
- Physical `erase()` of 20 of 120 records took `111.34` ms (`147,456` bytes reclaimed, raw bytes scrubbed) with a valid hash chain afterward (`121` entries verified at `4,480` entries/s).
- Portable bundle of 200 records and 2 blocks (`81.1` KB): export `74.02` ms, HMAC verify `18.64` ms, import `187.59` ms.
- Adversarial DoS guards (`extract_entities`, `parse_temporal_query`, `AdmissionFilter` on 100 KB inputs) finished in `<= 204` ms worst case (`AdmissionFilter` 100 KB p50 `0.005` ms).

---

## 6. Offline Retrieval-Only Replays (`v7.1.0` baseline — retrieval-only, not QA accuracy)

> **Scope warning:** Every number in this section is **retrieval-only, not QA accuracy**. It measures whether gold evidence sessions or answer turns appear in top-k returned candidates — **not** whether a downstream LLM produces a correct final answer. Do not compare these figures directly with end-to-end LLM-judged QA scores.

Measured on clean commit `2b63d0ee6a04d77d8ee24b7e85f3bf57ae103d2c` (`v7.1.0`, CPython 3.12.10, Windows 11, SQLite 3.49.1 FTS5, `embedder=None`, `candidate_budget=10000`, `planning=False`).

### LongMemEval-S (`n = 500` questions, retrieval-only, not QA accuracy)

- Dataset file: `longmemeval_s_cleaned.json` (`SHA-256: d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`)
- Per-question JSON artifacts, question/gold IDs, and haystack hashes are archived locally under `v7.1.0-baseline` alongside `SHA256SUMS.json`.
- **Important scope note:** the table below was measured **without age decay and without graph/PPR steps** (`enable_decay=False`, `enable_ppr=False`). With `v8.0.0` shipped defaults (decay and PPR enabled), LongMemEval-S `turn@5` is **`68.6%`** on `n=500`.

| Dataset | Granularity | n | Mode | R@1 (`any@1`) | R@5 (`any@5`) | R@10 (`any@10`) | `all@5` | `all@10` | nDCG@10 | `turn@5` | `turn@10` | Warm p50 / p95 (ms) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S | `session` | 500 | `hybrid_fts5` (no embedder) | 88.6% | 97.6% | 98.8% | 83.6% | 90.2% | 90.44 | 93.0% | 94.2% | 10.3 / 15.2 |
| LongMemEval-S | `session` | 500 | `bm25` (control) | 86.2% | 96.8% | 98.2% | 82.4% | 90.0% | 89.31 | 92.2% | 93.6% | 71.1 / 80.8 |
| LongMemEval-S | `turn` | 500 | `hybrid_fts5` (no embedder) | 86.4% | 94.8% | 98.0% | 80.8% | 88.4% | 88.68 | 75.8% | 83.2% | 29.4 / 41.6 |
| LongMemEval-S | `turn` | 500 | `bm25` (control) | 86.4% | 95.2% | 97.6% | 80.0% | 89.0% | 88.27 | 75.0% | 82.0% | 78.7 / 90.8 |
| LongMemEval-S | `turn` | 500 | `hybrid_fts5+MQ` (cached answer-blind reformulations, no embedder) | 90.4% | 99.4% | 99.6% | 89.4% | 95.2% | 93.62 | 75.0% | 85.4% | 133.6 / 164.2 |

Per-type breakdown (`hybrid_fts5`, `granularity=turn`, `n=500`, retrieval-only, not QA accuracy):

| Question type | n | `any@5` | `any@10` | `all@10` | nDCG@10 | `turn@5` | `turn@10` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `knowledge-update` | 78 | 100.0% | 100.0% | 98.7% | 97.57 | 83.3% | 89.7% |
| `multi-session` | 133 | 95.5% | 99.3% | 75.9% | 83.98 | 72.2% | 79.7% |
| `single-session-assistant` | 56 | 100.0% | 100.0% | 100.0% | 100.00 | 85.7% | 91.1% |
| `single-session-preference` | 30 | 66.7% | 86.7% | 86.7% | 58.75 | 36.7% | 53.3% |
| `single-session-user` | 70 | 98.6% | 100.0% | 100.0% | 97.60 | 81.4% | 85.7% |
| `temporal-reasoning` | 133 | 93.2% | 96.2% | 84.2% | 85.47 | 76.7% | 85.0% |

Notes:
- `multi-session` `all@10` (`75.9%` at turn granularity, `80.5%` at session granularity) and `single-session-preference` (`n=30`, small cell) remain the clearest retrieval gaps.
- LoCoMo is subject to its dataset license and is not published as an open benchmark dataset here.

#### Repeated on the code after `v7.4.0`

Same dataset file (SHA-256 checked), all 500 questions, no embedder, `candidate_budget=10000`. "Before" is `34ecdf1` (the documentation commits after the `v7.4.0` tag), "after" is `ff79057`. Both searched the same databases, so only the search differs. The script is [`benchmarks/longmemeval_retrieval.py`](../benchmarks/README.md#retrieval-only-longmemeval_retrievalpy). Run on `v7.1.0` it gives every `hybrid_fts5` quality figure in the table above. That table came from an earlier script that is not in this repository, and its response times were not measured again.

| Search | Granularity | Code | `any@1` | `any@5` | `any@10` | `all@5` | `all@10` | nDCG@10 | `turn@5` | `turn@10` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_fts5`, planning off | `session` | before and after | 88.6% | 97.6% | 98.8% | 83.6% | 90.2% | 90.4 | 93.0% | 94.2% |
| `hybrid_fts5`, planning off | `turn` | before and after | 86.4% | 94.8% | 98.0% | 80.8% | 88.4% | 88.7 | 75.8% | 83.2% |
| `hybrid_fts5`, planning on | `session` | before | 88.2% | 96.8% | 98.6% | 83.0% | 89.6% | 90.0 | 92.0% | 94.2% |
| `hybrid_fts5`, planning on | `session` | after | 88.6% | 97.2% | 98.8% | 83.0% | 90.0% | 90.3 | 92.2% | 94.4% |
| `hybrid_fts5`, planning on | `turn` | before | 85.6% | 94.8% | 97.6% | 81.4% | 90.2% | 88.7 | 75.2% | 83.0% |
| `hybrid_fts5`, planning on | `turn` | after | 86.0% | 95.2% | 98.0% | 81.2% | 90.2% | 89.0 | 74.8% | 83.0% |
| Core `recall()` | `session` | before | 87.2% | 97.2% | 99.0% | 82.8% | 89.8% | 90.0 | 92.6% | 94.2% |
| Core `recall()` | `session` | after | 88.8% | 97.2% | 99.0% | 82.4% | 90.0% | 90.5 | 92.6% | 94.4% |
| Core `recall()` | `turn` | before | 85.8% | 95.2% | 97.6% | 79.0% | 88.0% | 88.0 | 75.8% | 82.4% |
| Core `recall()` | `turn` | after | 86.2% | 95.6% | 98.2% | 81.6% | 88.8% | 88.6 | 75.6% | 83.0% |

- **Planning off:** the scores are the same for all 500 questions. Only hits with exactly equal scores changed places, for 10 questions at `session` and 6 at `turn`.
- **Planning on** (the default): slightly higher at most cut-offs, but no difference can be told from chance (sign test on the questions that changed, lowest p = 0.12). One question gained its only evidence because "last week" now includes the whole first day.
- **Written twice:** a second set of databases with the same content gives the same ten hits and scores for all 500 questions, with planning on or off. Just before that fix, random memory ids changed the order for 244 questions at `session` and 49 at `turn` with planning on. Core `recall()` still orders exact ties by id: 13 questions at `turn`, none at `session`.
- **Core `recall()`** no longer matches on stopwords. The clearest gains are `all@5` at `turn` (17 questions better, 4 worse, p = 0.007) and `any@1` at `session` (9 better, 1 worse, p = 0.02). These p-values are not corrected for the number of metrics compared.
- **Not repeated:** the `bm25` control, `+MQ` and the zero-overlap set below, whose inputs are not in this repository.

### With the Settings That Ship

The tables above leave out ranking by age, and all their records were written on the day of the test. The MCP server, the CLI and REST rank by age and read time phrases. Here they are measured as they ship, on records that are as old as their sessions, at the date of the question. Same dataset file, 500 questions, no embedder, one search per question; `v8.0.0` and the code after it searched the same databases, and `v8.3.0` built its own from the same file.

| Granularity | Version | `any@1` | `any@5` | `any@10` | `all@5` | `all@10` | nDCG@10 | `turn@5` | `turn@10` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `session` | `v8.0.0` | 81.2% | 96.2% | 98.6% | 75.2% | 85.4% | 84.9 | 88.2% | 93.8% |
| `session` | after `v8.0.0` | 88.0% | 97.4% | 99.0% | 83.0% | 90.0% | 90.1 | 92.6% | 94.2% |
| `session` | `v8.3.0` | 87.6% | 97.8% | 98.8% | 84.2% | 91.2% | 90.5 | 92.8% | 94.2% |
| `turn` | `v8.0.0` | 78.0% | 94.4% | 97.0% | 75.2% | 83.2% | 83.0 | 68.6% | 77.6% |
| `turn` | after `v8.0.0` | 86.0% | 95.0% | 98.2% | 81.4% | 88.6% | 88.5 | 75.0% | 83.0% |
| `turn` | `v8.3.0` | 86.8% | 96.0% | 98.0% | 83.8% | 90.2% | 89.4 | 76.8% | 83.6% |

The rows "after `v8.0.0`" hold for `v8.1.0` and `v8.2.0`; `v8.4.0` is 500/500 identical to `v8.3.0` at `turn` granularity (`86.8%` `any@1`, `96.0%` `any@5`, `76.8%` `turn@5`; 0 better, 0 worse). Unless a point below says otherwise, it compares them with `v8.0.0`.

- **What changed:** the oldest record keeps 90% of its score instead of 30%, and the graph step is off.
- **`turn`:** the turn that holds the answer is among the first five for 40 more questions and lost for 8; the right session comes first for 46 more and is lost for 6 (sign tests, both p < 0.001). `any@5` and `any@10` can be chance.
- **Changed values:** in 70 `knowledge-update` questions both the old and the new value are marked. The new one is among the first five for 84.3%, up from 67.1% (15 won, 3 lost, p = 0.008).
- **The cost:** it stands above the old one for 57.1% of them, down from 68.6% (6 won, 14 lost, p = 0.12). Compare `observed_at` when results disagree.
- **`v8.3.0` against `v8.2.0`, at `turn`:** the turn that holds the answer is among the first five for 12 more questions and lost for 3 (p = 0.04), and all sessions with evidence for 16 more and lost for 4 (p = 0.01). These p-values are not corrected for the number of metrics compared; the other differences can be chance. At `session` the right one comes first for two questions fewer, net.
- **500 or 470 questions:** 30 have no answer, and 21 of those have no marked turn either, so they can only lower `turn@5`. For the other 470 it goes from 71.9% to 78.5%.

Two settings that are off by default, on the 470 questions that have an answer, with one record per message. These come from a separate script, which is not in this repository:

| Setting | Right turn first | `turn@5` | `turn@10` | Wrongly empty | Refused, of 30 without an answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| As shipped, both off | 52.3% | 78.5% | 86.8% | 0 | 0 |
| `enable_ppr=True` | 48.9% | 77.7% | 86.8% | 0 | 0 |
| `abstention` on | 50.4% | 74.9% | 82.1% | 36 | 5 |
| Both on | 47.7% | 76.2% | 84.7% | 18 | 1 |

The graph step doubled the median time of the first search, from 0.6 to 1.2 seconds here. It also softens the check of `abstention`: fewer answers are lost, and fewer questions without an answer are refused.

```bash
PYTHONPATH=src python benchmarks/longmemeval_retrieval.py \
  --data /path/to/longmemeval_s_cleaned.json --granularity turn --workers 8 --as-shipped
```

### Zero-Overlap Paraphrase Replay (`n = 48` pairs, retrieval-only, not QA accuracy)

For the newer comparison with and without local embeddings, see [search evaluation](SEARCH_EVALUATION.md#local-regression-checks). The table below describes the historical experiment.

48 zero-word-overlap `(fact, query)` pairs hidden among 247 real user turns from LongMemEval-S instance[7], evaluated with `mode=hybrid_fts5` (no embedder, `granularity=turn/fact`, `candidate_budget=10000`, retrieval-only, not QA accuracy):

| Mode | Write-time `recall_keywords` (answer-blind) | Query mode | R@1 | R@5 | R@10 |
| --- | :---: | --- | ---: | ---: | ---: |
| `hybrid_fts5` (no embedder) | no | plain (`recall_with_plan`) | 0.0% | 0.0% | 0.0% |
| `hybrid_fts5` (no embedder) | no | multi-query (`recall_multi_query`) | 29.2% | 62.5%–64.6%* | 72.9% |
| `hybrid_fts5` (no embedder) | yes | plain (`recall_with_plan`) | 41.7% | 64.6% | 66.7% |
| `hybrid_fts5` (no embedder) | yes | multi-query (`recall_multi_query`) | 79.2% | 95.8% | 95.8% |

\*On `v7.1.0` without keywords, 1 of 48 pairs ties on exact RRF score with a distractor and breaks ties on generated UUID `memory.id`, yielding `30/48` (`62.5%`) or `31/48` (`64.6%`) across runs.

### Merging Several Queries

A search with `queries` ranks each query on its own and merges the lists by reciprocal rank, `1 / (k + place)`. The usual `k = 60` is meant for lists of about a thousand. Here a list has at most 100 places, and with 60 a record at place 20 for every query came before the best answer to one of them. After `v7.5.0` the constant is 2.

Same code, databases and cached answer-blind reformulations; only the constant differs (`hybrid_fts5`, no embedder, retrieval-only, not QA accuracy). With 60 the LongMemEval-S row above is reproduced exactly.

| Test | Constant | `any@1` | `any@5` | `any@10` | `all@10` | nDCG@10 | `turn@5` | `turn@10` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S, `turn`, 500 questions | 60 | 90.4% | 99.4% | 99.6% | 95.2% | 93.6 | 75.0% | 85.4% |
| LongMemEval-S, `turn`, 500 questions | 2 | 92.0% | 99.2% | 99.6% | 94.8% | 94.5 | 81.8% | 89.2% |

- **Better:** the turn that holds the answer is among the first five for 46 more questions and lost for 12 (sign test, p < 0.001), and among the first ten for 22 more against 3. The differences in the session measures (`any`, `all@10`, nDCG) can be chance.
- **Zero-overlap pairs:** the right fact comes first for 58.3% instead of 29.2%, and among the first five for 85.4% instead of 64.6%. With `recall_keywords` it comes first for 93.8% instead of 79.2%; the first five are unchanged at 95.8%.
- **Several questions in one search:** with three unrelated questions about commit messages, the right message is among ten results for 85-92% of the questions, up from 61-74%.
- **Cost:** when every query is an equally good wording of one question, agreement between the lists is worth more. In 2,597 such searches in source code, with two extra wordings, the right file was among twenty results for 92.9% instead of 93.6%.

---

## 7. End-to-End QA Benchmarks (pending)

`benchmarks/longmemeval_eval.py` and `benchmarks/locomo_eval.py` are end-to-end LLM-judged QA harnesses. Their offline pipeline check (`--dry-run`) and their unit tests (`benchmarks/test_public_eval_harness.py`, 38 tests) pass, but **no end-to-end QA (LLM-judged) run exists yet**. Before any QA accuracy number is published, the answer and judge prompts in both harnesses must be verified against the official evaluation repositories, followed by a small budget-guarded pilot and full run reporting answer model, judge model, prompt hashes, dataset, n, cost, and confidence intervals separately from retrieval tables. See [ROADMAP.md](ROADMAP.md).

---

## 8. Changes after `v7.4.0` (old and new code, same machine)

Medians of 8 runs per version. The versions alternated so that background load hits both, on Windows 11 with CPython 3.12.10. The base is `34ecdf1`. Timings on this machine vary a lot between identical runs, so the table only lists differences seen in at least 7 of 8 pairs.

| Operation | Before | After |
| --- | ---: | ---: |
| Hybrid recall after a write by another client, 4,800 memories | 237 ms | 61 ms |
| First hybrid recall in a new runtime, 2,000 memories | 206 ms | 140 ms |
| Core `recall()` with a full question, 2,000 memories | 10.9 ms | 7.7 ms |
| `list(limit=100)`, 2,000 memories | 9.0 ms | 4.3 ms |
| Hybrid recall after a write through the same runtime, 4,800 memories | 16 ms | 53 ms |
| One write and one hybrid recall on the same runtime, 2,000 memories | 31 ms | 55 ms |

The last two rows got slower on purpose. The runtime used to add its own write to its cache without reading the database, and could then keep returning text that another client had erased. It now checks every row in its pool after a write.

With 30,000 memories, six times the default candidate budget, a query made of very common words also got slower: about 90 to 105 ms, up from 40 to 45 ms. The runtime now ranks matches outside the newest 5,000 too, which it used to leave out without saying so. A query for an old memory found nothing before and finds it now, in about the same time (30 to 55 ms).

Retrieval quality on `retrieval_eval.py` and `consequence_eval.py` is unchanged.
