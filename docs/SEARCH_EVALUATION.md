# Search evaluation

These are local retrieval experiments on a Windows machine, Python 3.12.10. The baseline is [8.3.0 at 51e31f6](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/tree/51e31f6), compared against `v8.4.0`. The live MemROI `v9-season1` result is from `v8.4.0` (2026-12-31): an index of `52.65`, first of 15 memory systems at `k=1` and second at `k=10` with the page's default penalty. `v9.0.0` has not been measured there. Record the commit and any local changes alongside results.

## MemROI search replay

The [public season](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1) includes five MnemoCore 8.1.0 runs. Download the five `session-actions-all-mnemocore-8.1.0-r*` directories under `runs/protocol-v9`, preserving the directory structure. Only `calls.jsonl` and `probes.jsonl` are needed. Check out the [MemROI harness](https://github.com/sl4m3/memroi/tree/ffafeccaff49e7bc2726e57b2658be9ff10158276e16fa4236936544be9da6e7) next to this repository. From this checkout in PowerShell, with the harness dependencies available, run

```powershell
$env:PYTHONPATH = "src;../memroi"
python -B benchmarks/memroi_search_replay.py --runs ../memroi-benchmark/runs/protocol-v9 --rebuild
```

On Unix use `PYTHONPATH=src:../memroi`. Add `--tokens` for token estimates with tiktoken. Cache the vocabulary with `python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"` before going offline. No model or judge is called.

- The script imports the harness planner and ingestion adapter and injects the local memory store for testing. It backs up SQLite after each allowed prefix, before any probe. No probe answers go to the store or retrieval engine.
- To compare exactly the same database bytes, replace `--rebuild` with `--snapshots DIR`. Supply one closed pre-probe database per task, e.g. `DIR/E1-P1/snapshot.db`. The replay copies it to scratch storage. Never supply a database that has seen a later round.
- Only the last cumulative transcript per probe is read. The script reissues its recorded `memory_search` calls unchanged unless `--cap N` is requested. This fixes the agent's choices, including follow-up questions. It skips other tools.
- For each probe and field, pool case-folded, whitespace-normalized recorded values marked correct in the published runs. Count a field only if at least one such value occurs with word boundaries in that probe's active history. A hit means a literal value appears in returned content or a later hint. A mention can be coincidental, stale or negated. This proxy cannot establish answer correctness.
- The [official adapter](https://github.com/sl4m3/memroi/blob/main/docs/MNEMOCORE.md) pinned 8.1.0 when these runs were made and serialized Python tool results as JSON. It now pins 8.4.0 and uses the framed text. The alternative text column uses framed compact search output. In-process hosts can call `await server.render_compact_search(payload)` after a compact search. The stdio server already renders text. Neither column includes prompt history, generation, other tools or judge calls.

Five repeats, 24 probes each, 234 searches. Token counts use `o200k_base` (`8.3.0` on fixed snapshots; `8.4.0` rebuilt from the public corpus with `--rebuild --tokens`, uncapped).

| Version and experiment | First search | Any search | JSON tokens | Framed text tokens |
| --- | ---: | ---: | ---: | ---: |
| 8.3.0 | 427/490 (87.1%) | 477/490 (97.3%) | 883,462 | 746,887 |
| 8.4.0 | 431/490 (88.0%) | 477/490 (97.3%) | 886,257 | 748,892 |

Rebuilding from the public corpus reproduced the field counts for each version. IDs and timestamps vary across builds, so token counts can differ slightly. Changing the representation from JSON to framed compact text saves about 15.5% of search output in the `8.4.0` replay (`886,257` -> `748,892` tokens; 15.4% on `8.3.0`). The adapter has used the framed text since its update to 8.4.0. An exploratory 4,000-character cap dropped coverage to 403 first and 467 overall, and 8.4.0 kept its limit of 6,000 characters. `v9.0.0` uses 4,000 characters by default and chooses passages in another way. This table has not been made again for it.

The [leaderboard](https://huggingface.co/spaces/memroi/memroi-leaderboard) requires live evaluation. With the 1.4 wrong fields published for 8.4.0, no unknowns, no build cost and λ = 10, matching 56.83 would require roughly 2.36× agent cost or less, down from 2.75×. Perfect answers at 2.75× would score about 60.3. See the [score calculation](https://huggingface.co/spaces/memroi/memroi-leaderboard/blob/main/assets/model.js). These are targets, not projected scores.

## Local regression checks

```powershell
$env:PYTHONPATH = "src"
python benchmarks/swedish_search_eval.py
python benchmarks/changed_values_eval.py --split dev --variants 3 --workers 4
python benchmarks/changed_values_eval.py --split held_out --variants 3 --workers 4
python -m benchmarks.zero_overlap_replay PATH_TO_LONGMEMEVAL_S
```

- **Swedish MCP search** uses ten synthetic cases at limit one (`8` supported, `4` changed, `2` unsupported). On `8.4.0`, `4/8` answerable questions placed the correct record first with `0` false empty results; of the four changes, `1` returned an outdated value without a hint (short possessive form change); and `0` unsupported questions produced an unflagged hit (`1` empty result and `1` weak match). These fixtures were used during development.
- **Changed values** uses 72 logs per split (`54` changes and `18` unchanged controls). On `8.4.0`: `dev` has `16.7%` outdated results without a warning (`9/54`, all bare updates) and `0.0%` excluding bare updates, with `0.0` mean hints on unchanged logs (`99` chars, p50 `4.3 ms`); `held_out` has `20.4%` outdated overall (`11/54`) and `4.4%` excluding bare updates (`2/9` short), with `0.0` mean hints on unchanged logs (`83` chars, p50 `4.5 ms`). Bare updates without a subject or old value remain difficult.
- **Zero overlap** combines [48 fact, query and rewrite fixtures](../benchmarks/zero_overlap.jsonl) with 247 user turns from LongMemEval-S instance 7 (zero-based). Supply the [LongMemEval-S dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval) separately. No write-time keywords are used. Both `8.3.0` and `8.4.0` retrieved 0/48 at rank one with plain queries and 27/48 with rewrites (41/48 at five, 45/48 at ten). With `--semantic` and the [optional local model](CLI.md#local-embeddings), `8.4.0` retrieved 3/48 plain and 33/48 with rewrites (44/48 at five, 46/48 at ten). This is an English fixture, separate from MemROI.

## Operational checks

With one decision and 10,000 unrelated observations, median SQLite session brief latency across seven alternating calls fell from 153.52 ms to 7.33 ms. The output stayed identical. A pinned SQLite reader can delay WAL truncation. Routine writes retry cleanup on the next write, so monitor WAL growth for long-lived readers. Physical erasure still requires its strict checkpoint.

Current SQLite recall and explanation read the latest committed lifecycle interval even when multiple events share one clock tick. An explicit `known_at` still limits knowledge. The valid-time boundary continues to follow the request or the current clock.
