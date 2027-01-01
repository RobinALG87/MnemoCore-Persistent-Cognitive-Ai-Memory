# MnemoCore Roadmap

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents**

Version: 8.4.0 · License: MIT · **This file is the single canonical roadmap.**

---

## Vision

MnemoCore provides durable, exact-scope, auditable memory for AI agents in a
single local SQLite database — zero runtime pip dependencies, zero external
servers required for the core engine, and mathematically grounded hybrid
retrieval, abstention, and graph reasoning.

---

## Current Status (`v8.4.0`)

`v8.4.0` (2026-12-30) adds `doctor --deep` (content-free index coverage, duplicate, stale-derived, and bounded contradiction review suggestions), `suggest-update` (read-only correction previews), opt-in CLI/MCP `--semantic` local ONNX search, `weak_match` low-evidence flags across MCP/CLI/REST, REST source-revision warnings, and `V3StdioMCPServer.render_compact_search()`. `later_related` / `find_later()` reject competing-attribute collisions structurally, detect implicit typed-value and corpus-derived categorical updates, support abbreviation-aware sentence splitting (`t.ex.`, `kl.`, `e.g.`, `v2.4.1`), and search overflow records beyond `candidate_budget`; `recall-hook` emits framed compact plain-text lines; `session-brief` runs in a single SQLite snapshot (153.52 ms -> 7.33 ms median at 10,000 observations); `snapshot_timeline_query()` resolves same-tick `restore`/`recall`/`explain` races; and tied candidates break by stable content before random IDs. On LongMemEval-S as shipped (`n=500`, `turn`), retrieval is 500/500 identical to `v8.3.0` (`86.8%` R@1, `96.0%` R@5, `76.8%` `turn@5`). Live MemROI `v9-season1` results (`sl4m3/memroi` `39e2fe1`, 2026-12-31, `semantic-judge-v2`, `24` probes / `5` repeats) are measured on `v8.4.0`: MemROI Index **52.65** (`#1/17` `k=1`, `#2/15` memory arms at `k=10`, up `+16.2%` from `v8.1.0`: `45.31`), Judged **108.6/110** (`#1/15` memory arms; `108–109` per repeat, `W=1.4`, `U=0.0`, `0` tool errors, `0` clamps), Literal **101.6/110**, simulated agent cost **`$0.0282`** (`agent×=2.75`, down from `$0.0350` / `3.41×`), build `$0`, and tool-result tokens `~118–132k` (down from `~198–230k`). See [SEARCH_EVALUATION.md](SEARCH_EVALUATION.md) for offline search replays.

Prior `v8.3.0` (2026-12-29) added `session-brief`, `doctor`, `list` and `history` to the CLI, `memory_history` to MCP, and `--workspace auto`. `supersede`, `forget` and `quarantine` name the memories that were derived from the changed value. English plurals and singulars find each other, the age of a memory counts more evenly, dated searches are faster, compact search output is shorter, and `recall-hook` needs a better match before it prints anything. On LongMemEval-S as shipped, `turn@5` rose to 76.8% (`v8.2.0`: 75.0%).

Prior `v8.2.0` (2026-12-26) added Swedish temporal query support (`idag`/`i dag`, `igår`/`i går`, `förra veckan`, `sedan`/`sen`/`efter`/`före`/`innan`/`till`/`fram till`/`till och med`), primary-period inheritance across multi-query reformulations (`inherit_primary_period=True` default in MCP, opt-in in Python), future-dated correction visibility fixes (`replaced_after`, `holds_now`, `find_later`), lock-free CAS cache refresh with atomic churn fallback, value/operator/negation-aware context packing and dream verification, erased relation-reason scrubbing, interval-overlap admission dedup, Unicode `ß`/NFC recall fixes, and database-side `memory_stats` / revision-check speedups. LongMemEval-S retrieval parity is identical to `v8.1.0` on 500/500 questions.

Prior `v8.1.0` (2026-12-25) consolidated repaired search defaults (`min_factor=0.9`, `enable_ppr=False`, compact MCP omitting `structuredContent`, `drop_empty_time_window=True`), `#93` MemROI `v8.0.0` results & onboarding docs, `#94` recall-hook/framing hardening, server-enforced `max_total_chars` ceiling (`12,000`), erasure tombstones blocking bundle-import resurrection, CLI `mnemocore-v3 erase`, non-`episode` supersession + `forget()` on `superseded` records, and optional `source_ids` on MCP `memory_remember`.

**Breaking MCP default changes in `v8.0.0`:** use `--tools all --response-format full --max-total-chars 0 --later-related 0` to restore whole texts, all fields, and the full tool list (`max_chars: 0` returns whole texts from `memory_get`).

### What changed in `v8.0.0`

- **Short search answers by default.** `memory_search` limits stored text to `max_total_chars=6_000`, shared across results, with the first five results always showing a passage in `compact` mode; `response_format="full"` reserves a minimum passage for every matched result, so responses with many hits can exceed `max_total_chars` (`v8.1.0` adds a server-enforced `12,000` caller ceiling). Validated on independent LongMemEval data (170+170 questions): with a 6,000-character budget and the first five results always showing a passage, **93.5%** of answers are visible in whole conversations and **85.8%** in individual messages, vs 94.1% / 85.8% at 8,000 (8,000 adds only +0.6 pp).
- **Plain-text `render_search_text()`** for compact responses — frame-protected, original characters preserved (e.g. `"10²"` stays `"10²"`), spoofed frames recognised even with fullwidth, combining, and invisible characters. Not loss-free; `response_format="full"` is exact JSON.
- **Fail-closed `omitted_tail`** — budget-emptied tail hits are omitted only when every key is in the `_SAFE_OMIT_HIT_KEYS` allowlist; any warning, revision flag, quarantine, provenance, confidence, expiry, `later_related` target, or unknown key keeps the hit. `content=None` is never treated as an empty omittable hit.
- **Compact response format is the default** — default-valued fields, component scores, and repeated trust tags are omitted; every deviation is preserved.
- **Reduced tool surface by default** — only the tools a model needs are listed; `--tools all` restores the full list.
- **`later_related` per sub-query** — each sub-query in `queries` selects its own anchor independently with fair level-wise merge. **If any question in the search is dated, no references are given at all** (simple rule preventing future-dated leaks).
- **Recall-hook hardening** — `is_ready()` check is read-only (zero byte changes across 1,749 damaged/unusual databases; normal opening afterwards can still change journal mode), `_TAG_START` hardened against `<|…`, `invoke`, and mixed ASCII/fullwidth tags, bounded `stdin`, and a locked database reports "database is locked".
- **Snippet extraction hardened** — `share_passages()` fixes (`ZeroDivisionError`, infinite loop), Indian vowel mark handling, grouped numbers (`1 250 000`) kept whole except when attached to a very long word (over 64 characters) or a URL, `scores` with `inf`/`nan`/negatives/`bool` produce no errors, and character folding is linear.
- **Zero dependencies** (`dependencies = []`) and **schema v3** (`SCHEMA_VERSION == 3`) preserved.
- **MemROI benchmark (`v8.4.0`, `v9-season1`, 2026-12-31 `39e2fe1`):** Under the same `semantic-judge-v2` prompt digest, MnemoCore `v8.4.0` ([`sl4m3/memroi` `39e2fe1`](https://github.com/sl4m3/memroi/commit/39e2fe1), [leaderboard](https://huggingface.co/spaces/memroi/memroi-leaderboard), [dataset](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1)) scores MemROI Index **52.65** (`k=1` **`#1/17`**; `k=10` **`#2/15`** memory arms / **`#2/17`** overall, up `+16.2%` from `v8.1.0`: `45.31`), Judged **108.6/110** (`98.7%`, `108–109` per repeat, **`#1/15`** memory arms, `W=1.4`, `U=0.0`, `0` tool errors, `0` clamps), and Literal **101.6/110** (`92.4%`, **`#1/15`** memory arms, zero LLM judge), with simulated agent cost **`$0.0282`** (`agent×=2.75`, down from `$0.0350` / `3.41×`), `build×=0.00` (`$0`), and tool-result tokens `~118–132k` (down from `~198–230k`). Up from `v8.1.0` ([PR #34](https://github.com/sl4m3/memroi/pull/34), `45.31`, `k=1` `#1/17`, `k=10` `#3/17`, `P=108.2`, `W=1.8`, `agent×=3.41`), `v8.0.0` ([PR #33](https://github.com/sl4m3/memroi/pull/33), `40.27`, `k=1` `#2/17`, `k=10` `#5/17`, `P=107.6`, `W=2.4`, `agent×=3.77`), and `v7.5.0` (`23.56`, `agent×=10.01`, `stale=1.0`). At `k=10`, `ledgermind 5.10.0` leads (`56.83`, `44.18` `k=1`) and `claude_mem` is `#3` (`47.79`). `24` probes, `5` repeats/arm, `λ=10`, `R=323/24`.

### Release channel status (`v8.4.0`)

| Channel | Status | Notes |
| --- | --- | --- |
| GitHub `main` | `8.4.0` | CI green on Python 3.10–3.13 |
| GitHub Release | `v8.4.0` | Starts `release-publish.yml` |
| PyPI (`mnemocore`) | `8.4.0` | `Development Status :: 5 - Production/Stable` |
| Hugging Face Model (`Granis87/MnemoCore`) | `8.4.0` | Synced via `hf-sync.yml` (`_version.py` == `8.4.0`) |
| Hugging Face Space (`Granis87/MnemoCore-Demo`) | `8.4.0` | `sdk: static`, synced via `hf-sync.yml` |
| Official MCP Registry (`io.github.RobinALG87/mnemocore-mcp`) | `8.4.0` | Published automatically by `release-publish.yml` via GitHub OIDC (`mcp-registry-publish.yml` is manual fallback only) |

### Planned for a future release

- **Removal of alternative experimental retriever and projections** (deferred from `v8.0.0`, `v8.1.0`, `v8.2.0`, `v8.3.0`, and `v8.4.0`): `DeterministicHybridRetriever`, `MemoryTier`, `TierProjection`, `GraphProjection`, `rebuild_tier_projection`, and `rebuild_graph_projection` in `mnemocore.experimental` remain classified `remove` and are scheduled for removal in a future release unless a benchmark demonstrates a capability not covered by `HybridRetriever` and `ScopedProjectionStore`.

Evidence: `v8.4.0` `test-v3` selection collects **3,272 offline tests** (Windows CPython 3.12; Linux CI Python 3.10–3.13 plus `lint`, `security`, and `packaging-smoke`). Prior baseline evidence on `v8.3.0` (`51e31f6`: `3,130` collected / `3,128 passed, 2 skipped` Windows), `v8.2.0` (`a905fb85`: `3,034` collected), `v8.1.0` (`0a9727dc`: `2,838` collected / `2,833 passed, 5 skipped` Linux CI), `v8.0.0` (`c69b1b77`: `2,750` collected / `2,745 passed, 5 skipped` Linux CI; `2,748 passed, 2 skipped` Windows), `v7.5.0` (`ed7af5e`), and `v7.1.0` (`2b63d0e`) is recorded in [TEST_LANES.md](TEST_LANES.md) and [PERFORMANCE.md](PERFORMANCE.md).

See [`CHANGELOG.md`](../CHANGELOG.md) for the per-release record,
[`PERFORMANCE.md`](PERFORMANCE.md) for the single source of benchmark and latency
evidence, and [`docs/status/2026-12-15-v6.2.0-status.md`](status/2026-12-15-v6.2.0-status.md)
for the historical v6.2.0/v7.0 snapshot.

| Component | Status |
| --- | --- |
| Zero-Dep Bitemporal `AgentMemory` / `SyncAgentMemory` | ✅ Stable |
| Exact-Scope `MemoryScope` Isolation & Physical `erase()` | ✅ Stable |
| Hybrid FTS5/BM25 + 256-bit `BinaryHDV` (`convex` / `rrf`) | ✅ Stable |
| `ScopedHDVCache` Bounded Per-Scope LRU Cache (v3.1) | ✅ Stable |
| Order-Invariant Submodular `pack_context` + IDF Weights (v3.2) | ✅ Stable |
| Conformal Risk Control `calibrate_conformal_threshold` (v3.3) | 🧪 Experimental (`mnemocore.experimental`) |
| Bitemporal Personalized PageRank `bitemporal_ppr` (v3.4) | ✅ Stable |
| Zero-Daemon Stdio MCP (`mnemocore-mcp`) & CLI (`mnemocore-v3`) | ✅ Stable |
| Hardened `AdmissionFilter` (NFKC + Entropy + Secret Patterns + coding-agent false-positive fixes) | ✅ Stable |
| Prompt-Cache-Stable Context Compiler + Pinned Blocks (v6.0.0) | ✅ Stable |
| OWASP ASI06 Provenance & Quarantine Forensics (v6.0.0) | ✅ Stable |
| Portable Hash-Verified Bundles `mnemocore.portable/1` (v6.0.0) | ✅ Stable |
| Counterfactual Utility Ledger `UtilityLedger` (v6.0.0) | ✅ Stable |
| Ground-truth `run_sleep_cycle()` (v6.0.0) | 🧪 Experimental (`mnemocore.experimental`) |
| Kind-Aware Decay `DecayConfig.kind_aware()` (v6.0.0) | ✅ Stable |
| Bit-Parallel `BinaryHDV` + 2-Stage FTS5 Scaling + pluggable `SemanticEmbedder` (v6.1.0) | ✅ Stable |
| Zero-LLM Associative Graph (`infer_associative_edges`, corpus-scaled hub cap) | ✅ Stable |
| Intent-Aware Hybrid Runtime, Warm FTS5/PPR & SQLite Pooling (v6.2.0) | ✅ Stable |
| 1-Bit Binary Semantic Quantization & Incremental Graph Sidecar (v6.2.0) | ✅ Stable |
| Zero-LLM Write-Time Contradiction Detection (v6.2.0) | 🧪 Experimental (`mnemocore.experimental`) |
| Guided Onboarding (`mnemocore.onboarding`, CLI `onboard`) (v6.2.0) | ✅ Stable |
| Bounded Memory Dreamer planning (`plan_dream`, CLI `dream`, plan-only) (v6.2.0) | ✅ Stable |
| Bounded Memory Dreamer model execution (`run_dream`, providers; opt-in, OFF by default) (v6.2.0) | 🧪 Experimental (`mnemocore.experimental`) |
| Consistent-Snapshot `verify_commitments()` & Erasure Cascade (v6.2.0) | ✅ Stable |
| Source-Revision Staleness (`source_revisions`, `revalidate`, non-silent `skipped_ids`) (v7.1.0) | ✅ Stable |
| Compact MCP Search, Plain-Text `render_search_text()`, Fail-Closed `omitted_tail` (v8.0.0) | ✅ Stable |
| Automatic `recall-hook` (`UserPromptSubmit`, opt-in, read-only) (v8.0.0) | 🧪 Experimental (opt-in CLI) |
| Swedish Temporal Queries & Primary-Period Inheritance (`inherit_primary_period`) (v8.2.0) | ✅ Stable |
| Session Brief (`session-brief`), `doctor`, Value History (`history` / `memory_history`) & `--workspace auto` (v8.3.0) | ✅ Stable |
| `doctor --deep`, `suggest-update`, CLI/MCP `--semantic`, `weak_match` & REST source revisions (v8.4.0) | ✅ Stable |
| Optional FastAPI v3 REST API (`create_v3_app`, lifespan-initialised) | ✅ Stable |
| Packaging Smoke CI (wheel+sdist, clean venv, entry points, py.typed) | ✅ Active |
| Public MIT Distribution (GitHub & PyPI) | ✅ Active |

---

## Completed Architecture Milestones

### v3.0 Core Engine ✅
- Pure-stdlib bitemporal SQLite store (`[valid_from, valid_to)` and `known_at`)
- Append-only supersession history (`supersede()`, `history()`, `explain()`, `rebuild()`)
- Fail-closed `MemoryScope` isolation and `physically_erase()` with verification receipts

### v3.1–v3.4 Mathematical & Retrieval Upgrades ✅
- **v3.1 (`ScopedHDVCache` & Channel-Specific Abstention)**: Bounded per-scope LRU HDV vector cache with `sync_with()` stale-entry pruning and decoupled HDV vs lexical coverage abstention gates
- **v3.2 (True Submodular Context Packing)**: Order-invariant monotone submodular coverage utility (`F(S) = sum r_i + lambda * sum w_t * sqrt(c_t(S))`), IDF + query-boosted term weights, and greedy `cost**alpha` packing with best-singleton fallback
- **v3.3 (Conformal Risk Control)**: Distribution-free threshold calibration (`calibrate_conformal_threshold`) with finite-sample upper bound guarantees and automatic `abstain_all` small-sample safety
- **v3.4 (Bitemporal Personalized PageRank)**: Multi-hop associative discovery (`bitemporal_ppr`) over time-sliced `[valid_from, valid_to)` / `known_at` relation graphs while excluding `supersedes` and `contradicts` edges

### v5.0.0 Contract, Security & Packaging Hardening ✅
- Public async/sync/session `erase()` returning `ErasureReceipt` v2 SHA-256 digests and counts
- Thread-safe `SyncAgentMemory`, POSIX `0600` database/lock file permissions, and typed `StorageError` / `MemoryConflictError` / `ValidationError` contracts
- NFKC + zero-width stripping + Shannon entropy secret detection in `AdmissionFilter`
- Trust-tagged MCP outputs (`untrusted-stored-content`), opt-in `--admission`, protocol version negotiation, and zero-dependency `pyproject.toml` wheel builds
- Legacy v2 HAIM stack (REST engine, Redis/Qdrant sidecars) removed; zero-dep core only

### v6.0.0 Memory-Engine Features ✅
- Prompt-cache-stable context compiler: pinned named blocks (CAS `expected_version`, `read_only` directives, `owner_agent_id` single-writer locks) + append-only observation log with `CACHE_BREAKPOINT_MARKER` and a `pack_context()` tail
- OWASP ASI06 provenance anti-laundering: monotonic taint via `remember_derived()`, caveat preservation, reversible `quarantine()`/`restore()`, `trace_downstream()` blast-radius inspection
- Provable forgetting: content-free SHA-256 hash chain (`verify_chain()`), self-hashing `StoreManifest`, 256-bit salted commitments, physical `erase()`
- Portable bundles (`mnemocore.portable/1`): `export_bundle` / `verify_bundle` / `import_bundle` with atomic `AdmissionFilter` scanning
- Counterfactual utility ledger (Beta posteriors, zero online ranking weight) and deterministic `run_sleep_cycle()` ground-truth sleep with per-model `hidden_for` filtering
- Kind-aware decay half-lives and single-writer memory blocks

### v6.1.0 Performance, Scale & Security Hardening ✅
- Bit-parallel `BinaryHDV.encode()` with a bounded exact-scope LRU cache (the speedup was not reproduced on the v7 baseline; see [PERFORMANCE.md](PERFORMANCE.md))
- 2-stage FTS5 candidate prefiltering above 1,000 records (measured scale curve: [PERFORMANCE.md](PERFORMANCE.md))
- Pluggable `SemanticEmbedder` / `ScopedEmbeddingCache` / `FastEmbedAdapter` (`mnemocore[semantic]`)
- Corpus-scaled associative-graph hub cap so graph edges survive multi-thousand-record corpora
- v3 REST API initialises/migrates its SQLite schema once at app lifespan instead of on every request
- Security hardening pass (P0-1..P0-11, P1-2): API error mapping, admission/id validation, session hardening, unicode-safe untrusted escaping
- Packaging smoke CI job: wheel+sdist build, clean-venv install, entry-point `--version`, `py.typed` presence

### v6.2.0 Intent Planning, Sidecars, Guided Onboarding & Bounded Dreamer ✅
- Intent-aware retrieval planning (`plan_retrieval`), warm FTS5/PPR runtime caching, and SQLite connection pooling with WAL tuning
- 1-bit binary semantic quantization screening with persisted float32 + bitmask embeddings and incremental SQLite graph sidecar (`<db>.hybrid.db`) with GDPR erasure scrubbing
- Zero-LLM write-time contradiction detection (`detect_contradictions` / `find_contradictions` with optional `auto_supersede`)
- Guided onboarding (`mnemocore.onboarding`, `mnemocore-v3 onboard`): dry-run-first, secret-scanned setup creating pinned core blocks and seed facts
- Bounded Memory Dreamer (`hybrid/dream.py`, `hybrid/dream_providers.py`, `mnemocore-v3 dream`): opt-in (off unless `MNEMOCORE_DREAM` is set to `1`) deterministic planner, hard call/token/USD budget ceilings, zero-dependency HTTP proposers, and `gate=` hook for `run_sleep_cycle()`
- Consistent-snapshot `verify_commitments()`, downstream `derived_from` erasure cascade, supersession trust reset, unsigned bundle protections, and MCP outcome model enforcement

---

## v7.x Consolidation & Production-Hardening Plan

v7.0.0 (2026-12-15) was the consolidation and evidence release; v7.0.1–v7.0.2 graduated PyPI metadata and Official MCP Registry compatibility; v7.1.0 (2026-12-18) added read-time source-revision staleness, `revalidate()`, non-silent budget drops (`skipped_ids`), and `benchmarks/source_revision_eval.py`.

**Rule:** preserve zero core dependencies (`dependencies = []`) and frozen `SCHEMA_VERSION == 3`. Measure retrieval changes one change at a time against the pinned `v7.1.0` baseline in [PERFORMANCE.md](PERFORMANCE.md). Everything not listed here is in the "After v7" parking list below.

| Phase | Goal | Status |
| --- | --- | --- |
| 1. Baseline & truth alignment | Reproducible v7.1.0 baseline (tests, latency, scale, offline retrieval-only LongMemEval-S & zero-overlap with pinned dataset/haystack SHAs) and consistent docs | Done for Windows (CPython 3.12.10, `v7.1.0` `2b63d0e`): [PERFORMANCE.md](PERFORMANCE.md). Open: a Linux and CI-runner latency/operations baseline |
| 2. Public end-to-end QA benchmarks | LLM-judged LongMemEval QA accuracy from a real run, with verified official prompts and exact cost/model reporting | Offline retrieval-only replays exist for LongMemEval-S and zero-overlap (**retrieval-only, not QA accuracy**). End-to-end QA harnesses (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`) remain offline-verified only. Open: compare judge/answer prompts against official repos, run a budget-guarded pilot, then full run (paid runs require explicit budget approval). LoCoMo is handled under its dataset license and not published as open data. |
| 3. Consolidation | One implementation per concern, smaller files, wire-or-remove decision per experimental group | Done: `tx.py`, `_surface.py`, thin `SyncHybridMemoryRuntime`, `mnemocore.experimental`, ruff-only tooling. **Open: wire-or-remove review of all 6 experimental groups (36 names) and file-size consolidation (19 of 80 source files under `src/mnemocore/` exceed 800 lines; largest is `agent_memory/portable.py` at 2,111 lines)** |
| 4. Docs generated from code | Facts that live in code are not copied by hand | Done: `scripts/docs/gen_reference.py` generates MCP tools, CLI commands, constants, and schema tables; `tests/deployment/test_doc_truth_contract.py` enforces version, surface, stability, test-lane, and synthetic benchmark alignment |
| 5. Swedish and Norwegian tokenization and stopwords | Retrieval that treats Swedish and Norwegian text correctly | Done as an opt-in profile (`language="nordic"`): word forms, Nordic stopwords and distinct `å/ä/ö/æ/ø`, selectable in Python, CLI, MCP and REST. Test corpora: `benchmarks/nordic_tokenization_eval.py` and `benchmarks/nordic_word_forms.py`. Open: a corpus written by someone else, compounds, and vowel changes (`hand` / `händer`) |
| 6. Independent security & robustness tests | Tests that do not share the author's assumptions | Open: mutation testing of core packages; fuzzing MCP stdio JSON-RPC framing/arguments and `verify_bundle`/`import_bundle`; running OWASP ASI06 55-case benchmark on exact release; expanding Hypothesis property tests beyond `BinaryHDV` (`tests/test_binary_hdv_properties.py`) |

### Known gaps

- **Experimental features have no shipped caller.** Each group in `mnemocore.experimental` is either wired into a shipped surface with benchmark evidence or removed; see [FEATURES.md](FEATURES.md).
- **One-machine baseline.** All latency numbers come from a single Windows machine.
- **Full LongMemEval-S `+MQ` and `bm25` comparisons remain open.** See [PERFORMANCE.md](PERFORMANCE.md) section 6. The [48-case zero-overlap replay](SEARCH_EVALUATION.md#local-regression-checks) now includes the cached rewrites and has been rerun without write-time keywords.
- **Repeat the two-database LongMemEval-S check.** `v8.4.0` orders tied candidates using stable content before random IDs in core recall, full-text selection, semantic pre-screening and context packing. Identical texts can still tie. The earlier test changed the order for 13 of 500 questions and a quality figure for 2.
- **REST builds its search index for every recall request.** The CLI does too, but it is a new process each time. Only the MCP server and long-lived Python runtimes stay warm.

## After v7 (parking list)

Parked, not scheduled. All future additions preserve the **zero-dependency stdlib core** (`dependencies = []`); heavier accelerators or neural components remain strictly opt-in extras.

- **Measure optional semantic search and weak evidence on independent corpora.** [`v8.4.0`](CLI.md#reviewing-memories-and-searches) supports both CLI and MCP. See [search evaluation](SEARCH_EVALUATION.md) for what has been measured.
- **Warm runtime for REST**: keep one runtime per scope between requests, bounded in number and closed on erase.
- **Dreamer wiring**: connect the `gate=` hook to the deterministic `run_sleep_cycle()` judge in a shipped entry point and expose dream tools over MCP (see [`specs/2026-12-14-bounded-dreamer.md`](specs/2026-12-14-bounded-dreamer.md) §5). Today the CLI `dream` command is plan-only.
- **Adapter ecosystem**: additional lightweight framework adapters built strictly on top of `AgentMemory` and `HybridMemoryRuntime`; LangGraph and CrewAI adapters already exist in `src/mnemocore/integrations/`, remaining are PydanticAI and coding-agent ecosystems.
- **Multi-agent conformal calibration**: online calibration-drift diagnostics and benchmark suites across larger multilingual corpora.
- **Optional HTTP deployment tooling**: expanded `ScopeAuthorizer` reference implementations for production REST deployments.
- **Quantization**: RaBitQ-style quantization for corpora above 10k records (the 1-bit sidecar shipped in v6.2.0).
- **Accelerated HDV encoding**: optional NumPy/C-accelerated `BinaryHDV.encode` backend behind the existing pure-stdlib interface, bit-identical to the stdlib encoder.
- **Persistent reviewed-proposal queue with scoped erasure**: durable storage and human-approval workflow for proposals submitted via `--memory-review assisted`, bound to exact `MemoryScope`, revision-checked on apply, and fully covered by `erase()` and `audit_journal`.
- **External audit anchoring helpers**: standardized hooks for publishing periodic `StoreManifest` / `audit_journal` head hashes to external append-only logs or transparency anchors.
- **Multi-role governance for `revalidate()` (design note, deferred)**: if a server-startup role enum (configured alongside `--allow-write`, never caller-supplied) is added later, `revalidated` audit-journal entries must persist both the `role` name and a `policy_version` / `permissions_digest` so historical entries never silently change meaning when a role's permissions evolve.
- **Expanded multi-session evaluation harness**: larger synthetic and community-contributed multi-hop, temporal-shift, and taint-containment benchmarks runnable offline with zero API cost.
- **Multi-store federation**.

---

## Contributing & Distribution

MnemoCore is open source under the **MIT License**.

- **GitHub:** https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
- **Install from PyPI:** `pip install "mnemocore>=8.4.0"`
- **Install from Source:** `pip install -e .`
- **Issues & PRs:** welcome via GitHub Issues and Pull Requests

---

*For historical pre-v3 HAIM design notes, see [docs/archive/README.md](archive/README.md).*
