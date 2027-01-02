# MnemoCore Roadmap

**Long-term memory for coding agents, in one SQLite file on your machine**

Version: 9.0.0 · License: MIT · **This file is the single canonical roadmap.**

---

## Vision

MnemoCore gives an agent a memory that lasts, that can be checked, and that
stays on the machine: one SQLite database, a strict scope for each memory, no
packages to install for the core and no server to run.

---

## Current Status (`v9.0.0`)

**9.0.0 is not released yet.** The published version is 8.4.0. What 9.0 changes, in short:

- **One database for every client,** `~/.mnemocore/memory.db`. Until now each way to start MnemoCore had a default of its own. `mnemocore adopt` copies older files there.
- **Plugins** for Claude Code, Codex, Gemini CLI and Cursor. The first three show the model matching memories with each prompt, and the first two also pinned blocks and standing rules when a session starts.
- **Shorter answers for the agent.** `memory_get` returns the passages that answer a question, and saving returns a short receipt.
- **A recall hook for real prompts.** It says nothing more often when no memory fits, searches each sentence and line of code by itself, and says a memory once in a session. It still finds fewer answers than a search by the agent.
- **Shorter searches with the newest answer first.** A search shows at most 4,000 characters instead of 6,000, and passages end where a sentence ends.
- **Calls that work the first time.** Arguments are accepted in the form that models send them, and an error says what was meant.
- **Better matches** for file names and other exact names, for days in your own time zone, and in Japanese and Chinese. Searches in large stores take less time.
- **`mnemocore repair` and `mnemocore setup`,** and short ids on the command line.
- **A hint when a saved value changes.** Saving a fact names an older memory that seems to give the same thing another value.
- **A warm HTTP API,** and one command, `mnemocore`.

Everything is in the [changelog](../CHANGELOG.md), and what you have to change is in [Migrating to MnemoCore 9](MIGRATING_TO_9.md).

### Settings of earlier versions

- **Short answers** have been the default of the MCP server since `v8.0.0`. To get whole texts, all fields and the full tool list, start it with `--tools all --response-format full --max-total-chars 0 --later-related 0`.
- **Since `v9.0.0`**, `memory_get` shows about 4,000 characters at a time and answers in framed text. A program that reads the answer as JSON needs `--response-format full`, and `max_chars: 0` gives a whole text.

### Benchmark status

- **MemROI `v9-season1` (measured on 8.4.0; 9.0 has not been measured)** ([`39e2fe1`](https://github.com/sl4m3/memroi/commit/39e2fe1), 2026-12-31, [leaderboard](https://huggingface.co/spaces/memroi/memroi-leaderboard)): 108.6 of 110 fields correct, the highest of the 15 memory systems. The index is 52.65 at every k, because MnemoCore uses no model to build its memory. That is first at k = 1 (LedgerMind 5.10.0: 44.18) and second at k = 10 (LedgerMind 5.10.0: 56.83). k is the price of the agent model divided by the price of the memory model. These ranks use the page's default penalty for wrong answers, and the benchmark's maintainer also makes LedgerMind. 24 tasks, five runs for each system. Earlier versions of MnemoCore had 45.31 (8.1.0), 40.27 (8.0.0) and 23.56 (7.5.0).
- **LongMemEval-S, measured on 9.0.0 (retrieval only, not QA accuracy)** (500 questions, one memory for each message, default settings): the right conversation first for 86.8% and among the first five for 96.0%. The message with the answer is among the first five for 76.8% — identical to 8.4.0 (0 better, 0 worse). See [PERFORMANCE.md](PERFORMANCE.md) and [SEARCH_EVALUATION.md](SEARCH_EVALUATION.md).

### Release channel status

Every channel still has 8.4.0. This table changes when 9.0.0 is out.

| Channel | Published version | Notes |
| --- | --- | --- |
| GitHub Release | `v8.4.0` | Starts `release-publish.yml` |
| PyPI (`mnemocore`) | `8.4.0` | `Development Status :: 5 - Production/Stable` |
| Official MCP Registry (`io.github.RobinALG87/mnemocore-mcp`) | `8.4.0` | Published by `release-publish.yml` via GitHub OIDC (`mcp-registry-publish.yml` is the manual fallback) |
| Hugging Face Model (`Granis87/MnemoCore`) | `8.4.0` | Synced via `hf-sync.yml`, started by hand |
| Hugging Face Space (`Granis87/MnemoCore-Demo`) | `8.4.0` | `sdk: static`, synced via `hf-sync.yml` |
| Plugins (Claude Code, Codex, Gemini CLI, Cursor) | new in 9.0 | Installed straight from the default branch on GitHub |

**Order of the 9.0.0 release:** the plugins name the exact version on PyPI, `mnemocore==9.0.0`, and clients read them from the default branch. So **9.0.0 must be on PyPI before the plugin files reach the default branch.** Otherwise a new installation cannot start, and the hooks stay silent. The same holds for the install lines in the [README](../README.md) and for the Space.

### Planned after 9.0

Nothing here has a date. Each item needs its own test before it is switched on.

- **Memories tied to a file.** `remember --anchor PATH` would save the path and a checksum with the memory, and a search would say when the file has changed since. Only files inside the workspace are read. A later step could show such memories when the agent opens the file.
- **What changed since last time.** A command for agents, such as `mnemocore diff --since`, that lists new, replaced and ended memories from a position in the journal. Text that has been quarantined or forgotten stays hidden.
- **Import of old sessions.** Transcripts of Claude Code and Codex, only when you ask for it and with a trial run first. Text is saved as it stands, and anything that looks like a secret is skipped. It will never run by itself.
- **Smaller files.** `mcp/v3_stdio.py` has about 4,000 lines and `cli/v3_cli.py` about 2,900. They will be split after 9.0, without a change in behavior.
- **A decision on code without a caller.** The proposal queue, source ingestion and generation publication are used by no shipped command. Each gets one or goes.

Left out on purpose: a sync between machines, because in the version we tried an unsigned change from the other side could erase memories, and saving every session by itself.

Test counts and how to run the tests are in [TEST_LANES.md](TEST_LANES.md). The record of each release is in the [changelog](../CHANGELOG.md), and the numbers behind it are in [PERFORMANCE.md](PERFORMANCE.md).

| Component | Status |
| --- | --- |
| Zero-Dep Bitemporal `AgentMemory` / `SyncAgentMemory` | ✅ Stable |
| Exact-Scope `MemoryScope` Isolation & Physical `erase()` | ✅ Stable |
| Hybrid FTS5/BM25 + 256-bit `BinaryHDV` (`convex` / `rrf`) | ✅ Stable |
| `ScopedHDVCache` Bounded Per-Scope LRU Cache (v3.1) | ✅ Stable |
| Order-Invariant Submodular `pack_context` + IDF Weights (v3.2) | ✅ Stable |
| Conformal Risk Control `calibrate_conformal_threshold` (v3.3) | 🧪 Experimental (`mnemocore.experimental`) |
| Bitemporal Personalized PageRank `bitemporal_ppr` (v3.4) | ✅ Stable |
| Zero-Daemon Stdio MCP (`mnemocore-mcp`) & CLI (`mnemocore`) | ✅ Stable |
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
| Automatic `recall-hook` (read-only; on in the plugins for Claude Code, Codex and Gemini CLI) (v8.0.0) | 🧪 Experimental |
| Swedish Temporal Queries & Primary-Period Inheritance (`inherit_primary_period`) (v8.2.0) | ✅ Stable |
| Session Brief (`session-brief`), `doctor`, Value History (`history` / `memory_history`) & `--workspace auto` (v8.3.0) | ✅ Stable |
| `doctor --deep`, `suggest-update`, CLI/MCP `--semantic`, `weak_match` & REST source revisions (v8.4.0) | ✅ Stable |
| One database for every client, `mnemocore adopt`, `memory_get` with `query`, `possible_earlier`, `replacement_id` (v9.0.0) | ✅ Stable, unreleased |
| Plugins for Claude Code and Codex (v9.0.0) | ✅ Installed and run with the real programs, unreleased |
| Plugins for Gemini CLI and Cursor (v9.0.0) | 🧪 Written from the documentation, not run |
| Optional FastAPI v3 REST API (`create_v3_app`, lifespan-initialised, warm scopes since v9.0.0) | ✅ Stable |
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
- Guided onboarding (`mnemocore.onboarding`, `mnemocore onboard`): dry-run-first, secret-scanned setup creating pinned core blocks and seed facts
- Bounded Memory Dreamer (`hybrid/dream.py`, `hybrid/dream_providers.py`, `mnemocore dream`): opt-in (off unless `MNEMOCORE_DREAM` is set to `1`) deterministic planner, hard call/token/USD budget ceilings, zero-dependency HTTP proposers, and `gate=` hook for `run_sleep_cycle()`
- Consistent-snapshot `verify_commitments()`, downstream `derived_from` erasure cascade, supersession trust reset, unsigned bundle protections, and MCP outcome model enforcement

---

## v7.x Consolidation & Production-Hardening Plan

v7.0.0 (2026-12-15) was the consolidation and evidence release; v7.0.1–v7.0.2 graduated PyPI metadata and Official MCP Registry compatibility; v7.1.0 (2026-12-18) added read-time source-revision staleness, `revalidate()`, non-silent budget drops (`skipped_ids`), and `benchmarks/source_revision_eval.py`.

**Rule:** preserve zero core dependencies (`dependencies = []`) and frozen `SCHEMA_VERSION == 3`. Measure retrieval changes one change at a time against the pinned `v7.1.0` baseline in [PERFORMANCE.md](PERFORMANCE.md). Everything not listed here is in the "After v7" parking list below.

| Phase | Goal | Status |
| --- | --- | --- |
| 1. Baseline & truth alignment | Reproducible v7.1.0 baseline (tests, latency, scale, offline retrieval-only LongMemEval-S & zero-overlap with pinned dataset/haystack SHAs) and consistent docs | Done for Windows (CPython 3.12.10, `v7.1.0` `2b63d0e`): [PERFORMANCE.md](PERFORMANCE.md). Open: a Linux and CI-runner latency/operations baseline |
| 2. Public end-to-end QA benchmarks | LLM-judged LongMemEval QA accuracy from a real run, with verified official prompts and exact cost/model reporting | Offline retrieval-only replays exist for LongMemEval-S and zero-overlap (**retrieval-only, not QA accuracy**). End-to-end QA harnesses (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`) remain offline-verified only. Open: compare judge/answer prompts against official repos, run a budget-guarded pilot, then full run (paid runs require explicit budget approval). LoCoMo is handled under its dataset license and not published as open data. |
| 3. Consolidation | One implementation per concern, smaller files, wire-or-remove decision per experimental group | Done: `tx.py`, `_surface.py`, thin `SyncHybridMemoryRuntime`, `mnemocore.experimental`, ruff-only tooling. **Open: wire-or-remove review of the experimental groups (30 names) and smaller source files (the largest is `mcp/v3_stdio.py`)** |
| 4. Docs generated from code | Facts that live in code are not copied by hand | Done: `scripts/docs/gen_reference.py` generates MCP tools, CLI commands, constants, and schema tables; `tests/deployment/test_doc_truth_contract.py` enforces version, surface, stability, test-lane, and synthetic benchmark alignment |
| 5. Swedish and Norwegian tokenization and stopwords | Retrieval that treats Swedish and Norwegian text correctly | Done as an opt-in profile (`language="nordic"`): word forms, Nordic stopwords and distinct `å/ä/ö/æ/ø`, selectable in Python, CLI, MCP and REST. Test corpora: `benchmarks/nordic_tokenization_eval.py` and `benchmarks/nordic_word_forms.py`. Open: a corpus written by someone else, compounds, and vowel changes (`hand` / `händer`) |
| 6. Independent security & robustness tests | Tests that do not share the author's assumptions | Open: mutation testing of core packages; fuzzing MCP stdio JSON-RPC framing/arguments and `verify_bundle`/`import_bundle`; running OWASP ASI06 55-case benchmark on exact release; expanding Hypothesis property tests beyond `BinaryHDV` (`tests/test_binary_hdv_properties.py`) |

### Known gaps

- **Experimental features have no shipped caller.** Each group in `mnemocore.experimental` is either wired into a shipped surface with benchmark evidence or removed; see [FEATURES.md](FEATURES.md).
- **One-machine baseline.** All latency numbers come from a single Windows machine.
- **Full LongMemEval-S `+MQ` and `bm25` comparisons remain open.** See [PERFORMANCE.md](PERFORMANCE.md) section 6. The [48-case zero-overlap replay](SEARCH_EVALUATION.md#local-regression-checks) now includes the cached rewrites and has been rerun without write-time keywords.
- **Repeat the two-database LongMemEval-S check.** `v8.4.0` orders tied candidates using stable content before random IDs in core recall, full-text selection, semantic pre-screening and context packing. Identical texts can still tie. The earlier test changed the order for 13 of 500 questions and a quality figure for 2.
- **The CLI builds its search index for every recall,** because it is a new process each time. The MCP server, the HTTP API and long-lived Python runtimes stay warm.
- **Hints about changed values miss some changes.** About one change in three gets no hint in our test, and some hints are wrong. See `benchmarks/earlier_value_eval.py`.

## After v7 (parking list)

Parked, not scheduled. All future additions preserve the **zero-dependency stdlib core** (`dependencies = []`); heavier accelerators or neural components remain strictly opt-in extras.

- **Measure optional semantic search and weak evidence on independent corpora.** [`v8.4.0`](CLI.md#reviewing-memories-and-searches) supports both CLI and MCP. See [search evaluation](SEARCH_EVALUATION.md) for what has been measured.
- **Dreamer wiring**: connect the `gate=` hook to the deterministic `run_sleep_cycle()` judge in a shipped entry point and expose dream tools over MCP (see [`specs/2026-12-14-bounded-dreamer.md`](specs/2026-12-14-bounded-dreamer.md) §5). Today the CLI `dream` command is plan-only.
- **Adapter ecosystem**: additional lightweight framework adapters built strictly on top of `AgentMemory` and `HybridMemoryRuntime`; LangGraph and CrewAI adapters already exist in `src/mnemocore/integrations/`. Pydantic AI and the OpenAI Agents SDK can use the [MCP server](AGENT_MEMORY_INTEGRATIONS.md) instead, so no adapter is planned for them.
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
- **Install from PyPI:** `pip install mnemocore`
- **Install from Source:** `pip install -e .`
- **Issues & PRs:** welcome via GitHub Issues and Pull Requests

---

*For historical pre-v3 HAIM design notes, see [docs/archive/README.md](archive/README.md).*
