# MnemoCore Features

This page lists what MnemoCore does, split by stability. The README is the short version; this is the full inventory. For exact signatures see [API.md](API.md), for performance numbers see [PERFORMANCE.md](PERFORMANCE.md).

## Stability contract

| Tier | Where it lives | Promise |
| --- | --- | --- |
| **Stable** | Names exported from `mnemocore` (`len(mnemocore.__all__) == 120`, pinned by `tests/agent_memory/test_top_level_exports.py`), the `mnemocore-v3` CLI, the `mnemocore-mcp` stdio server, the `create_v3_app` REST layer, `mnemocore.integrations` and `mnemocore.onboarding` | Semantic versioning. A shipped surface calls the feature at runtime, or it is core storage and retrieval. |
| **Experimental** | `mnemocore.experimental` (36 names) | No semver promise. Implemented and tested, but no shipped surface calls these at runtime. They may change or be removed in any minor release. Their continued existence is decided by benchmark evidence. |

The experimental contract is written in the module docstring of [`src/mnemocore/experimental.py`](../src/mnemocore/experimental.py). The real implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`; `mnemocore.experimental` is the one supported place to import them from.

Importing an experimental name from the top-level package (for example `from mnemocore import run_sleep_cycle`) still works for one release but emits a `DeprecationWarning` that points to `mnemocore.experimental`. `dir(mnemocore)` still equals `mnemocore.__all__`. Both behaviors are asserted in `tests/agent_memory/test_top_level_exports.py`.

MnemoCore `8.x` is classified as `Development Status :: 5 - Production/Stable` on PyPI for the stable surface above (single-machine local/embedded use with explicit scopes and backups). Experimental modules under `mnemocore.experimental` remain outside semantic versioning and follow the historical no-stability caveats in [BETA_POLICY.md](BETA_POLICY.md).

---

## Stable features

### Storage and scope

- **Zero-dependency core.** `AgentMemory`, `SyncAgentMemory`, the hybrid retrieval stack, `mnemocore-mcp` and `mnemocore-v3` run on the Python 3.10+ standard library alone (`dependencies = []` in `pyproject.toml`). The package ships `py.typed` (PEP 561).
- **Exact-scope isolation.** Every record, block, journal entry and utility observation is bound to `MemoryScope(tenant_id, user_id, agent_id, project_id, session_id)`. Scoping fails closed; requesting a scope other than the bound one raises `ExactScopeError` in the hybrid runtime.
- **Bitemporal truth.** Records carry valid time (`valid_from`, `valid_to`) and knowledge time. `supersede()` keeps full history; `history()`, `explain()`, `recall(valid_at=..., known_at=...)` and `rebuild()` query and rebuild it.
- **Pinned core memory blocks.** Always-in-context named blocks (`upsert_block`, `append_block`, `replace_block`) with `char_limit`, `read_only` directives, optional `owner_agent_id` single-writer locks and optimistic `expected_version` compare-and-swap.

### Context

- **Prompt-cache-stable context compiler.** `compile_cache_stable_context()` and `CacheStableContextCompiler` pair a size-bounded pinned prefix (25 KiB and 200 lines by default) with an append-only observation log, an explicit `CACHE_BREAKPOINT_MARKER` and a per-turn dynamic tail. `measure_prefix_stability()` checks that a prefix only grew between turns.
- **Submodular context packing.** `pack_context()` with `compute_idf_term_weights()` and `evaluate_packed_utility()` selects diverse, non-redundant memories within a strict token budget, independent of input order.

### Retrieval

- **Hybrid lexical plus vector retrieval, no LLM.** `HybridRetriever` fuses SQLite FTS5 BM25 (`ScopedFTSIndex`) with 256-bit `BinaryHDV` vectors (`ScopedHDVCache`, a bounded per-scope LRU) using `convex` or `rrf` fusion, then applies score-shape abstention. Above a candidate threshold it prefilters through FTS5 (see [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md)).
- **FTS5 availability.** Core SQLite `AgentMemory` recall requires a SQLite build compiled with `fts5`. The standalone `hybrid.ScopedFTSIndex` falls back to a pure-Python BM25 scorer when `fts5` is missing. The fallback keeps the same scope isolation, but its scores differ from FTS5 (different IDF formula, stopword removal, no diacritic folding).
- **Optional local embeddings.** `SemanticEmbedder`, `ScopedEmbeddingCache` and `FastEmbedAdapter` (`pip install "mnemocore[semantic]"`) blend semantic similarity before abstention. Off by default. See the [CLI and MCP flags](CLI.md#reviewing-memories-and-searches).
- **Review signals.** Search can flag weak support, suggest later corrections and identify changes to sources. The CLI can [check a scope or preview a correction](CLI.md#reviewing-memories-and-searches) without applying changes. See the [offline search measurements](SEARCH_EVALUATION.md).
- **Every memory in the scope is searchable.** The hybrid runtime keeps the newest `candidate_budget` memories (default 5,000) ready in memory and looks older ones up in the database, so a large scope does not hide old memories.
- **Swedish and Norwegian word forms (opt-in).** `language="nordic"` in Python and REST, `--language nordic` in the CLI and MCP server. See [V3_HYBRID_RUNTIME.md](V3_HYBRID_RUNTIME.md#swedish-and-norwegian-word-forms-languagenordic).
- **Kind-aware decay.** `DecayConfig.kind_aware()` gives each `MemoryKind` its own half-life (for example observations decay faster than facts). Age costs a record at most a tenth of its score, so it does not hide old answers.
- **Intent-aware planning.** `plan_retrieval` is a deterministic, zero-LLM planner that detects exact-lookup, temporal and, with `enable_ppr=True`, associative multi-hop intent. The hybrid runtime uses it through `recall_with_plan()`.
- **Associative graph and temporal parsing.** `extract_entities()` and `infer_associative_edges()` link `co_entity`, session `follows` and `similar_to` edges for `bitemporal_ppr()`, which the hybrid runtime uses with `enable_ppr=True`. `parse_temporal_query()`, `matches_tags()` and `compile_metadata_filter()` handle natural-language time and structured filters.
- **1-bit semantic quantization sidecar.** A rebuildable `<db>.hybrid.db` sidecar stores quantized embeddings and the incremental graph; physical erasure scrubs it.

### Integrity, provenance and forgetting

- **Provenance anti-laundering.** `remember_derived()` applies monotonic taint through `SourceTrust` and `derive_provenance()`, and preserves caveats. Plain `remember()` is stored as `external_untrusted`.
- **Quarantine forensics.** `quarantine()`, `restore()` and `trace_downstream()` (blast radius) are reversible and journaled (`MemoryStatus.QUARANTINED`).
- **Source-revision staleness.** A derived memory whose transitive sources were superseded, quarantined, forgotten or erased is flagged `source_revised_since_derivation` at read time, from ids and supersession heads (so A to B to A is caught), independent of the token budget and without writes. Context marks it `[SOURCE REVISED SINCE DERIVATION]`; when a live review predates a quarantine, restore or forget event, `eligibility_changed_since_review` is set, `review_current` is `False`, and context emits `[REVIEW PREDATES ELIGIBILITY CHANGE]` (tracked in `review_stale_ids`). `observe_memory_inputs()` (Python, CLI `observe-inputs`, MCP `memory_observe_inputs`) reports the full single-snapshot evidence, including allowlisted `prior_quarantine_reason` and `unreviewed_ancestor_ids` (`ANCESTOR_NOT_CURRENT`). `revalidate()` clears the flag for one memory until a source changes again, through a content-free journal entry that never touches trust. `source_revisions()`, `revalidate()`, `observe_memory_inputs()`, CLI and MCP share `max_depth` (1 to 256, default 16). See [API.md](API.md#source-revision-staleness) and [MEMORY_INPUT_OBSERVATION.md](MEMORY_INPUT_OBSERVATION.md).
- **No silent budget drops.** `ContextPack.skipped_ids` lists active matches that did not fit the budget; the cache-stable result reports `skipped_count` and the first 100 ids in `skipped_ids`.
- **No silent "not checked".** `source_revisions_checked` on `ContextPack` and the cache-stable result is `False` when the store supplied no verdicts (a custom store without `source_revisions`), so an unflagged item from such a store is not mistaken for a verified one.
- **Source-revision eval.** `benchmarks/source_revision_eval.py` replays 7 deterministic FACT -> handoff -> checklist cases (ABA at depth 1 and 2 with ancestors outside the budget, unrelated-service and port-swap controls, per-note revalidation with an identical sibling, quarantined ancestor) and compares the `compile_context()` verdict with two text-only strategies. See [benchmarks/README.md](../benchmarks/README.md).
- **Hash-chained audit journal.** Each scope keeps a content-free SHA-256 chain (`verify_chain()`) and a self-hashing `StoreManifest` (`manifest()`). `verify_commitments()` recomputes every salted 256-bit content commitment against the stored rows and, where they exist, per-memory journal anchors.
- **Provable forgetting.** `erase()` physically destroys content, salts and utility rows while `verify_chain()` stays valid. Details and limits are in [FORGETTING.md](FORGETTING.md).
- **Portable bundles (`mnemocore.portable/1`).** `export_bundle` / `verify_bundle` / `import_bundle` use canonical JSON with optional HMAC signing, atomic `AdmissionFilter` secret scanning and `trust_ledger=False` by default. Unsigned bundles cannot overwrite existing pinned blocks (`overwrite_blocks=False`) or backdate knowledge time. The CLI writes bundle files owner-only (`0600` on POSIX, a current-user-only ACL on Windows).
- **Admission guard.** The opt-in `AdmissionFilter` screens secrets, high-entropy tokens, stack traces and near-duplicates before a write.

### Utility ledger

- **Counterfactual `UtilityLedger`.** Tracks Beta posteriors per memory across global, situation and `(model, agent)` contexts. Online outcomes carry zero ranking weight. `hidden_for(model_id)` hides memories that harmed a given model, which `mnemocore-mcp --model` and `clientInfo` use.

### Surfaces

- **`mnemocore-mcp` stdio server.** JSON-RPC 2.0 over stdio, read-only by default, every payload tagged `untrusted-stored-content`. `--allow-write` enables mutations, `--allow-export` enables bundle export, `--model` pins per-model hiding and `--memory-review assisted` exposes an isolated proposals-only review endpoint.
- **`mnemocore-v3` CLI.** Remember, recall, history, stats, blocks, compile-context, quarantine, restore, revalidate, observe-inputs, trace-downstream, relation, verify, manifest, export, import, onboard, dream (plan only) and `mcp`. See [CLI.md](CLI.md).
- **Optional REST API.** `mnemocore.api.create_v3_app(...)` (extra `mnemocore[server]`) with a caller-supplied `ScopeAuthorizer`.
- **Integrations.** Framework-neutral adapters in `src/mnemocore/integrations/` (the top-level `integrations/` directory holds client templates only). See [AGENT_MEMORY_INTEGRATIONS.md](AGENT_MEMORY_INTEGRATIONS.md).
- **Guided onboarding.** `plan_onboarding` / `apply_onboarding` and `mnemocore-v3 onboard`: dry-run first, secret-scanned, idempotent. See [ONBOARDING.md](ONBOARDING.md).
- **Dream planning.** `plan_dream`, `DreamSettings`, `DreamBudget`, `resolve_model` and `ModelProfile` build an offline, read-only consolidation plan with a token and cost estimate (`mnemocore-v3 dream`). No model is called. See [DREAM.md](DREAM.md).

---

## Experimental features (`mnemocore.experimental`)

Import from `mnemocore.experimental`. None of these 36 names is called by a shipped surface at runtime, none is covered by semantic versioning, and **no experimental group may perform silent LLM writes**.

### Experimental decision matrix (wire / park / remove)

The table below mirrors `mnemocore.experimental.EXPERIMENTAL_GROUP_DECISIONS` (enforced by `tests/agent_memory/test_experimental_governance.py`):

| Group | Names | Owner | Decision | Status & test evidence | Exit criteria |
| --- | --- | --- | :---: | --- | --- |
| Dreamer model execution | `build_dreamer`, `run_dream`, `DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport` | `hybrid/dream` | `park` | Opt-in off by default (`MNEMOCORE_DREAM=1`), zero auto-writes. Tested in `tests/hybrid/test_dream.py` and `tests/hybrid/test_dream_security_audit.py`. CLI `dream` is plan-only. | Requires persistent reviewed-proposal queue, deterministic gate, and benchmark evidence; never silent LLM writes. |
| Ground-truth sleep | `run_sleep_cycle`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport` | `hybrid/sleep` | `park` | Deterministic offline counterfactual replay. Tested in `tests/hybrid/test_sleep_ground_truth.py` and `benchmarks/consequence_eval.py`. | Wire only behind an explicit host-verifier entry point with real-world replay evidence. |
| Utility readers and verifier receipts | `ContextualUtilityScore`, `verdict_from_checks`, `verdict_from_tests`, `ReceiptError` | `agent_memory/utility` | `park` | Hierarchical Bayesian shrinkage score and deterministic check/test verdict helpers; zero online ranking weight. Tested in `tests/agent_memory/test_utility_and_checks.py` and `tests/hybrid/test_utility_ranking.py`. | Promote only alongside verified host-harness callers; never weight unverified online outcomes in ranking. |
| Conformal risk control | `calibrate_conformal_threshold`, `apply_conformal_gate`, `ConformalCalibrationSample`, `ConformalThresholdResult`, `DEFAULT_THRESHOLD_GRID` | `hybrid/conformal` | `park` | Distribution-free threshold calibration with finite-sample bound. Tested in `tests/hybrid/test_conformal.py`. | Wire only after measuring abstention impact against the pinned `v7.1.0` baseline without moving calibrated top-score abstention unintentionally. |
| Contradiction detection | `detect_contradictions`, `find_contradictions`, `ContradictionConfig`, `ContradictionCandidate` | `agent_memory/conflicts` | `park` | Zero-LLM write-time candidate detector behind opt-in `AdmissionConfig.detect_contradictions` (default off). Tested in `tests/agent_memory/test_conflicts_and_admission.py`. | Benchmark false-positive/false-negative supersession rates on real corpora before enabling on shipped surfaces. |
| Alternative retriever and projections | `DeterministicHybridRetriever`, `MemoryTier`, `TierProjection`, `GraphProjection`, `rebuild_tier_projection`, `rebuild_graph_projection` | `hybrid/retrieval` | `remove` | Superseded by `HybridRetriever`, `ScopedGraphIndex`, and `ScopedProjectionStore`. Tested in `tests/hybrid/test_projections.py` and `tests/hybrid/test_latest_revision_everywhere.py`. | Scheduled for removal in a future release unless a benchmark demonstrates a capability not covered by `HybridRetriever` and `ScopedProjectionStore`. |

Experimental features are kept only while governed by an explicit decision above and backed by tests. See [ROADMAP.md](ROADMAP.md) and [BETA_POLICY.md](BETA_POLICY.md).
