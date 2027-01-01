# MnemoCore v9.0.0 API Reference

This reference covers the v9.0.0 public Python API, the `mnemocore-mcp` stdio JSON-RPC tool contract, and the optional `mnemocore[server]` FastAPI endpoints. Entries marked **(experimental)** are not covered by semantic versioning and are imported from `mnemocore.experimental`; see [section 4](#4-experimental-api-mnemocoreexperimental) and [FEATURES.md](FEATURES.md).

---

## 1. Python Core API (`mnemocore` / `mnemocore.agent_memory`)

### Scope & Models
- `MemoryScope(user_id, agent_id, tenant_id="local", project_id=None, session_id=None)` — immutable exact-scope key (`scope.scope_key`).
- `MemoryKind`: `OBSERVATION`, `FACT`, `EPISODE`, `PROCEDURE`, `PREFERENCE`, `DECISION`, `SUMMARY`.
- `MemoryStatus`: `ACTIVE`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`.
- `MemoryEventType`: `REMEMBERED`, `REINFORCED`, `SUPERSEDED`, `CONTRADICTED`, `QUARANTINED`, `FORGOTTEN`, `RESTORED`.
- Errors (all inherit from `AgentMemoryError`): `ValidationError`, `ScopeError`, `MemoryNotFoundError`, `MemoryConflictError`, `ClosedStoreError`, `StorageError`, `BundleError`, and `ReceiptError` (experimental).

### `AgentMemory` (async) & `SyncAgentMemory` (thread-safe sync)
Open via `await AgentMemory.open(path, scope=scope)` or `SyncAgentMemory.open(path, scope=scope)` (both support context managers and expose identical method signatures):

| Category | Methods |
| --- | --- |
| **Writes & Bitemporal** | `remember(content, *, kind=OBSERVATION, metadata=None, idempotency_key=None, confidence=1.0, observed_at=None, valid_from=None, valid_to=None)` · `remember_many(writes)` (each `MemoryWrite(content, kind, confidence, metadata=None, observed_at=None, valid_from=None, valid_to=None)`) · `remember_many_with_active_sources(writes, *, source_memory_ids)` · `supersede(memory_id, content, *, effective_at, reason=None, metadata=None, confidence=1.0, idempotency_key=None)` |
| **Reads & Context** | `get(memory_id, *, include_forgotten=False, include_quarantined=False)` · `list(*, kind=None, status=ACTIVE, limit=100, offset=0)` · `recall(query, *, kinds=(), limit=10, as_of=None, use_hdv_rerank=False, embedder=None, include_ancestors=False, valid_at=None, known_at=None)` · `history(memory_id)` · `explain(memory_id, *, valid_at=None, known_at=None)` · `compile_context(query, *, token_budget=1200, include_ancestors=False)` · `start_session(goal=None, session_id=None)` |
| **Lifecycle & Erasure** | `forget(memory_id, *, reason=None)` · `quarantine(memory_id, *, reason)` · `restore(memory_id, *, reason=None)` · `erase(memory_ids, *, cascade=False, erase_blocks=False) -> ErasureReceipt` · `rebuild() -> int` |
| **Provenance & Forensics** | `remember_derived(content, *, source_memory_ids, kind=SUMMARY, requested_trust=DERIVED_SUMMARY, origin=None, caveats=(), metadata=None, confidence=1.0, idempotency_key=None)` · `trace_downstream(memory_id) -> DownstreamBlastRadius` · `source_revisions(memory_ids, *, max_depth=16) -> dict[str, SourceRevision]` · `observe_memory_inputs(memory_ids, *, max_depth=16) -> MemoryInputObservations` · `revalidate(memory_id, *, reason="", actor="", max_depth=16) -> SourceRevision` (see [Source-revision staleness](#source-revision-staleness)) |
| **Core Memory Blocks** | `upsert_block(label, value, *, description="", char_limit=4000, read_only=False, owner_agent_id=None, caller_agent_id=None)` · `get_block(label)` · `list_blocks()` · `append_block(label, text, *, separator="\n", expected_version=None, caller_agent_id=None)` · `replace_block(label, old_text, new_text, *, expected_version=None, caller_agent_id=None)` · `delete_block(label, *, caller_agent_id=None)` |
| **Utility Ledger** | `record_outcome(memory_id, task_id, delta, *, source=COUNTERFACTUAL, situation_key="", model_id="", agent_id="", verdict=None, idempotency_key=None, policy=None)` · `utility_stats(memory_id) -> UtilityStats` · `hidden_for(model_id, memory_ids=None, *, policy=None) -> set[str]` · `unretire(memory_id, model_id=None)` |
| **Audit & Portability** | `verify_chain() -> ChainVerificationResult` · `verify_commitments() -> CommitmentVerificationResult` · `manifest() -> StoreManifest` · `export_bundle(*, include_blocks=True, include_utility=True, allow_secrets=False, signing_key=None)` · `import_bundle(bundle, *, admission_filter=None, trust_ledger=False, allow_rescope=False, allow_secrets=False, signing_key=None, overwrite_blocks=False) -> ImportReport`. Without `signing_key` the text of every imported block is marked and quoted, and every imported memory carries the caveat `imported-untrusted` in `metadata["provenance"]` |

### Prompt-Cache-Stable Context Compiler (`mnemocore.agent_memory.cache_context`)
- `CacheStableContextConfig(max_pinned_bytes=25_600, max_pinned_lines=200, observation_token_budget=4_000, tail_token_budget=1_000, include_triple_timestamps=True, compact_before=None, deduplicate_tail=True, max_caveats_per_record=8, max_caveat_chars=200)`
- `compile_cache_stable_context(records, *, blocks=(), dynamic_hits=(), config=None, term_weights=None, history_by_id=None, source_revisions=None) -> CacheStableContextResult`. `source_revisions` maps memory ids to `SourceRevision` verdicts; a rendered record whose verdict is source-revised carries `SOURCE_REVISED_MARKER` and is listed in `source_revised_ids`, and a rendered record whose live native review predates an eligibility change carries `REVIEW_STALE_MARKER` and is listed in `review_stale_ids` (setting `prefix_invalidated=True` when in the observation log). `skipped_count` counts eligible records and tail hits that neither section had room for, and `skipped_ids` names the first `MAX_REPORTED_SKIPPED_IDS` (100) of them, so `skipped_count > len(skipped_ids)` means the list was truncated. Budgets are charged on the unmarked line, so verdicts never change selection; the reported `prefix_tokens_est` and `tail_tokens_est` include the marker.
- `measure_prefix_stability(previous, current) -> dict[str, Any]`
- `CacheStableContextCompiler(config=None)`

### Provenance & Admission (`provenance.py`, `admission.py`)
- `SourceTrust`: <!-- BEGIN GENERATED: source-trust-order -->`EXTERNAL_UNTRUSTED` < `TOOL_OUTPUT` = `DERIVED_SUMMARY` < `VERIFIED_CODE` < `USER_DIRECT`<!-- END GENERATED: source-trust-order -->.
- `Provenance`, `derive_provenance`, `extract_provenance`, `extract_trust`, `compute_blast_radius`.
- `AdmissionConfig`, `AdmissionFilter`, `AdmissionDecision`, `AdmissionResult`, `admit_or_skip(memory, scope, content, *, kind=OBSERVATION, metadata=None, idempotency_key=None, confidence=1.0, observed_at=None, valid_from=None, valid_to=None, admission_filter=None, config=None) -> AdmissionResult`. `AdmissionConfig` also carries the opt-in write-time contradiction fields `detect_contradictions`, `auto_supersede`, `contradiction_candidate_limit`, `contradiction_min_confidence` (experimental, off by default and not enabled by any shipped surface; see [CONFIGURATION.md](CONFIGURATION.md)); results surface them as `AdmissionDecision.contradiction_ids` / `superseded_ids`. A text like one that is stored already is refused as `near_duplicate`, unless a newer memory says something else about the same thing: then the old value has come back, and is stored.

### Source-revision staleness

A memory written with `remember_derived()` names the memories it was derived from. If any of them is later superseded, quarantined, forgotten or erased, the derived text may describe a state that no longer holds. MnemoCore reports this at read time; it never rewrites or hides the derived memory.

- `source_revisions(memory_ids, *, max_depth=16) -> dict[str, SourceRevision]` (on `AgentMemory`, `SyncAgentMemory`, `MemorySession`, `SyncMemorySession`): read-only, one snapshot read transaction, no writes. Ids not present in the exact scope are omitted. Custom stores without the `max_depth` keyword keep working at default `16` and raise `StorageError` on non-default values.
- `SourceRevision(memory_id, source_revised_since_derivation=False, stale_source_ids=(), revalidated=False, unavailable_source_ids=(), eligibility_changed_since_review=False)`: `source_revised_since_derivation` is true when any transitive `derived_from` ancestor is no longer active and no revalidation of this exact memory still holds; `stale_source_ids` names those ancestors. `unavailable_source_ids` is the subset of them with no trustworthy current revision in the scope: the ancestor (or the head of its supersession chain) is quarantined, forgotten, of unknown status, forked or cyclic, or has no row at all (erased, or not carried in an imported bundle). A routinely superseded or contradicted ancestor whose chain ends in an active head is revised, not unavailable. `eligibility_changed_since_review` is true when a live native revalidation (`revalidated=True`) predates a quarantine, restore or forget event on the memory, a transitive ancestor or an ancestor's current head; native `revalidated` stays `True` to preserve the existing contract. The read-only property `review_current` returns `revalidated and not eligibility_changed_since_review` (`observe_memory_inputs().review_current` is stricter and also checks active status, complete lineage and journaled history). A memory with no sources gets a clean verdict.
- The verdict is computed from memory ids, statuses and supersession heads, never from text, so reverting a fact to its original wording (A to B to A) still flags everything derived from the original. It does not depend on the token budget: an ancestor that is not selected into a context still counts.
- Supersession predecessors are transparent. A replacement made with `supersede()` is a new revision of the same fact, not derived from it: a plain replacement has no sources, and a replacement of a derived fact inherits the sources of the fact(s) it supersedes, so it (and anything derived from it) is flagged when those sources are revised.
- The lineage walk is cycle-safe, stays inside the exact `MemoryScope`, and is bounded (`max_depth`, default 16, range 1 to 256). Predecessor hops do not count toward `max_depth`. A lineage deeper than the bound is reported as stale at the point where it was cut off rather than assumed clean.
- `compile_context()` stamps the verdict on each selected item (using one SQLite read snapshot for all five recall levels and their verdicts on `SQLiteMemoryStore`; a store that overrides `recall()` or `source_revisions()` is read through those methods instead): `MemoryReceipt` and `ContextItem` carry `source_revised_since_derivation`, `stale_source_ids`, `revalidated`, `unavailable_source_ids`, `source_revision_checked` (whether a verdict was read for that item at all), `eligibility_changed_since_review` (forces `source_revision_checked=True` when `True`) and the read-only property `review_current`. `revalidated` tells "reviewed after a source moved" apart from "derived from the current head and never reviewed", which otherwise look the same (`False`, `()`); `review_current` separates "reviewed since the last quarantine/restore/forget" from "reviewed before it". `render_context_item(item)` prefixes a stale item's text with `SOURCE_REVISED_MARKER` (`"[SOURCE REVISED SINCE DERIVATION]"`), followed by `SOURCE_UNAVAILABLE_MARKER` (`"[SOURCE QUARANTINED OR REMOVED]"`) when a stale source is unavailable, and emits `REVIEW_STALE_MARKER` (`"[REVIEW PREDATES ELIGIBILITY CHANGE]"`) alone or appended when `eligibility_changed_since_review` is true; the main marker is always present for source-revised items, so existing detectors keep working. `explain()` stamps the receipt only for present-time queries (no `valid_at` / `known_at`), reading both the receipt and verdict in one SQLite read snapshot and raising `StorageError` if the verdict is unexpectedly missing.
- `ContextPack.skipped_ids` lists active memories that matched but did not fit the remaining `token_budget`, instead of dropping them silently. It never names a selected memory.
- `ContextPack.source_revisions_checked` and `CacheStableContextResult.source_revisions_checked` are `True` only when the store supplied verdicts. A custom store without `source_revisions` still compiles context but reports `False`, so a clean receipt is not mistaken for a checked one. Passing `source_revisions=None` to `compile_context_pack()` or `compile_cache_stable_context()` reports `False`; any mapping, even an empty one, reports `True`. Because a partial mapping also reports `True`, coverage is reported separately: `source_revisions_expected_count` (selected items, or distinct rendered ids), `source_revisions_checked_count` (how many of them had a verdict) and `source_revisions_unchecked_ids` (the rest). On `ContextPack` these are read-only properties derived from the items' receipts; on `CacheStableContextResult` they are fields and are included in `to_dict()`. Store-backed packs read a verdict for every selected memory, so they report full coverage.
- Stored text can never pass as a marker. Wherever content is rendered as text (compiled context records and pinned blocks, `render_context_item`, CLI text output), marker-like runs are replaced with `SOURCE_REVISED_PLACEHOLDER` (`"[ESCAPED_SOURCE_REVISED_MARKER]"`), `SOURCE_UNAVAILABLE_PLACEHOLDER` (`"[ESCAPED_SOURCE_UNAVAILABLE_MARKER]"`) or `REVIEW_STALE_PLACEHOLDER` (`"[ESCAPED_REVIEW_STALE_MARKER]"`), with or without verdicts. Matching ignores case, compatibility forms such as full-width characters, combining marks, invisible format characters, whitespace between letters, and whitespace, `_` or `-` between words. The helper is `neutralize_source_revised_marker(text)`; it, `source_revision_marker(unavailable_source_ids=(), *, source_revised=True, eligibility_changed_since_review=False)`, all three markers and all three placeholders are importable from `mnemocore.agent_memory.context` (`REVIEW_STALE_MARKER` and `REVIEW_STALE_PLACEHOLDER` are not re-exported at top level). Cross-script look-alike letters (for example Cyrillic or Greek) are not matched. Such text can only make a current memory look stale; it cannot remove the marker from a stale one, because the trusted marker is added outside the neutralized content.

`revalidate(memory_id, *, reason="", actor="", max_depth=16) -> SourceRevision` records that an operator re-checked one active derived memory against the current sources:

- It appends one content-free, hash-chained `revalidated` entry to `audit_journal`, bound to the memory's content commitment and listing the current supersession head of every transitive ancestor. An ancestor with no row in the scope (for example erased, or not carried in an imported bundle) is recorded as absent (`null`). Nothing else is written: not the memory row, its events, history, trust or attestation.
- The flag clears for that memory only, and only while every recorded head is still current and every absent ancestor is still absent. A later supersession, quarantine or forget of any ancestor, or the reappearance of an absent one, flags it again. Another memory with identical text keeps its own flag.
- It raises `MemoryConflictError` for a target that is not active, has no sources, or has a lineage deeper than the bound, and when an ancestor is quarantined or forgotten or has no single active revision (its supersession head is not active, or the chain forks or cycles); `MemoryNotFoundError` for an id outside the scope.
- Neither `reason` nor `actor` is stored: the entry carries only their SHA-256 digests (`reason_digest`, `actor_digest`), because the journal is immutable and outlives erasure. `actor` follows the identifier rules and rejects control and Unicode format characters.
- `verify_commitments()` also checks the latest revalidation of each memory (`revalidation_checked_count`, `revalidation_mismatched_ids`). An entry that is malformed, whose `ancestry_digest` disagrees with its ancestor map, or that is bound to other content makes the result invalid. These are consistency checks; the authenticity of journal entries comes from `verify_chain()` with an HMAC key.

Limits:

- Revalidations live only in the journal, so they appear in neither `history()` nor portable bundles; an imported memory starts unrevalidated.
- Bundle export writes a replacement's `provenance.derived_from` as its predecessor's effective sources (empty for a plain replacement) instead of the superseded predecessor, which is not exported. The bundle format is unchanged. A derived note whose source was superseded before export is still flagged after import, because that source is missing.
- Databases imported from bundles written by earlier versions can show replacement facts as source-revised, because their `derived_from` still names the unexported predecessor. Check them and call `revalidate()`; an absent ancestor is accepted.
- A replacement written with `supersede()` inherits the sources of the fact it replaces. Correcting a derived fact whose sources have already been revised therefore yields a replacement that is flagged from the start; call `revalidate()` on the replacement once it has been checked against the current sources.
- A custom `MemoryStore` without `source_revisions` still compiles context, without verdicts. Over HTTP, recall and `GET /v3/memories/{memory_id}` return the verdicts; the other endpoints do not.

#### Observing derived-memory inputs

`observe_memory_inputs(memory_ids, *, max_depth=16) -> MemoryInputObservations` (on `AgentMemory`, `SyncAgentMemory`, `MemorySession`, `SyncMemorySession`, CLI `mnemocore observe-inputs`, and read-only MCP `memory_observe_inputs`) is an additive, read-only batch read for agents and external systems that must decide whether a derived memory may be relied on. For every distinct requested id it resolves, in one SQLite read snapshot of the exact scope, the record's own status, the original source revisions, their current heads, the native verdict above, the latest review, eligibility history (quarantine, restore, forget) from the audit journal, allowlisted `prior_quarantine_reason` (ordered by `audit_journal.seq`), `unreviewed_ancestor_ids` (`ANCESTOR_NOT_CURRENT`), and ancestor coverage. Ids absent from the scope get an opaque unavailable result. It separates `origin_matches_current` (revision identity) from `revalidated` (native live review), `review_current` (strict review) and `eligibility_changed_since_derivation`, so two identically worded reviewed notes written from different revisions stay distinguishable. Unknown values are `null` and never read as valid. `to_dict()` emits the stable `mnemocore.memory-input-observation/1` JSON shape. A store without the capability raises `StorageError`. Fields, status rules, reason codes, the quarantine/restore comparison table, an example and limitations are in [MEMORY_INPUT_OBSERVATION.md](MEMORY_INPUT_OBSERVATION.md).

### Contradiction Detection (experimental, `mnemocore.experimental`)
Implemented in `mnemocore.agent_memory.conflicts`; import from `mnemocore.experimental`. The top-level `mnemocore` package no longer resolves these names (9.0).
- `find_contradictions(content, candidates, *, kind=FACT, config=None) -> tuple[ContradictionCandidate, ...]`: pure, zero-LLM; flags active stateful candidates (`FACT`, `PREFERENCE`, `DECISION`, `PROCEDURE`) that `content` contradicts.
- `await detect_contradictions(memory, scope, content, *, kind=FACT, candidate_limit=32, config=None) -> tuple[ContradictionCandidate, ...]`: fetches full-scope FTS plus recent active candidates from an `AgentMemory` (the `scope` must equal the client's scope) and runs `find_contradictions`. Never writes.
- `ContradictionConfig(min_confidence=0.65, stateful_kinds=STATEFUL_CONTRADICTION_KINDS)`; `ContradictionCandidate(memory_id, confidence, reason, shared_entities, matched_slot, target_kind)` where `reason` is `transition_update`, `polarity_inversion`, or `singular_slot_conflict`.

### Utility, Checks, and Assisted Review (`utility.py`, `checks.py`, `review.py`)
- `UtilityLedger`, `UtilityStats`, `PrunePolicy`, `OutcomeSource` (`COUNTERFACTUAL`, `VERIFIED_CHECK`, `ONLINE`).
- `CheckVerdict` (`ALLOW`, `REVIEW`, `BLOCK`). `verdict_from_checks`, `verdict_from_tests` and `ContextualUtilityScore` are **experimental**.
- `ReviewBudget`, `ReviewPolicy(enabled=False, approved_scope=..., approved_ids=None, approval_verifier=None, allow_metadata_approval=False, ...)`, `MemoryReviewSession` (`maintenance_status()`, `next_batch()`, `submit_review()`).

### Hybrid Retrieval (`mnemocore.hybrid`)
- `HybridMemoryRuntime` / `SyncHybridMemoryRuntime`: `.recall(scope, query, *, limit=10, hidden_memory_ids=None, kind=None, reference_time=None, utility_scores=None, utility_weight=0.0)`, `.recall_with_plan(scope, query, *, limit=10, hidden_memory_ids=None, kind=None, reference_time=None, utility_scores=None, utility_weight=0.0, abstention=None, drop_empty_time_window=False) -> PlannedRetrievalResponse`, `.remember(...)`, `.get(...)`, `.forget(...)`, `.apply(plan)`, `.last_retrieval_observability`. Constructor options include `enable_planning`, `enable_ppr` (default `False`), `ppr_weight`, `projection_store`, `persist_projections`, and `time_zone` (a `tzinfo` in which the days of a question begin; default UTC). `PlannedRetrievalResponse.periods` has the period that limited each query behind the results, or `None`.
- `plan_retrieval(query, *, reference_time=None, enable_ppr=True, enable_temporal=True, enable_decay=True, time_zone=None) -> RetrievalPlan` (`mnemocore.hybrid.planner`): deterministic, zero-LLM intent planner. `RetrievalPlan` carries `original_query`, `effective_query`, `intent` (`"exact_lookup"`, `"temporal"`, `"associative_multihop"`), `temporal`, `entities`, `use_ppr`, `use_decay`, `has_technical_identifiers`, `strategy_boosts`. Also `filter_records_by_temporal_plan`, `record_matches_temporal_plan`, `names_of_period`, `period_text`, `RetrievalIntent`.
- `RetrievalObservability(candidate_count, scoring_version, abstained, abstention_reason, intent, ppr_used, fts_backend, pool_truncated, overflow_count, time_window_dropped)` (`mnemocore.hybrid.contracts`): content-free diagnostics of the latest retrieval; `intent` is the planner intent.
- `ScopedProjectionStore.for_main_db(path, *, scope, read_only=False)` (`mnemocore.hybrid`): rebuildable `<db>.hybrid.db` sidecar (`quantized_embeddings`, `graph_nodes`, `graph_edges`, `projection_meta`).
- `HybridRetriever`: `.retrieve_with_abstention(...)`, `.retrieve(...)`, `AbstentionConfig`, `DecayConfig.kind_aware()`, `ScopedFTSIndex`, `ScopedHDVCache`.
- `pack_context`, `compute_idf_term_weights`, `evaluate_packed_utility`. (`calibrate_conformal_threshold` and `apply_conformal_gate` are experimental.)
- `bitemporal_ppr`, `extract_entities`, `infer_associative_edges`, `parse_temporal_query`, `matches_tags`, `compile_metadata_filter`, `matches_metadata`.
- Ground-truth sleep (`run_sleep_cycle`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport`) is **experimental**; see section 4.

### Memories for a prompt (`mnemocore.cli.recall_hook`)

- `await recall_for_prompt(db_path, scope, prompt, *, limit=10, max_chars=2500, language="default", model_id=None, time_zone=None, already_shown=()) -> str`

What [`mnemocore recall-hook`](CLI.md#recall-hook) prints, for a program that runs agents itself and does not want to start a process for each prompt. The result is framed text to put beside the prompt, or `""` when no memory has to do with it. `already_shown` takes the results from earlier in the same conversation, as long as the model still has them; what stands there is then only named. Days begin at midnight in `time_zone`, a `tzinfo`; without it they are UTC. The function reads only: `FileNotFoundError` if there is no database, `ValueError` if the file is not a current one. New options get a default and go last.

```python
from mnemocore.agent_memory import MemoryScope
from mnemocore.cli.recall_hook import recall_for_prompt

scope, shown = MemoryScope(tenant_id="local", user_id="default", agent_id="default"), []
if text := await recall_for_prompt("memory.db", scope, prompt, already_shown=shown):
    shown.append(text)  # and send it to the model with the prompt
```

Each call opens the database, so writes from other processes are seen. It pays only where it replaces searches that the agent would have made.

### Onboarding (`mnemocore.onboarding`)
Imported from its own module (not re-exported from `mnemocore`). Offline, idempotent, secret-scanned scope onboarding; see [ONBOARDING.md](ONBOARDING.md).
- `OnboardingAnswers(project_name, stack=(), conventions=(), preferences=(), seed_facts=(), read_only_blocks=False, schema_version=1)` with `OnboardingAnswers.from_mapping(payload)` (strict: unknown keys refused).
- `plan_onboarding(answers, *, existing_blocks=(), existing_contents=(), quarantined_contents=(), caller_agent_id=None) -> OnboardingPlan`: read-only; lists `steps`, `skipped`, `warnings`.
- `apply_onboarding(plan, *, upsert_block, remember) -> OnboardingReceipt`: writes only through the two injected callables, after re-validating every step.
- `render_block_values(answers) -> dict[str, str]`, `BLOCK_SPECS`, `OnboardingStep`, `OnboardingPlan`, `OnboardingReceipt`, `OnboardingError`.
- CLI: `mnemocore onboard --answers FILE [--apply]` (plan only unless `--apply`).

### Dreaming (`mnemocore.hybrid`; opt-in, off by default)
Bounded, proposals-only memory consolidation; full contract and agent procedure in [DREAM.md](DREAM.md). **Stable:** planning and settings (`DreamSettings`, `DreamBudget`, `ModelProfile`, `resolve_model`, `plan_dream`, the error types), which the `mnemocore dream` command uses. **Experimental:** model execution (`DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `run_dream`, `build_dreamer`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport`); import these from `mnemocore.experimental`.
- `DreamSettings.from_env(environ=None)` / `.ensure_enabled(action=...)`; `DreamBudget(max_input_tokens=120_000, max_output_tokens=20_000, max_usd=0.05, max_calls=200)`; `DreamLedger(budget, model=None)`; `ModelProfile(name, usd_per_mtok_input, usd_per_mtok_output)`.
- `plan_dream(records, *, similarity_threshold=0.70, batch_size=16, max_clusters=200, include_superseded=False, model=None, max_output_tokens_per_cluster=160, max_records=5000) -> DreamPlan`: offline, deterministic, read-only.
- `render_cluster_prompt(cluster, *, max_output_tokens=160) -> str`.
- `validate_proposals(raw, *, allowed_ids, max_text_chars=600, min_source_trust=SourceTrust.EXTERNAL_UNTRUSTED, inherited_caveats=()) -> (list[DreamProposal], list[str])`.
- `run_dream(plan, dreamer, *, ledger=None, gate=None, cache=None, max_output_tokens_per_cluster=160) -> DreamReport`: never writes to storage.
- `build_dreamer(settings, *, api_key=None, base_url=None, host=None, allow_insecure_http=False, allow_private_hosts=False, allow_remote_host=False) -> Dreamer` (raises `DreamDisabledError` while dreaming is off); `resolve_model(name=None) -> ModelProfile`; transports `OllamaDreamer`, `OpenAICompatibleDreamer`, `NullDreamer`; errors `DreamError`, `DreamDisabledError`, `DreamProviderError`.
- CLI: `mnemocore dream` is plan-only: it plans offline and makes no model calls.

---

## 2. Stdio MCP JSON-RPC Tools (`mnemocore-mcp`)

A client is given the tools a model needs: `memory_search`, `memory_get`, `memory_history`, and with `--allow-write` also `memory_remember`, `memory_supersede`, `memory_forget` and `memory_revalidate`, with `--allow-export` also `memory_export`. Start the server with `--tools all` to list every tool below. Unlisted tools can still be called if the other flags permit it.

The short list also leaves out four options of `memory_search` (`max_total_chars`, `max_chars`, `response_format`, `max_depth`), `max_chars` and `max_depth` of `memory_get`, and `max_depth` of `memory_revalidate`. The server accepts them all the same, but a client that checks arguments against the listed schema will refuse them: use `--tools all` with such a client.

| Mode / Flag | Tool Name | Behavior |
| --- | --- | --- |
| **Read-only** *(default)* | `memory_search` | Hybrid recall in bound scope with pre-truncation `hidden_memory_ids`, optional `limit` (1 to 100, default 10), `kind` filter and `max_depth` (1 to 256, default 16). Optional `queries` (up to 6 caller-written reformulations, 500 characters each, 2,000 in total) are fused with the primary query by reciprocal rank fusion, which favours the best hit of each query over one that is middling for all (`score_kind: "rrf_normalized"`; abstains only if every query abstains). Stored text is limited to `max_total_chars` for all results together (default 4,000; 1,000 to 12,000) and optionally to `max_chars` for each (80-4,000); see [Search responses](#search-responses). |
| **Read-only** | `memory_get` | Read one record by `memory_id` with its metadata and the source-revision keys (supports `max_depth`). Only a write-enabled server accepts `include_forgotten` and `include_quarantined`. Read-only `memory_history` also excludes hidden targets. With `query`, a long text gives only the passages that match it; without, it comes in parts of `max_chars` (default 4,000; at least 80, or 0 for no limit). See [Reading one memory](#reading-one-memory). |
| **Read-only** | `memory_history` | Return the audit history entries of `memory_id` and its `revision_chain`: the earlier and later values, newest first. At most 20 are shown, always with the newest and otherwise the ones closest to `memory_id`; `older_omitted` on a value counts the ones left out right after it. The text of a forgotten, quarantined or erased value is left out (`redacted: true`). |
| **Read-only** | `memory_stats` | Return counts by status and active kind for the bound scope. |
| **Read-only** | `memory_blocks_list` | List pinned core memory blocks in the bound scope. |
| **Read-only** | `memory_compile_cache_context` | Compile prompt-cache-stable prefix + dynamic tail with `CACHE_BREAKPOINT_MARKER` (accepts optional `max_depth` in 1 to 256). Source-revised and review-stale records are marked; the result carries `source_revised_ids`, `review_stale_ids`, `source_revisions_checked`, `source_revisions_expected_count`, `source_revisions_checked_count`, `source_revisions_unchecked_ids`, `skipped_count` and `skipped_ids` (capped at 100). |
| **Read-only** | `memory_trace_downstream` | Trace transitive `derived_from` blast radius for a memory ID. |
| **Read-only** | `memory_observe_inputs` | Read-only snapshot observation of `memory_ids` (up to `1,000` distinct; optional `max_depth` in 1 to 256) in the exact bound scope. Returns the `mnemocore.memory-input-observation/1` payload plus `scope` and `trust`, separating `origin_matches_current`, native `revalidated`, strict `review_current`, allowlisted `prior_quarantine_reason` and `unreviewed_ancestor_ids` (`ANCESTOR_NOT_CURRENT`). Blocked in `--memory-review assisted` mode. |
| **Read-only** | `memory_relation_timeline` | Query paginated bitemporal relations (`memory_id`, `relation_type`, `valid_at`, `limit`, `offset`) within the bound scope. |
| **Read-only** | `memory_verify` | Verify the scope's `audit_journal` hash chain and that stored contents still match their commitments. `valid` needs both; `chain_valid` and `commitments` give the parts. |
| **Read-only** | `memory_manifest` | Return content-free self-hashing `StoreManifest` (`mnemocore-manifest-1`). |
| **`--allow-write`** | `memory_remember` | Persist a new memory (screened when `--admission content\|strict`). Optional `keywords` (up to 8) are indexed for search only; see [Recall keywords](#recall-keywords). The answer can name an older value in `possible_earlier`; see [Write responses](#write-responses). |
| **`--allow-write`** | `memory_supersede` | Replace an active memory (any kind except `episode`) whose value changed: the old one leaves current recall when the change takes effect, but stays in the history. Optional `effective_at` (default: now), `reason`, `metadata`, `keywords`, `confidence`, `idempotency_key`; screened like `memory_remember`. Instead of `content`, `replacement_id` names an active memory of the same scope and kind that holds the new statement already: see [Write responses](#write-responses). `affected_downstream_ids` names up to 5 active memories that were derived from this value or an earlier one and should be reviewed, and `affected_downstream_total` counts them all. |
| **`--allow-write`** | `memory_forget` | Soft-forget an active or superseded memory record. Names affected memories as `memory_supersede` does. |
| **`--allow-write`** | `memory_quarantine` | Quarantine an active memory record (removes from search/list/export/review). Names affected memories as `memory_supersede` does. |
| **`--allow-write`** | `memory_restore` | Restore a quarantined memory back to active status. |
| **`--allow-write`** | `memory_revalidate` | Re-affirm one active derived memory against the current revisions of its sources (`memory_id`, optional `reason`, `actor`, `max_depth`), returning `eligibility_changed_since_review` and `review_current` alongside `revalidated`. Never served in read-only or `--memory-review assisted` mode. |
| **`--allow-write`** | `memory_relation_add` | Idempotently add a bitemporal directed relation (`source_id`, `target_id`, `relation_type`, optional `valid_from`, `valid_to`, `confidence`) within the bound scope. |
| **`--allow-write`** | `memory_relation_invalidate` | Close an active bitemporal relation at half-open boundary `effective_at`. |
| **`--allow-write`** | `memory_relation_supersede` | Atomically close an active bitemporal relation at `effective_at` and open its replacement targeting `new_target_id`. |
| **`--allow-write`** | `memory_record_outcome` | Record `source="online"` outcome telemetry (disallows `counterfactual`/`verified_check`). |
| **`--allow-write`** | `memory_block_append` | Append text to a mutable core block with optional optimistic CAS `expected_version`. |
| **`--allow-write`** | `memory_block_replace` | Replace target substring inside a mutable core block with optional CAS `expected_version`. |
| **`--allow-export`** | `memory_export` | Export a verified `mnemocore.portable/1` bundle for the bound scope (secret-scanned). |
| **`--memory-review assisted`** *(isolated)* | `memory_maintenance_status` | Content-free review eligibility, pending approved count, and session budget. |
| **`--memory-review assisted`** *(isolated)* | `memory_review_next` | Issue a bounded, expiring, delimiter-framed batch of out-of-band approved items. |
| **`--memory-review assisted`** *(isolated)* | `memory_review_submit` | Validate proposals-only findings with live revision re-checks and zero DB mutations. |

---

### Arguments

Models do not always send the type that the schema asks for, so the server reads arguments by the schema before it checks them, both over stdio and in `call_tool()`:

| Sent | Read as |
| --- | --- |
| `"10"` or `10.0` for an integer, `"0.5"` for a number | `10`, `0.5` |
| `"true"`, `"False"` for a boolean | `true`, `false` |
| A JSON string for a list or an object | the list or object |
| Any other string for a list of strings | a list with that one string |
| `"Facts"` or `" DECISION "` for a `kind` | `fact`, `decision` |
| An id in quotes, backticks or brackets, or sent as a number | the id |
| `null` for a declared argument | the argument left out |
| A date for `valid_from` of `memory_remember` and `memory_relation_add` | the start of that day in the time zone of the server |

What cannot be read this way is refused, and the limits of each argument still apply. Text is never changed: a memory whose content is `10` or `["a"]` is stored exactly as sent, and so are metadata values. `null` is still refused for `source` of `memory_record_outcome`, which takes `online` only.

An id in capitals is found too. If a longer id (9 to 40 hexadecimal characters) is not found, but exactly one memory that can be read in this scope starts with the same 8 characters, `memory_get` returns that one with the `requested_id` and a `note`. No other tool guesses: the error names the candidate, and nothing is changed.

### Errors

An error is a result with `isError: true` and a text that says what would have been right. An unknown argument is answered with the likely one and the arguments the client was shown, and an unknown `kind` with the seven kinds. Failures of the database are told apart:

| Text begins with | Meaning |
| --- | --- |
| `The memory database is busy.` | Another process holds the lock. Try again. |
| `The disk with the memory database is full.` | The user must free some space. |
| `The memory database is damaged.` | The user can find out more with `mnemocore doctor`. If only the search index is damaged, `mnemocore repair` mends it. |
| `Storage backend error` | Anything else. The text names `mnemocore doctor`. The details are on stderr. |

A tool that writes adds `Nothing was saved.` to the first three, and only if that is so. If a write succeeds but the search for affected memories after it fails, the answer is the receipt with `downstream_checked: false`. No text names a path, and what an error quotes from the database is escaped as [below](#what-a-model-is-shown).

A message over the size limit is answered with error `-32600` and with its own `id`, if that can be read from its first or last 1,024 bytes.

### Write responses

With `--response-format compact` (default), the writes answer with a short receipt: `id`, `kind` and `status` of the memory, `superseded_id` after `memory_supersede`, `forgotten_id` when a `replacement_id` was given, and the affected memories if there are any. `mnemocore-mcp --response-format full` gives the whole record instead. A client receives the receipt as one line of text, such as `id=e177ac47... kind=fact status=active`, and `possible_earlier` in a frame below it. `call_tool()` returns the same as a dictionary.

`memory_remember` compares a new fact, preference, decision, procedure or summary with the memories that search finds for it. If an active, older one gives the same thing another value, the receipt names it, here as a dictionary:

```json
{
  "id": "e177ac4748db48d48aa4628e6c3a83d0", "kind": "fact", "status": "active",
  "possible_earlier": {
    "id": "4d929889", "date": "2026-05-04",
    "content": "The staging port is 8080.", "trust": "untrusted-stored-content"
  },
  "next": "If this replaces possible_earlier, call memory_supersede with its id as memory_id and this id as replacement_id. If both hold, do nothing."
}
```

It is a hint. Nothing is replaced or refused because of it, it can be wrong, and its absence does not mean that no older value is stored. If the older memory is of another kind, `next` says to forget it, because a replacement keeps the kind of what it replaces. It reads values that are stated: numbers, dates and other typed values, and the one or two words that end a clause after "is", "=", ":" or an arrow, in texts of up to 600 characters. No model is called. Observations and episodes get no hint.

`memory_supersede` with `replacement_id` replaces the old memory with the content, keywords, metadata and confidence of the named one, and forgets that one with the reason `merged into <id>`, in one transaction. One active copy is left, with a new id. `content`, `keywords`, `metadata` and `confidence` cannot be given at the same time. The call is refused if the two ids are the same, if either memory is not active or is an episode, if their kinds differ, if the replacement has ended, or if it is not in this scope. Erasing any of the three with `cascade=True` erases them all.

With `--admission strict`, a memory that is stored already is not stored again: the answer is `{"id": "<the stored one>", "already_stored": true}`. A value that comes back after another one is a change and is stored. Secrets, dumps and other refused texts are still errors.

### What a model is shown

In the `compact` format, every tool that returns stored text answers with plain text and without `structuredContent`, because some clients show the model that instead: `memory_search`, `memory_get`, `memory_history`, `memory_blocks_list`, `memory_compile_cache_context`, `memory_export` and the writes. Stored text stands between `<<<UNTRUSTED_STORED_CONTENT:...>>>` and `<<<END_UNTRUSTED_STORED_CONTENT>>>`. `memory_export` has no frame: it is JSON in ASCII with every `<` as `\u003c`, and reads back as the same bundle. The other tools, which return counts, ids and verdicts, answer with JSON in both places. So do the review tools: each note there has a frame of its own, but its tags are as they were written. With `--response-format full` they all do.

One rule decides what is escaped in stored text, in all of these and in the recall hook, `session-brief`, `compile-context` and `suggest-update`. Invisible characters are removed, copies of the frame are replaced, and the `<` of a tag that clients use becomes `\u003c`: `system-reminder`, `system`, `developer`, `user`, `assistant`, `human`, `tool`, `tool_...`, `function_...`, `invoke`, `parameter`, `command-...` and the like, and `<|...|>`, opening and closing, also with fullwidth or similar characters, combining marks and spaces. HTML, generics and placeholders such as `</div>`, `List<String>` and `<user_id>` stay as written. A word that is also a name on the list, such as `Map<User, Tool>`, is escaped. Offsets always count in the stored text.

A host that calls the server in-process gets dictionaries with the stored text unchanged. To show one to a model, turn it into the text that stdio sends:

```python
reply = await server.call_tool("memory_history", {"memory_id": memory_id})
text = await server.render_compact("memory_history", reply)
```

`render_compact(tool_name, payload)` covers every tool. `render_compact_search(payload)` is the same for `memory_search`.

### Search responses

`memory_search` answers in one of two forms, chosen with `response_format` or, for the whole server, `--response-format`.

- **`compact`** (default) leaves out what is at its default, so what is there says something. A missing `status` means `active`, a missing `confidence` 1.0, a missing `kind` `observation`, and a missing source-revision key that the check found nothing. A memory that was not checked says `source_revision_checked: false`. `valid_from` is given where it is more than a second from `observed_at`, and `created_at` where several results have the same `observed_at`. `provenance` holds only what differs from the default: a missing `source_trust` means `external_untrusted`, a missing `attested` `false`, and missing `caveats`, `origin` and `derived_from` that there are none. `derived_from` gives short ids, the first 16 at most. Other metadata is read with `memory_get`. The text form shortens ids, to 8 characters or as many as tell them apart, and writes them without quotation marks; an id of digits only is still a string. It writes each time only as finely as sets it apart from the others: `2026-05-07`, but `2026-05-04T08:00:07Z` next to another one of the same minute. The trust tag stands once, on the response. The MCP text content (`content[0].text`) is rendered as plain text inside `<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>` / `<<<END_UNTRUSTED_STORED_CONTENT>>>` frames: original characters are preserved (e.g. `10²` stays `10²`), invisible characters are removed, and spoofed frames are replaced. That text is not loss-free, and it is the whole answer: there is no `structuredContent`, because some clients show the model that instead of the framed text.
- **`full`** has every field of every result, the scope and the `observability` block, as exact JSON in both the text content and `structuredContent`. Use it from programs.

When at least four entries share one observation date, compact search can print `observed_date=YYYY-MM-DD` once above the hits. Read each observation time with that date and its own time zone. This includes `later_related` entries. A different day or a missing observation keeps dates on individual entries. Validity dates and full JSON are unchanged.

A period in a question, such as "last week", limits the search to it: to observations and episodes noted then, and to facts, decisions, procedures, preferences and summaries that were valid then. If nothing is found, all dates are searched for the other words of the question, and the answer says so: `time_window` in `compact`, `observability.time_window_dropped` in `full`. A memory that names the day or month asked about, as `2026-11-18` or with an English or Swedish month and the year, belongs to the period whenever it was saved. The date is not a search word: the memory must also match the other words of the question. If that finds nothing either, the memories that name the day or month are listed, with `weak_match` if the question has other words. Records whose own dates say that they did not hold in the period stay out of the results.

A `compact` answer also says which period was applied, with or without results: `time_window=2026-12-01..2026-12-31`, the last day included. `2026-12-01..` has no end, and `all` stands for a wording without a period. Days are counted in the zone of the server ([`--timezone`](CLI.md#time-zone)), and the dates of the results are shown in it. If that is not UTC, the line above the results names it once: `timezone=local+01:00`, or `timezone=Europe/Stockholm` if the zone was named. Times stand without an offset then. `memory_get`, `memory_history`, the memory blocks and `possible_earlier` do the same. The payload that `call_tool` returns in Python, `full`, the compiled cache context and exports keep timestamps in UTC.

A search that finds nothing because the scope holds no memories at all says `scope_empty: true`, in both formats. Without it, there are memories, but none that match; forgotten ones count as memories.

In MCP, an undated wording in `queries` inherits the period in `query`. Explicit
dates in different wordings can produce a combined result covering several
periods. Use separate calls for separate timelines. After a fallback to all
dates, `later_related` excludes changes ruled out by the requested period and
is omitted for multiple distinct periods. See [periods in reformulations](V3_HYBRID_RUNTIME.md#periods-in-reformulations)
for Swedish time phrases and Python options.

Long texts are cut to the passages that match the question best, over all results together, within `max_total_chars` (default 4,000 for both `compact` and `response_format="full"`). A call can ask for 1,000 to 12,000. With `0` or more than that it gets 12,000, and the answer says so with `max_total_chars_clamped: true`. A server that was started with `--max-total-chars 0`, or with more than 12,000, allows more. The first five results always show a passage, so with very tight budgets the limit can be exceeded to keep them; later hits whose text is emptied by the budget can be omitted from `results` in `compact` responses and counted in `omitted_tail`. Omission is fail-closed: only hits whose keys are a subset of the neutral allowlist (`id`, `kind`, `observed_at`, `valid_from`, `created_at`, `score`, `content`, `content_length`, `content_truncated`) and that carry `content_truncated` or `content_length` can be omitted; `content=None`, warnings, revision flags, quarantine, provenance, confidence, expiry, `later_related` targets, and unknown keys always keep the hit in the response. A passage counts for the one wording in `query` and `queries` it answers best, so several questions can share one search. After the passages of the first five results comes, for each wording, the newest passage (by `observed_at`, and the last one within a text) that answers it at least 60% as well as the best one, with the best passage of the same text, and then the newest later line that is linked to it by another word they share, such as `pump: 30 -> 45`. In `compact`, any other passage that repeats one already chosen comes last. This is a choice of what to show, not a statement that nothing newer exists. A line of a log, list or table is a passage of its own, and the lines under a matching heading or table header count as matches too. A text is not cut to leave out less than a passage if there is room for it. Passages are verbatim and joined by `…`. They end with a sentence or a line where that takes at most half a passage more; of a sentence that is too long, the end is kept rather than the start, since `only if` and `except` mostly stand there. A cut splits no number or word of up to 64 characters. A path or address of up to 64 characters is also kept whole, unless `max_chars` leaves no room for it. `content_length` is then the length of the whole text (`full` also says `content_truncated: true`), and `memory_get` reads it.

`later_related`, when present, lists newer memories that are not among `results` but may update a value shown: up to `--later-related` (default `2`, range `0` to `5`) hints per question plus up to one newer direct answer if not already shown, capped at `8` total across multi-part queries (at most 240 characters each). It matches deterministically without model calls via old-value carryover (shared neighboring words), implicit updates pairing the anchor's subject/entity with a differing structurally typed value slot of the same shape (numbers with units, currencies, dates, times, versions, prefixed IDs), and corpus-derived categorical domain values. `later_than` names the result (rendered as `[L1->N]` in compact text). It is a hint, not a verdict: its absence does not mean that nothing changed. A search that is limited to a date, in `query` or `queries`, gets none; a date that the search does not recognise as one, such as "May 5", does not count. `--later-related 0` turns it off; in Python, `HybridMemoryRuntime.find_later()` returns the same as `LaterRelated` items.

### Reading one memory

`memory_get` takes the same two forms from `--response-format`. In **`compact`** (default) it leaves out the scope and what is at its default, as a search does, `valid_from` and `created_at` if they equal `observed_at`, and `updated_at` if it equals `created_at`. The metadata is always complete. A client receives framed text between `<<<UNTRUSTED_STORED_CONTENT:GET>>>` and `<<<END_UNTRUSTED_STORED_CONTENT>>>`, made safe like that of a search and without `structuredContent`. In Python, `await server.call_tool("memory_get", ...)` returns the same fields as a dictionary with the stored text unchanged, and `render_get_text()` makes the framed text from it. **`full`** has every field, as exact JSON in both places.

A text that is longer than one page (4,000 characters) by more than a quarter is not sent whole:

- **With `query`**, what you look for and other words for it in one string, the answer has `passages` instead of `content`: the parts of the text that match best, in the order of the text, at most 3,000 characters together. Each is a word-for-word slice of the stored text and has the `offset` where it starts, in framed text `@5120` on the line above it. The best passage is always shown, and so is the last one that says at least half as much, since what a log says last usually holds. `more_matches` counts the other passages of that strength that were left out: ask with more specific words to see them. Words are matched, not meaning, so a later change that is written with other words is not found. If no word of the query occurs, the answer is the first page with `query_matched: false`.
- **Without `query`**, the text comes in parts with `content_offset`, `content_length` and, until the last part, `next_offset` to pass as `offset`. No part ends inside a number or word of up to 64 characters.

`offset` counts characters of the stored text. With `query` it says where to start looking. A `max_chars` that is passed is exact, and sets the size of a part as well as that of all passages together.

### Recall keywords

A calling agent can attach up to 8 keywords when it saves a memory: words a
later question may use that the text itself lacks (categories, synonyms,
implications). Pass them as `keywords` to the MCP tool `memory_remember`, or
as `metadata={"recall_keywords": [...]}` to `remember`, `remember_many` and
`supersede`.

- Each keyword is letters, digits, single spaces, hyphens or apostrophes, at
  most 40 characters; 240 characters in total. Keywords are casefolded and
  deduplicated. Anything else, or a keyword that looks like a secret, rejects
  the write.
- Keywords are only used to find the memory: the hybrid FTS index searches
  them at half the weight of the content. They never appear in returned
  content, HDV vectors or packed context.
- `supersede` does not copy keywords to the replacement; pass new ones.
- Erasure removes them with the record.

## 3. Optional FastAPI HTTP Endpoints (`mnemocore[server]`)

Built via `mnemocore.api.v3_app.create_v3_app(sqlite_path, scope_authorizer=...)`. Every request must supply an exact scope (`tenant_id`, `user_id`, `agent_id`, optional `project_id`/`session_id`) authorized by the injected `ScopeAuthorizer` (returns `503` if unconfigured, `403` if unauthorized). The scope stands beside the other fields in the JSON body of a `POST`, and in the query string of a `GET` or `DELETE`:

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v3/memories` | Persist one scoped memory (`201 Created`; bounded JSON metadata validated). |
| `POST` | `/v3/memories/recall` | Run exact-scope hybrid recall (`query`, `limit` in `1..100`). `time_window_dropped: true` in the answer says that nothing matched in the period the query names, and that all dates were searched. |
| `POST` | `/v3/memories/{memory_id}/supersede` | Replace one active memory of any kind except `episode`, which keeps its kind (`content`, optional `effective_at`, `reason`, `confidence`, `metadata`); `201 Created` with `superseded_id` and the new `memory`. |
| `GET` | `/v3/memories/{memory_id}` | Fetch one active scoped memory (`404` if missing or out-of-scope). |
| `DELETE` | `/v3/memories/{memory_id}` | Soft-forget one scoped memory (`reason` optional). |

```bash
curl -X POST http://127.0.0.1:8100/v3/memories/recall \
  -H "Authorization: Bearer $SHOP_TOKEN" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "user_id": "alice", "agent_id": "shop", "query": "Which port does staging use?"}'
```

The token belongs to the [example in the integrations guide](AGENT_MEMORY_INTEGRATIONS.md#6-optional-fastapi-http-surface-mnemocoreserver).

| Option of `create_v3_app` | Default | Description |
| --- | --- | --- |
| `scope_authorizer` | `None` | Decides which scope a request may use. Without one every route answers `503`. |
| `max_warm_scopes` | `8` | How many scopes keep their search index in memory between recalls, the latest used ones. About 29 MB for a scope of 5,000 memories. `0` builds the index anew for every recall, and so does a [mounted app](DEPLOYMENT.md#warm-scopes-and-memory-use). |
| `language` | `"default"` | Search profile for recall; `"nordic"` links Swedish and Norwegian word forms. |
| `max_body_bytes` | `524288` | Larger request bodies are refused with `413`. |
| `rate_limit_per_minute` | `None` | Requests per client and minute before `429`. |

The index of a warm scope is brought up to date before every recall, so writes, corrections, `forget` and `erase` show at once, also when another process made them. See [DEPLOYMENT.md](DEPLOYMENT.md#warm-scopes-and-memory-use) for memory use and for how long erased text can stay in the memory of the process.

### Memory payload

Every endpoint that returns a memory serializes it with the same record serializer as the MCP server and the CLI (`serialize_record` in `src/mnemocore/_surface.py`). The answer is `{"scope_key": ..., "memory": {...}}`, and for a recall `{"scope_key": ..., "results": [{"memory": {...}, "score": ...}]}`. `memory` has:

| Field | Type | Notes |
| --- | --- | --- |
| `id`, `kind`, `content`, `metadata`, `status`, `confidence` | strings, an object and a number | As stored. |
| `observed_at`, `created_at`, `updated_at` | ISO 8601 string | In UTC. |
| `trust` | string | Always `"untrusted-stored-content"`: stored text must be treated as untrusted data. |
| `scope` | object | `tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id` (the last two may be `null`). |
| `valid_from`, `valid_to` | ISO 8601 string or `null` | When the statement holds: from, and until. |
| `source_revised_since_derivation`, `stale_source_ids` and the other [revision keys](#source-revision-staleness) | booleans and lists | In the answers of recall and `GET` only. |

Pinned by `tests/api/test_v3_memories.py::test_v3_memory_payload_carries_scope_trust_and_validity_window`.

---

## 4. Experimental API (`mnemocore.experimental`)

Everything below is **experimental**: implemented and tested, but not called by any shipped surface (the `mnemocore` CLI, the `mnemocore-mcp` server, the `create_v3_app` REST layer, `mnemocore.integrations`, `mnemocore.onboarding`). It may change or be removed in any minor release and is not covered by semantic versioning. The real implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`; `mnemocore.experimental` is the supported import path (`len(mnemocore.experimental.__all__) == 30`).

```python
from mnemocore.experimental import run_sleep_cycle, calibrate_conformal_threshold
```

Import all of them from `mnemocore.experimental`. The 17 names that the top-level `mnemocore` package still resolved with a `DeprecationWarning` in 7.x and 8.x were removed from it in 9.0.

| Group | Names |
| --- | --- |
| Dreamer model execution | `build_dreamer`, `run_dream`, `DreamLedger`, `render_cluster_prompt`, `validate_proposals`, `Dreamer`, `NullDreamer`, `OllamaDreamer`, `OpenAICompatibleDreamer`, `DreamProposal`, `DreamReport` |
| Ground-truth sleep | `run_sleep_cycle(tasks, pool, runner, *, scope=None, context_size=3, model_id="", agent_id="", prune_policy=None, on_observation=None, prior_observations=(), max_promotion_candidates=32, continue_on_error=False) -> SleepReport`, `SleepTask`, `RunResult`, `CounterfactualObservation`, `SleepPrunePolicy`, `SleepReport` |
| Utility readers and verifier receipts | `ContextualUtilityScore`, `verdict_from_checks`, `verdict_from_tests`, `ReceiptError` |
| Conformal risk control | `calibrate_conformal_threshold(samples, *, alpha=0.05, grid=None) -> ConformalThresholdResult`, `apply_conformal_gate(score, calibration) -> bool`, `ConformalCalibrationSample`, `ConformalThresholdResult`, `DEFAULT_THRESHOLD_GRID` |
| Contradiction detection | `detect_contradictions`, `find_contradictions`, `ContradictionConfig`, `ContradictionCandidate` (see above) |

The stability contract is also written in the module docstring of `src/mnemocore/experimental.py` and asserted by `tests/agent_memory/test_top_level_exports.py`.

See also: [Quickstart](AGENT_MEMORY_QUICKSTART.md) · [Features](FEATURES.md) · [Hybrid Runtime](V3_HYBRID_RUNTIME.md) · [Integrations](AGENT_MEMORY_INTEGRATIONS.md) · [CLI Reference](CLI.md)
