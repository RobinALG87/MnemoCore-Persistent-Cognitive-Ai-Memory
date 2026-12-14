# Bounded Dreamer — spec (2026-12-14, supersedes `enhanced_dreaming`)

**Status:** implemented (planning + providers), promotion gate pending
**Supersedes:** `docs/archive/SUBCONSCIOUS_AI.md` § Operation 2 — Enhanced Dreaming
**Modules:** `src/mnemocore/hybrid/dream.py`, `src/mnemocore/hybrid/dream_providers.py`
**CLI:** `mnemocore-v3 dream [--json]`

## 1. Problem

The archived `enhanced_dreaming` design let a model walk the whole store and
write back "insights". That breaks four properties MnemoCore relies on:

1. **Determinism** — consolidation stops being replayable, so effects cannot be
   demonstrated or audited.
2. **Cost control** — "read everything" grows linearly with the store, nightly.
3. **Injection safety** — stored text reaches a write loop.
4. **Scope isolation** — one prompt would span scopes.

## 2. Design

A *dream* is a two-phase pipeline where only the second phase is probabilistic.

```text
delta (retrievable records)
  -> deterministic clustering (conjunctive similarity + hard-slot router)
  -> bounded batches (budget: calls / tokens / USD)
  -> Dreamer: cheap model PROPOSES strict JSON (no writes)
  -> validate_proposals (ids, ops, lengths, duplicates)
  -> deterministic counterfactual gate (hybrid.sleep.run_sleep_cycle)
  -> caller persists accepted notes with derived_from provenance
```

### 2.1 Deterministic planner (`plan_dream`)

- Filters to `is_retrievable` records in exactly one scope (mixed scope raises).
- Collapses byte-identical content per kind (keeps the newest revision).
- Clusters per `MemoryKind` using a **conjunctive** score:
  `min(BinaryHDV similarity, content-token Jaccard) >= threshold` (default `0.70`).
  HDV alone over-merges short notes (`stage 0` vs `stage 1` score high);
  Jaccard alone misses reordering. Requiring both keeps paraphrases and refuses
  value swaps.
- Routes disagreement to `conflicts` instead of merging:
  `numeric_slot_mismatch`, `value_token_mismatch`, `negation_mismatch`.
- Caps the plan (`max_clusters`) and estimates input/output tokens and USD
  against a `ModelProfile`.

### 2.2 Proposer (`Dreamer` protocol)

`propose(prompt, *, max_output_tokens) -> str` returning JSON only. Memory text
is rendered inside `<untrusted_memory id="...">` envelopes: control characters
stripped, member text length-capped, tag delimiters escaped, member count
capped. Providers are zero-dependency (`urllib`):

| Provider | Endpoint | Cost model |
| --- | --- | --- |
| `OllamaDreamer` | `127.0.0.1:11434/api/generate` | free (local) |
| `OpenAICompatibleDreamer` | any `/chat/completions` (Mistral, OpenRouter, Groq, vLLM, llama.cpp) | per-token |
| `NullDreamer` | none | default, zero network |

### 2.3 Budget accounting (`DreamBudget` / `DreamLedger`)

Hard ceilings on input tokens, output tokens, USD and call count, checked before
every call. A run that hits a ceiling stops with `stopped_early=True` instead of
overrunning. Token counts are conservative character estimates (`len/4`), never
a tokenizer dependency.

### 2.4 Validation and gating

`validate_proposals` drops unknown ids, invalid ops, oversized texts,
non-finite/out-of-range confidences and duplicate proposals, returning errors
instead of raising so one bad batch cannot abort a run. `run_dream(..., gate=)`
accepts the deterministic gate hook; without a gate, proposals stay proposals —
nothing is written by this module.

## 3. Guarantees

- No network call unless a provider is explicitly constructed and passed.
- No writes, no schema change, no migration: the module is pure.
- Planning is deterministic for a fixed input order; identical input → identical
  plan (clusters sorted by size then id).
- Failure asymmetry: a weak model loses *opportunities* (rejected/missed
  consolidations), never injects values, because value/negation disagreements
  never reach it as a merge candidate.

## 4. Quality and cost model

| Lever | Effect | Mitigation |
| --- | --- | --- |
| Clustering at 0.70 | ~1–3% false-merge candidate rate | hard-slot router + gate |
| Delta-only scope | stale notes persist | rotating 5% window (planned) |
| Cheap model recall | misses multi-hop contradictions | re-attempted next dream |
| Verifier coverage | caps net quality | report coverage per scope |

Cost estimate for 10k memories: ~1.2k clusters after 8:1 grouping, 60 batched
calls ≈ 36k input / 12k output tokens ≈ **under $0.01** at nano-tier pricing.

## 5. Phases

1. **P1 (done)** planner, budget, validation, cache, CLI `dream` (dry-run).
2. **P2 (done)** zero-dep providers (Ollama, OpenAI-compatible).
3. **P3 (next)** gate wiring: feed proposals to `run_sleep_cycle`, promote only
   on positive held-out delta, persist with `derived_from` provenance.
4. **P4** MCP tools (`memory_dream_plan`, `memory_dream_apply`) + host-agent
   skill package for users without a local model.
5. **P5** `benchmarks/dream_eval.py`: deterministic-only vs dreamer-augmented
   (precision/recall, false-merge rate, retention@256, tokens).

## 6. Non-goals

- LLM-as-judge: the runner stays deterministic.
- Whole-store passes: only the delta plus a rotating window.
- Cross-scope prompts: one scope per plan, enforced.
