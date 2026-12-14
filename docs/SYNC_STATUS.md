# Sync status — MnemoCore v6.1.x work

Single source of truth for "where we stand".
Last update: 14 December 2026, ~17:30 (Europe/Stockholm) — v6.1.2 integrity batch merged.

## Repository state

| Fact | Value |
|---|---|
| Checkout / branch | `fix/v6-1-2-integrity-batch` (off `main` @ `b7dc76b`; PR #45 security hardening and #46–#48 distribution already on `main`) |
| Version | 6.1.0 (`src/mnemocore/_version.py`) — bump pending Robin's release decision |
| Remote | `origin` = github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory, `origin/main` @ `b7dc76b` |
| Test health | **905 passed / 1 skipped / 0 failed** on `fix/v6-1-2-integrity-batch`; mypy clean (64 files); `ruff check src/mnemocore` clean |
| Coverage | was 85.66 % on v6.0.0; new batch added ~115 regression tests (re-measure with `--cov` when P4-3 runs) |

## Completed this round (v6.1.2 integrity batch, merged from 6 parallel agent branches)

| Item | Evidence |
|---|---|
| P1-1 provenance trust no longer caller-asserted; `attested` flag; unsigned imports capped at DERIVED_SUMMARY + `imported-untrusted` caveat; HMAC-verified imports attested | `agent-a-provenance` @ `3d9a16c` |
| P1-5 `remember_derived()` single-transaction atomicity + replay conflict | `3d9a16c` |
| P1-6 `supersede()` inherits min-trust, `supersedes` edges traced in blast radius | `3d9a16c` |
| P1-3 prefix-stability claim scoped + `prefix_invalidated` flag | `agent-b-cache-context` @ `8fd913d` |
| P1-4 caveats/origin rendered (escaped, budgeted) + quarantine-restore caveat | `8fd913d` |
| P1-7 audit chain: trigger-presence check, optional HMAC chain key, head anchor vs truncation; SECURITY.md states exact guarantees | `agent-c-chain-erasure` @ `3bfc7aa` |
| P1-8/P2-14 erasure semantics documented (blocks are scope-level, not per-memory redacted) + raw-bytes regression test | `3bfc7aa` |
| P2-1..P2-4, P2-6 models validation/hashability, supersession invariants, cycle+depth cap, error taxonomy, block escaping | `agent-d-models-errors` @ `a251608` |
| P2-5 residual, P2-7, P2-8, P2-13, P2-15, P2-20 query/CLI/utility/timeline/`:memory:`/real-adapter tests | `agent-e-query-cli` @ `7e098ce` |
| P2-9, P2-17 cache-context truncation markers + conservative `estimate_tokens` (CJK/emoji surcharge) | `8fd913d` |
| P2-10..P2-12, P2-16, P2-18, P2-19 forensic/provenance hardening, deterministic ties, Windows ACL exports, EDEADLK backoff | `3d9a16c` / `3bfc7aa` |
| P3-4 graph df-cap scales with corpus (0 edges → thousands at 2k+), P3-5 API lifespan schema init (37→22 ms/req), P3-7 README timings refreshed | `agent-f-perf-docs` @ `38d3eb0` |
| P4-1 dead v2 `integrations/` purged + README repointed, P4-2 export surface (`__all__`, clean `dir()`), P4-5 packaging-smoke CI, P4-7 ROADMAP/status refresh | `38d3eb0` |

## In flight

| Owner | Branch | Scope | State |
|---|---|---|---|
| Gemini | `gemini/p1-9-p3-6` (from `93d376b`) | P1-9 (`portable.py`) + P3-6 (`sqlite_writes.py`, `sqlite_store.py` connect path) + owned tests | assigned 14 Dec ~18:00 — see `docs/GEMINI_HANDOVER_v6.1.2.md` |
| Vibe (orchestrator) | `fix/v6-1-2-integrity-batch` @ `93d376b` | integration + docs | idle; merges Gemini's branch when reported; push/PR awaits Robin |

## Next open work (from the 55-item backlog)

1. **P1-9** bundle hardening (`portable.py`): depth cap ≤64 + `RecursionError`→`BundleError`, `_milli_to_float` `OverflowError`→`BundleError`, body-stable timestamps (`+00:00` vs `Z`), report skipped ledger rows when `trust_ledger=False`, self-import ledger idempotency. → assigned to Gemini
2. **P3-6** per-connection overhead in `sqlite_writes.py` (WAL + chmods + sidecar lock per op) — measure and cache safely. → assigned to Gemini
3. **P4-3** coverage gaps (integrations adapters, `store.py`, `mcp/v3_stdio.py`, `portable.py`, `api/routes`, `context.py`) — re-measure baseline first.
4. **P4-4** formatter baseline: pick ruff-format vs black + one line length, format once.
5. **P4-6** external benchmarks (LongMemEval / LoCoMo / BEAM adapters) for honest competitor claims.
6. **P4-8** post-release PyPI smoke (clean venv install + README quickstart).
7. Release train decision: version bump for this batch (6.1.1/6.1.2?) + CHANGELOG entry — needs Robin's approval before any push/tag/PyPI.

## Coordination protocol

1. Before editing: add your branch + files to **In flight**.
2. After finishing: move the item to **Completed** with commit hash + test evidence; update the task-list checkboxes in `docs/reviews/2026-12-14-v6.0.0-remediation-tasklist.md`.
3. Shared-file conflict rule: whoever owns the file first wins; the other side rebases onto that branch.
4. Blockers/questions go under **Open questions** — do not guess across owners.
5. No release, PyPI upload, HF push, or tag without Robin's explicit approval.

## Open questions

- Version for the integrity batch: 6.1.1 (patch) or 6.1.2? CHANGELOG wording?
- Should `fix/v6-1-2-integrity-batch` be pushed and opened as a PR now? (905 tests green locally; not pushed yet.)
- P1-7 follow-up: expose `hmac_key` on the store/client API surface (currently only `verify_chain`/`append` level) — yes/no?
