# Gemini handover — MnemoCore v6.1.2 follow-up work

14 December 2026, ~18:00 Europe/Stockholm · base branch `fix/v6-1-2-integrity-batch` @ `93d376b`
(off `main` @ `b7dc76b`). This handover is standalone: everything you need is in here plus
`docs/reviews/2026-12-14-v6.0.0-remediation-tasklist.md` (55-item backlog, checkboxes current)
and `docs/SYNC_STATUS.md`.

## 0. Read this first

- The v6.1.2 integrity batch is **merged and green**: **905 passed / 1 skipped / 0 failed**, mypy clean (64 files), `ruff check src/mnemocore` clean. Nothing is pushed; Robin decides on PR/release.
- Your assignment: **P1-9 (bundle hardening) + P3-6 (per-connection overhead)** — the two remaining small code items. Everything else in P1–P3 is done.
- Setup in your own worktree:
  ```
  git checkout -b gemini/p1-9-p3-6 fix/v6-1-2-integrity-batch
  git log --oneline -3   # must show 93d376b on top
  ```
  Do NOT check out `fix/v6-1-2-integrity-batch` itself (checked out in the orchestrator's worktree) — create your own branch at that commit.

## 1. Where the project stands

| Item | State |
|---|---|
| Branch / HEAD | `fix/v6-1-2-integrity-batch` @ `93d376b`; `main` @ `b7dc76b` (PRs #45 security, #46–#48 distribution) |
| Version | `6.1.0` (`src/mnemocore/_version.py`) — bump pending Robin's approval |
| Tests | **905 passed, 1 skipped, 0 failed** (CI subset, `PYTHONPATH=src`, `-p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py`) |
| Types / lint | `mypy src/mnemocore --ignore-missing-imports --no-strict-optional` clean; `ruff check src/mnemocore` clean |
| Architecture | zero-dep stdlib core, bitemporal SQLite, exact-scope, MCP stdio + CLI + optional FastAPI (`mnemocore[server]`) |

## 2. Done in the v6.1.2 batch (do NOT redo — verify before touching)

- **P1-1** (`3d9a16c`): `remember`/`remember_many`/`supersede`/`remember_derived` **reject caller-supplied `metadata["provenance"]`** with `ValidationError` at client + store layers. Provenance is minted only internally (`remember_derived`, supersede) and re-validated fail-closed. Unsigned bundle imports are capped at `DERIVED_SUMMARY` with an `imported-untrusted` caveat; HMAC-verified imports keep trust and set `Provenance.attested=True` (new field, round-trips, default `False`).
- **P1-5** (`3d9a16c`): `remember_derived()` is a single `BEGIN IMMEDIATE` transaction (source re-check → insert → relation writes); idempotent replay with a *different* source set raises `MemoryConflictError`.
- **P1-6** (`3d9a16c`): `supersede()` mints replacement provenance from the superseded source (monotonic min-trust); blast radius follows `supersedes` edges.
- **P1-3/P1-4/P2-9/P2-17** (`8fd913d`): cache-context docstrings scope the prefix-stability claim to pure appends; `CacheStableContextResult.prefix_invalidated` flag; `origin=`/`caveats=` rendered (escaped, budgeted); `quarantine_restore_caveat()` appends `quarantined:<ts>:<reason>` on restore; truncation markers (`kept=K of=N`) + count flags; `estimate_tokens` has a non-ASCII surcharge (conservative for CJK/emoji).
- **P1-7/P1-8/P2-14/P2-19** (`3bfc7aa`): `verify_chain()` checks trigger presence (`REQUIRED_AUDIT_TRIGGERS`), supports optional `hmac_key` (result `.keyed`), and `expected_head_seq` anchor flags truncation (`.truncated`); SECURITY.md states exact guarantees. Erasure: blocks are scope-level, NOT redacted by per-memory `erase()` (documented); raw-bytes regression test pins marker-absent-after-erase+VACUUM. EDEADLK lock retry: 50 ms→2 s backoff + jitter, bounded.
- **P2-1..P2-8, P2-10..P2-13, P2-15, P2-16, P2-18, P2-20** (`a251608`, `7e098ce`, `3d9a16c`): `MemoryRecord` coerces kind/status to enums, enforces 5 supersession invariants, is hashable (metadata excluded from hash), rejects cyclic/deep (>100) metadata with `ValidationError`; error taxonomy = `AgentMemoryError` subclasses only (sqlite_codecs passes `ValidationError` through); `trace_downstream` unknown id → `MemoryNotFoundError`; quarantine reason capped at 1000 chars, control chars rejected; FTS maintenance scope-gated; deterministic rank tie-break `(rank, enum name)`; Windows export ACL via `icacls` (fail-closed); `:memory:` rejected with clear `ValidationError` in `SQLiteMemoryStore.open` (CLI rc=1, MCP rc=2); `prune()` persists `dormant` (`UtilityStats.dormant`, idempotent); timeline semantics documented + dead code removed; query parser intersects all relative phrases and clamps degenerate windows to `[X, X+1µs)`; CLI `recall --kind` pre-filters (verified already fixed, pinned); real-client test per integrations adapter.
- **P2-6** (`a251608`): no `executescript` outer-tx commit (verified gone, pinned); block closing-tag escape covers case/whitespace/`/` variants; `-->`/`--!>` neutralized in descriptions.
- **P3-1..P3-3** (#44 on main): bit-parallel `BinaryHDV` (84.6→2.98 ms/record), 2-stage FTS5 (cold 230→13.3 ms), limit clamps.
- **P3-4/P3-5/P3-7, P4-1/P4-2/P4-5/P4-7** (`38d3eb0`): graph df-cap scales with corpus (`max(max_entity_df, ceil(n·ratio))` + pair budget; 0 edges at n≥400 before → 3k–8k after); API lifespan `SQLiteInitCache` (60 reqs: 60→0 migrations, 37.2→22.5 ms/req, per-request `PRAGMA user_version` check); README benchmark timings refreshed; dead v2 `integrations/` purged + repointed; export surface fixed (129 public names, clean `dir()`); `packaging-smoke.yml` CI; ROADMAP + `docs/status/2026-12-14-v6.1.0-status.md` refreshed.

### Behaviour changes to be aware of (tests/callers may rely on these)

- `metadata={"provenance": ...}` in `remember*` now raises `ValidationError` — sources without provenance fail closed to `EXTERNAL_UNTRUSTED` in `derive_provenance`.
- `Provenance.to_dict()` includes `"attested"`; old DB rows parse with `attested=False`.
- Supersede replacements always carry minted provenance (`derived_from=(source.id,)`).
- `client.remember_derived` on a store without `remember_derived` fails closed with `StorageError`.

### Do NOT chase (refuted, with evidence)

- "Quadratic ReDoS in `uri_credential`" — measured linear (~1.1 µs/char). Do not "fix".
- "FTS5 shadow tables leak erased content after VACUUM" — not reproducible; raw-byte scan shows marker absent after erase. Pinned as regression test (P2-14).

## 3. Your tasks

Work from `gemini/p1-9-p3-6` (created at `93d376b`). Own ONLY: `src/mnemocore/agent_memory/portable.py`, `src/mnemocore/agent_memory/sqlite_writes.py`, `src/mnemocore/agent_memory/sqlite_store.py` (connect/init paths only), `tests/agent_memory/test_portable_bundle.py`, `tests/agent_memory/test_sqlite_store.py`, `tests/agent_memory/test_v3_contract_hardening.py`. Do not touch other files — the orchestrator may run other agents in parallel.

### P1-9 — Bundle hardening (`portable.py`; refs ~:96-102, 146, 601; line numbers shifted — re-locate)

1. Depth cap ≤64 on bundle JSON decode/encode paths + `RecursionError` → `BundleError`.
2. `_milli_to_float` `OverflowError` → `BundleError`.
3. Body-stable timestamps: normalize `+00:00` vs `Z` (and equivalents) so `body_sha256` is stable across producers.
4. When `trust_ledger=False`, the `ImportReport` must report how many ledger rows were skipped.
5. Self-import ledger idempotency: re-importing the same bundle must not duplicate ledger/utility rows.

**Acceptance:** four+ new bundle tests in `test_portable_bundle.py`, each failing before / passing after (prove fail-before on a scratch copy of `93d376b` sources).

### P3-6 — Per-connection overhead (`sqlite_writes.py` ~:50-60; `sqlite_store.py` connect path)

`_connect` re-applies WAL + 3 chmods per connection and takes the sidecar lock per op. Measure first (e.g. time 1000 `remember` ops), then cache what is safe **without changing durability or locking semantics** (e.g. skip redundant `PRAGMA journal_mode=WAL` when already in WAL — verify with `PRAGMA journal_mode`; cache chmod results per path per process; keep the sidecar lock per write). Document what was cached and why it's safe.

**Acceptance:** before/after timing on a micro-benchmark (report numbers) + full suite green + a test asserting journal_mode stays WAL and files keep 0600 POSIX perms.

### Stretch (only if both above are done and green)

- P4-3 coverage for `portable.py`/`sqlite_writes.py`/`sqlite_store.py` only (leave the rest to the orchestrator's coverage pass).

## 4. Ground rules

1. `git status -sb` first; one owner per file; never `reset --hard`, never revert another owner's commits; branch per task.
2. Read-only until assigned (you are assigned §3); scratch files only under `/tmp` or `D:\tmp`.
3. Every fix needs a regression test that fails before and passes after; run the FULL suite plus mypy + ruff before finishing:
   ```
   export PYTHONPATH=src
   python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment benchmarks/test_agent_memory_baseline.py tests/test_version_contract.py -p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py -q
   mypy src/mnemocore --ignore-missing-imports --no-strict-optional
   ruff check src/mnemocore
   ```
4. No push, no merge into the batch branch, no tag, no release, no PyPI/HF — report instead; the orchestrator merges.
5. Do not reformat unrelated files (`ruff format` baseline is dirty on ~41 files by design; P4-4 is a separate task).
6. Commit with trailer: `Generated by Mistral Vibe.` / `Co-Authored-By: Mistral Vibe <vibe@mistral.ai>`.
7. Update `docs/SYNC_STATUS.md` (In flight → Completed with commit hash + test counts) and the tasklist checkboxes, and **commit the docs**.

## 5. Still open after your batch (orchestrator's queue, do not start unless assigned)

- **P4-3** coverage gaps (re-measure baseline on the batch branch first).
- **P4-4** formatter baseline (ruff-format vs black + one line length; format once; own PR).
- **P4-6** external benchmarks: LongMemEval / LoCoMo / BEAM adapters under `benchmarks/external/`.
- **P4-8** post-release PyPI smoke (needs Robin's release approval).
- Release decision pending: version bump for the integrity batch (6.1.1 vs 6.1.2), CHANGELOG, push `fix/v6-1-2-integrity-batch` + PR — Robin's call.

## 6. Return report format

One consolidated message: per-task status (done/blocked/refuted), branch + commit SHAs, test counts before/after, before/after behaviour (with PoC where relevant), which doc checkboxes you flipped, remaining risks. No release without Robin's approval.
