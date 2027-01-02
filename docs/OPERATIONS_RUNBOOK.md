# MnemoCore Operations Runbook (Backup, Restore, Upgrade & Platform Support)

This runbook documents verified operational procedures for single-machine local/embedded MnemoCore deployments (`v9.x`, SQLite Schema v3).

---

## 1. Platform & Runtime Support Matrix

| Platform | Python versions | SQLite / FTS5 | Verification status |
| --- | --- | --- | --- |
| **Linux (`ubuntu-latest`)** | 3.10, 3.11, 3.12, 3.13 | System SQLite with FTS5 | Verified in GitHub Actions CI (`lint`, `test-v3`, `packaging-smoke`, `security`). **Latency baseline on Linux remains open** (see [ROADMAP.md](ROADMAP.md)). |
| **Windows 11 (`AMD64`)** | 3.12 | SQLite 3.49.1 with FTS5 | The CI job `windows-storage` checks exports, long paths and WAL cleanup. Everything else is verified locally (full CI test selection, clean wheel/sdist build, latency & offline retrieval-only baselines in [PERFORMANCE.md](PERFORMANCE.md); 1 POSIX-only `chmod` test skips on Windows). |
| **macOS** | 3.10–3.13 | System SQLite with FTS5 | POSIX-compatible code paths (`fcntl.flock`, `0600` permissions), **not yet CI-verified on a macOS runner**. |

### FTS5 Requirement & Fallback
- **Core `SQLiteMemoryStore` / `AgentMemory`:** Requires a Python SQLite build compiled with `FTS5`. Verify before deployment:
  ```bash
  python -c "import sqlite3; c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE t USING fts5(x)'); print('FTS5 OK')"
  ```
- **Standalone `ScopedFTSIndex`:** Supports a pure-Python BM25 fallback (`use_fts5=False`) when SQLite FTS5 is absent; scope isolation is preserved, though scores differ slightly from SQLite FTS5.

---

## 2. Backup Procedures

Always back up `memory.db` cleanly. Never copy only `memory.db` while `-wal` / `-shm` companion files are active.

### Option A: Online SQLite Backup (WAL-safe, full database)
```python
import sqlite3

with sqlite3.connect("memory.db") as src, sqlite3.connect("memory-backup.db") as dst:
    src.backup(dst)
```
Or via SQLite `VACUUM INTO` (produces a single compacted snapshot file):
```bash
python -c "import sqlite3; c=sqlite3.connect('memory.db'); c.execute('VACUUM INTO ?', ('memory-snapshot.db',)); c.close()"
```

### Option B: Signed Portable Bundle (per-scope, cross-machine, secret-scanned)
```bash
export MNEMOCORE_BUNDLE_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
mnemocore --db ./memory.db export \
  --output ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY
```
- Portable bundles exclude `<db>.hybrid.db` (it is a rebuildable cache).
- Unsigned bundles cannot create `read_only=True` blocks or overwrite existing blocks, and every memory imported from one is marked `imported-untrusted`; always sign production backups with an HMAC key.

---

## 3. Restore & Verification Procedure

### Restoring a SQLite Snapshot
1. Stop all writers/MCP servers targeting `memory.db`.
2. Remove stale `-wal`, `-shm`, and `<db>.hybrid.db*` sidecar files next to the target path.
3. Place the verified backup snapshot at the target `memory.db` path.
4. Run health, integrity, chain, and commitment verification **before** resuming traffic:
   ```bash
   mnemocore --db ./memory.db doctor
   mnemocore --db ./memory.db verify
   mnemocore --db ./memory.db manifest --json
   ```
   All three must exit `0`, and `verify` must report `chain.valid = true` and `commitments.valid = true`. If you use a keyed audit chain (`hmac_key`), verify with the same key and compare `head_seq`/`head_hash` against your external anchor to detect tail truncation.

### Repairing a Damaged Search Index
If `doctor` says that only the search index is damaged, no backup is needed:
```bash
mnemocore --db ./memory.db repair --dry-run
mnemocore --db ./memory.db repair
mnemocore --db ./memory.db doctor
```
`repair` refuses when the memories or their audit journal are damaged too; then restore a snapshot. It makes a copy of the database beside it first and removes it after a successful check. With `--keep-copy` that copy stays, and it holds all text, also of memories that are erased later. See [`repair`](CLI.md#repair).

### Restoring a Signed Portable Bundle
```bash
mnemocore --db ./restored.db import ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY \
  --trust-ledger
mnemocore --db ./restored.db verify
```

---

## 4. Rebuilding a Corrupt or Stale Hybrid Sidecar (`<db>.hybrid.db`)

`<db>.hybrid.db` stores derived projections only (incremental graph nodes/edges, watermark, optional quantized embeddings). `memory.db` is always the source of truth.

- **MCP (`mnemocore-mcp`):** does not use the file. One that is left from `v8.0.0` or earlier can be deleted.
- **Writable runtime that uses the graph or an embedder, and `erase()`:** Fails closed if `<db>.hybrid.db` is corrupt (aborting `erase()` **before** modifying `memory.db`).
- **Recovery steps:**
  1. Stop processes using `memory.db`.
  2. Delete `<db>.hybrid.db`, `<db>.hybrid.db-wal`, and `<db>.hybrid.db-shm`.
  3. Reopen with `persist_projections=True`; if the runtime uses the graph or an embedder, the sidecar is recreated and repopulated incrementally from `memory.db`.

---

## 5. Upgrade & Rollback

1. **Pre-upgrade:** Take a verified online backup (Section 2) and record `mnemocore --db ./memory.db manifest --json`.
2. **Schema v3 compatibility:** All `v7.x`, `v8.x` and `v9.x` releases keep `SCHEMA_VERSION == 3` frozen. Opening an existing Schema v3 database requires no destructive migration.
3. **Fail-closed version guard:** If an older binary encounters a newer `PRAGMA user_version`, opening fails closed with `StorageError` rather than silently corrupting rows.
4. **Rollback:** Stop writers, restore the pre-upgrade snapshot (Section 3), remove `<db>.hybrid.db*`, downgrade the wheel (`pip install mnemocore==<prev>`), and run `mnemocore --db ./memory.db verify`.

---

## 6. Crash, Lock & Contention Troubleshooting

- **Cooperative sidecar lock (`<db>.lock`):** Physical `erase()` and store operations coordinate via `database_operation_lock` (`fcntl.flock` on POSIX, `msvcrt.locking` with bounded exponential backoff + jitter on Windows). Never access `memory.db` with an uncoordinated raw SQLite writer during `erase()`.
- **"is in use by another program":** the command waited and gave up, and nothing was changed. Run it again, or close the clients that use the database. Only `onboard --apply` saves in steps, and says that a part may be saved; the next run skips that part.
- **Filesystems:** Keep `memory.db` on a local filesystem supporting advisory locking (avoid NFS/SMB for concurrent writers).
- **Interrupted writes:** All write paths execute inside `write_tx()` (`BEGIN IMMEDIATE` / `SAVEPOINT`), rolling back atomically on failure; re-run `mnemocore --db ./memory.db verify` after any unexpected process crash.
- **HTTP service boundary:** Optional `mnemocore[server]` (`create_v3_app`) runs single-worker per SQLite file behind a TLS reverse proxy and is **not** a pre-audited multi-tenant SaaS server (see [DEPLOYMENT.md](DEPLOYMENT.md) and [SECURITY.md](../SECURITY.md)).
