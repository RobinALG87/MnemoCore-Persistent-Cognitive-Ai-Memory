# MnemoCore Deployment Guide

MnemoCore is a **local-first, zero-dependency, single-file SQLite memory engine** for Python 3.10+. There is no mandatory daemon, no Docker container, no Redis, and no external vector database required for the core engine, CLI, or stdio MCP server.

For step-by-step backup, restore, sidecar rebuild, upgrade/rollback, and platform support matrix details, see [OPERATIONS_RUNBOOK.md](OPERATIONS_RUNBOOK.md). For EU AI Act Article 12 record-keeping capability mapping and limits, see [compliance/article-12-mapping.md](compliance/article-12-mapping.md).

---

## 1. Local Embedded Python Library (Recommended Default)

Install the zero-dependency core package and point `AgentMemory` or `SyncAgentMemory` at a local SQLite file:

```bash
pip install mnemocore
```

```python
from mnemocore import MemoryScope, SyncAgentMemory

scope = MemoryScope(
    tenant_id="acme",
    user_id="alice",
    agent_id="assistant",
    project_id="backend",
)

with SyncAgentMemory.open("./data/memory.db", scope=scope) as memory:
    memory.remember("Release branches freeze on Thursdays at 16:00 UTC.")
    hits = memory.recall("When is the release freeze?")
```

### Persistence & Permissions

- MnemoCore opens SQLite in WAL mode with foreign keys enforced and restricts database and lock file permissions to owner-only (`0600`) on POSIX platforms.
- Every record, block, audit-journal entry, and utility observation is bound to an exact `MemoryScope` with fail-closed isolation.
- Keep database files on durable local filesystems that support POSIX advisory locking (avoid uncoordinated network filesystems such as NFS for concurrent SQLite writers).

---

## 2. Zero-Daemon Stdio MCP Server (`mnemocore-mcp`)

For coding agents and desktop AI clients (Claude Code, Cursor, Codex, Windsurf), run `mnemocore-mcp` over stdio directly against the local SQLite database. No background HTTP server or port binding is needed.

### Read-Only Default Configuration

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", "/path/to/memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default"
      ]
    }
  }
}
```

### Security & Opt-In Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--allow-write[=BOOL]` | `false` | Opt in to write tools; also takes `true` or `false` (`memory_remember`, `memory_supersede`, `memory_forget`, `memory_quarantine`, `memory_restore`, `memory_revalidate`, `memory_record_outcome`, `memory_block_append`, `memory_block_replace`, `memory_relation_add`, `memory_relation_invalidate`, `memory_relation_supersede`). |
| `--allow-export` | `false` | Opt in to `memory_export`. |
| `--admission {off,content,strict}` | `off` | Pre-write secret, high-entropy token, and near-duplicate screening via `AdmissionFilter`. |
| `--model ID` | *(none)* | Bind caller model ID for per-model counterfactual utility hiding (`hidden_for`). |
| `--candidate-budget N` | `5000` | Newest active records kept ready in memory for ranking. Older records are looked up in the database, so they are still found. |
| `--language NAME` | `default` | Search profile: `default`, `en`, `nordic`, `sv` or `no`. The last three are the same profile and link Swedish and Norwegian word forms. |
| `--timezone NAME` | *(this computer's)* | Where `today` and dates without a time zone are counted and shown: a name such as `Europe/Stockholm`, `local` or `UTC`. Without the option `MNEMOCORE_TIMEZONE` counts, and then the zone of this computer. |
| `--tools {core,all}` | `core` | Tools listed to the client. `core`: `memory_search`, `memory_get`, `memory_history`, and with `--allow-write` also `memory_remember`, `memory_supersede`, `memory_forget`, `memory_revalidate`, with `--allow-export` also `memory_export`. `all` adds the tools for operators and integrations, and the options that `core` leaves out of the list. The flag shortens the list and is no access control: an unlisted tool can still be called if the other flags permit it, and an unlisted option is still accepted. |
| `--response-format {full,compact}` | `compact` | What the model gets; `memory_search` can choose for itself. `compact`: text with stored text escaped and marked as data, for searches, `memory_get`, `memory_history`, blocks, the compiled context and exports, and a short receipt for writes. Values at their default are left out. `full`: exact JSON with every field, for programs. |
| `--max-total-chars N` | `4000` | Characters of stored text in one `memory_search` response, shared by its results. Longer texts are cut to the passages that match best. `0`: no limit. |
| `--later-related N` | `2` | Per-question cap (`0` to `5`) on indirect newer-update hints in `later_related` (plus up to one newer direct answer per question, capped at `8` total across multi-part queries), on top of `--max-total-chars` (at most 240 characters each). |
| `--max-payload-bytes N` | `1048576` | Hard JSON-RPC frame size limit (1 MiB default). |

- Stored text returned over MCP is marked as data, not instructions: inside a frame of untrusted content in the default format, and with `untrusted-stored-content` in `--response-format full`.
- `memory_record_outcome` over MCP is strictly restricted to `source="online"` (which carries zero ranking or retirement weight), preventing untrusted clients from forging counterfactual or verified check outcomes.

### Opt-In Assisted Memory Review Mode (Proposals-Only)

Run a dedicated read-only review endpoint that exposes only `memory_maintenance_status`, `memory_review_next`, and `memory_review_submit` over an explicit out-of-band allowlist of approved IDs:

```bash
mnemocore-mcp \
  --db ./memory.db \
  --tenant local --user default --agent default \
  --workspace my-project \
  --memory-review assisted \
  --review-approved-file ./approved_ids.txt \
  --review-max-notes 30 \
  --review-max-input-tokens 6000 \
  --review-max-output-tokens 1200 \
  --review-max-per-session 2
```

Without `--review-approved-ids` or `--review-approved-file`, assisted review defaults to **0 approved records** so ordinary writers cannot self-approve memories. See [integrations/claude_code/README.md](../integrations/claude_code/README.md) and [integrations/codex/README.md](../integrations/codex/README.md) for client templates.

---

## 3. Optional Scoped FastAPI HTTP Service (`mnemocore[server]`)

When you need an HTTP service boundary, install the optional `[server]` extra (`fastapi`, `pydantic`, `uvicorn`) and compose the standalone v3 FastAPI app with a mandatory `ScopeAuthorizer`:

```bash
pip install "mnemocore[server]"
```

```python
from mnemocore.api import create_v3_app
from mnemocore.api.scope_authorization import ScopeAuthorizer

# Implement a ScopeAuthorizer that maps authenticated caller credentials
# (JWT, mTLS, API gateway headers) to the exact authorized MemoryScope.
app = create_v3_app(
    sqlite_path="/var/lib/mnemocore/memory.db",
    scope_authorizer=my_scope_authorizer,
    # language="nordic",  # link Swedish and Norwegian word forms in recall
    # max_warm_scopes=8,  # scopes whose search index stays in memory; 0 for none
)
```

Serve behind a TLS-terminating reverse proxy bound to loopback:

```bash
uvicorn my_app.server:app --host 127.0.0.1 --port 8100 --workers 1
```

### HTTP Deployment Requirements & Multi-Tenant Boundary

- **Fail-closed authorization**: If `scope_authorizer` is omitted, all memory routes reject requests (`503`). A reference constant-time per-scope Bearer-token implementation (`StaticTokenScopeAuthorizer`) is provided in `mnemocore.api.scope_authorization`; never rely on a single shared global API key across tenants.
- **Request hardening & rate limiting**: `create_v3_app()` rejects ambiguous `Content-Length` + `Transfer-Encoding` headers (`400`), enforces `max_body_bytes` (`413`), attaches defensive headers (`X-Content-Type-Options`, `Cache-Control: no-store`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Content-Security-Policy`), and supports an optional in-process `rate_limit_per_minute` ceiling (`429` + `Retry-After`).
- **Single-writer discipline**: SQLite is single-writer; run a single Uvicorn worker per SQLite file (or partition tenants across separate SQLite files).
- **Network perimeter**: Bind Uvicorn to `127.0.0.1` and enforce TLS, authentication, rate limiting, and request-size limits at your reverse proxy or ingress.
- **Multi-tenant enterprise boundary**: Multi-tenant SaaS operation is **not** derived from local-first support and requires a separate architecture and security review (external IdP/OIDC/mTLS, per-tenant isolation/quotas, centralized audit anchoring, and ingress WAF/rate limiting).

### Warm Scopes and Memory Use

Most of the time of a recall goes to building the scope's search index. The app therefore keeps the index of the `max_warm_scopes` latest used scopes (default `8`) in memory. Each scope has its own index and its own connection, and the `ScopeAuthorizer` is still asked for every request.

- **Memory:** about 29 MB for a scope of 5,000 memories, so about 230 MB for eight such scopes. Lower `max_warm_scopes` when memory is short, or set `0` to build the index anew for every recall. The setting applies to one Uvicorn worker.
- **Freshness:** every recall first checks the scope's change marker. What any process writes, corrects, forgets or erases shows in the next recall.
- **Erased text:** when another process erases a memory, its text can stay in the memory of this process, never in an answer, until the next recall in that scope. A scope that nobody asks is dropped five to six minutes after its last recall. To drop everything at once, restart the service.
- **Open file:** a warm scope keeps the database open. On Windows the file cannot be moved or deleted until then; `erase` works all the same.
- **Mounted apps:** scopes stay warm only while the app's lifespan runs, which also drops idle ones and closes the rest at shutdown. Starlette does not run the lifespan of a mounted app, so there every recall builds its index anew. Run the lifespan from the outer app to change that.

---

## 4. Backup, Portable Bundles & Physical Erasure

### Portable Bundle Backups (`mnemocore.portable/1`)

For logical, verifiable, scope-isolated backups or cross-machine transfers, use `mnemocore export` and `import` with an HMAC-SHA256 signing key:

```bash
export MNEMOCORE_BUNDLE_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"

# Export (secret-scanned by default, written atomically with 0600 permissions on POSIX)
mnemocore --db ./memory.db export \
  --output ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY

# Verify & import on destination (pass --trust-ledger only for your own trusted backups)
mnemocore --db ./restored.db import ./backups/scope-bundle.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY \
  --trust-ledger
```

### Raw SQLite Backups

If taking file-level SQLite backups instead of portable bundles, always use SQLite's online backup API or `VACUUM INTO` so WAL state is captured consistently; copying only the `.db` file while a `-wal` file is active can produce a corrupted or stale snapshot.

### Hybrid Sidecar (`<db>.hybrid.db`) Is Rebuildable

`HybridMemoryRuntime(persist_projections=True)` keeps derived retrieval projections (associative graph state with `enable_ppr=True`, 1-bit quantized embeddings when a semantic embedder is configured, and a sync watermark) in a co-located `<db>.hybrid.db` file, with `-wal` / `-shm` companions while it is open. `mnemocore-mcp` wrote one up to `v8.0.0`; it uses neither, so it no longer does, and one left from an earlier version can be deleted. It is a cache, not a source of truth: everything in it is derived from `memory.db`, and portable bundles never contain it.

- **Backups**: you can omit it. Include it only if you also back up `memory.db` at the same point in time, and delete any existing sidecar before restoring an older `memory.db`.
- **Rebuild**: there is no dedicated rebuild command. Stop the server, delete the `.hybrid.db` file (and its `-wal` / `-shm`), and it is created again on first use by a runtime with `persist_projections=True` that uses the graph or an embedder, or that forgets a record, then repopulated incrementally from `memory.db` via its stored watermark.
- **Erasure**: `erase()` also scrubs the sidecar (it refuses to scrub a symlinked sidecar), so erased content does not linger in derived projections.

### Provable Forgetting (`erase()`) & Audit Verification

- `memory.erase(memory_ids, cascade=...)` executes under a cooperative cross-process sidecar lock, verifies exact scope ownership, deletes target memories, salts, and utility rows, appends a content-free `erased` entry to `audit_journal`, compacts via `VACUUM`, verifies integrity/foreign keys, and returns a content-free `ErasureReceipt`.
- All processes accessing the database must coordinate through `SQLiteMemoryStore` / `AgentMemory` during physical erasure.
- Periodically run `mnemocore --db ./memory.db verify` and `manifest --json` to verify per-scope SHA-256 journal continuity.
