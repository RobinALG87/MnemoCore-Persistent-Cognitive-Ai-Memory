# MnemoCore Integrations

Connect MnemoCore's persistent bitemporal memory to your AI coding tools.

MnemoCore (`v8.4.0`) ships **zero-daemon** surfaces that run directly against a local
SQLite file — no REST server, no API key, no Docker required:

| Surface | Where it lives | What it is |
| --- | --- | --- |
| **Stdio MCP server** | `mnemocore.mcp` (`mnemocore-mcp` / `python -m mnemocore.mcp.v3_stdio`) | JSON-RPC 2.0 over stdio, read-only by default |
| **v3 CLI** | `mnemocore.cli` (`mnemocore-v3`, also aliased as `mnemocore-cli`) | <!-- BEGIN GENERATED: cli-command-names -->`remember` / `suggest-update` / `supersede` / `get` / `forget` / `erase` / `recall` / `recall-hook` / `history` / `list` / `session-brief` / `doctor` / `stats` / `mcp` / `verify` / `manifest` / `dream` / `onboard` / `export` / `import` / `blocks` / `compile-context` / `quarantine` / `restore` / `revalidate` / `trace-downstream` / `observe-inputs` / `relation`<!-- END GENERATED: cli-command-names --> |
| **Framework adapters** | `mnemocore.integrations` (`src/mnemocore/integrations/`) | `AgentMemoryBridge`, `LangGraphMemory`, `CrewAIMemoryTools`, `OpenClawMemory`, `MCPMemoryTools` |
| **Optional HTTP API** | `mnemocore.api.v3_app.create_v3_app` (`mnemocore[server]`) | Scoped FastAPI `/v3/memories` routes with an injected `ScopeAuthorizer` |
| **Client templates** | `integrations/claude_code/`, `integrations/codex/` (this directory) | Assisted memory-review subagent templates and an opt-in [recall hook](../docs/CLI.md#recall-hook) |
| **Dreamer template** | `integrations/dreamer/memory-dreamer.md` | Opt-in, proposal-only consolidation planner (planning only, never writes) |
| **Onboarding template** | `integrations/onboarding/memory-onboarding.md` | Dry-run-first project memory setup (pinned blocks + approved seed facts) |

The full guide with flags and safety invariants is
[docs/AGENT_MEMORY_INTEGRATIONS.md](../docs/AGENT_MEMORY_INTEGRATIONS.md).

---

## 1. Stdio MCP server (`mnemocore-mcp`) — recommended for coding agents

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "mnemocore-mcp",
      "args": [
        "--db", "~/.mnemocore/memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default"
      ]
    }
  }
}
```

Read-only by default, so a new database stays empty until something else fills it. Add `"--allow-write", "--admission", "strict"` to let the agent save memories. Tools served and the flag that enables each:

<!-- BEGIN GENERATED: mcp-tools -->
| Tool | Mode | Enabled by | Description |
| --- | --- | --- | --- |
| `memory_blocks_list` | read-only | `--tools all` | List pinned core memory blocks in the bound scope. |
| `memory_compile_cache_context` | read-only | `--tools all` | Compile a prompt-cache-stable context payload from pinned core blocks, append-only ACTIVE scope observations, and optional dynamic recall hits. |
| `memory_get` | read-only | none (default) | Read one memory by id (or unique 8+ hex prefix) with metadata. |
| `memory_history` | read-only | none (default) | List lifecycle events and revision_chain (newest first; older_omitted: versions left out) for a memory by id or unique prefix. |
| `memory_manifest` | read-only | `--tools all` | Return the content-free self-hashing store manifest for the bound scope. |
| `memory_observe_inputs` | read-only | `--tools all` | Read-only snapshot observation of one or more memory IDs and their transitive derivation inputs in the bound exact scope. |
| `memory_relation_timeline` | read-only | `--tools all` | Query paginated bitemporal relations within the bound exact scope. |
| `memory_search` | read-only | none (default) | Search exact-scope memory. |
| `memory_stats` | read-only | `--tools all` | Return record counts by status and kind for the bound scope. |
| `memory_trace_downstream` | read-only | `--tools all` | Trace all memories in the bound scope transitively derived from a root memory ID. |
| `memory_verify` | read-only | `--tools all` | Verify the bound scope: the hash-chained audit journal and that stored contents still match their commitments. |
| `memory_block_append` | write | `--tools all` and `--allow-write` | Append text to an existing mutable pinned core memory block. |
| `memory_block_replace` | write | `--tools all` and `--allow-write` | Replace a substring in an existing mutable pinned core memory block. |
| `memory_forget` | write | `--allow-write` | Soft-forget an active memory by id (kept in audit history). |
| `memory_quarantine` | write | `--tools all` and `--allow-write` | Quarantine an active memory record in the bound scope, excluding it from default recall, search, export, and review. |
| `memory_record_outcome` | write | `--tools all` and `--allow-write` | Record an outcome observation for a memory in the bound scope. |
| `memory_relation_add` | write | `--tools all` and `--allow-write` | Idempotently add a bitemporal directed relation between two memories in the bound scope. |
| `memory_relation_invalidate` | write | `--tools all` and `--allow-write` | Close an active bitemporal relation at half-open boundary effective_at. |
| `memory_relation_supersede` | write | `--tools all` and `--allow-write` | Atomically close an active relation at effective_at and open its replacement. |
| `memory_remember` | write | `--allow-write` | Save a memory in the bound scope. |
| `memory_restore` | write | `--tools all` and `--allow-write` | Restore a previously quarantined memory record back to active status. |
| `memory_revalidate` | write | `--allow-write` | Re-affirm one derived memory against its current source revisions, clearing source_revised_since_derivation without changing trust or attestation. |
| `memory_supersede` | write | `--allow-write` | Replace an active memory (except 'episode') when a value changes; keeps history, returns new record with 'superseded_id' and any affected_downstream_ids. |
| `memory_export` | export | `--allow-export` | Export a portable hash-verified JSON memory bundle for the bound scope. |
| `memory_maintenance_status` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Return metadata-only assisted memory review eligibility, pending approved count, and session budget limits without exposing any stored note text. |
| `memory_review_next` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Fetch the next bounded, expiring batch of explicitly approved memories for proposals-only review. |
| `memory_review_submit` | review (proposals only) | `--memory-review assisted` (requires `--workspace`) | Submit validated proposals-only review findings for an issued review batch. |

`--tools all` only lists a tool; a program can call an unlisted one. In `--memory-review assisted` mode only the review tools are served; every other tool is disabled.
<!-- END GENERATED: mcp-tools -->

Add `--admission strict` for the pre-write admission gate. Use an absolute `--db` path (or `${CLAUDE_PROJECT_DIR}/memory.db` in Claude Code) and keep `--agent default` across CLI, MCP, and hooks unless you intentionally isolate scopes. On Windows, quote paths containing spaces and use forward slashes (or escaped `\\`) inside JSON configs. Without
`mnemocore-mcp` on `PATH`, run `uvx --from mnemocore mnemocore-mcp` or `python -m mnemocore.mcp.v3_stdio` with
`PYTHONPATH=src`.

## 2. v3 CLI (`mnemocore-v3`)

```bash
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default remember "Use WAL mode for SQLite."
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default recall "SQLite journal mode"
mnemocore-v3 --db ./memory.db --tenant local --user default --agent default stats --json
```

<!-- BEGIN GENERATED: cli-commands -->
| Command | Arguments and options | Description |
| --- | --- | --- |
| `mnemocore-v3 remember` | `<content>` `--kind` `--confidence` `--metadata` `--idempotency-key` `--source` `--keyword` `--valid-from` `--valid-to` | Persist a new memory. |
| `mnemocore-v3 suggest-update` | `<content>` `--previous-id` | Preview a possible correction in this scope without changing the database. |
| `mnemocore-v3 supersede` | `<memory_id>` `<content>` `--effective-at` `--reason` `--confidence` `--metadata` `--idempotency-key` | Replace an active memory (all kinds except episode) with a new value, keeping the old one in history. |
| `mnemocore-v3 get` | `<memory_id>` | Show one memory record by ID. |
| `mnemocore-v3 forget` | `<memory_id>` `--reason` | Soft-forget an active or superseded memory: hidden from recall, text stays in SQLite. |
| `mnemocore-v3 erase` | `<memory_ids>` `--cascade` `--erase-blocks` `--dry-run` `--yes` | Physically erase memories from SQLite and the hybrid sidecar (dry-run by default). |
| `mnemocore-v3 recall` | `<query>` `--language` `--semantic` `--semantic-model` `--semantic-weight` `--limit` `--kind` `--max-depth` | Search memories using hybrid lexical + HDV retrieval. |
| `mnemocore-v3 recall-hook` | `--language` `--limit` `--max-chars` `--model` | Print the memories that answer a prompt, for a coding client's UserPromptSubmit hook (event as JSON on stdin). |
| `mnemocore-v3 history` | `<memory_id>` `--no-chain` | Show audit/event history and revision chain for a memory ID. |
| `mnemocore-v3 list` | `--status` `--kind` `--limit` `--offset` `--max-depth` | List memories in the bound scope. |
| `mnemocore-v3 session-brief` | `--max-chars` `--include-all` `--max-depth` | Print a compact, byte-stable SessionStart brief of pinned blocks and standing rules (strictly read-only). |
| `mnemocore-v3 doctor` | `--deep` `--strict` | Run strictly read-only environment, scope, and integrity diagnostics. |
| `mnemocore-v3 stats` | - | Show memory counts by status and kind for the bound scope. |
| `mnemocore-v3 mcp` | `--allow-write` `--allow-export` `--model` `--admission` `--memory-review` `--review-approved-ids` `--review-approved-file` `--review-max-notes` `--review-max-input-tokens` `--review-max-output-tokens` `--review-max-per-session` `--semantic` `--semantic-model` `--semantic-weight` `--candidate-budget` `--language` `--tools` `--response-format` `--max-total-chars` `--later-related` `--max-payload-bytes` | Run the zero-daemon v3 stdio MCP server. |
| `mnemocore-v3 verify` | - | Verify the SHA-256 hash-chained audit journal for the scope. |
| `mnemocore-v3 manifest` | - | Emit the content-free self-hashing store manifest. |
| `mnemocore-v3 dream` | `--similarity` `--batch-size` `--max-clusters` `--max-usd` `--model` `--include-superseded` | Plan a bounded, offline memory-dreaming pass (no model calls). |
| `mnemocore-v3 onboard` | `--answers` `--apply` | Plan or apply guided scope onboarding (dry-run by default). |
| `mnemocore-v3 export` | `--format` `--output` `--no-blocks` `--no-utility` `--allow-secrets` `--signing-key-env` | Export a portable hash-verified memory bundle or JSONL memory records. |
| `mnemocore-v3 import` | `<bundle_path>` `--trust-ledger` `--allow-secrets` `--allow-rescope` `--signing-key-env` | Verify and import a portable memory bundle into the scope. |
| `mnemocore-v3 blocks` | - | Manage pinned core memory blocks in the bound scope. |
| `mnemocore-v3 blocks list` | - | List pinned memory blocks. |
| `mnemocore-v3 blocks set` | `<label>` `<value>` `--description` `--char-limit` `--read-only` | Create or replace a pinned block. |
| `mnemocore-v3 blocks append` | `<label>` `<text>` `--expected-version` | Append text to an existing mutable pinned block. |
| `mnemocore-v3 compile-context` | `--language` `--query` `--limit` `--model` `--max-depth` `--max-pinned-bytes` `--max-pinned-lines` `--observation-token-budget` `--tail-token-budget` | Compile a prompt-cache-stable context from blocks, active records, and optional query. |
| `mnemocore-v3 quarantine` | `<memory_id>` `--reason` | Quarantine an active memory record from default recall, export, and review. |
| `mnemocore-v3 restore` | `<memory_id>` `--reason` | Restore a quarantined memory record back to active status. |
| `mnemocore-v3 revalidate` | `<memory_id>` `--reason` `--actor` `--max-depth` | Re-affirm a derived memory against the current revisions of its sources. |
| `mnemocore-v3 trace-downstream` | `<memory_id>` | Trace all memories transitively derived from a root memory ID. |
| `mnemocore-v3 observe-inputs` | `<memory_ids>` `--max-depth` | Read-only observation of derived-memory inputs and lineage coverage. |
| `mnemocore-v3 relation` | - | Manage bitemporal relations between memories in the bound scope. |
| `mnemocore-v3 relation add` | `<source_id>` `<target_id>` `<relation_type>` `--valid-from` `--valid-to` `--confidence` | Idempotently add a bitemporal relation. |
| `mnemocore-v3 relation invalidate` | `<relation_id>` `--effective-at` `--reason` | Close an active relation at effective_at. |
| `mnemocore-v3 relation supersede` | `<relation_id>` `--new-target` `--effective-at` `--relation-type` `--confidence` | Atomically supersede a relation at effective_at. |
| `mnemocore-v3 relation timeline` | `--memory-id` `--relation-type` `--valid-at` `--limit` `--offset` | Query paginated bitemporal relation timeline. |

Scope and output options (`--db`, `--tenant`, `--user`, `--agent`, `--workspace`, `--json`) apply to every command and are omitted from the options column.
<!-- END GENERATED: cli-commands -->

See [docs/CLI.md](../docs/CLI.md) for the full command reference.

## 3. Framework adapters (`mnemocore.integrations`)

Pure-Python adapters built on the public `AgentMemory` API, all sharing the
policy-controlled `AgentMemoryBridge`:

```python
import asyncio
from mnemocore.agent_memory import AgentMemory, MemoryScope
from mnemocore.integrations import AgentMemoryBridge, IntegrationPolicy


async def main() -> None:
    scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")
    async with await AgentMemory.open("./memory.db", scope=scope) as memory:
        bridge = AgentMemoryBridge(memory, policy=IntegrationPolicy(allow_writes=True))
        await bridge.remember("Use WAL mode for SQLite.", kind="fact")
        context = await bridge.context("SQLite journal mode")
        print(context)


asyncio.run(main())
```

`LangGraphMemory`, `CrewAIMemoryTools`, `OpenClawMemory`, and `MCPMemoryTools`
wrap the same bridge for their respective frameworks. See
`src/mnemocore/integrations/` and
[docs/AGENT_MEMORY_INTEGRATIONS.md](../docs/AGENT_MEMORY_INTEGRATIONS.md).

## 4. Optional scoped HTTP API (`mnemocore[server]`)

```bash
pip install "mnemocore[server]"
```

```python
import hmac
from fastapi import Request
from mnemocore.agent_memory import MemoryScope
from mnemocore.api.scope_authorization import ScopeAuthorizer
from mnemocore.api.v3_app import create_v3_app


class ScopeTokenAuthorizer(ScopeAuthorizer):
    def __init__(self, tokens_by_scope_key: dict[str, str]) -> None:
        self._tokens_by_scope_key = dict(tokens_by_scope_key)

    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        expected = self._tokens_by_scope_key.get(scope.scope_key)
        provided = request.headers.get("X-Scope-Token")
        if expected is None or provided is None:
            return False
        return bool(hmac.compare_digest(provided, expected))


allowed_scope = MemoryScope(
    tenant_id="acme", user_id="alice", agent_id="ops-bot", project_id="proj-a"
)
app = create_v3_app(
    "memory.db",
    scope_authorizer=ScopeTokenAuthorizer(
        {allowed_scope.scope_key: "replace-with-random-secret"}
    ),
)
```

Without a configured `scope_authorizer`, all `/v3/memories` routes fail closed
with `HTTP 503`. Serve it with any ASGI server, e.g.
`uvicorn mymodule:app --port 8100` — the app factory is `create_v3_app`, not a
module-level `app`. See [docs/API.md](../docs/API.md) for route schemas.

## 5. Client templates in this directory

- **Claude Code**: [claude_code/README.md](claude_code/README.md) — project-scoped
  stdio config (`mcp_config.json`) and assisted-review subagent
  (`memory-reviewer.md`, `mcp.review.example.json`), and automatic recall
  (`recall-hook.example.json`)
- **OpenAI Codex**: [codex/README.md](codex/README.md) — `memory-reviewer.toml` and
  `recall-hook.example.json`
