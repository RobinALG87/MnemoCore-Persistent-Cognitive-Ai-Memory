# Migrating to MnemoCore 9

MnemoCore 9 opens a database of version 8 as it is. The schema is still version 3, so there is nothing to convert. What needs your attention is where the database is, the plugins, and programs that read the answers of the MCP server.

This guide follows the order in which you meet the changes.

1. [Update](#update)
2. [One database](#one-database)
3. [Plugins and hooks](#plugins-and-hooks)
4. [Commands](#commands)
5. [What the MCP server answers](#what-the-mcp-server-answers)
6. [Export and import](#export-and-import)
7. [Python](#python)
8. [HTTP API](#http-api)
9. [Going back to 8.4.0](#going-back-to-840)

---

## Update

1. Close the clients that use MnemoCore.
2. Copy your database file to a safe place.
3. Install version 9: `pip install --upgrade mnemocore`. If your client starts MnemoCore with `uvx`, write the version in its configuration, `uvx --from mnemocore==9.0.0 ...`, because `uvx` can go on using a version that it has stored.
4. Run `mnemocore doctor` in the folders where you used version 8. It shows which database is used now and why, and names older files that lie there.

---

## One database

The command line, the MCP server, the hooks and the plugins now use the same file. In version 8 each had a default of its own:

| Started by | Version 8 | Version 9 |
| --- | --- | --- |
| `mnemocore-v3`, `mnemocore-mcp` without `--db` | `./mnemocore_v3.db` | `~/.mnemocore/memory.db` |
| Claude Code plugin | `memory.db` in the project | `~/.mnemocore/memory.db` |
| Codex plugin | `./memory.db` | `~/.mnemocore/memory.db` |
| Gemini CLI extension | `memory.db` in the workspace | `~/.mnemocore/memory.db` |
| `server.json`, `smithery.yaml` | `./memory.db` | `~/.mnemocore/memory.db` |
| The commands in the README | `~/.mnemocore/memory.db` | the same |

- **You name the file with `--db` everywhere:** nothing changes.
- **To name it once for all of them,** set the environment variable `MNEMOCORE_DB`. `--db` comes before it.
- **A file in the working folder is no longer used on its own.** A cloned repository can bring a `mnemocore_v3.db`, and its text would reach your agent. If one lies there, the command line and the server name it on `stderr`.
- **Projects share one memory** unless you add `--workspace NAME`, and then to every program that should see it.
- **Keep the scope you had.** A memory is only found in the scope where it was saved. If your configuration has `--tenant`, `--user`, `--agent` or `--workspace`, leave them in. The defaults are the same as before: `local`, `default`, `default` and no workspace.

### Bring old memories along

```bash
mnemocore adopt ./mnemocore_v3.db
mnemocore adopt ./memory.db --merge
```

- **The first file is copied whole:** old values, pinned blocks, every scope and the audit journal.
- **For every further file, add `--merge`.** It imports the active memories of one scope. Old values, pinned blocks and other scopes stay in the old file, and the command says how many. For a file that was used with a workspace, add `--workspace NAME`.
- **Merged memories carry the mark `imported-untrusted`,** like every import without a signature, because the command cannot know who wrote the file. They are found and ranked as before. The mark is shown with them and takes some room. To avoid it, adopt the file with the most memories first, without `--merge`. You can also move a file with a [signed export](#export-and-import).
- **The old file is not changed and not deleted.** It still holds all its text, so delete it yourself when you no longer need it.
- **Close your clients first.** Running the command again changes nothing. Details are in the [CLI reference](CLI.md#adopt).

To keep a project apart, leave its file where it is and go on naming it with `--db`.

---

## Plugins and hooks

The plugins for Claude Code and Codex moved from the root of the repository to `plugins/`. Remove the plugin of version 8, for Gemini CLI too, and install the new one as in [Plugins](AGENT_MEMORY_INTEGRATIONS.md#2-plugins).

| | Version 8 | Version 9 |
| --- | --- | --- |
| Database | a `memory.db` in each project | `~/.mnemocore/memory.db` for all |
| Memories with each prompt | no | yes, in Claude Code, Codex and Gemini CLI |
| Pinned blocks and standing rules at session start | no | yes, in Claude Code and Codex |
| Saving | off | off. In Claude Code, the setting `allow_write` turns it on. Elsewhere, add your own [MCP entry](../README.md#any-mcp-client) with `--allow-write` |

If you copied a hook from `integrations/`, replace it with the new example:

| Version 8 | Version 9 |
| --- | --- |
| `"command": "mnemocore-v3"` with `"args": ["recall-hook", "--db", ...]` | `"command": "mnemocore recall-hook; exit 0"` without `args` |

It names no database. It ends with `; exit 0`, so that a missing or older MnemoCore cannot make the client reject your prompts. In Claude Code, leave out `args`, because with it there is no shell to run that ending.

If you do not want text added to your conversation, use the [MCP entry](../README.md#any-mcp-client) instead of the plugin. The agent then decides when to search.

The hook still prints at most 2,500 characters for each prompt. With Claude Code, a memory that it has already shown in the session is only named by its id after that; `--no-session-filter` turns this off. If a program reads what the hook prints, note what is new: a line that begins with `[all]`, for what all shown memories are marked with, a line `Shown earlier, still stored` with ids, and `timezone=...` at the end of the first line unless times are in UTC. Give the hook 30 seconds in your own settings, as the examples do.

---

## Commands

| Version 8 | Version 9 |
| --- | --- |
| `mnemocore-v3`, `mnemocore-cli` | `mnemocore`; the old names still work and give no warning |
| `python -m mnemocore.cli.v3_cli` | `python -m mnemocore`; the old module still works |
| `mnemocore-mcp` | unchanged; `mnemocore mcp` is the same server with the same options |
| A shortened option, such as `--allow-w` | refused; write options in full. `export --all` used to mean `--allow-secrets` |
| `recall`, `stats`, `compile-context` and `dream` without a database created one | they answer that there are no memories and create nothing |
| `doctor` without a database ended with exit code 1 | exit code 0 for the default database, because a new installation has none yet. `doctor --strict` still ends with 1, and so does a missing file that `--db` or `MNEMOCORE_DB` names |
| `mnemocore-mcp` without `--allow-write` and without a database created one | it answers as from an empty memory, and uses the real one as soon as it exists |
| `--allow-write` | the same, and also `--allow-write=true` or `--allow-write=false` for clients that pass a setting |
| `suggest-update` and `doctor --deep` give the reason `singular_slot_conflict` or `transition_update` | `different_value`; `polarity_inversion` is unchanged |
| `mnemocore-v3` without arguments was an error, exit code 2 | it shows where to start, exit code 0 |
| `--version` printed `mnemocore-v3 8.4.0` | `mnemocore 9.0.0`, under the old names too |

`mnemocore remember` can print a second line, `Possible earlier value ...`. It names an older memory that seems to give the same thing another value. Nothing is replaced unless you run `mnemocore supersede OLD_ID --replacement-id NEW_ID`.

New in version 9: `mnemocore repair` builds a damaged search index again, `mnemocore setup` prints the lines that connect a client, and every command except `erase` takes the first 8 characters of an id.

**Days follow your clock.** `yesterday` and a date such as `2026-12-31` used to begin at midnight UTC. Now they begin at midnight in the time zone of the computer, in `recall`, `recall-hook`, `compile-context` and the MCP server. The times in the compact answers of the MCP server and in the hook are shown in that zone. A plain date as `valid_from` begins at midnight in the same zone. To keep UTC, add `--timezone UTC` or set `MNEMOCORE_TIMEZONE=UTC`. The output of the other commands, `--json`, the Python library and the HTTP API still use UTC.

---

## What the MCP server answers

Compact search can show a common `observed_date` above the results. Each observation keeps its time and zone. Use full JSON if you parse timestamps.

With more than 50 indexed records the prompt hook can stay silent on incidental word matches. Ask `memory_search` directly when a detail is missing or conflicting. Use `memory_get` to check a condition that may be outside an excerpt.

The read-only server rejects `include_forgotten` and `include_quarantined` on `memory_get`. It also refuses `memory_history` for a hidden target. For operator review, use the Python client with an explicit inclusion flag. Keep the agent read-only.

The shared context builder now uses the runtime candidate limit (5,000 by default). Older active records beyond this pool can be absent from context.

Agents need no change: they read the new answers as they read the old ones. If a program of yours reads the answers, or you want the old form, start the server with `--response-format full`. Then every tool answers with JSON and every field. The lengths, `already_stored`, `possible_earlier`, `serverInfo.name` and the error texts in this table are new in both formats.

| Call | Version 8 | Version 9 |
| --- | --- | --- |
| `memory_get` | JSON with every field, also as `structuredContent` | framed text with the fields that say something. With `--response-format full`: the JSON of version 8 |
| `memory_get` on a long memory | up to 12,000 characters | about 4,000, and a rest of up to 1,000 comes along. `next_offset` says where the next page starts. `max_chars: 0` still gives the whole text |
| `memory_get` with a question | not possible | `query` gives the passages that match, with their positions, up to 3,000 characters |
| `max_chars` of `memory_get` | in the tool list | works, but is only listed with `--tools all`. Some clients refuse an argument that is not listed |
| `memory_remember`, `memory_supersede`, `memory_forget` | the whole record | `{"id": ..., "kind": "fact", "status": "active"}`, and what was affected. With `--response-format full`: the whole record |
| Saving the same thing twice with `--admission strict` | an error, `near_duplicate of ID` | no error: `{"id": ID, "already_stored": true}` |
| `memory_remember` with a new value for something known | nothing | `possible_earlier` with the older memory, and how to connect the two |
| `memory_supersede` | needs `content` | `content`, or `replacement_id` for an active memory of the same kind that is already saved. That memory gets a new id, and the answer names the old one as `forgotten_id` |
| `memory_search`, compact | every field of `provenance`, and `valid_from` | only what says something: no default values, and no `valid_from` that equals `observed_at`. Ids in `derived_from` are short |
| `memory_search`, length | at most 6,000 characters of stored text | at most 4,000, with the newest answer first. `--max-total-chars 6000` gives the old length |
| Compact MCP times | UTC, as in `2026-12-31T23:30Z` | the time zone of the computer, named once in the answer, across compact `memory_search`, `memory_get`, `memory_history`, memory blocks and `possible_earlier`. `--timezone UTC` gives the old form; `--response-format full`, `memory_compile_cache_context`, `memory_export`, CLI `remember`/`list`/`history`/`session-brief`, Python and HTTP still use UTC |
| `memory_history`, memory blocks, `memory_compile_cache_context` | JSON, also as `structuredContent` | framed text. With `--response-format full`: JSON |
| `memory_export` | JSON, also as `structuredContent` | the same JSON as text only. With `--response-format full`: both |
| `memory_revalidate`, `memory_quarantine`, `memory_restore` | the whole record | a short receipt. With `--response-format full`: the whole record |
| A number, list or `true` sent as text | an error | accepted, if it can be read as what the tool asks for |
| Wrong arguments, a busy or damaged database | an error | an error with another text, which says what helps |
| `serverInfo.name` | `mnemocore-v3` | `mnemocore` |

**Long memories:** the first page shows less than before, so an answer further down is easier to miss. Agents are told to pass `query`. If your program reads whole memories, pass `max_chars: 0`.

**Searches are shorter:** in our test, an agent saw about 1,200 tokens for each search instead of 1,600, and the first search showed the answer a little less often. It can read the rest with `memory_get`. If your tasks need more text at once, start the server with `--max-total-chars 6000`.

---

## Export and import

Unsigned imports must resolve 32-character hexadecimal source IDs in the bundle or destination scope. A superseded source may be absent from an active-only export. In that case, sign the original export and verify it on import with the same key. Verify the source before trusting it. A signature does not restore missing history. A later export from a database still missing that source can fail secret screening.

An unsigned `derived_from` edge must agree with the new record's provenance. Active-only transfers cannot assert `supersedes` links. A file cannot attach system lineage to a record already in the destination.

| Version 8 | Version 9 |
| --- | --- |
| A memory from a file without a signature was marked only if the file said something about its source | every memory from such a file is marked `imported-untrusted` |

When you move your own memories, sign the file. Put the same secret text in an environment variable on both machines and name the variable:

```bash
mnemocore export --output memories.json --signing-key-env MNEMOCORE_KEY
mnemocore import memories.json --signing-key-env MNEMOCORE_KEY
```

On Windows, an exported file now loses the access that other users had to a file of the same name. If the disk cannot do that, as with some network drives and USB sticks, the export fails. Export to your own disk and copy the file.

---

## Python

Use the same content, kind, confidence, metadata and time inputs when retrying a write. Reusing an idempotency key with a different payload can now raise `MemoryConflictError`. New keyed derived writes also remember the requested trust, origin and caveats for comparison.

`verify_commitments()` reports `projection_mismatched_ids` and `projection_check_failed`. It compares records and lifecycle intervals to event replay in a single read snapshot. This costs time and memory proportional to scope history. Run `mnemocore verify --strict` to also fail on missing journal anchors, including legitimate imports and older databases. Normal verification reports those separately.

Replay checks internal consistency. Coordinated edits to events and projections, other tables, backups and copies outside the database are outside its guarantee. Use an independently retained journal head for rollback detection.

`import mnemocore` loads a module when you first use a name from it. Names, types, `from mnemocore import *` and pickled objects are as before.

A program that calls `V3StdioMCPServer.call_tool` gets the [shorter answers](#what-the-mcp-server-answers) too. Open the server with `response_format="full"` for whole records, and with `max_total_chars=6000` for the old length of a search. Pass `max_chars: 0` to `memory_get` for a whole text.

`import_bundle()` without `signing_key` marks every memory and every pinned block `imported-untrusted`, as the [command](#export-and-import) does. `admit_or_skip()` now stores a value that has changed and then changed back; it used to refuse it as a repeat. `mnemocore.mcp.DEFAULT_DB_PATH` is `~/.mnemocore/memory.db`.

### Names with a new import

These 17 names were at the top level with a `DeprecationWarning`. Import them from `mnemocore.experimental`:

```python
from mnemocore.experimental import (
    ConformalCalibrationSample,
    ConformalThresholdResult,
    ContextualUtilityScore,
    ContradictionCandidate,
    ContradictionConfig,
    CounterfactualObservation,
    ReceiptError,
    RunResult,
    SleepReport,
    SleepTask,
    apply_conformal_gate,
    calibrate_conformal_threshold,
    detect_contradictions,
    find_contradictions,
    run_sleep_cycle,
    verdict_from_checks,
    verdict_from_tests,
)
```

### Names that are gone

| Name | Use instead |
| --- | --- |
| `mnemocore.Memory` | `mnemocore.AgentMemory` or `mnemocore.SyncAgentMemory`. The name only raised an error. |
| `DeterministicHybridRetriever` | `mnemocore.hybrid.HybridRetriever` |
| `GraphProjection`, `rebuild_graph_projection` | `mnemocore.hybrid.ScopedGraphIndex` |
| `MemoryTier`, `TierProjection`, `rebuild_tier_projection` | nothing; no part of MnemoCore used them |
| `mnemocore.hybrid.StrategyBoostLevel` | nothing; no part of MnemoCore used it |
| `mnemocore.hybrid.snippets.shared_words` | `telling_words` in the same module |
| `ScopedGraphIndex.has_watermark()` | nothing; no part of MnemoCore used it |

---

## HTTP API

Requests and answers are the same. The app now keeps the search index of the latest 8 scopes in memory:

- **Memory:** about 29 MB for a scope of 5,000 memories. `create_v3_app(max_warm_scopes=0)` behaves as version 8.
- **Open file:** the database stays open for some minutes after the last request. On Windows you cannot move or delete the file until then.
- **Mounted apps** build the index for every request, as before, unless the outer app runs the lifespan. See [Deployment](DEPLOYMENT.md#warm-scopes-and-memory-use).

---

## Going back to 8.4.0

8.4.0 opens a database that 9 wrote. It can list, search, verify, save and correct, and 9 can use the file again afterwards.

1. Install it: `pip install mnemocore==8.4.0`.
2. **Name the database:** `mnemocore-v3 --db ~/.mnemocore/memory.db ...`, and the same `--db` for `mnemocore-mcp`. Without it, 8.4.0 uses `./mnemocore_v3.db` in the current folder.
3. Use the old command names. `mnemocore`, `adopt` and the plugins need version 9.

**One thing does not work: 8.4.0 does not fully erase a memory that 9 merged.** When you connect an old value with a memory that is already saved (`replacement_id`, `--replacement-id`), 9 keeps a second, forgotten copy of the same text. `mnemocore-v3 erase` in 8.4.0 does not know about that copy, says that it has erased the memory, and leaves the text in the file. **Erase such memories with version 9,** which removes both. It also removes a copy that 8.4.0 left behind: find its id with `mnemocore list --status forgotten`, then run `mnemocore erase ID --cascade --yes`.
