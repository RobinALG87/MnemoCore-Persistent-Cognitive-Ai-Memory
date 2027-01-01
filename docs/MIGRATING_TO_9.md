# Migrating to MnemoCore 9

MnemoCore 9 opens databases of version 8 as they are, and MnemoCore 8.4.0 opens a database that 9 wrote: the schema is still version 3. What can need your attention is where the database is, a few names in Python, and your client configuration.

Run `mnemocore doctor` in the folders where you used version 8. It shows which database is used now and why, and names older files that lie there.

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

### Bring old memories along

```bash
mnemocore adopt ./mnemocore_v3.db          # or ./memory.db of a plugin
```

- **The first file is copied whole:** old values, pinned blocks, every scope and the audit journal.
- **For every further file, add `--merge`.** It imports the active memories of one scope. Old values, pinned blocks and other scopes stay in the old file, and the command says how many. To keep a project apart, leave its file where it is and go on naming it with `--db`.
- **The old file is not changed and not deleted.** It still holds all its text, so delete it yourself when you no longer need it.
- Close your clients first. Running the command again changes nothing. Details are in the [CLI reference](CLI.md#adopt).

---

## Commands

| Version 8 | Version 9 |
| --- | --- |
| `mnemocore-v3`, `mnemocore-cli` | `mnemocore`; the old names still work and give no warning |
| `python -m mnemocore.cli.v3_cli` | `python -m mnemocore`; the old module still works |
| `mnemocore-mcp` | unchanged; `mnemocore mcp` is the same server with the same options |
| A shortened option, such as `--allow-w` | refused. Write options in full: `export --all` used to mean `--allow-secrets` |
| `mnemocore-v3 recall` without a database created one | It answers that there are no memories and creates nothing |
| `mnemocore-mcp` without `--allow-write` and without a database created one | It answers as from an empty database, and uses the real one as soon as it exists |

`--allow-write` also takes a value, `--allow-write=true` or `--allow-write=false`, for clients that pass a setting. Without a value it is on, as before.

The MCP server now calls itself `mnemocore` in `serverInfo.name`. It was `mnemocore-v3`.

---

## Plugins and hooks

The plugin manifests moved from the root of the repository to `plugins/`. Remove a plugin of version 8 and install it again as in [Plugins](AGENT_MEMORY_INTEGRATIONS.md#2-plugins). The Claude Code, Codex and Gemini plugins now also give the model matching memories with each prompt. They are still read-only until you turn on saving.

If you copied a hook from `integrations/`, replace it with the new example. It names no database, and it ends with `; exit 0`, so that a missing or older MnemoCore cannot make the client reject your prompts. In Claude Code, leave out `args`, because with it there is no shell to run that ending.

---

## Python

`import mnemocore` loads a module when you first use a name from it. Names, types, `from mnemocore import *` and pickled objects are as before.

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
