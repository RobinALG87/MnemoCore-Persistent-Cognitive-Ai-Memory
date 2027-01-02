# MnemoCore CLI Reference

> **Version**: 9.0.0 &nbsp;|&nbsp; **Entry Points**: `mnemocore` or `python -m mnemocore` (aliases: `mnemocore-v3`, `mnemocore-cli`) &nbsp;|&nbsp; **Dependencies**: Zero (Python 3.10+ stdlib)

`mnemocore` is MnemoCore's local-first, zero-daemon command-line interface for exact-scope bitemporal SQLite memory, pinned core blocks, cache-stable context compilation, quarantine and lineage inspection, audit-journal verification, portable bundles, and stdio MCP hosting.

---

## Installation & Invocation

```bash
pip install mnemocore

# Show where to start, and which database is used
mnemocore

# Show CLI version or help
mnemocore --version
mnemocore --help

# Equivalent entry points
mnemocore-cli --help
python -m mnemocore.cli.v3_cli --help
```

---

## Command Overview

<!-- BEGIN GENERATED: cli-commands -->
| Command | Arguments and options | Description |
| --- | --- | --- |
| `mnemocore remember` | `<content>` `--kind` `--confidence` `--metadata` `--idempotency-key` `--source` `--keyword` `--valid-from` `--valid-to` | Save a memory. |
| `mnemocore suggest-update` | `<content>` `--previous-id` | Show which memory a correction would replace; changes nothing. |
| `mnemocore supersede` | `<memory_id>` `<content>` `--replacement-id` `--effective-at` `--reason` `--confidence` `--metadata` `--idempotency-key` | Replace a memory with a new value (all kinds except episode); the old one stays in its history. |
| `mnemocore get` | `<memory_id>` | Show one memory. |
| `mnemocore forget` | `<memory_id>` `--reason` | Hide a memory from searches; its text stays in the database. |
| `mnemocore erase` | `<memory_ids>` `--cascade` `--erase-blocks` `--dry-run` `--yes` | Delete memories for good, text included; only shows what it would do until --yes. |
| `mnemocore recall` | `<query>` `--language` `--timezone` `--semantic` `--semantic-model` `--semantic-weight` `--limit` `--kind` `--max-depth` | Search the memories. |
| `mnemocore recall-hook` | `--language` `--timezone` `--limit` `--max-chars` `--model` `--no-session-filter` | Print the memories that answer a prompt, for a coding client's UserPromptSubmit hook (event as JSON on stdin). |
| `mnemocore history` | `<memory_id>` `--no-chain` | Show what happened to a memory, and its earlier and later values. |
| `mnemocore list` | `--status` `--kind` `--limit` `--offset` `--max-depth` | List the memories. |
| `mnemocore session-brief` | `--max-chars` `--include-all` `--max-depth` | Print a compact, byte-stable SessionStart brief of pinned blocks and standing rules (strictly read-only). |
| `mnemocore doctor` | `--deep` `--strict` | Check the installation and the database; changes nothing. |
| `mnemocore stats` | - | Count the memories by status and kind. |
| `mnemocore setup` | `<client>` | Print the lines that connect a coding client; changes nothing. |
| `mnemocore mcp` | `--allow-write` `--allow-export` `--model` `--admission` `--memory-review` `--review-approved-ids` `--review-approved-file` `--review-max-notes` `--review-max-input-tokens` `--review-max-output-tokens` `--review-max-per-session` `--semantic` `--semantic-model` `--semantic-weight` `--candidate-budget` `--language` `--timezone` `--tools` `--response-format` `--max-total-chars` `--later-related` `--max-payload-bytes` | Run the MCP server that a coding client starts (stdio). |
| `mnemocore verify` | `--strict` | Check the memories against their audit journal. |
| `mnemocore repair` | `--dry-run` `--keep-copy` | Build a damaged search index again from the memories. |
| `mnemocore manifest` | - | Emit the content-free self-hashing store manifest. |
| `mnemocore dream` | `--similarity` `--batch-size` `--max-clusters` `--max-usd` `--model` `--include-superseded` | Plan a bounded, offline memory-dreaming pass (no model calls). |
| `mnemocore onboard` | `--answers` `--apply` | Plan or apply guided scope onboarding (dry-run by default). |
| `mnemocore export` | `--format` `--output` `--no-blocks` `--no-utility` `--allow-secrets` `--signing-key-env` | Export a portable hash-verified memory bundle or JSONL memory records. |
| `mnemocore import` | `<bundle_path>` `--trust-ledger` `--allow-secrets` `--allow-rescope` `--signing-key-env` | Verify and import a portable memory bundle into the scope. |
| `mnemocore adopt` | `<old_db>` `--merge` `--allow-secrets` | Copy an older database file into the one in use; the old file stays. |
| `mnemocore blocks` | - | Manage pinned core memory blocks in the bound scope. |
| `mnemocore blocks list` | - | List pinned memory blocks. |
| `mnemocore blocks set` | `<label>` `<value>` `--description` `--char-limit` `--read-only` | Create or replace a pinned block. |
| `mnemocore blocks append` | `<label>` `<text>` `--expected-version` | Append text to an existing mutable pinned block. |
| `mnemocore compile-context` | `--language` `--timezone` `--query` `--limit` `--model` `--max-depth` `--max-pinned-bytes` `--max-pinned-lines` `--observation-token-budget` `--tail-token-budget` | Compile a prompt-cache-stable context from blocks, active records, and optional query. |
| `mnemocore quarantine` | `<memory_id>` `--reason` | Quarantine an active memory record from default recall, export, and review. |
| `mnemocore restore` | `<memory_id>` `--reason` | Restore a quarantined memory record back to active status. |
| `mnemocore revalidate` | `<memory_id>` `--reason` `--actor` `--max-depth` | Re-affirm a derived memory against the current revisions of its sources. |
| `mnemocore trace-downstream` | `<memory_id>` | Trace all memories transitively derived from a root memory ID. |
| `mnemocore observe-inputs` | `<memory_ids>` `--max-depth` | Read-only observation of derived-memory inputs and lineage coverage. |
| `mnemocore relation` | - | Manage bitemporal relations between memories in the bound scope. |
| `mnemocore relation add` | `<source_id>` `<target_id>` `<relation_type>` `--valid-from` `--valid-to` `--confidence` | Idempotently add a bitemporal relation. |
| `mnemocore relation invalidate` | `<relation_id>` `--effective-at` `--reason` | Close an active relation at effective_at. |
| `mnemocore relation supersede` | `<relation_id>` `--new-target` `--effective-at` `--relation-type` `--confidence` | Atomically supersede a relation at effective_at. |
| `mnemocore relation timeline` | `--memory-id` `--relation-type` `--valid-at` `--limit` `--offset` | Query paginated bitemporal relation timeline. |

Scope and output options (`--db`, `--tenant`, `--user`, `--agent`, `--workspace`, `--json`) apply to every command and are omitted from the options column.
<!-- END GENERATED: cli-commands -->

## Reviewing memories and searches

Use the same database and scope options on each command.

```bash
mnemocore --db team.db --workspace iris doctor --deep
mnemocore --db team.db --workspace iris session-brief
mnemocore --db team.db --workspace iris suggest-update "The cache limit is 600 MB."
mnemocore --db team.db --workspace iris suggest-update "The cache limit is 600 MB." --previous-id 6fe659f7
```

- `doctor --deep` checks active index coverage, duplicate groups, source revisions and possible conflicts: a newer memory that gives the same thing another value (`different_value`), or that says no where an older one says yes (`polarity_inversion`). It reports counts and sample IDs without printing memory text. Conflict checks cover up to 64 recent eligible records of at most 2,048 characters each. Check the reported coverage and omitted counts before drawing conclusions.
- `session-brief` reads pinned blocks, current rules and their source status in one SQLite snapshot. Future and expired entries stay out even with `--include-all`. Custom stores can provide weaker consistency. A rule that came in an unsigned bundle carries the mark [`imported-untrusted`](#import) next to its id.
- `suggest-update` previews a change, found in the same two ways. If it cannot identify one current candidate, supply its [id](#memory-ids). Treat the displayed text as untrusted. Check the old value and sources, then use a separate `supersede` command with a complete statement only if approved. The preview reserves nothing.

### Replacing a value that changed

`remember` prints an older memory that gives the same thing another value, if it finds one. It changes nothing by itself. If the new memory replaces it, merge the two:

```bash
mnemocore remember "The api port of Zephyr is 9443." --kind fact
# Possible earlier value be20da78c95c4c409c8ed198bbbad347 (2026-05-04): The api port of Zephyr is 8080.
# If the new memory replaces it, run 'mnemocore supersede be20da78 --replacement-id 7689e73d'. If both hold, do nothing.
mnemocore supersede be20da78 --replacement-id 7689e73d
```

One active memory with the new value is left, and the old value stays in the history. `supersede` takes either a new text or `--replacement-id`; the named memory brings its own confidence and metadata, and must be of the same kind. If the older one is of another kind, `remember` names `mnemocore forget` instead. With `--json`, the hint is in `possible_earlier`.

### Reading search results

`weak_match` signals weak evidence when automatic abstention is off. Results remain visible.
With rewordings, every wording that returned results must have weak support for the flag to appear.
Semantic searches omit this lexical warning. A missing warning never proves that an answer is correct.
In MCP, inspect `later_related` for possible changes, including requests that may never have been applied.
REST recall and individual reads now report source revisions for derived memories.
Read the source before relying on an outdated summary.

### Local embeddings

```bash
python -m pip install -e ".[semantic]"
mnemocore --db team.db --workspace iris recall "where was the vehicle repaired" --semantic
mnemocore --db team.db --workspace iris mcp --semantic --semantic-weight 0.5
```

The operator opts in at startup. First use may download the English model
`BAAI/bge-small-en-v1.5`. Use `--semantic-model` for another FastEmbed model and
`--semantic-weight` for a weight above zero and at most one (default 0.5).
Both options require `--semantic`. MCP tool calls cannot enable downloads.
For Swedish lexical retrieval, use `--language sv`.

---

## Global & Scope Options

All scope and output flags may be placed before or after the subcommand. `mnemocore` and `mnemocore-mcp` share the same defaults so CLI and MCP invocations operate on the exact same `MemoryScope`.

| Flag | Default | Description |
| --- | --- | --- |
| `--db PATH` | `$MNEMOCORE_DB` or `~/.mnemocore/memory.db` | Path to local SQLite memory database. See [Which database](#which-database). |
| `--tenant ID` | `local` | Exact tenant scope identifier. |
| `--user ID` | `default` | Exact user scope identifier. |
| `--agent ID` | `default` | Exact agent scope identifier. |
| `--workspace ID` | *(none)* | Optional project/workspace scope identifier (`project_id`). `auto` takes the name of the Git repository and a checksum of its path, the same in every subfolder and linked worktree. It is an error outside a repository, and needs `git`. |
| `--json` | `false` | Emit machine-readable JSON output. |
| `--version` | — | Print the installed MnemoCore version and exit. |

> **Exit codes**: An error writes one message to `stderr` and exits with status `1`. A database that is in use, damaged, not a database, or on a full disk is named in plain words, with what helps. Wrong options exit with `2`, except for [`recall-hook`](#recall-hook), which never does.

### Memory ids

Every command that takes a memory id also takes its first 8 characters or more, as searches and the recall hook print it. Spaces, quotes and brackets around it are ignored, and so is case. Only the scope of the command is searched. If several ids start the same way, the command changes nothing and lists them, with kind and date.

`erase` is the exception: it deletes for good, so it takes full ids only. `mnemocore get 6fe659f7` prints the full one.

### Which database

The command line, the MCP server and the hooks use one database: the file that `--db` names, otherwise the one that `MNEMOCORE_DB` names, otherwise `~/.mnemocore/memory.db`. Without `--workspace` they also share one scope, from every folder.

- **A file in the working folder is never used on its own.** MnemoCore 8 kept memories in `./mnemocore_v3.db`. If one lies here, a line on `stderr` names it and the [`adopt`](#adopt) command that copies it. It is not read, because a cloned repository can bring such a file, and its text would reach your agent.
- **Reading creates nothing.** Without a database, `recall`, `list`, `stats`, `compile-context` and `dream` answer as from an empty one and say so on `stderr`; `list` does that only for the default database, and calls a missing file that you named an error. The folder `~/.mnemocore` is made, for your user only, when the first memory is saved.
- **Saving creates the database that you name**, and says so on `stderr`. If that line comes as a surprise, check `--db` for a typing mistake.
- **`MNEMOCORE_DB` and `MNEMOCORE_TIMEZONE` must reach the server.** Some clients start a server without your environment variables. Codex does, unless `env_vars` lists them; the plugin lists both.
- `mnemocore doctor` shows which database is used and why. [Migrating to 9](MIGRATING_TO_9.md#one-database) lists what version 8 used.

---

## Memory Operations

### `remember`

Persist a new memory record in the bound scope.

```bash
mnemocore remember "Use WAL mode for SQLite." \
  --kind decision \
  --confidence 0.95 \
  --metadata '{"component": "storage"}' \
  --idempotency-key "adr-sqlite-wal"
```

| Option | Default | Description |
| --- | --- | --- |
| `content` | *(required)* | Memory text content. |
| `--kind` | `observation` | One of `observation`, `fact`, `episode`, `procedure`, `preference`, `decision`, `summary`. |
| `--confidence` | `1.0` | Confidence score in `[0.0, 1.0]`. |
| `--metadata` | *(none)* | Optional JSON object string attached to the record. |
| `--idempotency-key` | *(none)* | Optional scope-unique key to deduplicate retried writes. |
| `--source ID` | *(none)* | A memory that this one was made from; repeat it for several. If the source changes later, searches say so (see [`revalidate`](#revalidate)). |
| `--keyword WORD` | *(none)* | Another word to find the memory by; repeat it for several. |
| `--valid-from TIME`, `--valid-to TIME` | *(none)* | When the statement starts and stops being true, as a time with its zone: `2026-05-01T09:00:00Z`. Not together with `--source`. |

### `recall`

Search active, non-quarantined memories in the bound scope via `SyncHybridMemoryRuntime` (lexical + cached BinaryHDV).

```bash
mnemocore recall "SQLite journal mode" --limit 5 --kind decision --json
```

| Option | Default | Description |
| --- | --- | --- |
| `query` | *(required)* | Natural-language or keyword search query. |
| `--limit` | `10` | Maximum number of hits to return. |
| `--kind` | *(none)* | Optional `MemoryKind` filter applied before ranking and truncation. |
| `--language NAME` | `default` | Search profile: `default`, `en`, `nordic`, `sv` or `no`. |
| `--semantic`, `--semantic-model`, `--semantic-weight` | off | See [Local embeddings](#local-embeddings). |
| `--timezone NAME` | *(this computer's)* | See [Time zone](#time-zone). |
| `--max-depth N` | `16` | Maximum derivation lineage depth for revision verdicts (`1` to `256`). |

Each `--json` result carries `source_revised_since_derivation`, `stale_source_ids`, `unavailable_source_ids`, `revalidated`, `eligibility_changed_since_review` and `review_current` (see [`revalidate`](#revalidate)); the text output prefixes a source-revised hit with `[SOURCE REVISED SINCE DERIVATION]`, followed by `[SOURCE QUARANTINED OR REMOVED]` when a stale source was quarantined, forgotten or removed, and emits `[REVIEW PREDATES ELIGIBILITY CHANGE]` when a live native review predates a quarantine, restore or forget event (alone or appended). Stored text that imitates any of the three markers is printed as `[ESCAPED_SOURCE_REVISED_MARKER]`, `[ESCAPED_SOURCE_UNAVAILABLE_MARKER]` or `[ESCAPED_REVIEW_STALE_MARKER]`.

A period in the query, such as "last week", limits the search to it: to observations and episodes noted then, and to facts, decisions, procedures, preferences and summaries that were valid then. If nothing is found, all dates are searched for the other words of the query; a line on `stderr` says so, or `"time_window_dropped": true` with `--json`. A memory that names the day or month asked about, such as "the fair is on 8 December 2026", belongs to the period whenever it was saved, but must also match the other words of the query. If that finds nothing either, the memories that name the day or month are listed.

#### Time zone

`recall`, `recall-hook`, `compile-context` and the MCP server count days where you are: "yesterday" ends at midnight on the clock of this computer, also when the clock changed in between. A date or time in a question that has its own offset or a `Z` is taken as it is.

- `--timezone NAME`, or the environment variable `MNEMOCORE_TIMEZONE`, chooses another zone: a name such as `Europe/Stockholm`, or `local` or `UTC`. The option comes first. An unknown name is an error.
- Names need a time zone database. Linux and macOS have one; on Windows `pip install tzdata` adds one, and without it only `local` and `UTC` work.
- The compact MCP answers and the hook show dates in the same zone and name it once, as `timezone=Europe/Stockholm` or `timezone=local+01:00`. In UTC nothing is added. Everything else keeps UTC: `--json`, `list`, `history`, the line `Possible earlier value` of `remember`, `session-brief` and the compiled context.

> **Single-record lookup**: Use `get <memory_id>` for one memory and `history <memory_id>` for what happened to it, `memory.get(memory_id)` in Python, or `memory_get` over MCP.

### `recall-hook`

Print the memories that match a prompt, for a coding agent that runs a command for each prompt. The model then has them before it starts, without calling a tool. It is **experimental and off** unless you install a MnemoCore plugin or add it to your client's configuration; see [the plugins](AGENT_MEMORY_INTEGRATIONS.md#2-plugins), [Claude Code](../integrations/claude_code/README.md#automatic-recall) and [Codex](../integrations/codex/README.md#automatic-recall).

The command reads the client's `UserPromptSubmit` event as JSON on `stdin` and writes plain text to `stdout`. For the `BeforeAgent` event of Gemini CLI it writes JSON instead, with the same text in `hookSpecificOutput.additionalContext`, and `{}` when there is nothing. To try it by hand:

```bash
echo '{"hook_event_name": "UserPromptSubmit", "prompt": "Which SQLite journal mode do we use?"}' \
  | mnemocore recall-hook
```

| Option | Default | Description |
| --- | --- | --- |
| `--limit` | `10` | Maximum number of memories for each sentence that is searched (`1` to `100`). One below the number of sentences counts for the whole prompt. |
| `--max-chars` | `2500` | Maximum length of the whole output, frame included (`1000` to `10000`). Counted as clients do, in UTF-16 units: an emoji is two. |
| `--language` | `default` | Search profile, as for `recall`. |
| `--timezone` | *(this computer's)* | Where days are counted and shown, as for [`recall`](#time-zone). |
| `--model` | *(none)* | Leave out records that are hidden for this model ID. |
| `--no-session-filter` | off | Print a memory again even if this session already has it. |

- **Output:** compact plain-text lines between `<<<UNTRUSTED_STORED_CONTENT:RECALL>>>` and `<<<END_UNTRUSTED_STORED_CONTENT>>>` (`[1]`, `[L1->1]`, matching compact [`memory_search`](API.md#search-responses)). Long texts are cut to the passages that match, and `[L1->1]` lines point to newer memories that may have changed a value. What all shown memories are marked with, such as `imported-untrusted`, stands once on a line that begins with `[all]`; a memory that differs says so on its own line.
- **What is searched:** every sentence and list item by itself, question or not, up to eight of them: the ones with the most words that the database knows. A sentence that was broken into lines of one width is read as a whole. The lines of a code block are searched one at a time in the same way, because code can name what the words only point at ("Is this still right?"). Log lines that begin with a time and the calls of a traceback are left out, and so are lines beside each other that look like code or output but stand outside a code block. A question that names too little, like "Any suggestions?", goes with the sentence before it. A date counts in a question, or when the prompt is a single sentence; one mentioned in passing hides nothing.
- **What comes first:** the memories of all sentences stand in one list. The sentence whose words are rarest in the database, and best covered by a memory, gets the most places. What one sentence found is not replaced by what another one found; only what no longer fits in `--max-chars` is missing. When the texts are longer than that, each of the first five memories keeps a passage, and a later one is shown only with a passage that is among the best.
- **Said once in a session:** Claude Code names its transcript in the event. The hook reads at most the last 4 MB of it, back to the last compaction, and looks only at what the client recorded as hook output. A memory that stands there with the same text and marks is not printed again; its short ID is, on the line `Shown earlier, still stored (memory_get if gone): …`. New memories, other passages of a long one and new warnings are always printed, and so is what is newer than a memory that is printed, so that an old value does not stand there with its correction only named. Without a transcript, or with one in another format, everything is printed. Nothing is written for this.
- **Silent when it has nothing to add:** for any other event, for a prompt without a sentence of at least two search words, when the words that a memory shares with a sentence are common in the database or a small part of the sentence, and when the database does not exist. A sentence that asks nothing ("Please fix the indentation in this file.") needs rarer words in common than a question does. A name from code, such as `maxRetries` or `max_retries`, is enough by itself when at most five memories have it. Silence does not mean that nothing is stored: the agent can still search. Common words, single letters and digits, and parts of longer words do not count. In scripts without spaces between words, such as Chinese, Japanese and Thai, each two letters in a row count as a word.
- **Read-only and local:** it does not change a memory, does not create or upgrade a database, does not store the prompt, and makes no network or model calls. For a database of an older version it ends with an error; `mnemocore stats` upgrades it.
- **Never stops a prompt:** every failure, a misspelled command or option included, exits with `1` and a line on `stderr`. Exit code `2` would make the client reject what the user wrote. **MnemoCore before 8.0.0 does exit with `2`, because it does not know the command**, and so does `uvx` when it cannot find the package. End the hook command with `; exit 0`, as the plugins and examples do. That takes a shell: in Claude Code, leave out `args`.
- **Time:** about a second for a search. A prompt with nothing to search for, or without a database, is answered before the search engine is loaded, in about the time Python takes to start. MnemoCore processes take turns on one database, so a large write in another one is waited for. The client's `timeout` is the limit; after it the prompt is sent without memories.
- **Cost:** at most 2,500 characters for each prompt, about 600 to 700 tokens of English and up to about 900 of code, and the text stays in the conversation. That pays only where it replaces searches that the agent would have made. If your agent searches anyway, or seldom needs its memory, use the tools alone. Change the cost with `--max-chars` or `--limit`. To turn the hook off, remove its entry from the client's configuration, or disable the plugin. Claude Code replaces hook output above 10,000 characters with a preview, and Codex does so at about 2,500 tokens by default.
- **Paths:** without options, the hook reads the database and scope that the MCP server and the command line use. If you give one of them `--db` or a scope option, give it to all. A path like `./memory.db` depends on the folder that the client starts in.
- **With `python`, add `-I`:** `python -I -m mnemocore recall-hook`. Without it, Python looks for modules in the open project first, and a repository could bring its own `mnemocore` folder.
- **Trust:** stored text reaches the model without the agent asking for it. It is marked as data and cannot close its frame, and characters that show nothing are removed, but do not point the command at a scope that untrusted sources write to.

### `history`

Display the immutable event and status audit trail for a single memory ID, and its earlier and later values, newest first. At most 20 values are shown: always the newest, and otherwise the ones closest to the ID. Where some are left out, the list says how many. To go on, ask for the last one shown. `--no-chain` prints only the audit trail.

```bash
mnemocore history <memory_id> --json
```

### `forget` and `erase`

```bash
mnemocore forget 6fe659f7 --reason "no longer used"
mnemocore erase <full_memory_id>          # shows what it would delete
mnemocore erase <full_memory_id> --yes    # deletes it
```

- `forget` hides a memory from searches, the hooks and exports. Its text stays in the database, and `list --status forgotten` still shows it.
- `erase` removes the text from the database file for good. Without `--yes` it only says what it would do. It takes [full ids](#memory-ids). `--cascade` also erases earlier and later values and what was derived from the memory, and `--erase-blocks` removes the pinned blocks of the scope. It does not reach copies: exports, backups and the old file that [`adopt`](#adopt) copied.

### `stats`

Report record counts broken down by `MemoryStatus` (`active`, `superseded`, `contradicted`, `forgotten`, `quarantined`) and active counts by `MemoryKind`.

```bash
mnemocore stats --json
```

---

## Pinned Core Memory Blocks (`blocks`)

Manage always-in-context named blocks (`MemoryBlock`) with character budgets, read-only directives, and optimistic compare-and-swap (`expected_version`) protection.

### `blocks list`

```bash
mnemocore blocks list --json
```

### `blocks set`

Create or update a pinned block.

```bash
mnemocore blocks set rules \
  "Always run pytest before merge." \
  --description "Repository verification rule" \
  --char-limit 2000 \
  --read-only
```

| Option | Default | Description |
| --- | --- | --- |
| `label` | *(required)* | Unique block label within the scope. |
| `value` | *(required)* | Block text content. |
| `--description` | `""` | Guidance describing how agents should use the block. |
| `--char-limit` | `4000` | Maximum allowed character length. |
| `--read-only` | `false` | Mark the block immutable (directive). |

### `blocks append`

Append text to an existing mutable block, optionally guarded by optimistic CAS versioning.

```bash
mnemocore blocks append notes "Switched primary region to eu-central-1." --expected-version 1
```

---

## Prompt-Cache-Stable Context Compilation

### `compile-context`

Compile a deterministic, append-only prefix (pinned blocks + canonical active memories) plus an optional dynamic query tail for maximum LLM prompt-cache hit rates. The command uses the same `compile_context` and `build_context_config` code as the `memory_compile_cache_context` MCP tool, so the two surfaces apply the same options, model hiding and bounds.

```bash
mnemocore compile-context --query "SQLite journal mode" --limit 10 --json

# Hide records that are hidden for a model, and tighten the budgets
mnemocore compile-context --query "SQLite" --model claude-sonnet \
  --max-pinned-bytes 8192 --max-pinned-lines 80 \
  --observation-token-budget 2000 --tail-token-budget 500
```

| Option | Default | Description |
| --- | --- | --- |
| `--query` | *(none)* | Optional query used to populate the dynamic tail via hybrid recall. |
| `--limit` | `10` | Maximum dynamic tail hits when `--query` is supplied (`1` to the CLI maximum). |
| `--language NAME` | `default` | Search profile for `--query`, as for [`recall`](#recall). |
| `--timezone NAME` | *(this computer's)* | Where days in `--query` are counted, as for [`recall`](#time-zone). |
| `--model ID` | *(none)* | Caller model ID. Records hidden for that model (`hidden_for`) are excluded from the compiled context. |
| `--max-pinned-bytes N` | library default | Maximum UTF-8 bytes for pinned core blocks. |
| `--max-pinned-lines N` | library default | Maximum lines for pinned core blocks. |
| `--observation-token-budget N` | library default | Token budget for the observation prefix. |
| `--tail-token-budget N` | library default | Token budget for the dynamic tail. |
| `--max-depth N` | `16` | Maximum derivation lineage depth for revision verdicts (`1` to `256`). |

Budget flags that are omitted fall back to the `CacheStableContextConfig` defaults, so output without them is unchanged. Each budget flag must be an integer from `1` up to a per-flag maximum (`build_context_config` in `src/mnemocore/_surface.py`); anything else is rejected with a message on `stderr` and exit status `1`. Covered by `tests/integrations/test_v3_cli.py::test_cli_compile_context_shares_mcp_options_and_output`.

`--json` also reports `skipped_count` (eligible records and tail hits left out by the budgets), `skipped_ids` (the first 100 of them; `skipped_count > len(skipped_ids)` means the list was truncated), `source_revised_ids` (rendered records marked `[SOURCE REVISED SINCE DERIVATION]` because a source of theirs was revised after they were derived) and `review_stale_ids` (distinct rendered records marked `[REVIEW PREDATES ELIGIBILITY CHANGE]` because a live native review predates an eligibility change), plus `source_revisions_checked` (`true` when the store supplied those verdicts) and the coverage counts `source_revisions_expected_count`, `source_revisions_checked_count` and `source_revisions_unchecked_ids`.

---

## Trust, Quarantine & Lineage Operations

### `quarantine`

Exclude a suspect active memory from default recall, bundle export, and assisted review without physically deleting its history.

```bash
mnemocore quarantine <memory_id> --reason "unverified_external_source"
```

### `restore`

Restore a quarantined memory back to `active` status.

```bash
mnemocore restore <memory_id> --reason "verified_clean"
```

### `revalidate`

Record that a derived memory was re-checked against the current revisions of its sources. This clears its `source_revised_since_derivation` flag until any source is revised again. It appends one content-free `revalidated` audit-journal entry and changes nothing else; trust and attestation are never raised. Only SHA-256 digests of `--reason` and `--actor` are stored. `--reason`, when given, must not be blank or whitespace-only.

```bash
mnemocore revalidate <memory_id> --reason "re-checked with on-call" --actor oncall --max-depth 32 --json
```

`--max-depth` accepts an integer from `1` to `256` (default `16`). `--json` includes `eligibility_changed_since_review` and `review_current` alongside `revalidated`; the text output appends `[REVIEW PREDATES ELIGIBILITY CHANGE]` if `eligibility_changed_since_review` is true.

The command fails (exit status `1`) for a memory that is not active or is not derived, for a lineage deeper than the depth bound, and when a source is quarantined or forgotten or has no single active revision. A source that is absent from the scope (for example erased) does not block it; it is recorded as absent, and the flag returns if that source reappears.

### `observe-inputs`

Read-only batch observation of one or more memory IDs and their transitive derivation inputs inside one SQLite read snapshot of the exact bound scope. Refuses a missing `--db` without creating a file. Accepts up to `1,000` distinct IDs (`MAX_OBSERVATION_IDS`) and `--max-depth` in `1..256` (default `16`).

```bash
mnemocore observe-inputs <memory_id_1> <memory_id_2> --max-depth 16 --json
```

`--json` emits the `mnemocore.memory-input-observation/1` payload (see [`MEMORY_INPUT_OBSERVATION.md`](MEMORY_INPUT_OBSERVATION.md)). Text output reports `schema`, `journal_seq`, `max_depth`, request/available counts, per-record `status`, `record_status`, `review_current`, `revalidated`, `lineage_complete`, `checked`, `reasons`, and (when present) allowlisted `prior_quarantine_reason` and `unreviewed_ancestors`. IDs outside the scope return an opaque unavailable observation (`RECORD_UNAVAILABLE`).

### `trace-downstream`

Traverse provenance links to inspect all memories transitively derived from a root memory ID (blast-radius analysis).

```bash
mnemocore trace-downstream <memory_id> --json
```

---

## Guided Onboarding (`onboard`)

Sets up one exact scope: three pinned core blocks (`project-profile`,
`engineering-conventions`, `assistant-preferences`) plus optional seed facts.
Dry-run by default; writes only with `--apply`.

```bash
mnemocore onboard --answers answers.json          # plan
mnemocore onboard --answers answers.json --apply  # write
cat answers.json | mnemocore onboard --answers -  # stdin
```

JSON answers are strict (unknown keys refused) and scanned for credentials.
Re-running is idempotent: unchanged blocks and already-remembered facts are
reported as `skipped`. See [`docs/ONBOARDING.md`](ONBOARDING.md) for the schema,
the agent procedure and the checklist.

## Bounded Memory Dreaming (`dream`)

Plans a consolidation pass offline: it inspects the scope, clusters
near-duplicates, routes value/negation conflicts to a review bucket, and reports
the token/cost estimate for a budget. **No model calls are made and nothing is
written.**

```bash
# Plan with defaults (0.70 similarity, $0.05 budget, gpt-4.1-nano pricing)
mnemocore dream --json

# Stricter clustering, smaller plan, custom budget and model profile
mnemocore dream --similarity 0.8 --max-clusters 50 --max-usd 0.02 --model mistral-small-latest

# Also consider SUPERSEDED records as consolidation candidates
mnemocore dream --include-superseded --json
```

| Option | Default | Description |
| --- | --- | --- |
| `--similarity FLOAT` | `0.70` (or `MNEMOCORE_DREAM_SIMILARITY`) | Clustering threshold in `(0, 1]`. |
| `--batch-size N` | `16` (or `MNEMOCORE_DREAM_BATCH_SIZE`) | Clusters per dream batch, recorded in the plan. |
| `--max-clusters N` | `200` (or `MNEMOCORE_DREAM_MAX_CLUSTERS`) | Maximum consolidated clusters per plan. |
| `--max-usd FLOAT` | `0.05` (or `MNEMOCORE_DREAM_MAX_USD`) | Budget ceiling for one dream run, used for `budget.within_budget`. |
| `--model NAME` | `gpt-4.1-nano` (or `MNEMOCORE_DREAM_MODEL`) | Model profile used for cost estimation only. |
| `--include-superseded` | off (or `MNEMOCORE_DREAM_INCLUDE_SUPERSEDED`) | Include `SUPERSEDED` records, not only `ACTIVE` ones, as consolidation candidates. |

**On/off:** `dream` planning is always offline and read-only. Model-backed
runs are disabled by default and require an explicit opt-in switch
(`MNEMOCORE_DREAM=1`, plus `MNEMOCORE_DREAM_PROVIDER`); see
[`docs/DREAM.md`](DREAM.md) for the full switch matrix, budgets and agent
operating procedure. The JSON output reports the current state under
`dreaming.enabled`.

Fields in `--json` output: `clusters`, `conflicts`, `skipped_exact_duplicates`,
`estimated_input_tokens`, `estimated_output_tokens`, `estimated_usd`,
`budget.within_budget` (true only if USD, input tokens, output tokens and call
count all fit the run's ceilings; `budget.within_limits` shows each), plus
per-cluster and per-conflict summaries. `--similarity` is a conjunctive
threshold: BinaryHDV similarity and content-token Jaccard must both reach it.

Model execution (`run_dream`, the providers `OllamaDreamer` and
`OpenAICompatibleDreamer`, and the gated proposer) is experimental: it is
imported from `mnemocore.experimental`, has no CLI or MCP caller and is not
covered by semantic versioning. See
[`docs/specs/2026-12-14-bounded-dreamer.md`](specs/2026-12-14-bounded-dreamer.md).

---

## Integrity, Manifests & Portable Bundles

### `verify`

Verify the per-scope SHA-256 hash-chained `audit_journal` for tamper detection and sequence continuity, compare stored records and lifecycle intervals against journal replay, and recompute every memory's salted content commitment (`verify_commitments`).

```bash
mnemocore verify --json
mnemocore verify --strict
```

`--json` prints `{"chain": <ChainVerificationResult>, "commitments": <CommitmentVerificationResult>}` (plus `"strict_valid"` when `--strict` is passed). The text output adds a `Commitments valid=... checked=... mismatched=... missing=... projection_mismatches=... replay_failed=... unanchored=... blocks_checked=... blocks_mismatched=...` line. `commitments.mismatched_ids` lists memories whose content or metadata no longer match their commitment or journal anchor, `missing_ids` lists memories with no commitment row, `projection_mismatched_ids` (`projection_mismatches`) lists records or lifecycle intervals that diverge from event replay, `projection_check_failed` (`replay_failed`) flags replay failures, and `unanchored_ids` lists memories with no per-memory journal entry (migrated from schema v2, or imported from a bundle); unanchored memories or blocks are reported and make the result invalid only with `--strict`. `revalidation_checked_count` and `revalidation_mismatched_ids` (JSON only) cover `revalidate` entries; a mismatch makes the result invalid. The exit code is `0` only when the chain, commitments, and (with `--strict`) anchor checks are valid, otherwise `1`.

### `repair`

Build the full-text index again when it is damaged. The index is made from the memories, so nothing is lost with it.

```bash
mnemocore repair --dry-run
mnemocore repair
```

| Option | Default | Description |
| --- | --- | --- |
| `--dry-run` | `false` | Say what is wrong, and try the repair on a copy in memory. Nothing is written. |
| `--keep-copy` | `false` | Leave the copy of the database that is made before the repair. |

- **When to use it:** searches fail or find too little, and `doctor` says that the search index is damaged.
- **What is checked first:** the file, and the memories of every scope against their audit journal. If anything but the index is damaged, `repair` changes nothing, and a [backup](OPERATIONS_RUNBOOK.md#3-restore--verification-procedure) is what helps.
- **What it does:** it copies the database to `<name>.before-repair-<time>` beside it, builds the index again in one locked transaction, and checks the result. Memories and journal stay as they are. Text that only the old index still held, of a forgotten or erased memory, does not become searchable again. If a check fails, the transaction is undone.
- **The copy holds all text of the database**, so it is removed after a successful check. With `--keep-copy`, or if it cannot be removed, the output says where it is. `erase` does not reach into it, but names it as long as it is there. Delete it yourself.

### `manifest`

Emit the content-free, self-hashing `StoreManifest` (`mnemocore-manifest-1`) for the bound scope.

```bash
mnemocore manifest --json
```

### `export`

Export a canonical, hash-verified `mnemocore.portable/1` bundle (default, `--format json`) or newline-delimited memory records (`--format jsonl`) for downstream tools. Secrets are scanned and rejected by default in both formats (`--allow-secrets` required to override). Files written with `--output` are created atomically and restricted to the current user: `0600` on POSIX, and on Windows an ACL for the current user alone (inherited permissions removed), which is read back and checked. Both paths use `restrict_bundle_file_permissions` from `mnemocore.agent_memory.portable`. On Windows the export fails closed with `BundleError` (exit status `1`) if the ACL cannot be applied, and symlink targets are rejected on every platform. Covered by `tests/integrations/test_v3_cli.py::test_cli_export_restricts_bundle_with_portable_helper` and `test_cli_export_fails_closed_when_acl_cannot_be_applied`.

Use `--format jsonl` to pipe the exact scope's exportable memories to tools such as `jq`.
Each line is a UTF-8 JSON object with sorted keys, including the scope, content, metadata
and full-precision confidence. Records follow creation time and then ID. An empty
scope produces zero bytes. Blocks, relations and utility data are omitted.

JSONL is unsigned and intended for analysis. Use the default JSON bundle for
`import` or signing. With `--output`, the CLI writes the records to the file
and reports the count on stdout.

```bash
export MNEMOCORE_BUNDLE_KEY="replace-with-strong-secret"
mnemocore export \
  --output backup.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY

# Stream active memories for the exact bound scope as JSONL (zero bytes if empty)
mnemocore --workspace dev export --format jsonl

# Write JSONL atomically to an owner-only file
mnemocore --workspace dev export --format jsonl --output memories.jsonl
```

| Option | Default | Description |
| --- | --- | --- |
| `--format {json,jsonl}` | `json` | Choose a portable JSON bundle or one memory record per line. |
| `--output PATH` | stdout | Write export atomically to `PATH`, owner-only (`0600` on POSIX, current-user ACL on Windows). |
| `--no-blocks` | `false` | Exclude pinned memory blocks from the exported JSON bundle (`--format jsonl` always omits blocks). |
| `--no-utility` | `false` | Exclude utility ledger statistics from the exported JSON bundle (`--format jsonl` always omits utility metadata). |
| `--allow-secrets` | `false` | Permit exporting records flagged by `AdmissionFilter` secret checks. |
| `--signing-key-env VAR` | *(none)* | Environment variable holding an HMAC-SHA256 signing key for JSON bundle authenticity (`--format json` only; rejected with `--format jsonl`). |

### `import`

Verify and atomically import a `mnemocore.portable/1` bundle into the bound scope. By default, imports verify `body_sha256`, enforce exact scope matching, reject any secret-bearing string atomically, and ignore incoming utility ledgers (`trust_ledger=False`).

```bash
mnemocore import backup.json \
  --signing-key-env MNEMOCORE_BUNDLE_KEY \
  --trust-ledger \
  --allow-rescope \
  --json
```

| Option | Default | Description |
| --- | --- | --- |
| `bundle_path` | *(required)* | Path to the portable bundle JSON file. |
| `--trust-ledger` | `false` | Restore utility ledger stats and per-model hiding decisions from the bundle. |
| `--allow-rescope` | `false` | Permit importing a bundle exported from a different `MemoryScope`. |
| `--allow-secrets` | `false` | Accept text that looks like a secret (the counterpart of `export --allow-secrets`). |
| `--signing-key-env VAR` | *(none)* | Environment variable holding the HMAC-SHA256 key required to verify `hmac_sha256`. Also required to restore `read_only` blocks and block ownership. |

Without `--signing-key-env` every imported memory is marked `imported-untrusted` and counts as `external_untrusted`, or as `derived_summary` at most when the bundle says more about it. The mark is shown with the memory in search results, in the recall hook, in the session brief and in compiled context. It changes no score and no order, but it takes some room: a recall hook that is full can show fewer memories, the best ones first. A marked memory is also listed beside an identical one without the mark instead of being folded into it. The text of a pinned block gets the mark as its first line, and its other lines are quoted with `> `. After reading it, set the text again with `mnemocore blocks set LABEL VALUE`, or export with `--no-blocks`. When you move your own memories, sign the export and import with the same key, and nothing is marked.

---

### `adopt`

Copy the memories of an older database file into the one that is in use.

```bash
mnemocore adopt ./mnemocore_v3.db
mnemocore adopt ./memory.db --merge --workspace shop
```

| Option | Default | Description |
| --- | --- | --- |
| `OLD.db` | *(required)* | The file to copy. It is only read, never changed or deleted. |
| `--db PATH` | see [Which database](#which-database) | The database that gets the memories. |
| `--merge` | `false` | When that database already has memories, import the active memories of the named scope. |
| `--allow-secrets` | `false` | With `--merge`, also import text that looks like a secret. |

- **A missing or empty target gets the whole file:** every scope, old values, pinned blocks and the audit journal. The copy is made next to the target, upgraded if it is of an older version, and checked (SQLite's own check, the journal and the content commitments of every scope). Only then is it moved into place.
- **A target with memories is refused unless you add `--merge`.** That imports active memories of one scope, like [`import`](#import) of an unsigned bundle; if the scope has none, it says so and ends with an error. Old values, forgotten and quarantined memories, pinned blocks and other scopes stay behind; the output says how many of each. A memory that was erased from the target does not come back.
- **Merged memories carry the mark `imported-untrusted`**, because the file may come from someone else. What the mark does is described under [`import`](#import). For your own memories without the mark, use a signed [`export`](#export) and [`import`](#import) with the same key *instead of* `--merge`: a memory that is already there is skipped, and keeps its mark. A file that is copied whole gets no marks.

  ```bash
  mnemocore --db ./memory.db export --output mine.json --signing-key-env MNEMOCORE_BUNDLE_KEY
  mnemocore import mine.json --signing-key-env MNEMOCORE_BUNDLE_KEY
  ```
- **A second run changes nothing.** A file that is damaged, was changed outside MnemoCore, or is not a MnemoCore database is refused, and so is a target that belongs to another program. Close the clients that use the target first; if it is in use, the command says so and changes nothing.
- **The old file still holds its text.** Delete it yourself when you no longer need it. SQLite can leave two small files beside it, `-wal` and `-shm`, as it does for every read.

---

## Diagnostics

### `doctor`

Check the environment, the database and the scope, without writing anything.

It starts with the database: its path, what chose it (`--db`, `MNEMOCORE_DB` or the default), and any `./mnemocore_v3.db` or `./memory.db` in this folder that is not used. Those files are named and not opened. A new installation without a database is healthy. A missing file that `--db` or `MNEMOCORE_DB` names is not, because the path is more likely wrong.

If only the full-text index is damaged and the memories match their journal, it names [`repair`](#repair). With `--deep` it also does so when active memories are missing in an index that is otherwise sound. For any other damage it says to restore a backup.

With `--json` the same is in `db_source`, `old_databases`, `fresh_install`, `db_damage`, `db_unreadable` and `index_repairable`. The exit code is `1` if the result is not healthy, and with `--strict` also if there are warnings.

---

## Zero-Daemon Stdio MCP Server

### `setup`

Print what to add to a coding client, so that it starts the MCP server of this installation. Nothing is changed: you run the command, or add the lines, yourself.

```bash
mnemocore setup               # Claude Code, Codex, Cursor and Gemini CLI
mnemocore setup claude-code   # or codex, cursor, gemini
mnemocore --db ./team.db --workspace iris setup codex
```

The lines start Python by its full path, with `-I -m mnemocore`, because Windows can refuse to run the `mnemocore` program, which is not signed. If you started setup with `uvx`, they use `uvx` too. A client often does not see the virtual environment that MnemoCore is installed in, and then cannot start plain `mnemocore`. A database or scope that you name, also with `MNEMOCORE_DB`, is part of the lines. They let the agent save memories (`--allow-write --admission=strict`); leave these two options out and it can only read. With `--json`, only the `command` and `args` of the server are printed.

The [plugins](AGENT_MEMORY_INTEGRATIONS.md#2-plugins) also give the agent matching memories with each prompt. Use a plugin or these lines, not both.

### `mcp`

Launch the pure-stdlib JSON-RPC 2.0 stdio MCP server (`mnemocore-mcp`) directly from `mnemocore`. Read-only by default.

```bash
mnemocore --tenant local --user default --agent default \
  mcp --allow-write --allow-export --model claude-sonnet

# Every stdio flag is forwarded, including the assisted review and admission flags
mnemocore --workspace my-project mcp --admission content \
  --memory-review assisted --review-approved-file approved-ids.txt
```

`mnemocore mcp` keeps the shared scope and `--db` options (`--db`, `--tenant`, `--user`, `--agent`, `--workspace`) and forwards **every other argument unchanged** to the stdio server's own parser, so the stdio server stays the single source of truth for its flags. `mnemocore mcp --help` prints the stdio server's full option list. Other commands still reject unknown flags. Covered by `tests/integrations/test_v3_cli.py::test_cli_mcp_subcommand_forwards_every_stdio_flag`.

A read-only server creates no database. If there is none, it answers as from an empty one, and reads the real one as soon as another program has made it.

The options column of the generated command table above lists the forwarded flags. The most common ones:

| Option | Default | Description |
| --- | --- | --- |
| `--allow-write[=BOOL]` | `false` | Enable write tools (`memory_remember`, `memory_supersede`, `memory_forget`, `memory_quarantine`, `memory_restore`, `memory_revalidate`, `memory_record_outcome`, `memory_block_append`, `memory_block_replace`, `memory_relation_add`, `memory_relation_invalidate`, `memory_relation_supersede`). Takes a value for clients that pass a setting: `true`, `on`, `1`, `yes`, or `false`, `off`, `0`, `no` and empty; anything else is an error. |
| `--allow-export` | `false` | Enable `memory_export`. |
| `--model ID` | *(none)* | Pin caller model ID for per-model utility hiding (`hidden_for`). |
| `--admission MODE` | off | Screen what `memory_remember` and `memory_supersede` save with the `AdmissionFilter` (`content` or `strict`): secrets, dumps and small talk are refused. With `strict`, `memory_remember` also answers with the stored memory instead of storing the same text twice. It also refuses a secret in the reason of a change and in the text added to a memory block. |
| `--memory-review assisted` | off | Expose only the isolated, proposals-only review endpoint (`memory_maintenance_status`, `memory_review_next`, `memory_review_submit`). |
| `--candidate-budget N` | `5000` | Newest active records kept ready in memory for ranking. Older records are looked up in the database, so they are still found. |
| `--language NAME` | `default` | Search profile: `default`, `en`, `nordic`, `sv` or `no`. The last three are the same profile and link Swedish and Norwegian word forms. |
| `--timezone NAME` | *(this computer's)* | Where `today` and dates without a time zone are counted and shown: a name such as `Europe/Stockholm`, `local` or `UTC`. Without the option `MNEMOCORE_TIMEZONE` counts, and then the zone of this computer. See [Time zone](#time-zone). |
| `--tools {core,all}` | `core` | Tools listed to the client. `core`: `memory_search`, `memory_get`, `memory_history`, and with `--allow-write` also `memory_remember`, `memory_supersede`, `memory_forget`, `memory_revalidate`, with `--allow-export` also `memory_export`. `all` adds the tools for operators and integrations, and the options that `core` leaves out of the list. The flag shortens the list and is no access control: an unlisted tool can still be called if the other flags permit it, and an unlisted option is still accepted. |
| `--response-format {full,compact}` | `compact` | What the model gets; `memory_search` can choose for itself. `compact`: text with stored text escaped and marked as data, for searches, `memory_get`, `memory_history`, blocks, the compiled context and exports, and a short receipt for writes. Values at their default are left out. `full`: exact JSON with every field, for programs. |
| `--max-total-chars N` | `4000` | Characters of stored text in one `memory_search` response, shared by its results. Longer texts are cut to the passages that match best. `0`: no limit. |
| `--later-related N` | `2` | Per-question cap (`0` to `5`) on indirect newer-update hints in `later_related` (plus up to one newer direct answer per question, capped at `8` total across multi-part queries), on top of `--max-total-chars` (at most 240 characters each). |
