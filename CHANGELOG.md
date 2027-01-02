# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [9.0.0] - unreleased

One database for every client, plugins that work after installation, shorter answers for the agent, and hints when a stored value may be out of date.

- **Short corrections.** Search can point from a longer record to a later change such as “Rotor 1200 → 1350rpm” when the question and both records share a subject and the original record includes the old measurement. A pointer is a reason to check the source. It does not replace the record.
- **Quieter recall.** In larger stores the prompt hook checks whether the matches support a specific topic before adding context. It still recognizes its previous messages in ongoing sessions. Compact search can print a shared observation date once, keeping each time and the full excerpt.
- **Your memories stay as they are.** The database schema is still version 3, so there is nothing to convert. 8.4.0 can open a database that 9.0 wrote; only erasing needs care, see [Going back to 8.4.0](docs/MIGRATING_TO_9.md#going-back-to-840).
- **How to change over, step by step:** [Migrating to MnemoCore 9](docs/MIGRATING_TO_9.md).
- **Read-only MCP** hides forgotten and quarantined targets from both direct reads and history. Reusing a write key for different content raises a conflict. Cognitive plan writes and their source links commit together on SQLite.
- **Verification and transfers.** `verify` compares records and lifecycle intervals with event replay. `verify --strict` also fails on unanchored memories or blocks. Sign transfers that omit a referenced source. An unsigned relation alone cannot establish system lineage.
- **Bounded context.** The shared context builder respects the active candidate limit (5,000 by default). HTTP storage errors return a generic 503.
- **Search finds as much as in 8.4.0 on LongMemEval-S:** 86.8% R@1, 96.0% R@5 and 76.8% `turn@5` for 500 questions, 0 better and 0 worse. The published MemROI result is from 8.4.0 and was not measured again.

### What breaks, and what to do

**For everyone**

| Change | What to do |
| --- | --- |
| **One database.** Everything uses `--db`, or else the environment variable `MNEMOCORE_DB`, or else `~/.mnemocore/memory.db`. `./mnemocore_v3.db` in the working folder is no longer read, because a cloned repository can bring one. | Run `mnemocore adopt ./mnemocore_v3.db` once, or go on naming your file with `--db`. |
| **New plugins.** They moved to `plugins/`, and no shipped configuration names a database or a scope any more. The old plugins kept a `memory.db` in each project. | Remove the old plugin and install it again. Bring old files along with `mnemocore adopt`. |
| **The plugins for Claude Code, Codex and Gemini CLI add text to your conversation:** matching memories with each prompt and, in Claude Code and Codex, pinned blocks and standing rules when a session starts. | If the agent should decide when to search, use the [MCP entry](README.md#any-mcp-client) instead of the plugin. |
| **A search returns at most 4,000 characters of stored text.** It was 6,000. The first five results still show a passage each. | For the old length, start the server with `--max-total-chars 6000`. |
| **`memory_get` returns about 4,000 characters of a memory at a time.** It was 12,000. | Agents pass `query` to get the parts that answer a question. Programs pass `max_chars: 0` for the whole text. |
| **`today`, `yesterday` and dates without a time zone follow the clock of the computer** in the MCP server, `recall`, `recall-hook` and `compile-context`. The compact MCP answers and the hook show times in that zone and name it. It was UTC. The Python library and the HTTP API still use UTC. | For UTC, use `--timezone UTC` or set `MNEMOCORE_TIMEZONE=UTC`. |
| **An import without a signature marks every memory `imported-untrusted`.** The order of results is the same. The text of a pinned block gets the mark as its first line, and its other lines are quoted with `> `. | Export and import with the same key: `--signing-key-env NAME`. Or set the text of a block again: `mnemocore blocks set LABEL VALUE`. |

**For programs that read the answers of the MCP server**

Start the server with `--response-format full`. The answers are then JSON with every field, as before. These changes remain:

- The two shorter lengths above.
- With `--admission strict`, saving the same thing twice is not an error any more. The answer has the id of the stored memory and `already_stored: true`. Secrets and dumps are still refused with an error.
- `memory_remember` can add `possible_earlier` and `next`.
- `max_chars` of `memory_get` works but is not in the short tool list. If your client checks arguments against the list, start the server with `--tools all`.
- `serverInfo.name` is `mnemocore`. It was `mnemocore-v3`.
- Error texts are new. Numbers, booleans and lists that are sent as text are accepted.

In the default format, `compact`, this is also different:

- `memory_get`, `memory_history`, the memory blocks, the compiled context and the tools that save answer with framed text, without `structuredContent`. Until now only `memory_search` did. `memory_export` is still JSON, but also without `structuredContent`.
- `memory_remember`, `memory_supersede`, `memory_forget`, `memory_revalidate`, `memory_quarantine` and `memory_restore` answer with a short receipt instead of the whole record.
- `memory_search` leaves out more values that are at their default, and writes ids without quotation marks. Each time is written only as finely as sets it apart from the others.

**For scripts that use the command line**

- **Options must be written in full.** `--allow-w` turned on saving, and `export --all` meant `--allow-secrets`. Both are refused now.
- **`mnemocore doctor` ends with exit code 0 when the default database does not exist yet.** It was 1, and still is for a missing file that `--db` or `MNEMOCORE_DB` names. Use `doctor --strict` in a script that must find a database.
- **`mnemocore` without arguments shows where to start and ends with exit code 0.** It was 2.
- **Reading no longer creates a database.** `recall`, `stats`, `compile-context`, `dream` and a server without `--allow-write` answer as from an empty one.
- **`suggest-update` and `doctor --deep` give one reason for a changed value, `different_value`,** instead of `singular_slot_conflict` and `transition_update`. `polarity_inversion` is unchanged.
- **`--version` prints `mnemocore 9.0.0`,** also under the old command names. It began with `mnemocore-v3`.
- **`recall-hook` prints new kinds of lines:** `[all]` with what all shown memories are marked with, `Shown earlier, still stored` with ids, and `timezone=` at the end of the first line.

**For Python programs**

- **`V3StdioMCPServer.call_tool` gives the same new answers.** Open the server with `response_format="full"` and, for the old length of a search, `max_total_chars=6000`.
- **17 experimental names are no longer exported from `mnemocore`.** Import them from `mnemocore.experimental`. They had a `DeprecationWarning`.
- **These names are gone:** `mnemocore.Memory`, `DeterministicHybridRetriever`, `GraphProjection`, `MemoryTier`, `TierProjection`, `rebuild_graph_projection`, `rebuild_tier_projection`, `mnemocore.hybrid.StrategyBoostLevel`, `mnemocore.hybrid.snippets.shared_words` and `ScopedGraphIndex.has_watermark`. See [what to use instead](docs/MIGRATING_TO_9.md#names-that-are-gone).

### Added

**To connect**

- **Plugins** for Claude Code, Codex, Gemini CLI and Cursor. In Claude Code, saving is a setting, `allow_write`. The Gemini CLI and Cursor files follow the documentation of those clients and have not been run in them.
- **The command `mnemocore`,** also as `python -m mnemocore`. `mnemocore-v3` and `mnemocore-cli` still work.
- **`mnemocore setup`** prints the lines that connect Claude Code, Codex, Cursor or Gemini CLI to this installation. It changes nothing. The lines start Python, because Windows can refuse to run the `mnemocore` program, which is not signed.
- **`mnemocore adopt OLD.db`** copies an older database to the place where everything now looks. `--merge` adds the active memories of one scope to a database that is in use. The old file is not changed.
- **`--allow-write` takes `true` or `false`,** for clients that pass a setting. `recall-hook` answers Gemini CLI in the JSON form that it expects.
- **Guides** for the OpenAI Agents SDK and Pydantic AI over MCP. They follow the documentation of those libraries and have not been run.

**To keep values up to date**

- **`possible_earlier`** in the answer of `memory_remember`, and a line from `mnemocore remember`: an older memory that seems to give the same thing another value. It is a hint. It can be wrong or missing, and nothing is replaced by itself.
- **`replacement_id` in `memory_supersede`,** and `mnemocore supersede OLD_ID --replacement-id NEW_ID`, connect an old value with one that is already saved. Both must be active and of the same kind. The connected memory gets a new id; the answer names the one that was passed as `forgotten_id`.

**To find and read**

- **`query` in `memory_get`** returns the passages of a long memory that match, with their positions, up to 3,000 characters.
- **`--timezone NAME`** and the environment variable `MNEMOCORE_TIMEZONE`. `valid_from` of `memory_remember` takes a plain date, which means the start of that day in the time zone of the server.
- **A search says more about itself:** `time_window` names the period that limited it, and `scope_empty` says that nothing is stored yet.
- **A question about a day finds what names it.** `What happens on 2026-11-18?` lists the memories that name that day or month, if the search would otherwise find nothing.
- **Japanese and Chinese** are searched by pairs of characters.
- **Short ids on the command line.** Every command takes the first 8 characters or more of an id, as search prints them. `erase` still needs whole ids.

**To look after the database**

- **`mnemocore repair`** builds a damaged search index again from the memories. It checks the file and the journal first, and changes nothing if they are damaged. The MCP server names it when a save meets a damaged database.
- **`mnemocore doctor`** says which database is used and why, names older files in the folder, and names `repair` when it helps.

**For Python programs**

- **`time_zone`** in `HybridMemoryRuntime`, `SyncHybridMemoryRuntime`, `parse_temporal_query`, `plan_retrieval` and `V3StdioMCPServer.open`. Without it, the library uses UTC.
- **`V3StdioMCPServer.render_compact(tool_name, payload)`** gives the text that stdio sends.
- **`recall_for_prompt()`** is documented. It is what the recall hook runs.

### Changed

- **Shorter answers from a search.** When results share the room, the newest passage that answers comes first. Passages end where a sentence or a line ends, so that `only if` and `except` stay with what they limit. With 176 questions from LongMemEval-S, a search took about 1,200 tokens instead of 1,600, and the first search showed the answer for 78.5% of the questions instead of 81%. With 120 questions about notes from five open-source projects, it showed every part of the answer for as many as in 8.4.0 (99), with 27% fewer tokens.
- **Names are also searched as they are written:** file names, paths, identifiers, versions and ids.
- **The recall hook is silent more often when no memory fits.** On notes from the same five projects, it printed something in 6.8% (17 of 250) of cases where no memory had the answer, against 38% in 8.4.0. It showed 66 of 148 wanted answers, against 55, which can be chance. `memory_search` with the same prompts showed 89, so an agent should still search. The hook now searches every sentence, list item and line of a fenced code block by itself, and leaves out log lines that begin with a time.
- **The recall hook shows a memory once in a session** with Claude Code, and after that only its id. `--no-session-filter` turns this off.
- **Less waiting:** a hook that has nothing to search does not load the search engine, `import mnemocore` loads only what is used, and searches in large stores read less. With 30,000 memories, a search took about a third of the processor time in a local test. The database has no new index.
- **Saving a fact through the MCP server takes longer,** because it looks for an earlier value. In a local test that was 25 to 40 ms of processor time with 5,000 memories and 65 to 80 ms with 20,000.
- **The HTTP API keeps the search index of the latest 8 scopes in memory,** so later searches do not build it again. One scope of 5,000 memories takes about 29 MB. The database stays open for five to six minutes after the last search, and on Windows it cannot be moved or deleted until then. `create_v3_app(max_warm_scopes=0)` turns this off.
- **The server tells the model more:** whether the memory is empty, whether it can save, and how to write a memory that can be found again.
- **Errors say what helps:** which argument was meant, and whether the database is in use, damaged or on a full disk.
- **The Smithery configuration** starts the server with `--admission=strict`. The MCP Registry entry no longer lists `--tenant`, `--user` and `--agent`; they still work.
- **The plugins and examples** give the recall hook 30 seconds instead of 10. The example for Codex prints at most 2,500 characters, as the one for Claude Code does.

### Fixed

- `erase` failed on Windows when the path of the database, or its file name alone, had about 200 characters or more.
- `--admission strict`, and `admit_or_skip` in Python, refused a value that had changed and then changed back.
- `mnemocore doctor` stopped with an error when SQLite removed a temporary file while it was looking.
- A memory with 64 caveats, one of them `imported-untrusted`, stopped the whole import the next time it was moved.
- A question about a day or a month hid memories that name that date but were saved earlier. They must still match the other words of the question, unless nothing else is found.
- `memory_history` showed some characters in another form than they were stored, such as 10² as 102.
- With `--language nordic`, passages missed a word inside a longer one, such as `timeout` in `uploadTimeoutMs`.
- A long text without spaces was cut into pieces of one character.
- Two times in the hour that a clock shows twice in autumn looked the same. They are written with their offset.
- A message that is too large is answered with its own id, and a failure after a completed save no longer looks like a failed save.
- `session-brief` did not show the mark `imported-untrusted`.
- The recall hook failed when another process closed the database at the same moment.
- Sentences also end at 。！？, for passages and for the recall hook.
- `erase` without `--yes` and `onboard` could not open a database on a network share. `onboard` says plainly when the file is damaged or is not a database.
- The error for an unsigned bundle with read-only blocks names `--signing-key-env`. It named a Python argument.
- The source package could pick up copies of the source in nested folders.

### Security

- **Stored text can no longer end its frame early or hide characters** in a compact `memory_get`.
- **One rule keeps stored text from opening the tags that coding clients use,** such as `<\system-reminder>` and tool calls, in every compact answer, in errors, in the recall hook and in `session-brief`. HTML and placeholders stay as they were written.
- **The plugins start Python with `-I`,** so a folder named `mnemocore` in the open project is not loaded in place of the package.
- **A hook that fails no longer blocks the prompt.** The shipped hook commands end with `; exit 0`.
- **An exported file on Windows loses the access that other users had to an existing file,** and this is checked after writing. Where the file system cannot do that, the export fails.
- **`~/.mnemocore` is created for your user only** on Linux and macOS.
- **A pinned block from a bundle without a signature could look like your own rules** in the session brief. It is now marked and quoted.
- **An imported relation can no longer tie a memory that you already had to one in the bundle** with `supersedes` or `derived_from`. Erasing the imported memory with `--cascade` could erase yours too. Such a relation is skipped, also from a signed bundle. A relation whose id or type is free text is refused.
- **Stored text cannot pose as something else in the output of the command line.** `recall`, `get`, `list`, `history` and `blocks list` indent further lines, escape the tags that coding clients use, and show the mark `imported-untrusted`. `--json` has the text as it is stored.
- **`--admission strict` also refuses a secret in the reason of a change** and in the text that is added to a memory block.
- **If you copied the HTTP example from the integrations guide, change it.** Its token was `tenant:user`, which anybody can guess. The guide now uses `StaticTokenScopeAuthorizer` with a secret token for each scope.

## [8.4.0] - 2026-12-30

The schema stays at version 3, runtime dependencies remain empty (`dependencies = []`), and `8.3.0` and `8.4.0` can take turns on the same database.

On LongMemEval-S (`n=500`, `--as-shipped`, `turn` granularity), retrieval is 500/500 identical to `8.3.0` (`86.8%` R@1, `96.0%` R@5, `76.8%` `turn@5`; 0 better, 0 worse). Live MemROI `v9-season1` leaderboard results remain measured on `v8.1.0` (`45.31`); `v8.2.0`–`v8.4.0` have not yet been live-measured on MemROI. Offline search replays are documented in [docs/SEARCH_EVALUATION.md](docs/SEARCH_EVALUATION.md).

### Added

- `mnemocore-v3 doctor --deep` inspects active FTS5 index coverage, duplicate groups, stale derived memories, and bounded potential contradictions (up to 64 recent eligible records of at most 2,048 characters each) in the same read-only snapshot, reporting counts and sample IDs without exposing stored text. Empty scopes skip scanning the full `memory_fts` table.
- `mnemocore-v3 suggest-update` previews a possible correction in the bound scope without writing to SQLite, supporting `--previous-id` for short or ambiguous updates, escaping untrusted preview lines and tags, validating against lone UTF-16 surrogates, and running a single candidate fetch across `fact`, `preference`, and `procedure`.
- Optional local ONNX semantic search flags (`--semantic`, `--semantic-model`, `--semantic-weight`) on `mnemocore-v3 recall` and `mnemocore-mcp` / `mnemocore-v3 mcp` (requires `mnemocore[semantic]`; off by default and operator-configured at startup only).
- `weak_match` signal on MCP `memory_search`, CLI `recall`, and REST `/v3/memories/recall` when automatic abstention is off and lexical evidence is weak across all answering wordings (omitted for semantic searches; results remain visible).
- `V3StdioMCPServer.render_compact_search(payload)` for in-process hosts that want the exact framed compact text emitted by stdio (tolerating `None` result/hint groups).
- Source-revision staleness fields (`source_revised_since_derivation`, `stale_source_ids`, `unavailable_source_ids`, `eligibility_changed_since_review`) on REST `/v3/memories/recall` and `/v3/memories/{memory_id}`.
- Offline search evaluation scripts and documentation: `docs/SEARCH_EVALUATION.md`, `benchmarks/memroi_search_replay.py`, `benchmarks/swedish_search_eval.py`, `benchmarks/zero_overlap.jsonl`, and `benchmarks/zero_overlap_replay.py`.

### Changed

- **`later_related` / `find_later()` precision and coverage:** rejects competing-attribute field collisions structurally without hardcoded word lists, detects implicit typed-value slot and corpus-derived categorical updates, splits sentences without breaking common abbreviations (`t.ex.`, `bl.a.`, `kl.`, `e.g.`, `i.e.`, `etc.`) or dotted identifiers (`v2.4.1`), checks overflow matches beyond `candidate_budget`, caps per-call split queries (`_MAX_ACTIVE_QUERIES = 16`), and allows up to `--later-related` indirect hints plus one newer direct answer per question (capped at `8` total across multi-part queries).
- **`recall-hook` output and multi-question splitting:** prints framed compact plain-text lines (`[1]`, `[L1->1]`, matching compact `memory_search`) and splits multi-question prompts with the same abbreviation-aware sentence splitter, merging per-question hits fairly.
- **Snippet passage selection (`share_passages`):** prefers distinct passages before repeating identical excerpts while keeping guaranteed top hits, recording seen passages only when actually accepted into the budget and tracking remaining budget in O(1).
- **Deterministic tie-breaking:** orders tied lexical, full-text, semantic pre-screen, and `pack_context()` candidates by stable content before random memory IDs.
- **Non-blocking routine WAL truncation:** routine writes attempt `PRAGMA wal_checkpoint(TRUNCATE)` with `busy_timeout=0` and retry on the next write instead of blocking on pinned readers; physical `erase()` keeps its mandatory strict checkpoints.
- **CI and release workflows:** pre-cache `tiktoken` `cl100k_base` before running offline tests.

### Fixed

- **Same-tick `restore` / `recall` / `explain` race:** `snapshot_timeline_query()` reads the latest committed open lifecycle interval when `known_at` is omitted, preventing stale reads when two writes share one wall-clock tick on Windows while strictly preserving explicit `known_at` and valid-time boundaries.
- **`session-brief` snapshot parity and speed:** native SQLite reads now run in one snapshot, exclude future and expired records even with `--include-all`, use `_legacy_compatible_timestamp_sql` for legacy 20-char UTC timestamps, fail closed on scope mismatch, and reduced median latency at 10,000 unrelated observations from 153.52 ms to 7.33 ms in local runs.
- Deterministic clock handling in coarse-clock Windows tests (`test_recall_completeness.py`, `test_sqlite_store.py`).

## [8.3.0] - 2026-12-29

The schema stays at version 3, and `8.2.0` and this version can take turns on the same database.

On LongMemEval-S, with the settings of the MCP server and the CLI and records as old as their sessions, the turn that holds the answer is among the first five for 76.8% of 500 questions; with 8.2.0 it was 75.0%.

### Added

- `mnemocore-v3 session-brief` prints the pinned blocks and the standing rules (preferences, decisions, procedures) for a `SessionStart` hook, and `--include-all` the other memories too. It only reads. An example is in `integrations/claude_code/session-brief-hook.example.json`.
- `mnemocore-v3 doctor` checks Python, SQLite, the schema, the audit chain, the content commitments and the database file itself. It exits with `1` when something is wrong and changes nothing. A single wrong byte inside a stored text can go unnoticed.
- `mnemocore-v3 list` shows the memories of a scope page by page.
- `--workspace auto` names the workspace after the git repository, the same for subfolders and linked worktrees. Outside a repository it is an error. `mnemocore-mcp` takes it as well; until now both used the word itself as the name.
- `mnemocore-v3 remember` takes `--source` and `--keyword`.
- `memory_history` and `mnemocore-v3 history` show the earlier and later values of a memory, at most 20: always the newest, and otherwise the ones closest to the memory asked for. `older_omitted` says how many are left out and where. The text of a value that was forgotten, quarantined or erased is left out.
- `supersede`, `forget` and `quarantine` name the active memories that were derived from the changed value or an earlier one.
- MCP tools accept the first 8 or more characters of an ID when they fit only one memory in the scope.

### Changed

- **Age counts more evenly.** An observation fell to 90% of its score in two days, and from there age made no difference. It now approaches 90%: 95% after 30 days, 91% after 90. The half-life of an observation is 30 days instead of 14.
- **A question in the plural finds the singular and the other way round** in English: "databases" and "database", "policies" and "policy". An exact match still counts for more.
- **`recall-hook` shows less.** A memory has to share words with the prompt that are rare enough in the database, and the default for `--max-chars` is `2500` instead of `8000`. It also finds memories by their `recall_keywords`, and shows up to two newer memories on the same subject as one that it shows.
- A compact `memory_search` over MCP is shorter: short IDs, dates without a time of day where that is unambiguous, and no scores. `valid_from` and `valid_to` keep their time of day, because the date in UTC can be the day before.
- The core MCP tool list has shorter descriptions and leaves out four operator options of `memory_search`, which are still accepted. A client that checks arguments against the listed schema needs `--tools all` to use them. With `--allow-write` the list includes `memory_revalidate`.
- `SCORING_VERSION` is `hybrid-lexical-binary-hdv-v3`.

### Faster

- At 5,000 memories a dated search was 6 to 16 times faster in our runs, and `recall()` in the Python library about twice as fast.

## [8.2.0] - 2026-12-26

Temporal search, concurrency, Unicode, erasure, and context-packing hardening release. LongMemEval-S retrieval parity is verified identical to `8.1.0` across all 500 questions (`--as-shipped`, turn granularity: `86.0%` R@1, `95.0%` R@5, `75.0%` turn@5, 0 better / 0 worse). Live MemROI `v9-season1` results remain measured on `v8.0.0` (`40.27`); `v8.2.0` has not yet been live-measured on MemROI.

### Added

- Temporal search recognizes Swedish words for today, yesterday and the previous calendar week (UTC).

### Changed

- MCP search now applies the primary question's period to undated reformulations. Explicit dates keep their own periods. Python callers can opt in with `inherit_primary_period=True` on `recall_multi_query`.
- When a search falls back to all dates, `later_related` excludes changes whose dates rule out the requested period. A fallback involving several distinct time windows omits these hints.
- `sedan`, `sen`, `efter`, `före`, `innan`, `till`, `fram till` and `till och med` before a period now bound it. "före idag" used to search today.
- REST `supersede` accepts the kind of the memory it replaces. It said that only facts can be superseded, which stopped being true in 8.1.0.

### Fixed

Search:

- **A correction made ahead of time hid the value that still holds.** After `supersede(..., effective_at=<next week>)` a search gave next week's value as today's, the prompt-cache context of `compile-context` listed only next week's value, and the Python `compile_context()` gave neither. The old value now answers until the new one takes effect.
- **"yesterday and today" searched only yesterday,** and "from March 2026 to May 2026" only March. Whole periods that follow each other now count as one, and a range covers what lies between its ends.
- `förra veckan` now sets `valid_at` to the end of the previous week; overlapping periods joined by punctuation or conjunctions merge without dropping earlier days and advance `valid_at`; mixed ISO/relative and reversed ranges preserve both endpoints; and dangling conjunctions between stripped temporal spans no longer trigger fallback search.
- German `ß`/`ẞ` now folds to `ss` in default FTS5 indexing (`ScopedFTSIndex`), and arrival tie-breaking avoids Windows pre-1970 `.timestamp()` errors.
- Core `AgentMemory.recall()` now NFC-normalizes queries so macOS NFD accents (e.g. `Göteborg`, `Ångström`, `går`) match cleanly.
- Interval-overlap deduplication, concurrent refresh, and future-correction hardening.
- Among equal matches, a search kept those with the lowest random ids. It now keeps the newest. Indexes saved by `persist_projections=True` are built again once.
- A search for one `kind` could miss matches, because records of other kinds took places in the candidate list.
- Letters written with separate accents, as macOS file names have them, did not match the same letters in one piece ("igår", "Zoë").
- `recall_multi_query()` with a `limit` above 100 raised an error.
- A search that ran beside a `supersede()` could miss both the old and the new value until the next write.
- A dated search with several wordings builds one index for their common period instead of one each.

Context:

- **Packing took a correction for a copy.** "port 5432" and "port 6432", or "is allowed" and "is not allowed", were alike enough for one of them to be left out. Texts now count as copies only if their numbers and negations agree and one of them has all words of the other, in the same order.
- One record longer than the observation budget emptied the whole log of `compile-context`.
- A supersession chain of about 1,000 changes made `recall()`, `explain()` and `compile_context()` fail with "too deep".

Storage:

- **Erasing a memory left the reason why a relation to it had ended**, which is free text and can be about the erased memory. That text is now erased as well.
- A bundle with a relation from a value written by `supersede()`, or with a block that holds only white space, could not be imported. After the import of a relation, `explain()` and `recall()` could report corruption.
- With admission on, a repeated request with the same `idempotency_key` was turned down as a duplicate of itself. It gets its memory back.
- Admission turned down a fact as a duplicate of one that has expired or is not valid yet.
- `remember_derived()` failed when its sources had more than 64 caveats together. Those of the summary itself are kept, and one line says how many of the sources' were left out.
- `recall()` in the Python library did not find words with "ß".

Interfaces:

- MCP relation tools answered odd arguments with an internal error, as did a number too large for a float in any tool.
- The MCP server refused the first message of clients that send a byte order mark.
- `quarantine`, `restore`, `revalidate`, `trace-downstream`, `relation`, `blocks list` and `blocks append` created an empty database when `--db` was mistyped.
- `onboard --apply` reported seed facts as written that somebody had forgotten or replaced since. They stay as they are, and the receipt says so.
- REST answered metadata keys with broken Unicode with status 500, now 422.
- `pre_compaction_flush()` stored one memory per character when given one string instead of a list. It now refuses.
- `run_dream()` accepted proposals that changed a name with a value in it, such as RS256 to HS256.

### Faster

- `memory_stats` and `mnemocore-v3 stats` count in the database: 2 ms instead of 300 ms at 5,000 records.
- `compile-context` checks the sources only of the records it shows, and per-model hiding asks the database once instead of once per record.
- Revision checks no longer read the whole scope: 10 ms instead of 72 ms at 20,000 records.

## [8.1.0] - 2026-12-25

Production memory release consolidating the repaired search defaults (after `v8.0.0`), the `v8.0.0` MemROI benchmark and onboarding documentation (#93), recall-hook/framing hardening (#94), and five targeted production fixes. Note: live MemROI `v9-season1` results remain measured on `v8.0.0` (`40.27` Index, `#2/17` `k=1`, `#5/17` `k=10`); `v8.1.0` has not yet been live-measured on MemROI.

On LongMemEval-S, with the settings of the MCP server and the CLI and records as old as their sessions, the turn that holds the answer is among the first five for 75.0% of 500 questions, 30 of which have no answer; with 8.0.0 it was 68.6% (40 questions better, 8 worse). See [PERFORMANCE.md](docs/PERFORMANCE.md#with-the-settings-that-ship). Retrieval only, not QA accuracy.

### Changed

- **Age no longer hides old answers.** An observation lost half its score in two weeks and 70% in under four, so an exact answer from last month ranked below loose matches from yesterday. The oldest record now keeps 90%: `DecayConfig.kind_aware(min_factor=0.9)`, was `0.3`. An observation gets there in two days and a fact in two weeks; between records older than that, age only decides when their scores are equal. A newer value that matches less well therefore ranks below the older one more often: on 70 questions about a changed value, the new one is among the first five for 84.3% (67.1% in 8.0.0), but above the old one for 57.1% (68.6%). Read `observed_at` when results disagree. Python callers get the old settings with `min_factor=0.3` and `enable_ppr=True`. This applies to MCP, the CLI, REST and `compile-context`.
- **The graph step is off by default.** `HybridMemoryRuntime` and `SyncHybridMemoryRuntime` take `enable_ppr=False`, was `True`. With age repaired it improved no measure on LongMemEval-S beyond chance, it put the right turn first less often, and it took half the time of the first search ([figures](docs/PERFORMANCE.md#with-the-settings-that-ship)). `enable_ppr=True` turns it on in Python; it can find a linking record that shares no word with the question. Questions with two or more names, or with words such as "why" or "how", used to report the intent `associative_multihop`. They now report `exact_lookup`, or `temporal` if they name a period.
- **With `abstention` switched on, more searches come back empty:** 36 of 470 LongMemEval-S questions that have an answer (20 in 8.0.0), and 5 of 30 that have none (2 in 8.0.0). The graph step used to soften that check. Abstention itself is still off by default.
- **The MCP server no longer writes `<db>.hybrid.db`**, because that file holds the graph and the vectors of an embedder, and the server uses neither. One that is there from an earlier version can be deleted; `erase()` still cleans it.
- **A compact `memory_search` over MCP no longer has `structuredContent`.** Some clients, Claude Code and Codex among them, show the model that field and drop the text beside it, and with it the frame and the neutralized delimiters that mark stored text as data. Programs that read the field ask for `response_format: "full"`, or start the server with `--response-format full`; that answer is unchanged, and so are all other tools.
- **Supersession now supports all memory kinds except `episode`, and `forget()` accepts `superseded` memories.** `supersede()` preserves the source record's `kind` across `fact`, `observation`, `preference`, `decision`, `procedure`, and `summary` (only `episode` remains immutable). `forget()` now soft-forgets `superseded` records cleanly while keeping hash-chain, lifecycle, and `rebuild()` invariants intact (`contradicted` still raises `MemoryConflictError`). `mnemocore-v3 forget` text output now states clearly that stored text remains in SQLite and points to `mnemocore-v3 erase`. **Do not go back to 8.0.0 on the same database after using this:** where 8.1.0 superseded anything but a fact, `recall()` and `rebuild()` of the 8.0.0 Python library raise `StorageError`, and where it forgot a superseded record, `rebuild()` does.
- **Server-enforced `max_total_chars` caller ceiling (`12,000`) on MCP `memory_search`.** When the server runs with a bounded budget `<= 12,000` (including the default `6,000`), caller requests above `12,000` or `0` (unlimited) are clamped to `12,000` with `max_total_chars_clamped: true` and `requested_max_total_chars` emitted only when clamped. Explicit operator `--max-total-chars 0` or values above `12,000` remain authoritative.

### Added

- **`mnemocore-v3 erase` CLI command (dry-run by default).** Exposes physical erasure (`AgentMemory.erase()`, including `<db>.hybrid.db` sidecar scrubbing) with `--dry-run` (default when `--yes` is omitted), `--yes` / `-y`, `--cascade`, and `--erase-blocks`.
- **Optional `source_ids` on MCP `memory_remember`.** Routes derived writes through `remember_derived()` (exact-scope, monotonic `EXTERNAL_UNTRUSTED` provenance, strict admission secret/dedup checks) so `source_revision` staleness warnings work end-to-end via MCP. Cannot be combined with `valid_from` or `valid_to`.
- **`ImportReport.skipped_erased`.** Tracks bundle entries skipped because their IDs were tombstoned by physical erasure in the destination scope's `audit_journal`.
- `benchmarks/longmemeval_retrieval.py --as-shipped` searches with the settings of the MCP server and the CLI, among records of their real age. The other runs leave ranking by age out and could not show what it did.
- `recall_with_plan()` and `recall_multi_query()` take `drop_empty_time_window`, and their response says `time_window_dropped`.

### Fixed

- **Bundle import no longer resurrects erased memories.** `import_bundle()` checks `audit_journal` `erased` tombstones for the destination exact scope, skips matching memory IDs (counting them in `skipped_erased` and recording `skipped_erased` in the `bundle_imported` journal payload), and skips relations and utility rows referencing them. Existing `forgotten` and `superseded` rows continue to be skipped without overwrite.
- **"today" or "last week" no longer empties an answer.** A period in the question limits the search to it, so "what is the database port today" found nothing when the port was saved as an observation last month. If nothing at all is found in the period, all dates are now searched for the other words of the question, and the answer says so: `time_window` in a compact `memory_search`, `observability.time_window_dropped` in a full one, `time_window_dropped` in REST and `--json`, a line on `stderr` in the CLI. With `queries`, all of them have to come back empty. Records whose own dates say that they did not hold in the period stay out of the results. In Python this is off unless you ask for it, and `compile-context` keeps the strict period. Two limits remain: a loose match inside the period hides a better one outside it, and a question about a period alone ("what did we do today") finds nothing, or a loose match from another date.
- **A record found through the graph now ages like any other.** Its score was added without the reduction that direct hits had, so after a few weeks a neighbour could rank above the record it was found from.
- **The README set up a memory that stayed empty.** Its command started a read-only server on a new database, in whichever folder the client was opened. It now shows one that can save, with one fixed place for the database. The server and recall-hook examples in `integrations/` use the same place, so a hook finds what the server saved.
- **Recall-hook metadata retention, rendering, error reporting, and tag escaping.** `recall_hook.render()` now elides verbose lists/dicts only when non-content overhead pushes the output past `max_chars`, instead of eagerly stripping metadata above `max_chars * 0.125`. When elision does occur, `_without_long_lists()` retains `metadata.provenance.source_trust`, capped `caveats`, and a capped preview (or count) for non-empty `stale_source_ids` and `unavailable_source_ids`. `render()` now includes kept `later_related` items in `bare` size accounting and handles `content=None` cleanly without raising `TypeError`. `is_ready()` now propagates `SQLITE_BUSY`, `SQLITE_LOCKED`, `SQLITE_PERM`, `SQLITE_READONLY`, `SQLITE_CANTOPEN`, and WAL shared-memory `SQLITE_IOERR_SHM*` errors (and matching messages) instead of reporting them as *"not a current MnemoCore database"*, and `mnemocore-v3 recall-hook` surfaces the actual `OperationalError` while remaining strictly read-only. `_TAG_START` now catches `<|/` closers, digits, whitespace, underscore, and `<||>` variants as well as `<instructions>`, `<prompt>`, `<reminder>`, `<command>`, `<role>`, `<function>`, and `<parameters>` tags.
- **MCP search framing and non-finite float safety.** `v3_stdio._CHEVRON_RE` now covers the remaining NFKD `<`-equivalents (`U+2329`, `U+FE3D`, `U+FE3F`), `_LOOKS_LIKE` adds `⫷`/`⫸`, `⪡`/`⪢`, `⧼`/`⧽`, and `ᐸ`/`ᐳ`, and `_FRAME_CLOSE_RE` neutralizes `TAG\n>>`, `a<b>>>`, `a>b>>`, and suffix tails longer than 64 characters in linear time. `render_search_text()` now formats `NaN`, `Infinity`, and `-Infinity` as valid JSON strings instead of raising `ValueError`.
- **CLI terminal normalization.** `_terminal_safe()` now normalizes Unicode `Zl`/`Zp` separators (`U+2028`, `U+2029`) to `\n`.
- **Snippet edge cases.** `excerpt_terms()` now guards `max_chars <= 2 * len(ELLIPSIS)` (and clamps passage count for tiny budgets) so values like `max_chars=1` never return `text[0:-1]`. `_rank_weights()` now rejects `bool` values in `scores` with `TypeError` instead of coercing them to `0.0`/`1.0`.
- **`HybridMemoryRuntime.find_later()` abstention check.** `find_later()` now checks `response.abstained` directly so abstained responses never yield `later_related` pointers even if `results` is non-empty.

## [8.0.0] - 2026-12-24

**Christmas Edition** — Major release updating MCP server defaults for dense, frame-protected recall. The package version is `8.0.0`.

The defaults of the MCP server change, so this is a major release (8.0.0). `--tools all --response-format full --max-total-chars 0 --later-related 0` brings back whole texts, every field and the whole tool list; `max_chars: 0` returns whole texts from `memory_get`. The CLI, REST and the database are not affected. In the Python API the order and the fused scores of `recall_multi_query()` results change.

### Changed

- **Breaking: `memory_search` answers are short by default.** They held every matched text whole, so one search could cost a model more than 50,000 tokens. The stored text of one response is now limited to 6,000 characters (default `max_total_chars=6_000`), shared by its results: long texts are cut to the passages that match best, never inside a number or word of up to 64 characters (unless no safe boundary exists within 64 characters), and say so with `content_length`. With `response_format="compact"`, the first five results always show a passage within the budget; `response_format="full"` reserves a minimum passage for every matched result (`guarantee_top=None`), so responses with many hits can exceed `max_total_chars`. The default was validated on independent LongMemEval data (170+170 questions): with a 6,000-character budget and the first five results always showing a passage, 93.5% of answers are visible in whole conversations and 85.8% in individual messages, vs 94.1% / 85.8% at 8,000 — 8,000 adds only 0.6 percentage points. `later_related`, below, can add up to 480. When a search asks several things in `queries`, each gets room. If everything fits, nothing is cut.
- **Breaking: compact response format.** Values at their default, component scores, metadata other than provenance and repeated trust tags are left out. Every deviation is still there: a superseded status, a lower confidence, changed or unavailable sources. `response_format: "full"` or `--response-format full` has every field.
- **Breaking: compact `memory_search` returns plain text, not JSON.** The text content of a compact search response is now rendered by `render_search_text()` as plain text inside `<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>` / `<<<END_UNTRUSTED_STORED_CONTENT>>>` frames, with every content line indented two spaces and spoofed frames neutralized so stored text cannot spoof headers or close the frame. Original characters are preserved (e.g. `"10²"` stays `"10²"`). The plain-text answer is not loss-free, but `structuredContent` and `response_format="full"` remain exact JSON objects as before.
- **Breaking: the server lists the tools a model needs.** `memory_search`, `memory_get`, `memory_history`, and with `--allow-write` also `memory_remember`, `memory_supersede` and `memory_forget`. The other definitions were sent with every request of a client that never used them. `--tools all` lists them; programs can call them either way.
- **Breaking: `memory_get` returns long texts in parts** of up to 12,000 characters, with `next_offset` to read on.
- **Breaking: `max_chars` in `memory_search` keeps the passages around the match.** It used to keep the first characters of a text, whether or not they had to do with the question.
- Shorter tool descriptions.
- **Faster first search with long memories.** Vectors are computed at the first search of a process; for 155 source files that search now takes about 2.7 s instead of 4.3 s. The vectors are the same, bit for bit.
- **Searches with `queries` rank differently.** The lists were merged with a constant meant for lists of a thousand, which made places 1 and 20 nearly equal: a record that was middling for every query came before the best answer to one of them. That hid answers when one search asked for several things, or when only one wording matched. See [PERFORMANCE.md](docs/PERFORMANCE.md#merging-several-queries). Searches without `queries` are unchanged.
- **Experimental retriever and projections removal deferred to `v8.1`.** `DeterministicHybridRetriever`, `MemoryTier`, `TierProjection`, `GraphProjection`, `rebuild_tier_projection`, and `rebuild_graph_projection` remain in `mnemocore.experimental` (classified `remove`) for `v8.0.0`; no Python code was deleted.

### Added

- **`later_related` in `memory_search`, selected per sub-query.** When a value was changed several times within hours, the last change is often a short note that ranks below older, longer texts. The response now points to up to two newer memories that reuse the words around the value shown. When a search asks several things in `queries`, each sub-query selects its own anchor independently (fair level-wise merge, deduplicated, newest first), so a higher-IDF sub-query cannot mask updates for another. **If any question in the search is dated, no references are given at all** — this simple rule prevents future-dated records from leaking across sub-queries. Results and ranking are unchanged. It is found by shared words, so its absence proves nothing. `HybridMemoryRuntime.find_later()` offers the same in Python.
- **`omitted_tail` in compact `memory_search`.** When the character budget empties tail hits completely, they are omitted from `results` and the response reports `omitted_tail` with the count. Omission is fail-closed: only hits whose keys are a subset of the neutral allowlist `_SAFE_OMIT_HIT_KEYS` (id, kind, observed_at, valid_from, created_at, score, content, content_length, content_truncated) and that carry `content_truncated` or `content_length` can be omitted. Any warning, revision flag, quarantine, provenance, confidence, expiry, `later_related` target, or future unknown key keeps the hit in the response.
- **Automatic recall, off by default.** `mnemocore-v3 recall-hook` searches for the prompt a user just sent and gives the model the matches before it starts, in clients that run a command for each prompt. It only reads, never stops a prompt, says nothing when no memory matches, and keeps its whole output within `--max-chars` (default 8,000). An older MnemoCore does not know the command, and the client then rejects every prompt, so upgrade before you add it. Example configurations for Claude Code and Codex are in `integrations/`.
- `benchmarks/changed_values_eval.py` measures how often a search shows or points to the latest of several changes, and `benchmarks/compact_search_eval.py` what a shortened text retains.

### Fixed

- **Snippet extraction hardened.** `share_passages()` no longer raises `ZeroDivisionError` on empty input or loops forever when the budget is smaller than the joint header. Indian two-part vowel marks (e.g. Bengali `ো`) are handled via `_is_combining_mark()`. Numbers in groups of up to five 3-digit groups (e.g. `1 250 000`) are kept whole whenever a safe boundary exists within 64 characters (falling back to a structural break or the character cap when none exists). Optional `scores` with `inf`, `nan`, negatives, zeros and `bool` produce no errors. Character folding is now linear instead of quadratic for certain long words.
- **Recall-hook hardened.** `is_ready()` delegates read-only checking to `schema._is_up_to_date()` and changed zero bytes across 1,749 damaged or unusual databases. `_names_the_hook(["recall hook"])` returns `1` (not `2`). `stdin` reading is bounded. `_TAG_START` is hardened against more variants including `<|…`, `invoke`, and mixed ASCII + fullwidth tags. A locked database reports "database is locked". The redundant `score` field was removed and `_HEADING` shortened. The JSONL contract is preserved.
- **Stored text could stall the escaping of untrusted content.** A memory with a delimiter cut short by a long run of blanks, with thousands of unclosed `<memory_block` tags, or with thousands of accents on one letter, took time that grew with the square of its length: seconds to minutes for 100,000 characters. It now grows in proportion. Fillers and reserved characters that show nothing are removed as well, so they cannot split a delimiter.
- **Opening an up-to-date database no longer writes to it.** Every start of the CLI or the MCP server changed two bytes of the file. The schema is still validated in full. The first start after `erase()` still sets the journal mode, and MnemoCore processes still take turns on one database.
- **Nordic search finds letters written with a separate mark.** `möte` typed on a system that stores `o` and the dots as two characters was split into two words. A saved Nordic index is built again once.
- **`~` in `--db`.** The CLI looked for a directory of that name when it checked whether the database exists.

## [7.5.0] - 2026-12-22

### Added

- **Corrections from every surface.** A changed fact could only be replaced from Python; over MCP, the CLI and REST an agent had to store a second, conflicting fact. New: MCP tool `memory_supersede`, CLI commands `supersede`, `get` and `forget`, and `POST /v3/memories/{id}/supersede`. The replaced fact stays in the history. `memory_remember` and `remember` also accept `valid_from` / `valid_to`.
- **MCP tool annotations and server instructions.** Clients can tell read tools from write tools, and the server says once when to search, store and supersede. Protocol `2025-11-25` is supported.
- **Swedish and Norwegian search can be switched on.** The Nordic profile existed only inside `ScopedFTSIndex` and no surface could use it. `--language nordic` on `mnemocore-v3 recall`, `compile-context` and `mnemocore-mcp`, and `language="nordic"` on the hybrid runtimes and `create_v3_app`, make `bokning` find `bokningarna` and `nycklar` find `nyckeln`. The default is unchanged, and so is the database.

### Changed

- An MCP client that asks for an unknown protocol version is offered the newest supported one, as the specification asks, instead of the oldest.

### Fixed

- **Memories beyond the candidate budget are found again.** `HybridMemoryRuntime`, and with it CLI `recall` and MCP `memory_search`, kept only the newest `candidate_budget` records (default 5,000) in its warm pool. In a larger scope every older memory was silently unreachable: the answer was "No matching memories found", although core `AgentMemory.recall()` found it. When a scope holds more records than the pool, the whole scope is now also searched through the canonical FTS table and the recall keywords, and the matches are ranked together with the pool. Results within the budget are unchanged. `RetrievalObservability` gains `pool_truncated` and `overflow_count`; `candidate_count` still counts the warm pool only. The test `test_recall_candidate_budget_bounds_paged_scan` had pinned the old behaviour (it asserted that the best match was *not* returned) and was replaced by `test_candidate_budget_bounds_the_pool_without_hiding_older_matches`.
- **Core `recall()` no longer matches on English stopwords** when the query has other words. "What is the capital of France?" used to return every note containing "what", "is" or "the". A query made only of stopwords is still searched as before.
- **Lifecycle lookups use the `memory_id` index.** The query planner chose the `(scope_key, status)` index and scanned every active row in the scope per record in `get()` of a superseded memory, `list(status=SUPERSEDED)`, `supersede()`, `forget()`, `quarantine()` and `restore()`. `list()` now sorts ids instead of full rows. No schema or index change.
- **Admission no longer rejects corrections as duplicates.** With `--admission strict`, "Logs are kept for 90 days" was refused as a `near_duplicate` of "... 30 days" (vector similarity 0.91), so the outdated value stayed active. A near-duplicate must now also use the same words in the same order; numbers, names, negations, signs, units and protocols such as `http` / `https` all count as differences.
- **Admission recognises common credential formats** it used to let through: `DB_PASSWORD=...`, `JWT_SECRET=...`, `dbPassword: ...`, `{"password": "..."}`, `secret: ...`, "the password is ...", "the token is ...", hyphenated values starting with prose words, and the Swedish, Norwegian and Danish words for password.
- **Admission no longer mistakes ordinary text for secrets.** Class names, file paths, `PWD=/path` shell notes, prose instructions after `Password:` / `Lösenord:`, image tags, ISO timestamps, commit ids next to the word "API", long Nordic compounds and branch names such as `feature/task-queue-retry-with-backoff` were rejected, and one such memory made `export_bundle()` fail for the whole scope. On 140 bullet points from this repository's docs, 51 were blocked before and none now. Detection of random keys was measured before and after: unchanged at 100% for base62 and base64 keys, 98% (was 100%) for 24-character keys made only of letters.
- **Experimental contradiction detection** no longer treats settings of different environments as a conflict, so `auto_supersede` cannot replace a staging fact with a production one. A move between environments ("moved from staging to production", "promoted from staging to prod-eu-1", "moved from staging to the production cluster", or a move following another transition in the same note) still replaces the old fact.
- **`memory_verify` over MCP and stored content.** It checked only the journal chain, so content edited directly in the database passed. It now also re-checks the content commitments; `valid` is true only when both hold, and `chain_valid` / `commitments` give the parts.
- **CLI output on Windows.** Piped output used the ANSI code page: `remember` with an emoji or an arrow failed after the memory had been written, and exports were not the documented UTF-8. `import` and `onboard --answers` also accept a byte order mark.
- **One ranking on every surface.** Only the MCP server applied kind-aware decay, so the CLI and REST could order the same hits differently. All three apply it now.
- **MCP server crashes.** A lone surrogate in a request id or an argument name, or an integer above 4,300 digits, stopped the server.
- **Mistyped paths and parameters.** `export`, `history`, `get`, `forget` and `supersede` no longer create a database at a mistyped `--db`; `recall`, `stats`, `compile-context` and `dream` say on stderr when they start an empty one. REST `GET` and `DELETE` refuse unknown query parameters instead of using a wider scope.
- **Cache-stable context on large scopes.** Compiling read the history of every active record one at a time; it now reads the quarantine entries it needs in one query.
- **Assisted-review templates.** The Claude Code and Codex examples ran as agent `memory-reviewer`, whose exact scope holds no notes. They now use the writing agent's ID.
- **Strict admission names the duplicate.** A refused duplicate write now includes the ID of the memory it repeats.
- **`erase()` on Windows with the database open elsewhere.** Any other process holding the file, such as a running MCP server, made every erasure fail, and with a hybrid sidecar open the call failed after the main database had already been rewritten. The rewrite is now written into the open file in one transaction, and the sidecar is scrubbed first.
- **Leftovers of a killed `erase()`.** A temporary copy holding the text to be erased could stay on disk for good. The next open or erase removes it.
- **Stalls with several writers on Windows.** The database lock was retried once per second, so a writer could wait up to ten seconds while others kept writing. It is now polled every 1-30 ms.
- **Bundles give back what was exported.** Metadata numbers were rounded to three decimals; numbers above 9e12 and strings over 100,000 characters made the whole export fail; signed bundles lost block ownership; and `export --allow-secrets` had no counterpart (`import --allow-secrets`, `import_bundle(allow_secrets=True)`). Older releases read the new decimal form as a small mapping, and only for numbers they would have rounded or refused.
- **Imported times in the future.** A bundle could carry a memory whose `updated_at` lay so far ahead that it could be neither forgotten nor quarantined. Creation and update times are now capped at the time of the import.
- **`rebuild()` after the clock was set back.** An imported memory that was then changed under an earlier clock made the history impossible to replay. Events now always follow the latest change to the same memory.
- **`rebuild()` with many forgotten memories.** It scanned the search index once per forgotten, superseded or quarantined memory; it now reads it once.
- **Relations.** Superseding a relation that had an end date no longer makes the replacement open-ended, and the `reason` given when invalidating a relation is stored in its event.
- **Lone surrogates** in ids and text raise `ValidationError` instead of `UnicodeEncodeError`.
- **Time phrases.** "before March 2026", "since yesterday", "until Q1 2026" and similar were read as the period itself; "before March 2026" returned March. The word in front now decides which side is meant.
- **"Last week" includes its whole first day.** "last week", "past month", "last 7 days" and similar counted back from the minute of the question, so a question asked in the evening missed what was observed earlier on the first day. These periods now start at midnight UTC.
- **Dates that are not times.** `anthropic-version 2023-06-01` or a dated file name hid every memory from other days. A date now filters only after a word such as "on", "since", "before" or "between"; otherwise it is a search term.
- **"between 2026-03-15 08:00 and 2026-03-15"** covered the hours before 08:00 instead of the hours after.
- **The recall part of a compiled context keeps its budget.** Only the memory text was counted, not the id, score and trust shown with it, so a 1,000-token budget gave up to 2,200 tokens. The best hit is now always included when it fits; `pack_context(keep_top_hit=True)` offers the same.
- **Time-bounded multi-hop recall is faster.** The graph over superseded memories was rebuilt for every query; it is now built once per change.
- **The same ranking in every process.** For entities shared by many memories, the graph depended on Python's per-process string hashing.
- **Random ids no longer decide the ranking.** The graph keeps at most eight links per memory, and between equally strong links the random memory id chose. Two databases with the same memories could therefore rank them differently. The oldest link is now kept, and among hits with the same score the newest memory comes first. Links already saved in a hybrid sidecar stay until something stronger replaces them.
- **A failed write to the hybrid sidecar** (a locked file, for example) was recorded as saved, and the gap survived restarts. The next write now sends the whole graph.
- **List items.** The first word of a bullet, quote or heading ("- Added ...") was taken for a name and linked unrelated memories.
- **A semantic model that changes vector size** under the same name made recall raise `ValueError`; stored vectors of the old size are now computed again.
- **Nordic word forms.** The stemmer missed many common forms (`möte` / `möten`, `nyckel` / `nycklar`, `kollega` / `kolleger`) and merged some different words (including `sommar` / `sommer` collapsing to the stopword `som`). On the word lists in `benchmarks/nordic_word_forms.py` it now links 94-100 % of the forms, up from 50-70 %, and merges 2 of 60 look-alike pairs.
- **Search right after a write.** A write that did not go through the hybrid runtime itself, which includes every MCP write tool, made the next search read and index all active memories again (about 240 ms at 4,800 memories). Only the changed rows are read now (about 60 ms). A search after a write through the runtime itself takes the same path and got slower (from about 16 to 53 ms), because the shortcut it used could return erased text; see Fixed.
- **The change check before each recall** read the newest `updated_at` out of every row in the scope. It uses the head of the audit journal instead, so `scope_watermark()` returns that hash as its third value and also changes on writes that touch no memory, such as block edits.
- **Erased text could still be returned.** A Python process with an open hybrid runtime counted changes to decide whether it was up to date. When another client had erased one memory and written another, the next `remember()` on that runtime hid both changes, and recall kept returning the erased text and missed the new one until the next write. The runtime now reads what changed instead of counting.
- **Parallel `remember()` calls on one hybrid runtime** raised `TypeError` for most of the calls although the memories were saved, so a retry stored duplicates. A recall at the same time could also list a new memory twice.
- **Rare short words in large scopes.** Beyond the candidate budget, `port` could be crowded out by hundreds of memories with `portfolio`. The exact word now counts on its own.
- **Search with a `kind` filter in large scopes** scored older memories of that kind without the full-text index.
- **A store subclass that overrides `list()`**, to hide records for example, is respected again by the hybrid runtime's faster reads.
- **Saved Nordic `ScopedFTSIndex` files** are indexed again when they were written with an older stemmer.

### Docs

- **LongMemEval-S retrieval replay repeated** (`n=500`, retrieval-only, not QA accuracy), with a script anyone can run: `benchmarks/longmemeval_retrieval.py`. `hybrid_fts5` without planning gives the figures published for `v7.1.0`. Core `recall()` finds slightly more than before the stopword change. Details in `docs/PERFORMANCE.md` section 6.

## [7.4.0] - 2026-12-21

### Added

- Read-only `mnemocore-v3 observe-inputs <id>... [--max-depth N] [--json]` CLI command and read-only `memory_observe_inputs` stdio MCP tool (blocked in `--memory-review assisted` mode), exposing `observe_memory_inputs()` with exact-scope isolation, `MAX_OBSERVATION_IDS` (1,000) validation, opaque unavailable results and missing-DB refusal on CLI.
- `eligibility_changed_since_review` and read-only `review_current` property on `SourceRevision`, `MemoryReceipt` and `ContextItem` (forcing `source_revision_checked=True` on `MemoryReceipt`), closing the `Review -> quarantine -> restore` blind spot outside `observe_memory_inputs()` while keeping native `SourceRevision.revalidated=True` unchanged.
- `REVIEW_STALE_MARKER` (`"[REVIEW PREDATES ELIGIBILITY CHANGE]"`) and `REVIEW_STALE_PLACEHOLDER` (`"[ESCAPED_REVIEW_STALE_MARKER]"`) in `mnemocore.agent_memory.context` (not re-exported at top level, keeping `len(mnemocore.__all__) == 120`), integrated into `source_revision_marker()`, `render_context_item()`, `neutralize_source_revised_marker()`, `compile_cache_stable_context()` (new `review_stale_ids` field, also in `to_dict()`, invalidating the prefix when in the observation log), CLI `recall` / `revalidate`, and MCP `memory_search` / `memory_get` / `memory_revalidate` / `memory_compile_cache_context`.
- Additive `mnemocore.memory-input-observation/1` fields: allowlisted `prior_quarantine_reason` (from `audit_journal` only, never free text, no legacy fallback) on `SourceObservation` and `MemoryInputObservation`, plus `unreviewed_ancestor_ids` and reason code `ANCESTOR_NOT_CURRENT` for active stale intermediate derived ancestors (such as `handoff` in `fact -> handoff -> checklist`).
- `max_depth` keyword parity (1 to 256, default 16) on `AgentMemory` / `SyncAgentMemory` `source_revisions()` and `revalidate()`, `MemorySession` / `SyncMemorySession` `source_revisions()`, CLI `recall` / `compile-context` / `revalidate`, and MCP `memory_search` / `memory_get` / `memory_compile_cache_context` / `memory_revalidate`. Custom stores without `max_depth` continue to work at default 16 and raise `StorageError` on non-default values.

### Fixed

- `_quarantine_reasons()` in `sqlite_observation.py` orders quarantine reasons by `audit_journal.seq` via the recorded `event_id` rather than `(occurred_at, id)` (legacy fallback kept only for currently quarantined rows without a journal entry).
- Present-time `explain()` and `SQLiteMemoryStore`-backed `compile_context()` each execute in a single SQLite read snapshot (`BEGIN..ROLLBACK`); `explain()` raises `StorageError` if its verdict is unexpectedly missing. A store that overrides `recall()` or `source_revisions()` (a subclass, an instance attribute or a patch) is still read through those methods, so the snapshot path never bypasses an override.

### Docs

- Updated `docs/MEMORY_INPUT_OBSERVATION.md` with the strict-policy opening example, the HF forum #194015 side-by-side comparison table (`Quarantine -> restore -> review` vs `Review -> quarantine -> restore`), updated JSON example, intermediate-ancestor and quarantine-reason notes, single-snapshot scope and CLI/MCP exposure.
- Updated `docs/CLI.md`, `docs/API.md` and `docs/FEATURES.md` to match the additive fields, markers, `max_depth` parity and `observe-inputs` / `memory_observe_inputs` surfaces (no `SCHEMA_VERSION` change; it stays `3`).

## [7.3.0] - 2026-12-20

### Added

- `observe_memory_inputs(memory_ids, *, max_depth=16)` on `AgentMemory`, `SyncAgentMemory`, `MemorySession` and `SyncMemorySession`: a read-only batch observation of derived-memory inputs, resolved from one SQLite read snapshot of the exact scope. Each `MemoryInputObservation` separates the record's own status, `origin_matches_current` (revision identity, `true`/`false`/`null`), eligibility history from the audit journal (`eligibility_changed_since_derivation`, `eligibility_generation`), the native `revalidated` verdict, the strict `review_current`, lineage completeness and ancestor coverage (`required_count`, `checked_count`, `unchecked_ids`), with per-source `SourceObservation` entries, closed status and reason-code vocabularies and allowlisted quarantine codes. Ids absent from the scope get an opaque unavailable result. `MemoryInputObservations.to_dict()` emits the versioned `mnemocore.memory-input-observation/1` JSON shape, and `journal_seq` names the snapshot. Two identically worded reviewed notes written from different source revisions stay distinguishable (HF forum #194015). Additive: `source_revisions()`, receipts, packs, CLI and MCP are unchanged, and `SCHEMA_VERSION` stays 3. See `docs/MEMORY_INPUT_OBSERVATION.md`.
- `MemoryReceipt.revalidated` and `ContextItem.revalidated` (HF forum #24, #25). After `revalidate()` a derived note reads `source_revised_since_derivation=False, stale_source_ids=()` exactly like a note freshly derived from the current head; `revalidated` now travels with the compiled item and the `explain()` receipt, so the two can be told apart without a separate `source_revisions()` call.
- Source-revision coverage counts (HF forum #23). `source_revisions_checked` stays `True` for any supplied mapping, including a partial one, so `ContextPack` and `CacheStableContextResult` now also report `source_revisions_expected_count`, `source_revisions_checked_count` and `source_revisions_unchecked_ids` (in `to_dict()`, so in the `memory_compile_cache_context` MCP result and `mnemocore-v3 compile-context --json`). Each receipt carries `source_revision_checked`.
- `SourceRevision.unavailable_source_ids` and the companion marker `SOURCE_UNAVAILABLE_MARKER` (`"[SOURCE QUARANTINED OR REMOVED]"`) (HF forum #27). A stale source that was quarantined, forgotten, erased or left without a single active revision is now named separately from a routinely superseded one, and its rendered text reads `[SOURCE REVISED SINCE DERIVATION] [SOURCE QUARANTINED OR REMOVED] ...`. The main marker is always kept, so existing detectors keep working. `neutralize_source_revised_marker()` also rewrites imitations of the new marker to `SOURCE_UNAVAILABLE_PLACEHOLDER`. The JSON verdict fields of MCP `memory_search` / `memory_get` / `memory_revalidate` and the CLI gain `unavailable_source_ids`.

## [7.2.0] - 2026-12-20

### Added

- **JSONL memory export (`mnemocore-v3 export --format jsonl`)**: deterministic newline-delimited UTF-8 export of scoped memories with secret scanning and owner-only file permissions (#74).
- `ContextPack.source_revisions_checked` and `CacheStableContextResult.source_revisions_checked` (the latter is also included in `CacheStableContextResult.to_dict()`, so in the `memory_compile_cache_context` MCP result and `mnemocore-v3 compile-context --json`). It is `True` only when source-revision verdicts were supplied by the store. A custom store or facade without `source_revisions` still compiles context, but now reports `False` instead of looking checked and clean: an item's `source_revised_since_derivation=False` then means "not checked", not "no source revised". `compile_context_pack(..., source_revisions=None)` and `compile_cache_stable_context(..., source_revisions=None)` report `False`; any mapping, even an empty one, reports `True`.
- **First-class bitemporal relations API (`sqlite_relations.py`, `MemoryRelation`)**: idempotent `add_relation()`, `invalidate_relation()`, atomic `supersede_relation()` at shared half-open `[valid_from, valid_to)` boundary, and paginated `relation_timeline()` exposed across Python (`AgentMemory`, `SyncAgentMemory`), CLI (`mnemocore-v3 relation add|invalidate|supersede|timeline`), and MCP (`memory_relation_timeline` read-only; `memory_relation_add`/`invalidate`/`supersede` behind `--allow-write`), preserving exact scope, append-only audit hash chain, and physical GDPR erasure (`tests/agent_memory/test_bitemporal_relations.py`).
- **Source-state & traceable ingestion adapter (`mnemocore.integrations.ingestion.SourceStateIngestor`)**: content SHA-256 identity, pinned `parser_version`/`chunker_version`, exact character `SourceSpan`s, sequential `next_chunk` relations, completeness markers, interrupted-import detection & safe idempotent replay, and bounded `neighbor_context(max_chars=...)` keeping main SQLite as single source of truth (`tests/integrations/test_source_state_ingestion.py`).
- **Embedder identity validation & generation-based sidecar publication (`ScopedProjectionStore`)**: persists `(model_id, dim, normalizer, generation)` per scope in `<db>.hybrid.db`; an explicit `validate_embedder_identity()` call fails closed with `EmbedderMismatchError` on mismatch (it is not yet wired into hydration/scoring). `publish_candidate_generation()` builds a private candidate for the calling scope, runs `PRAGMA integrity_check`, and swaps only that scope's rows into the shared sidecar in one `BEGIN IMMEDIATE` transaction under the database operation lock, so sibling scopes and their concurrent writes are untouched and the previous generation survives any failure; `reader_lease()` covers in-process readers only (`tests/hybrid/test_embedder_identity_and_generations.py`).
- **Pre-compaction flush & persistent reviewed-proposal queue (`AgentMemoryBridge.pre_compaction_flush`, `PersistentProposalQueue`)**: zero-LLM bounded transcript flushing with shared deadline, idempotent `flush_id`, atomic `remember_many` or assisted-review queueing, plus exact-scope persistent `review_proposals` table (in `_OPTIONAL_TABLES_V3`, keeping `SCHEMA_VERSION == 3` frozen) with explicit approve/apply/revoke, a compare-and-set claim so concurrent applies or a racing revoke cannot double-write, exact scope and database binding of the applying memory, `recover_interrupted()` for crashed applies, `PersistentProposalQueue.for_memory()` to inherit the journal HMAC key, live revision checking on apply, salted `proposal_commitment` audit entries, and physical erasure (`erase()` removes proposals linked by memory ID or matching exact erased memory content, while `erase_proposals(scope)` physically wipes all remaining/substring proposals in the scope via rewrite + `VACUUM`) (`tests/agent_memory/test_proposal_queue_and_flush.py`).
- **Code consolidation (behavior-preserving splits)**: extracted `agent_memory/_portable_acl.py` from `portable.py` and `mcp/_framing.py` from `v3_stdio.py` while keeping all public and private imports re-exported.
- **Provenance-preserving exact duplicate folding (`HybridRetriever(..., dedupe_exact_content=...)`)**: read-time SHA-256 grouping of normalized exact duplicates with compatible scope, kind, trust/attestation/caveats, lifecycle status, and bitemporal validity bounds; returns one primary hit carrying folded duplicate IDs in `HybridRecallResult.also_in`, backfills freed top-k slots, and reports `HybridRetrievalResponse.distinct_results_truncated` without altering top-match absolute scores or calibrated abstention (`tests/hybrid/test_exact_duplicate_folding.py`).
- **Opt-in Swedish & Norwegian tokenization (`ScopedFTSIndex(..., language="nordic"|"sv"|"no")`)**: uses `unicode61 remove_diacritics 0` (eliminating Swedish/Norwegian minimal-pair false collisions from `60.0%` to `0.0%` on `benchmarks/nordic_tokenization_eval.py`), adds `NORDIC_STOPWORDS` (preserving polarity/negation terms such as `inte`, `ikke`, `aldrig`, `aldri`), adds conservative pure-stdlib `stem_nordic_token` (`pure_morphology` R@1 `0.0% -> 91.67%` on both FTS5 and pure-Python BM25 fallback, `100.0%` abstention), and passes active FTS stopwords into `evaluate_abstention()` (`tests/hybrid/test_nordic_tokenization.py`).
- **Wave 2 evaluation suites**: `benchmarks/nordic_tokenization_eval.py`, `benchmarks/preference_and_paraphrase_eval.py` (`n=60` license-clean preference corpus separating `plain`, `keywords`, `multi_query`, `keywords+multi_query`, and optional `--semantic`), and `benchmarks/test_wave2_evals.py`.
- **Experimental governance registry (`mnemocore.experimental.EXPERIMENTAL_GROUP_DECISIONS`)**: assigns every one of the 36 experimental exports to one of 6 groups with an explicit owner, decision (`park` or `remove`), test evidence paths, and exit criteria, mirrored in `docs/FEATURES.md` and enforced by `tests/agent_memory/test_experimental_governance.py`.
- **Independent security & robustness testing**:
  - `tests/test_security_and_core_properties.py` (Hypothesis property tests covering ASI06 escaping, `MemoryScope` injectivity, keyed/unkeyed hash-chain tamper detection, `pack_context` budget/order-invariance, and fail-closed `dedupe_latest_revisions`).
  - `tests/integrations/test_mcp_and_bundle_fuzz.py` (Hypothesis fuzzing of MCP stdio framing, Content-Length headers, read-only MCP dispatch, `verify_bundle`/`import_bundle` atomic rollback, plus fail-closed corrupt bundle/sidecar/interrupted-write checks).
  - `scripts/ops/mutation_check.py` (pure-stdlib AST mutation runner; 39/39 = 100.0% kill rate across `untrusted.py`, `eligibility.py`, and `recall_keywords.py`).
  - `benchmarks/asi06_security_eval.py` & `benchmarks/test_asi06_security_eval.py` (clean-room deterministic 55-case OWASP ASI06 security & poisoning evaluation: 40/40 attacks defended, 15/15 benign controls allowed, 0 over-blocking).
- **Operations & compliance hardening**:
  - `docs/OPERATIONS_RUNBOOK.md` and `tests/deployment/test_ops_backup_recovery.py` verifying online WAL backup/restore, `VACUUM INTO`, signed portable bundle restore, `<db>.hybrid.db` sidecar deletion & rebuild, forward schema-version guard, pure-Python FTS5 fallback, and concurrent WAL access.
  - `docs/compliance/article-12-mapping.md`: factual, non-legal-advice technical mapping of shipped MnemoCore capabilities to EU AI Act Article 12 with explicit operator responsibilities and multi-tenant boundary.
  - `StaticTokenScopeAuthorizer` (constant-time Bearer-token reference `ScopeAuthorizer` bound to exact `MemoryScope`) in `mnemocore.api.scope_authorization`, optional pure-stdlib `rate_limit_per_minute` (`429` + `Retry-After`) in `create_v3_app()`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` header, and HTTP request-smuggling rejection (`400`) when both `Content-Length` and `Transfer-Encoding` are present (`tests/api/test_v3_http_hardening.py`).

### Fixed

- **`hybrid.multi_query.fuse_ranked_lists` broke equal RRF+best-rank ties on random UUID `memory.id` instead of underlying query relevance score.** Ties are now broken by `(-rrf, best_rank, -best_score, -lexical_score, -hdv_score, memory_id)`, eliminating the `1/48` run-to-run UUID variance on zero-overlap multi-query replay and raising `multi_query` R@1 on the `n=60` preference benchmark from `46.67%` to `61.67%` (nDCG@10 `75.02 -> 82.27`, retrieval-only, not QA accuracy; `tests/hybrid/test_multi_query.py`).
- **`hybrid.eligibility._tie_key` ignored `sort_keys=True` on `MappingProxyType` metadata.** Caught by AST mutation testing: `json.dumps(record.metadata, sort_keys=True, default=str)` fell back to `str(mappingproxy(...))` instead of canonical sorted JSON, making same-timestamp/same-status tie-breaking sensitive to dict insertion order. Nested mappings are now normalized to plain dicts before canonical JSON serialization.

### Docs

- **Reproducible `v7.1.0` (`2b63d0e`) baseline & documentation harmonization.** Re-measured all deterministic offline benchmarks (`retrieval_eval.py`, `source_revision_eval.py`, `consequence_eval.py`, `agent_memory_baseline.py`, `production_bench.py`) and offline retrieval-only replays (LongMemEval-S `n=500` at `session` and `turn` granularities with `hybrid_fts5`, `hybrid_fts5+MQ`, and `bm25` controls; zero-overlap `n=48` pairs among 247 turns — **retrieval-only, not QA accuracy**) on clean commit `2b63d0ee6a04d77d8ee24b7e85f3bf57ae103d2c` (`v7.1.0`).
- Reconciled `README.md`, `docs/PERFORMANCE.md`, `docs/ROADMAP.md`, `docs/FEATURES.md`, `docs/BETA_POLICY.md`, and `docs/TEST_LANES.md` so release channel status (including Official MCP Registry still at `7.0.2`), CI test counts (`1,594` on tagged `v7.1.0`, `1,600` with the new contract tests), deterministic `retrieval_eval.py` scores (`hybrid_fts5` `87.5%` R@1 / `93.8%` R@5 / `0.906` MRR), stability policy (`Production/Stable` vs historical pre-7.0.1 beta policy for `mnemocore.experimental`), and the distinction between offline retrieval-only replays and pending end-to-end LLM-judged QA benchmarks never contradict each other.
- Added `tests/deployment/test_doc_truth_contract.py` (6 contract tests) enforcing cross-document version, export count, stability-policy, CI test-lane, retrieval-only disclaimer, and deterministic `retrieval_eval.py` table alignment.

## [7.1.0] - 2026-12-18

Driven by community feedback in Hugging Face Forum topic #194015: a derived handoff stayed in context, unmarked, after the fact it was derived from had been revised, and memories that did not fit the token budget disappeared without a trace. The database schema is unchanged (version 3), the bundle format is unchanged, and there are no new dependencies.

### Added

- **Source-revision staleness.** A memory written with `remember_derived()` is reported as `source_revised_since_derivation`, with the responsible ancestors in `stale_source_ids`, when any transitive `derived_from` ancestor has been superseded, quarantined, forgotten or erased. The verdict is computed at read time from memory ids and supersession heads, never from text, so a fact revised and then reverted to its original wording (A to B to A) is still detected. It does not depend on the token budget and performs no writes, so it also works in read-only `mnemocore-mcp`. Supersession predecessors are transparent: a plain replacement is not derived, and a replacement of a derived fact inherits that fact's sources. The lineage walk is cycle-safe, exact-scope and bounded (`max_depth`, default 16; predecessor hops do not count); a lineage cut off by the bound is reported as stale. New stable names: `SourceRevision`, `SOURCE_REVISED_MARKER`, `render_context_item` (`len(mnemocore.__all__)` 117 -> 120), plus `source_revisions(memory_ids)` on `AgentMemory`, `SyncAgentMemory`, `MemorySession` and `SyncMemorySession`.
- **Staleness on every read surface.** `MemoryReceipt` and `ContextItem` carry `source_revised_since_derivation` and `stale_source_ids` (`compile_context()`, and `explain()` for present-time queries). Rendered context keeps the derived memory visible for audit but prefixes it with `[SOURCE REVISED SINCE DERIVATION]`: `render_context_item()`, `compile_cache_stable_context(..., source_revisions=...)` (prefix and tail, with `source_revised_ids` on the result), CLI `recall` and `compile-context`, and MCP `memory_compile_cache_context`. MCP `memory_search` / `memory_get` and CLI `recall --json` return `source_revised_since_derivation`, `stale_source_ids` and `revalidated` per record. Budgets are charged on the unmarked line, so verdicts never change which records are selected.
- **`revalidate(memory_id, *, reason="", actor="")`** on `AgentMemory` and `SyncAgentMemory`, CLI `mnemocore-v3 revalidate`, and MCP `memory_revalidate` (served only with `--allow-write`). It appends one content-free, hash-chained `revalidated` audit-journal entry, bound to the memory's content commitment, that records the current supersession head of every transitive ancestor, or `null` for an ancestor absent from the scope. The flag clears for that memory only and only while every recorded head is still current and every absent ancestor is still absent; any later revision of a source flags it again.
- **`skipped_ids`** on `ContextPack`, and `skipped_count` plus `skipped_ids` (the first `MAX_REPORTED_SKIPPED_IDS` = 100) on `CacheStableContextResult` (CLI `compile-context --json`, MCP `memory_compile_cache_context`): active memories that matched but did not fit the budget are reported instead of dropped silently. Existing positional and keyword construction of `ContextPack` is unchanged.
- **`neutralize_source_revised_marker()`** and `SOURCE_REVISED_PLACEHOLDER` in `mnemocore.agent_memory.context`.
- **`verify_commitments()`** also checks revalidation entries and reports `revalidation_checked_count` and `revalidation_mismatched_ids`; a malformed or internally inconsistent entry, or one no longer bound to the memory's content, makes the result invalid.
- **`benchmarks/source_revision_eval.py`**: 7 deterministic cases (ABA at depth 1 and 2 with every ancestor outside the token budget, unrelated-service and port-swap controls, per-note revalidation with an identical-text sibling, quarantined ancestor) scoring the `compile_context()` verdict against two text-only strategies, with pytest contract tests in `benchmarks/test_source_revision_eval.py`.

### Changed

- The `MemoryStore` protocol declares `source_revisions()` and `revalidate()`. `compile_context()` on a custom store that lacks `source_revisions()` still works and returns items without staleness verdicts.
- Stored text that imitates the staleness marker is rewritten to `[ESCAPED_SOURCE_REVISED_MARKER]` wherever content is rendered as text, with or without verdicts. For stores that contain such text, the prompt-cache-stable prefix bytes change once on upgrade.
- Bundle export writes a supersession replacement's `provenance.derived_from` as its predecessor's effective sources (empty for a plain replacement) instead of naming the superseded predecessor, which is never exported.

### Security

- `revalidate()` never changes `SourceTrust`, attestation, the memory row, its events or its history. It rejects targets that are not active or not derived, lineages deeper than the bound, and lineages with a quarantined or forgotten ancestor or one without a single active revision. Neither the reason nor the actor is stored, only their SHA-256 digests (`reason_digest`, `actor_digest`), because the journal is immutable and survives erasure; `actor` rejects control and Unicode format characters. The entry's `ancestry_digest` is an unkeyed consistency check; authenticity comes from `verify_chain()` with an HMAC key.
- The staleness marker cannot be forged or masked by stored text in compiled context (records and pinned blocks), `render_context_item()` or CLI text output: marker-like runs are matched across case, compatibility forms, combining marks, invisible format characters and separators.
- `memory_revalidate` is never advertised or dispatchable in read-only or `--memory-review assisted` mode.

### Known limits

- Revalidations live only in the audit journal: they do not appear in `history()` and are not carried in portable bundles, so an imported memory starts unrevalidated. A derived note whose source was superseded before export is still flagged after import, because that source is missing.
- Databases imported from bundles written by earlier versions can show replacement facts as source-revised, because their `derived_from` still names the unexported predecessor. Check them and call `revalidate()`, which accepts absent ancestors.
- Cross-script look-alike letters (for example Cyrillic or Greek) are not recognised as the marker. Such text can only make a current memory look stale; it cannot hide the marker on a stale one.
- The REST layer (`create_v3_app`) does not return staleness verdicts.

## [7.0.2] - 2026-12-15

### Fixed
- **Official MCP Registry compatibility**: Added PyPI ownership marker (`mcp-name: io.github.RobinALG87/mnemocore-mcp`) to `README.md`, matched exact GitHub namespace casing (`io.github.RobinALG87/mnemocore-mcp`), and shortened `server.json` description to <=100 characters.

## [7.0.1] - 2026-12-15

### Changed

- **PyPI classifier graduated to Production/Stable.** Updated `Development Status :: 4 - Beta` to `Development Status :: 5 - Production/Stable` in `pyproject.toml`.
- **Glama MCP registry badge.** Added the live Glama MCP Server score badge to the top badge row in `README.md`.

## [7.0.0] - 2026-12-15

Consolidation release. Three retrieval changes were admitted under the roadmap's measured-gap exception (see `docs/ROADMAP.md`); every retrieval number below is an offline retrieval-only replay, not QA accuracy.

### Upgrading from 6.2.0

- Quarantine and restore conflicts raise `MemoryConflictError` instead of `ValidationError`. Both derive from `AgentMemoryError`; catch that or `MemoryConflictError`.
- 17 experimental names moved from `mnemocore` to `mnemocore.experimental`. Importing them from `mnemocore` still works in 7.0 with a `DeprecationWarning`; `from mnemocore import *` no longer includes them.
- `mnemocore-v3 verify` and `manifest` require `--db`.
- Hybrid rankings below the top result change (calibrated BM25). The database schema is unchanged (version 3), so existing databases open as they are; a persistent FTS sidecar is upgraded in place on first open.

### Changed

- **BREAKING-ish: 17 experimental names leave the top-level `mnemocore.__all__` (134 -> 117).** Features that no shipped surface (CLI, stdio MCP server, REST app, `mnemocore.integrations`, `mnemocore.onboarding`) calls at runtime now live in the new `mnemocore.experimental` module (36 names) with an explicit no-semver stability contract. Removed from `__all__`: `ConformalCalibrationSample`, `ConformalThresholdResult`, `ContextualUtilityScore`, `ContradictionCandidate`, `ContradictionConfig`, `CounterfactualObservation`, `ReceiptError`, `RunResult`, `SleepReport`, `SleepTask`, `apply_conformal_gate`, `calibrate_conformal_threshold`, `detect_contradictions`, `find_contradictions`, `run_sleep_cycle`, `verdict_from_checks`, `verdict_from_tests`. **Deprecation shim:** importing any of them from `mnemocore` still works for one release and emits `DeprecationWarning("mnemocore.<name> is experimental; import it from mnemocore.experimental")`; `dir(mnemocore)` still equals `__all__`. Migration: `from mnemocore.experimental import run_sleep_cycle`. The implementations stay in `mnemocore.hybrid` and `mnemocore.agent_memory`, so imports from those modules are unchanged.
- **Tooling unified on ruff.** `ruff check` (rules `E4`, `E7`, `E9`, `F`, `I`) and `ruff format` at line length 88 replace black, isort and flake8. A one-time reformat was applied and `ruff format --check` is a hard CI gate. `mypy` is configured in `[tool.mypy]` and runs as plain `mypy`. Coverage moved from `.coveragerc` to `[tool.coverage.*]` in `pyproject.toml` (`fail_under = 80`). The `dev` extra now includes `mcp` and `tiktoken` (so `importorskip` tests run in CI) and pins ranges for `ruff`, `mypy` and `bandit`. Python 3.13 classifier added.
- **`SyncHybridMemoryRuntime` is a thin wrapper.** It now drives the async `HybridMemoryRuntime` on the private event loop of `SyncAgentMemory` instead of maintaining a near-duplicate implementation. Public methods and signatures are unchanged.
- **One transaction helper.** `agent_memory/tx.py` provides `write_tx(conn, name)` (`BEGIN IMMEDIATE` on an idle connection, a uniquely named `SAVEPOINT` when already in a transaction, rollback and re-raise on any failure including a failed commit) and replaces the duplicated writers in blocks, utility, sqlite_writes, provenance, sqlite_rebuild and schema.
- **Shared private modules.** `src/mnemocore/_surface.py` holds the one implementation of record, scope, history and block serialization, identifier validation, `list()` paging, stats collection and cache-stable context compilation used by the CLI, MCP server, REST API and runtime. `agent_memory/_util.py` collapses duplicated key coercion, microsecond timestamp formatting and surrogate checks. Provenance SQL operations moved to `agent_memory/sqlite_provenance.py` (`provenance.py` keeps the trust model and its public imports). Names previously importable from `mcp.v3_stdio` stay importable.
- **Hybrid ranking keeps BM25's signal (behavior change).** The FTS score of each match below the top is now `top_score * bm25 / bm25_top` instead of the saturating `bm25 / (bm25 + 1)`, so strong matches stay distinguishable after fusion. The top match keeps its calibrated score, so abstention thresholds are unaffected; rankings and the scores of lower matches change. Offline retrieval-only replay with `hybrid_fts5`, before -> after: LongMemEval-S (500 questions) answer-turn recall@5 73.4% -> 75.8%, @10 82.0% -> 83.2%, session recall@1 84.6% -> 88.6%, recall@5 97.0% -> 97.6%; with agent reformulations session recall@1 89.2% -> 90.4%, recall@5 99.2% -> 99.4%; LoCoMo (1,982 questions, session) recall@1 68.2% -> 67.2%, recall@5 89.5% -> 89.7%. An IDF-weighted lexical coverage was evaluated and rejected: it moved the abstention calibration and differed between the FTS5 and pure-Python backends.
- **Legacy store capability probing removed from `AgentMemory` and `MemorySession`.** `SQLiteMemoryStore` is the only `MemoryStore` implementation, so the client calls store methods directly.
- **REST memory payload** is produced by the shared serializer (additive fields, see Added).
- **`mnemocore-v3 compile-context`** now runs the same `compile_context` and `build_context_config` code as the MCP tool; defaults reproduce the previous CLI output.

### Added

- **Write-time recall keywords.** `memory_remember` (MCP) accepts optional `keywords`: up to 8 short words or phrases (letters, digits, spaces, hyphens, apostrophes; 40 characters each, 240 in total) that a future question may use but the text lacks, such as "food allergy" for "I'm allergic to shellfish". The library accepts the same list as `metadata["recall_keywords"]` on `remember`, `remember_many` and `supersede`. Keywords are validated and screened for secrets on every write path, whether or not admission filtering is on; they live in the record's metadata, so audit commitment, export and physical erasure cover them. The hybrid layer indexes them in a separate FTS column at half the weight of the content (a content match still ranks first) and never adds them to HDV vectors, the lexical score or returned content (they are returned in `metadata`). The abstention coverage check counts them, so a memory found through its keywords is not abstained on. `supersede` does not carry keywords over to the replacement. An existing persistent FTS sidecar is upgraded in place on open, in one transaction. Offline retrieval-only replay, 48 facts among 247 real conversation turns where question and fact share no content word, keywords written by an agent that never saw the questions: recall@5 0% -> 64.6% for plain search, and 64.6% -> 95.8% combined with multi-query.
- **Batch writes carry event time.** `MemoryWrite` accepts optional `observed_at`, `valid_from` and `valid_to` (timezone-aware ISO-8601, validated on construction like `remember()`), so `remember_many` can import historical conversations and note archives in one atomic batch. Existing positional calls are unchanged.
- **Agent-assisted multi-query search.** `memory_search` (MCP) accepts optional `queries`: up to 6 reformulations written by the calling agent (paraphrases, likely original wording, keywords). Each runs the normal planned hybrid pipeline in the same exact scope and the ranked lists are fused with reciprocal rank fusion (`mnemocore.hybrid.multi_query`, `HybridMemoryRuntime.recall_multi_query` and its sync facade). The library makes no LLM calls. Fused scores are normalized RRF values and responses carry `score_kind` and `query_count`; the fused response abstains only when every query abstains. Optional `max_chars` truncates returned contents. Calls without `queries` return the same results as before. Offline replay with cached, answer-blind reformulations: zero-overlap paraphrase recall@5 0% -> 64.6% (48 pairs among 247 real turns); LongMemEval-S (500 questions, turn granularity) with `hybrid_fts5`: session recall@5 97.0% -> 99.2%, recall@1 84.6% -> 89.2%, answer-turn recall@10 82.0% -> 85.6%. Retrieval-only replay, not QA accuracy.
- **`mnemocore.experimental`** with a documented stability contract, plus one-line "Experimental:" notes in the docstrings of the affected modules and symbols. Contract tests in `tests/agent_memory/test_top_level_exports.py` pin the stable top-level set (117) and assert that the experimental names warn.
- **`mnemocore-v3 compile-context` flags**: `--model`, `--max-pinned-bytes`, `--max-pinned-lines`, `--observation-token-budget`, `--tail-token-budget`.
- **REST memory payload fields** `trust` (`"untrusted-stored-content"`), `scope` (`tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`), `valid_from` and `valid_to` on every `/v3/memories` response. Existing keys are unchanged.
- **`scripts/docs/gen_reference.py`** (stdlib only): generates the MCP tool table, CLI command table (including the options `mnemocore-v3 mcp` forwards), user-visible constants, decay half-lives and the SQLite schema (main database and hybrid sidecar) inside Markdown from code. `--check` exits 1 with a diff when a block is stale, rejects malformed markers, flags hard-coded HDV widths that contradict `BinaryHDV.bits`, and requires every MCP tool to be documented in `docs/API.md`. Covered by `tests/deployment/test_docs_generated.py`.
- **LongMemEval and LoCoMo evaluation harnesses** (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`, shared `benchmarks/_public_eval.py` and a stdlib OpenAI-compatible client in `benchmarks/_llm_eval.py`) with an offline `--dry-run` and a deterministic mock LLM, retry, usage capture, a `--max-usd` and `--max-calls` budget guard and a response cache. Verified offline only (`benchmarks/test_public_eval_harness.py`, 38 tests). No real run exists, so no numbers are published, and the judge and answer prompts must be checked against the official repositories first.
- **New tests**: `tests/agent_memory/test_tx.py`, `test_util.py`, `test_top_level_exports.py`, `tests/integrations/test_surface_helpers.py`, and extended CLI and API tests. The CI selection is 1,462 tests (including the 4 Hypothesis property tests), up from 1,260.
- **`docs/FEATURES.md`** (stable vs experimental feature inventory).

### Removed

- black, isort and flake8 (dev extra, pre-commit, CI).
- `.coveragerc`, `.dockerignore`, `.github/workflows/docker-publish.yml` (there was no Dockerfile, so the workflow always skipped) and `.github/workflows/packaging-smoke.yml` (folded into `ci.yml`).
- Dead code: `_get_scope_block_owners`, `_detect_secret`, `_extract_trust_label`, `_scrub_hybrid_sidecar`, the `connect_fn` test seam, `chunks()` and `_validate_url` in the hybrid dream code, the unused `embedder` parameter of the private `sqlite_recall._recall` (`SQLiteMemoryStore.recall` still rejects a non-`None` embedder with `ValidationError`), the duplicated `_is_positive_int` and `_write_tx`, v2-era redis and qdrant plumbing and unused markers in `tests/conftest.py`, and tests that fabricated legacy stores for the removed fallbacks.
- The 17 names above from the top-level `__all__` (still importable with a warning for one release).

### Fixed (full-system review)

- **`hybrid.graph_builder.extract_entities` was quadratic in leading stopwords.** Trimming a greedy title-case span used `list.pop(0)` in a loop, so one crafted 100 KB memory body ("The " repeated) cost ~2.3 s of CPU in every graph sync (reachable from record content and from `RetrievalRequest.query`). It is an index scan now (linear, ~0.27 s for the same input) and the ReDoS regression test guards the case with budgets that survive a coverage trace.
- **"Latest revision per ID" is now order-independent.** `hybrid.retrieval`, `graph_builder`, `sleep`, `planner`, `fts_index` and `dream` each deduplicated duplicate snapshots of one memory by "last iterated wins", so a newer QUARANTINED/FORGOTTEN revision only suppressed an older ACTIVE copy when the caller happened to iterate it last. All sites, plus `hybrid.projections` and `hybrid.associative.bitemporal_ppr` (which deduplicated *after* its activity filter), use one shared rule (`hybrid.eligibility.dedupe_latest_revisions`: newest `updated_at`, then fail-closed status severity, then a total key over content, kind, confidence and metadata) and are tested in both input orders.
- **Pinned memory blocks are inside the audit contract.** `upsert_block`/`append_block`/`replace_block`/`delete_block` appended no journal entry, so a rewritten block body passed `verify_chain()` and `verify_commitments()`. Each mutation, and each block written by `import_bundle()`, now appends a content-free `block_written`/`block_deleted` journal entry on the store's keyed or unkeyed chain. The entry holds salted commitments of the value and description; the per-block salt lives in the optional `memory_block_salts` table (no schema version change), so `erase_blocks=True` destroys it and the append-only journal can no longer confirm a guessed block text after erasure. `verify_commitments()` verifies `memory_blocks` (value, description and `read_only`) against it and reports `block_checked_count` / `block_mismatched_labels` / `block_unanchored_labels`, which `mnemocore-v3 verify` prints.
- **Untrusted stored text can no longer open or close an HTML comment.** The prompt frame is built from HTML comments (`<!-- description: ... -->`, cache-breakpoint and truncation markers), and a stored value containing a bare `<!--` swallowed the host's authentic closing marker and the following trusted framing. `sanitize_block_text` and `escape_untrusted_line` escape `<!--`, `-->` and `--!>` now, and a regression test asserts exactly one opener/closer per compiled prompt.
- **`rebuild()` no longer destroys relations it cannot replay.** It deleted every `memory_relations` row in the scope but only replays `supersedes`/`derived_from`, so edges stored by `import_bundle()` (e.g. `related_to`) were lost on every repair. Replayable rows are rebuilt; the rest are captured and restored.
- **REST request validation answered 500 instead of 422.** The handler was registered for pydantic's `ValidationError`, while request parsing raises `RequestValidationError`, so FastAPI's stock handler echoed the raw `input` through `json.dumps` and raised on `NaN`/`Infinity` (also mirroring body fragments back to the caller). Both exceptions now produce `{loc, msg, type}` only. `status.HTTP_413_CONTENT_TOO_LARGE` (added in starlette 0.47, while the `server` extra allows much older releases) is resolved through a compatibility constant.
- **`parse_approved_ids(None)` returned an explicit empty allowlist**, so `--memory-review assisted` without approved ids silently approved nothing forever. `None` now means "no allowlist".
- **`write_tx` fails closed when a nested block swallows SQLite's own transaction abort** (e.g. `INSERT OR ROLLBACK`). It used to surface as a confusing `no such savepoint`; it now raises `OperationalError` naming the lost transaction instead of returning normally, because the enclosing transaction's earlier writes are gone and later statements would autocommit outside it.
- **`hybrid.runtime` plan lineage** used a raw `BEGIN IMMEDIATE`/`commit` on a possibly reused store connection; it uses `write_tx` now.
- **Graph sync missed changes that do not bump `updated_at`**: the `content_sha256` comparison was unreachable behind an early `continue`, and `session_id` was not compared at all. The session comparison uses the same extraction as the stored node (scope or `metadata["session_id"]`), so unchanged imported records are not re-extracted on every sync.
- **`admission._has_high_entropy_token`** excluded context words by object identity (`w is not raw_word`), so earlier occurrences of an interned token were dropped from the hex/secret context windows.
- **Quarantine/restore state conflicts** raised `ValidationError` (HTTP 422) while `forget` raised `MemoryConflictError` (409); all three are conflicts now.
- **`ScopedGraphIndex.sync_records()` read its `records` argument twice** after the revision fix, so a generator (the signature accepts any `Iterable`) produced an empty graph; it is materialized once.
- **`last 0 days` / `0 days ago`** were not recognised, so the phrase leaked into the lexical query; both now mean the reference day.
- **`metadata_validation`** used a bare `assert` (removed under `python -O`); it raises `ValueError` instead.
- **`mnemocore-v3 verify`/`manifest` now require an existing file**: on a mistyped or moved `--db` they created an empty database and reported `Chain valid=True entries=0` with exit 0.
- **`mnemocore-v3 onboard --answers -`** counted characters read from text mode (CRLF translated to LF), so the documented 256 KiB byte cap could be exceeded roughly twofold; it reads bytes.
- **stdio MCP framing** accepted non-RFC `Content-Length` values (`1_0`, `+5`, `5.0`) and silently let the last duplicate header win; it requires `1*DIGIT` and rejects conflicting duplicates. A missing, invalid or ambiguous length is fatal for the connection, because the unread body would otherwise be parsed as the next frame.
- **`python -m mnemocore.cli.v3_cli` / `mnemocore.mcp.v3_stdio`** printed a `RuntimeWarning` on every run because each package `__init__` imported the module eagerly; both package exports are lazy now.
- **`erase_blocks=True` is reachable from every surface.** It was documented in `SECURITY.md` and the erasure docstring but only available to direct `physically_erase()` callers; it is plumbed through `SQLiteMemoryStore`, `AgentMemory`, `SyncAgentMemory`, `MemorySession` and `SyncMemorySession`, and covered by a test that scans the raw file bytes.
- **`scripts/ops/check_links.py`** skipped any link target containing whitespace and reported `%20` targets as broken; it matches `(...)`, strips an optional title and percent-decodes the target.
- The review itself is recorded in [docs/reviews/2026-12-15-full-system-review.md](docs/reviews/2026-12-15-full-system-review.md): scope, method, every finding with evidence and severity, the six claims it rejected, the residual risks and the open questions.
- A harder second pass over the *fixed* state found twenty more issues, ten of them introduced or half-finished by the first pass; all twenty are fixed and pinned by tests. Recorded as §13 of the same review document. The High ones: `append_block`/`replace_block`/`delete_block` appended **unsigned** journal entries on a keyed store (permanent `entry_hash mismatch`, `manifest()` attesting `journal_valid=false`), and `import_bundle()` wrote blocks with **no** journal anchor, so a rewritten imported prompt block passed `verify` with exit 0 while a legitimate signed overwrite raised a false tamper alarm. Also fixed: a graph dirty-check regression that disabled the incremental fast path for metadata-only session ids (301x extra entity extraction), the last `latest`-revision sites in `ScopedGraphIndex.sync_records()` and `hybrid/projections.py`, embedding-cache keys derived from `id(embedder)` (one model's vectors served to another), a sdist that shipped a test suite it could not run, a Hugging Face demo tab that always raised, raw terminal escape sequences in `recall`/`remember`/`blocks list` output, `MemoryBlock` leaking `UnicodeEncodeError` instead of `ValidationError`, the remaining 422-vs-409 conflict classes, quadratic `plan_dream()` with a new `max_comparisons` ceiling, a dream budget a single over-long provider response could breach, fusion weights whose sum overflowed to `+inf`, a dead `if True:` block, MCP `memory_get` rejecting the documented `include_quarantined`, the unreachable `parse_approved_ids(None)` branch, stale `docs/TEST_LANES.md` counts, a tautological test assertion, and a missing `.gitattributes`.
- Docs corrected: `docs/EVENTS.md` (`restore()` only accepts `QUARANTINED`; forgetting is terminal), `docs/FORGETTING.md` (forget drops the FTS row), `docs/TEST_LANES.md` and `README.md` (test counts), `CONTRIBUTING.md` and `docs/TEST_LANES.md` (lint commands include `scripts`), `docs/PERFORMANCE.md` and the status snapshot (the cited benchmark commit did not exist and the formatter version was mixed), `pyproject.toml` (explicit, complete sdist contents) and `ci.yml` (the sdist must contain `docs/CLI.md` and the tests; `twine check` runs in `packaging-smoke`).

### Fixed

- `write_tx`: top-level store writes use `allow_nested=False`, so a write can no longer silently join a caller's open transaction that is later rolled back (matches the previous raw `BEGIN IMMEDIATE` behavior); a nested rollback no longer masks the original SQLite error when SQLite already aborted the outer transaction.
- **`mnemocore-v3 export` on Windows.** It used `erasure._restrict_file_permissions`, which does nothing on Windows. It now calls `portable.restrict_bundle_file_permissions` on the staged file before any bytes are written: `0600` on POSIX, a current-user-only ACL through `icacls` on Windows, and it fails closed with `BundleError` if the ACL cannot be applied.
- **`mnemocore-v3 mcp` dropped most stdio flags.** The subcommand re-declared only 4 of the stdio server flags, so `--admission`, `--memory-review` and the review budgets could not be passed. It now keeps the shared scope and `--db` options and forwards every other argument to the stdio server's own parser. Other commands still reject unknown flags.
- **`mnemocore-v3 compile-context`** now honors per-model hiding (`--model`) and the same bounds as the MCP tool.
- **Dream providers** share one retry loop (`_with_retries`) instead of two copies.

### Docs

- README shortened to what MnemoCore is, who it is for, install, quickstart, honest status and links; the long feature list moved to `docs/FEATURES.md`. Synthetic benchmark tables are labeled as deterministic synthetic tests, public LongMemEval and LoCoMo numbers are stated as pending, and test counts match `pytest --collect-only`.
- `docs/PERFORMANCE.md` is the single source of latency numbers and was re-measured on 2026-12-15 (CPython 3.12.10, Windows 11, SQLite 3.49.1); the stale 6.0.0 and 6.1.0 latency figures were replaced or marked as not reproduced.
- `docs/ROADMAP.md` gains a "v7.0 (in progress)" plan and an "After v7" parking list.
- Updated for the new tooling and surfaces: `CONTRIBUTING.md`, `docs/TEST_LANES.md`, `docs/ONBOARDING.md`, `scripts/README.md`, `docs/CLI.md`, `docs/API.md`, `docs/V3_HYBRID_RUNTIME.md`, `docs/DREAM.md` (model execution is experimental, the CLI is plan-only), `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, `docs/CONFIGURATION.md`, and the status snapshot (new v7 evidence rows).
- Corrected the `calibrate_conformal_threshold` and `apply_conformal_gate` signatures in `docs/V3_HYBRID_RUNTIME.md` to match the code.
- Earlier in this cycle: documentation aligned with the 6.2.0 code (executed README and quickstart provenance snippets, 256-bit HDV, real `memories` columns, `.env.example` variable names), and completed plans, ADR 0001 and the July baseline moved to `docs/archive/`.

### CI

- `lint` job installs `.[dev]` and runs `ruff check`, `ruff format --check`, plain `mypy`, `scripts/ops/check_links.py` and `scripts/docs/gen_reference.py --check`.
- `test-v3` matrix adds Python 3.13 and runs the whole `tests/deployment` directory.
- The packaging smoke job (wheel and sdist build, clean-venv installs, entry points, `py.typed`) lives in `ci.yml` under the same job name and gates `build-status`; the separate `test-minimal-install` job and `packaging-smoke.yml` are gone.
- The `security` job installs `bandit` through the `dev` extra instead of an unpinned `pip install`.
- `release-publish.yml` runs `tests/deployment` as a directory and drops the duplicate smoke-script step (covered by `tests/deployment/test_agent_memory_release_smoke.py`).

## [6.2.0] - 2026-12-14

### Added

- **Intent-Aware Retrieval Planning, Warm FTS5/PPR Runtime & SQLite Connection Pooling (`hybrid/planner.py`, `hybrid/runtime.py`, `agent_memory/sqlite_store.py`)**: Deterministic query-intent planning (`plan_retrieval`, temporal/entity decomposition), warm FTS5/PPR runtime caching, and SQLite connection pooling with WAL tuning.

- **1-Bit Binary Semantic Quantization, Incremental Graph Sidecar & Write-Time Contradiction Detection (`agent_memory/conflicts.py`, `hybrid/projection_store.py`, `hybrid/graph_builder.py`, `hybrid/semantic.py`)**: Two-stage 1-bit sign quantization screening with persisted float32+bitmask embeddings, incremental SQLite graph sidecar (`<db>.hybrid.db`) with GDPR erasure scrubbing, zero-LLM write-time contradiction detection (`detect_contradictions` / `find_contradictions` with optional `auto_supersede`), and 4-competency `benchmarks/long_horizon_eval.py`.
- **Guided Onboarding (`mnemocore.onboarding`, CLI `onboard`)**: Dry-run-first project setup that turns a strict JSON answers document into three pinned core blocks (`project-profile`, `engineering-conventions`, `assistant-preferences`) plus optional `fact` seed memories, then verifies the audit chain and commitments. `plan_onboarding()` is offline and idempotent (unchanged blocks and already-remembered facts are reported as `skipped`), `apply_onboarding()` takes injected writers so it never imports storage, every free-text answer passes the existing admission secret scanner (credentials refused), and limits bound blocks to context-safe sizes. Adds the agent template `integrations/onboarding/memory-onboarding.md` and the operating guide `docs/ONBOARDING.md`.
- **Bounded Memory Dreamer (`hybrid/dream.py`, `hybrid/dream_providers.py`)**: Deterministic dream planner (exact-duplicate collapse, conjunctive `min(BinaryHDV, token-Jaccard)` clustering at `0.70`, hard-slot conflict router for numeric/value-token/polarity disagreement), hard budget accounting (`DreamBudget`/`DreamLedger` on calls, tokens and USD), strict proposal validation, per-prompt response cache, and a `gate=` hook for the deterministic `run_sleep_cycle` judge. Zero-dependency providers (`OllamaDreamer`, `OpenAICompatibleDreamer` over `urllib`) let a cheap model *propose* consolidations without ever writing to storage or being trusted as a judge. New `mnemocore-v3 dream` CLI command prints the offline plan, cluster/conflict counts and token/cost estimate without network calls. Dreaming is opt-in and **off by default**: `DreamSettings` (`MNEMOCORE_DREAM`, `MNEMOCORE_DREAM_PROVIDER`, budget/model/threshold variables) gates every model-backed entry point with `DreamDisabledError`, `build_dreamer()` is the single provider factory, and the `dream` command reports the switch state in `--json` (`dreaming.enabled`). Adds an agent-facing template (`integrations/dreamer/memory-dreamer.md`) and an operational reference for agents (`docs/DREAM.md`). Supersedes the archived `enhanced_dreaming` design (see `docs/specs/2026-12-14-bounded-dreamer.md`).

### Fixed

- **F0.1 ReDoS guard**: the snake_case identifier regex is linear, and hybrid queries are capped at `MAX_QUERY_LENGTH = 100_000` in `RetrievalRequest` and `plan_retrieval`.
- **F0.2 Keyed chain**: `hmac_key` is threaded through quarantine, restore and `remember_derived`, so the keyed audit chain stays valid.
- **F0.3 FTS deletes**: FTS rows use deterministic rowids (`agent_memory/fts_rows.py`) with a fallback for legacy rows, replacing a full virtual-table scan.
- **F1.1 Commitment verification**: added `verify_commitments()` / `CommitmentVerificationResult` on the store, `AgentMemory` and `SyncAgentMemory`. It reports mismatched, missing and unanchored (v2-migrated or bundle-imported, not invalid) memories, reading memory rows and journal entries within a single consistent read-transaction snapshot.
- **C1 Commitment anchors after erase and re-import**: `verify_commitments()` anchors each memory on the earliest `remembered`/`superseded` journal entry since its last erasure, so erasing and re-importing a memory no longer reports a healthy store as invalid (it is listed in `unanchored_ids`), and forget/quarantine/restore entries no longer act as anchors.
- **F1.2 Supersede trust**: supersede replacements are always `external_untrusted` with `attested=False`; lineage and caveats are kept. **Behavior change**: replacements no longer inherit the source's trust or attestation. Migration: re-derive trust explicitly via `remember_derived` if needed.
- **F1.3 Unsigned bundle import**: unsigned bundles cannot overwrite an existing differing block unless `overwrite_blocks=True` (skips are counted in `ImportReport.blocks_skipped`), cannot create new `read_only=True` blocks, import sets `known_from` and the `remembered` event `occurred_at` to import time, caveat overflow raises `BundleError`, and the client fallback path keeps the keyed chain. An unsigned bundle's differing block is skipped and counted even when the existing block is read-only (it no longer raises), and `blocks_skipped` is recorded in the `bundle_imported` journal payload. **Behavior change**: unsigned imports no longer overwrite blocks or backdate knowledge time. Migration: sign bundles, or pass `overwrite_blocks=True`.
- **F1.4 Erasure cascade**: `erase()` follows `derived_from` edges (both `memory_relations` and metadata-only `provenance.derived_from`) downstream and transitively alongside bidirectional `supersedes` components, and requires `cascade=True` when supersession or derived dependents exist. **Behavior change**: `erase()` now fails without `cascade=True` when dependents exist. Migration: pass `cascade=True` (erases bidirectional supersession components and downstream derived summaries); inspect `trace_downstream()` first.
- **F1.5 MCP outcome model**: `memory_record_outcome` rejects a `model_id` that differs from the session model (pinned `--model` or `clientInfo.name`), and rejects any `model_id` when the session has no identity. **Behavior change**: callers can no longer attribute outcomes to an arbitrary model. Migration: omit `model_id`, or pin `--model`.

### Changed

- F1.6 was withdrawn as a false positive: the packer's redundancy filter already matches checking every selected item, so there is no packer behavior change; only packer order-invariance regression tests were added.
- **Behavior change**: `mnemocore-v3 verify` JSON is now `{"chain": ..., "commitments": ...}`, adds a commitments text line, and exits `0` only if both are valid.
- **Docs**: aligned `max_entity_df_ratio` (`0.5`, no cap), prefilter thresholds (`1,000` on `HybridRetriever`, `1,500` runtime default), the RRF boost formula (`divisor / (rrf_k + rank)`), the FTS fallback claim, and the security guarantees (`SECURITY.md`, `docs/FORGETTING.md`) with the code.

## [6.1.0] - 2026-12-14

### Added

- **Bit-Parallel `BinaryHDV.encode` + Feature Hash Cache (`hybrid/retrieval.py`)**: Replaced the 256-iteration inner Python bit-shift loop with a pure-stdlib bit-parallel ripple counter and `@functools.lru_cache(maxsize=8192)` feature hashing (`_hash_hdv_feature`), accelerating cold encoding from `6.288 ms/record` to `0.201 ms/record` (**31.3× faster** cold, `0.200 ms/record` / **31.5× faster** warm) while remaining 100% bit-for-bit identical across all inputs.
- **2-Stage FTS5 Candidate Prefiltering (`hybrid/retrieval.py`)**: Added `prefilter_threshold=1_000`, `prefilter_max_candidates=300`, and `prefilter_recent_fallback=64` (`heapq.nlargest` recency safety net) to `HybridRetriever`. On `10,000`-record scopes, retrieval speeds up from `1165.79 ms -> 72.00 ms` (**16.2× faster** cold) and `248.69 ms -> 41.95 ms` (**5.9× faster** warm) while keeping corpora `<= 1,000` records bit-identical and preserving honest `candidate_count`.
- **Pluggable `SemanticEmbedder` & Optional `mnemocore[semantic]` Extra (`hybrid/semantic.py`, `pyproject.toml`)**: Added pure-stdlib `SemanticEmbedder` protocol, `CallableEmbedder`, `cosine_similarity`, exact-scope `ScopedEmbeddingCache` (`EmbeddingCacheStats`), and lazy-imported `FastEmbedAdapter` (`pip install "mnemocore[semantic]"` -> `fastembed>=0.3.0`), plus `HybridRetriever` `embedder` / `embedding_cache` / `semantic_weight` blending strictly prior to abstention and utility reranking. Core `dependencies = []` remains zero-dependency.

## [6.0.0] - 2026-12-14

### Added

- **Prompt-Cache-Stable Context Compiler (`cache_context.py`)**: Added `CacheStableContextCompiler`, `compile_cache_stable_context()`, and `measure_prefix_stability()` combining `<25 KB / 200-line` pinned core boot blocks (`DEFAULT_MAX_PINNED_BYTES`, `DEFAULT_MAX_PINNED_LINES`) with an append-only active observation log (triple timestamps, provenance trust labels, escaped untrusted delimiters), `CACHE_BREAKPOINT_MARKER`, and a `pack_context()` dynamic per-turn tail—guaranteeing byte-for-byte append-only prefix stability.
- **OWASP ASI06 Provenance Anti-Laundering & Quarantine Forensics (`provenance.py`, `models.py`, `sqlite_store.py`, `client.py`)**: Added `SourceTrust`, `Provenance`, `derive_provenance()`, `extract_provenance()`, `extract_trust()`, `remember_derived()`, `trace_downstream()` (`DownstreamBlastRadius`), and reversible `quarantine()` / `restore()` (`MemoryStatus.QUARANTINED`) with monotonic taint propagation, caveat preservation, FTS/recall/export/review exclusion, deterministic `sqlite_rebuild` replay, and cycle-safe multi-hop blast-radius inspection.
- **Kind-Aware Decay & Single-Writer Core Blocks (`hybrid/retrieval.py`, `agent_memory/blocks.py`)**: Added `DecayConfig.kind_aware()` (`DEFAULT_KIND_HALF_LIVES_DAYS` from 14-day observations to non-decaying preferences) and optional `owner_agent_id` single-writer locks (`memory_block_owners`) on pinned core blocks with `MemoryConflictError` enforcement.
- **SQLite Schema v3 & Provable Forgetting**: Added canonical JSON serialization (`canonical.py`), per-scope immutable SHA-256 hash-chained audit journal (`hashchain.py`), 256-bit salted content commitments, self-hashing content-free `StoreManifest` (`manifest.py`), and `py.typed` (PEP 561). Physical `erase()` destroys salts and utility rows while keeping `verify_chain()` valid.
- **Counterfactual Utility Ledger & Check Receipts**: Added `UtilityLedger` (`utility.py`) tracking Beta posteriors across global, situation, and per-`(model, agent)` contexts with strict channel separation (online outcomes carry zero ranking/retirement weight), per-model `hidden_for()` isolation, reversible model-scoped `unretire()`, and deterministic `verdict_from_checks()` (`checks.py`).
- **Sleep with Ground Truth & Consequence Benchmark**: Added pure-stdlib counterfactual replay engine (`hybrid/sleep.py`) with leave-one-out, add-one, and promotion probes, plus the deterministic offline synthetic benchmark (`benchmarks/consequence_eval.py`) evaluating strictly disjoint train vs held-out splits at equal `context_size = 3`.
- **Pinned Core Memory Blocks & Portable Bundles (`mnemocore.portable/1`)**: Added always-in-context `memory_blocks` (`blocks.py`) with `char_limit`, `read_only` directives, and optimistic CAS `expected_version` concurrency, plus hash-verified portable bundles (`portable.py`) with atomic `AdmissionFilter` secret scanning, optional HMAC-SHA256 signing, scope enforcement, and `trust_ledger=False` defaults.
- **Zero-LLM Associative Graph Builder & Query Parser**: Added deterministic entity/identifier extraction and bounded `co_entity` / session `follows` / BinaryHDV `similar_to` edge inference (`hybrid/graph_builder.py`), plus signal-scored natural-language temporal query parsing, 5-mode tag matching, and parameterized SQLite `json_extract` metadata filtering (`hybrid/query_parser.py`).
- **Hybrid Ranking Extensions**: Added opt-in utility-aware ranking with evidence-sufficiency gating, soft access-aware memory decay (`DecayConfig`, 0.3x floor), and rank-space RRF strategy boosting (`HybridRetriever`), plus `ScopedHDVCache` reuse and pre-truncation hidden/kind filtering in `HybridMemoryRuntime`.
- **Assisted Memory Review Mode (Opt-In, Proposals-Only)**: Added read-only assisted review policy (`agent_memory/review.py`) with trusted out-of-band approval (`--review-approved-ids` / `--review-approved-file`), delimiter-framed untrusted payloads, revision checks, and token/batch/session budgets, exposed via `mnemocore-mcp --memory-review assisted` along with Claude Code / Codex templates and `examples/assisted_memory_review_demo.py`.
- **CLI & MCP Expansion**: Added `compile-context`, `quarantine`, `restore`, `trace-downstream`, `blocks`, `verify`, `manifest`, `export`, and `import` subcommands to `mnemocore-v3`, and `memory_compile_cache_context`, `memory_trace_downstream`, `memory_quarantine`, `memory_restore`, `memory_verify`, `memory_manifest`, `memory_export` (`--allow-export`), `memory_record_outcome` (strictly `online` over MCP), and `memory_blocks_*` tools to `mnemocore-mcp`.

### Fixed

- Unified `memory_utility` / `memory_utility_context` DDL between `schema.py` v3 and `utility.py`, bounded utility `delta` updates, and fixed global `unretire()` visibility across per-model summaries.
- Hardened `parse_temporal_query()` against out-of-range relative year offsets, reversed `between` ranges, and ISO timestamps with time components; added hex/ASCII pre-validation before `hmac.compare_digest` in `hashchain.py` and `manifest.py`.
- Fixed `README.md` `compute_idf_term_weights()` example, removed dead `benchmarks/memory_footprint.py`, updated `benchmarks/README.md`, added automatic `src/` `PYTHONPATH` propagation in `benchmarks/agent_memory_baseline.py`, strengthened `consequence_eval.py` and `retrieval_eval.py` probes, and guarded `.github/workflows/docker-publish.yml` when no `Dockerfile` is present.

## [5.0.0] — 2026-12-13

### Added

- **`ScopedHDVCache` & channel-specific abstention gates (v3.1)**: Bounded exact-scope LRU cache for precomputed 256-bit `BinaryHDV` vectors keyed by record ID, timestamp, content hash, and encoder version, paired with decoupled HDV-only vs lexical query-coverage abstention gates.
- **Order-invariant submodular context packing (v3.2)**: Monotone submodular coverage utility with `compute_idf_term_weights()` and `evaluate_packed_utility()`.
- **Conformal Risk Control (v3.3)**: `calibrate_conformal_threshold()` and `apply_conformal_gate()` with finite-sample upper-bound guarantees and small-sample `abstain_all` safety.
- **Bitemporal Personalized PageRank (v3.4)**: `bitemporal_ppr()` multi-hop associative discovery with `[valid_from, valid_to)` / `known_at` filtering, retroactive-supersession prior-interval replay (`superseded_at` / `previous_valid_to`), and `supersedes` / `contradicts` exclusion.
- **Public `erase()` & security hardening**: Async/sync/session `erase()` with `ErasureReceipt` SHA-256 digests and scope-filtered `DELETE`s, thread-safe `SyncAgentMemory`, POSIX `0600` database/lock permissions, NFKC + zero-width stripping + Shannon entropy secret detection in `AdmissionFilter`, trust-tagged stdio MCP (`mnemocore-mcp`), and lightweight CLI (`mnemocore-v3`).

### Changed

- Pure Python 3.10+ standard-library core (`dependencies = []` in `pyproject.toml`), with optional `[server]` (`create_v3_app`) and `[mcp]` (`mcp>=0.1.0,<2`) extras.
- Modularized `sqlite_store` into an acyclic 5-module DAG (`sqlite_writes`, `sqlite_rebuild`, `sqlite_explain`, `sqlite_recall`, `sqlite_store`).

### Removed

- Removed legacy v2 HAIM, Qdrant, Redis, Docker, Helm, and Kubernetes stacks, obsolete `requirements*.txt` files, and legacy v2 test suites.

## [3.0.0] — 2026-07-14

### Added

- **v3 hybrid-runtime milestone** — `HybridMemoryRuntime` and its explicit
  synchronous facade provide exact-scope lexical/BinaryHDV retrieval above
  AgentMemory, with a versioned scoring identifier and content-free retrieval
  observability.
- **Rebuildable cognitive derivatives** — tier and graph projections derive
  from AgentMemory records rather than creating another persistence path.
- **Validated cognitive plans** — plans and proposals carry provenance and
  confidence; the runtime marks each persisted cognitive output as synthetic.
  Invalid, cross-scope, low-confidence, or conflicting plans are rejected before
  an atomic AgentMemory write.
- **Scoped v3 API composition** — `create_v3_app()` accepts an injected
  `ScopeAuthorizer`; without one, memory routes fail closed.

### Changed

- `HAIMEngineAdapter` is the deprecated compatibility bridge for legacy
  store/query/delete flows. In the v3 migration path, `LiteEngine`
  and `Memory(profile="lite")` are removed and raise a migration error instead
  of creating unscoped memory.

### Security

- Replaced MD5-based duplicate detection in the legacy self-improvement worker
  with SHA-256.

## [2.0.0] — 2026-03-01

### Added

#### Phase 5.0–5.4: Cognitive Memory Architecture
- **SemanticStoreService** — Full Qdrant persistence, CLS-style hippocampus→neocortex consolidation, reliability decay, `find_nearby_concepts_qdrant()` with local fallback
- **EpisodicStoreService** — Temporal chain verification/repair, LTP calculation (`outcome × events × reward × decay`), max active episode enforcement, agent-scoped history eviction
- **ProceduralStoreService** — JSON disk persistence, word-overlap semantic matching, `create_procedure_from_episode()` bridge, outcome recording with boost/penalty, reliability decay
- **SelfImprovementWorker** — Phase 0 dry-run worker with 5 validation gates (semantic drift, fact safety, structure, policy, resource), candidate selection, rule-based proposals, 7 metrics counters, decision audit logging, backpressure detection
- **Pulse Loop** — All 7 cognitive phases implemented: WM maintenance, episodic chaining, semantic refresh, gap detection, insight generation, procedure refinement, meta self-reflection
- **Cognitive Configuration** — 6 frozen config dataclasses (`WorkingMemoryConfig`, `EpisodicConfig`, `SemanticConfig`, `ProceduralConfig`, `MetaMemoryConfig`, `SelfImprovementConfig`) wired into `HAIMConfig`
- **Engine Integration** — `procedural_store` and `meta_memory` wired via DI container; lazy-loaded cognitive accessors (`get_context_prioritizer`, `get_future_simulator`, `get_forgetting_analytics`)
- **Cognitive Health** — `cognitive_services` section added to `health_check()` with stats from all stores

#### Phase 6: Research-Backed Cognitive Services
- **StrategyBank** (Reasoning Bank) — 5-phase closed loop for strategy distillation: Evaluate→Select→Apply→Distill→Store. Bayesian confidence tracking, 60/40 positive/negative exemplar balance, category/tag indexing, disk persistence, capacity enforcement
- **KnowledgeGraph** — Bidirectional semantic graph with spreading activation, edge weight decay, reciprocal linking, community detection (label propagation), subgraph extraction, activation snapshots, max 50k nodes
- **MemoryScheduler** (MemoryOS) — Priority-queue job scheduler for memory operations: consolidation, pruning, linking, decay, health checks. Memory interrupts for critical information, system load awareness with automatic load shedding, stale job expiry, health-based lifecycle scoring (STM→MTM→LTM)
- **SAMEP** (Shared Associative Memory Exchange Protocol) — Multi-agent memory sharing with HMAC integrity verification, access control (NONE/READ/WRITE/ADMIN), tier-based visibility, semantic search via word overlap, access auditing
- **Pulse Loop Extended** — 4 new research phases: strategy refinement (Phase 8), graph maintenance (Phase 9), scheduler tick (Phase 10), exchange sync (Phase 11)

#### Subconscious AI Worker (Phase 4.4+, 2026-02-28)
- **Multi-provider support**: Ollama, LM Studio, OpenAI, Anthropic integration
- **Resource guard**: CPU usage monitoring with configurable limits
- **Pulse integration**: Background cognitive processing with configurable intervals
- **aiohttp dependency**: Added for async HTTP requests to AI providers
- **psutil dependency**: Added for CPU monitoring in ResourceGuard

#### Testing & Documentation
- **136+ dedicated tests** (2026-02-28): Added for Phase 4.3 regressions and new features
- **200+ new tests** (2026-03-01): Added across Phase 5 and Phase 6 covering all services, edge cases, integration flows, and regression guards (full test suite: **1291 tests passing**)
- **Ollama integration docs**: Complete setup guide for local AI model integration
- **Docker docs**: Environment variable configuration for subconscious AI

### Changed

- **Config system** — 41 frozen dataclasses organized with §1–§9 section markers. All cognitive service config fields aligned to match service `getattr()` reads (eliminates silent fallback-to-default bugs)
- **Pulse loop** — Expanded from 7 to 11 cognitive phases
- **Container** — `build_container()` now wires all Phase 6 services with config injection
- **Engine** — Constructor accepts 4 new DI params: `strategy_bank`, `knowledge_graph`, `memory_scheduler`, `memory_exchange`
- **Dynamic timestamps**: LLM integration now uses `datetime.now().isoformat()` instead of hardcoded timestamp `"2026-02-04"` for accurate temporal tracking
- **Phase 4.3 hardening**:
  - Chrono-weighting uses batched node lookup instead of per-node await chain
  - `include_neighbors` now preserves `top_k` result contract
  - `_dream_sem._value` private access replaced by public `locked()` API
  - Episodic chaining race reduced with serialized store path (`_store_lock`, `_last_stored_id`)
  - `engine_version` in stats updated to `4.3.0`
  - HOT-tier `time_range` filtering enforced in `TierManager.search()`
  - `orchestrate_orch_or()` made async and lock-guarded

### Deprecated

#### Float HDV deprecation (`src/core/hdv.py`)
- **HDV class**: All public methods emit `DeprecationWarning` when called
- **Migration path**: Use `BinaryHDV` from `src.core.binary_hdv` instead
- **API mappings**:
  - `HDV(dimension=N)` -> `BinaryHDV.random(dimension=N)`
  - `hdv.bind(other)` -> `hdv.xor_bind(other)`
  - `hdv.unbind(other)` -> `hdv.xor_bind(other)` (XOR is self-inverse)
  - `hdv.cosine_similarity(other)` -> `hdv.similarity(other)`
  - `hdv.permute(shift)` -> `hdv.permute(shift)`
  - `hdv.normalize()` -> No-op (binary vectors are already normalized)
- **Removal timeline**: Float HDV scheduled for removal in a future version

#### BinaryHDV compatibility shims added
- **bind()**: Alias for `xor_bind()` — for legacy API compatibility
- **unbind()**: Alias for `xor_bind()` — XOR is self-inverse
- **cosine_similarity()**: Alias for `similarity()` — returns Hamming-based similarity
- **normalize()**: No-op for binary vectors
- **__xor__()**: Enables `v1 ^ v2` syntax for binding

### Security

#### Hardening improvements
- **Thread safety**: Added proper locking in MemoryScheduler `_execute_job()`, SAMEP `discover()`, and StrategyBank `distill_from_episode()`
- **Interrupted jobs list**: Capped at 100 entries to prevent unbounded growth
- **Docker security**: Non-root user execution, read-only root filesystem, dropped capabilities
- **Network security**: Docker compose ports bound to 127.0.0.1 only, network policies in Helm chart

### Fixed

- **Config-service alignment** — 5 critical field-name mismatches fixed where YAML config values were silently ignored (services always fell back to hardcoded defaults)
- **Thread safety** — `_execute_job()` in MemoryScheduler now wraps `_active_job` and `_completed_count` mutations inside lock; `discover()` in SAMEP wraps `access_count` mutations inside lock; `distill_from_episode()` in StrategyBank moves ratio check inside lock
- **Pulse scheduler_tick** — Fixed bug where `process_tick()` dict return was logged as an integer; now extracts `result.get('processed', 0)`
- **Interrupted jobs list** — Capped at 100 entries to prevent unbounded growth
- **Unused imports** — Cleaned across 5 service files (`hashlib`, `asdict`, `Literal`, `Callable`, `Iterable`, `Set`, `Tuple`, `traceback`)
- **llm_integration.py (6 fixes)**:
  - Fixed incorrect import paths from `haim.src.core.engine` to `src.core.engine` and `haim.src.core.node` to `src.core.node`
  - Added missing `from datetime import datetime` for dynamic timestamps
  - Changed `self.haim.memory_nodes.get()` to `self.haim.tier_manager.get_memory()`
  - Replaced non-existent `superposition_query()` call with combined hypotheses retrieval path
  - Replaced non-existent `bind_concepts()` with placeholder (`bind_memories()` available on engine)
  - Integrated `orchestrate_orch_or()` from engine and removed workaround sorting path
- **api/main.py (1 fix)**: Fixed delete endpoint attribute reference from `engine.memory_nodes` to `engine.tier_manager.hot`
- **engine.py (1 fix)**: Implemented `_save_synapses()` JSONL persistence (parent directory creation, `neuron_a_id`, `neuron_b_id`, `strength`, `fire_count`, `success_count`, `last_fired`, error logging)

### Removed

- Obsolete debug/temp files: `error_log.txt`, `failed_*.txt`, `test_*.txt`, `coverage.json`, `phase 6.md.md`
- Leaked temp directories: `.tmp_phase43_tests/`, `.tmp_pytest/`, `pytest_base_temp/`, `MagicMock/`, `test_data_perf/`
- Debug scripts: `mnemocore_verify.py`, `test_qdrant_scores.py`
- Obsolete docs: `docs/Aggera som en innovatör och en senior arkitekt ino.md`
