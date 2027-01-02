# Security Policy

## Supported Versions

Security fixes land on `main` and ship in the next patch release.

| Version | Supported |
| --- | --- |
| 9.x | Yes |
| 8.x | Yes |
| 7.x | Yes |
| 6.2.x | Security fixes only, until the next minor release |
| < 6.2 | No |

## Reporting a Vulnerability

Please report vulnerabilities privately to:
- Robin@veristatesystems.com

Include:
- Affected component/file
- Reproduction steps
- Impact assessment
- Suggested remediation (if available)

## Disclosure Policy

- Please do not open public issues for unpatched vulnerabilities.
- We aim to acknowledge reports quickly and coordinate responsible disclosure.

## Audit hash chain — exact guarantees

Each scope's `audit_journal` is an append-only hash chain. The guarantees differ
by mode, and `verify_chain()` reports which mode it ran in via the result's
`keyed` flag:

- **Unkeyed (default, backward compatible).** `entry_hash = SHA-256(canonical(entry))`.
  This is tamper-evident against **accidents and corruption outside the database
  file**, but **NOT against an attacker who can write to the database**: such an
  attacker can drop the immutability triggers, rewrite rows, and recompute the
  whole chain, and the rows alone would still verify. `verify_chain()` therefore
  reports `keyed=False` in this mode.
- **Keyed (opt-in).** Pass `hmac_key=` to `append_journal_entry()` /
  `verify_chain()` and `entry_hash = HMAC-SHA256(key, canonical(entry))`. This is
  tamper-evident against database writers **who lack the key**; verification fails
  on any mismatch. The result reports `keyed=True`.
- **Trigger presence is re-checked at verification time.** The
  `trg_audit_journal_immutable_update` / `trg_audit_journal_immutable_delete`
  triggers (`hashchain.REQUIRED_AUDIT_TRIGGERS`) are droppable by a DB writer, so
  `verify_chain(verify_triggers=True)` (the default) fails if any of them is
  missing from `sqlite_master`. "Drop trigger + rewrite history + re-hash rows"
  therefore fails verification.
- **Tail truncation needs an external anchor.** A truncated prefix is still
  internally valid, so the chain alone cannot detect tail truncation. Record an
  anchor when the chain is last known-good (`verify_chain()` returns
  `head_seq`/`head_hash`; erasure receipts carry `journal_seq`/`journal_hash`)
  and pass it back as `expected_head_seq` / `expected_head_hash`. The result
  then reports `truncated=True` (verified count below the anchored head seq)
  or a head-hash mismatch.

## Content commitments (`verify_commitments()`)

- `verify_commitments()` (store, `AgentMemory`, `SyncAgentMemory`, and
  `mnemocore verify`) recomputes every memory's salted `content_hash` and
  `metadata_hash` from the stored salt and row, and compares the commitment with
  the earliest journal entry that minted it since the memory's last erasure
  (only `remembered`/`superseded` entries anchor; forget, quarantine and
  restore entries never do, and an `erased` entry resets the anchor). Edits to `memories.content` or
  `memories.metadata_json` (including `provenance.source_trust` / `attested`)
  are reported in `mismatched_ids`; memories without a commitment row are
  reported in `missing_ids`.
- **Unanchored memories are not invalid.** Memories migrated from schema v2
  (no per-memory journal entry) and memories imported from a bundle (anchored
  only by the bundle-level journal entry) are listed in `unanchored_ids`: their
  row is checked against its commitment row, but there is no per-memory journal
  anchor to compare against.
- **Pinned memory blocks are covered too.** Every `upsert_block()`,
  `append_block()`, `replace_block()` and `delete_block()` appends a
  `block_written` / `block_deleted` journal entry carrying the SHA-256 of the
  block value and description (never the text itself). `verify_commitments()`
  compares each row of `memory_blocks` against the latest such entry and reports
  rewrites done outside the API in `block_mismatched_labels` (with
  `block_checked_count` / `block_unanchored_labels` for blocks written before
  this rule existed, e.g. by `import_bundle()`). Block bodies are rendered into
  every prompt, so they are treated as auditable content, not configuration.
- `mnemocore verify` prints `{"chain": ..., "commitments": ...}` and exits
  `0` only if both the chain and the commitments are valid.
- **Same limit as the unkeyed chain.** Without `hmac_key`, the chain and the
  commitments protect against accidents and corruption, not against an attacker
  with database write access, who can rewrite rows, commitments and journal
  consistently. Defending against that needs `hmac_key` plus an external head
  anchor (`expected_head_seq` / `expected_head_hash`).

## Provenance trust on supersede and import

- **`supersede` does not launder trust.** The replacement memory is always
  `external_untrusted` with `attested=False`, exactly like a plain `remember`,
  because its content is new and caller-supplied. `derived_from=(source.id,)`
  and the source's caveats are still carried.
- **Unsigned bundles are capped.** Without a verified `signing_key`, imported
  memories are capped at `derived_summary` trust, marked with the
  `imported-untrusted` caveat and `attested=False`; a record whose caveats would
  overflow the cap raises `BundleError`. A record that carries no provenance is
  marked too, as `external_untrusted`.
- **Unsigned bundles cannot overwrite existing blocks or create `read_only=True` blocks.** Blocks are rendered as
  trusted frames, so an unsigned bundle may create new mutable (`read_only=False`) blocks,
  cannot create `read_only=True` blocks, and never
  overwrites an existing block whose content differs unless the caller passes
  `overwrite_blocks=True`. Skipped blocks are counted in
  `ImportReport.blocks_skipped`; an identical block is a no-op, not a skip.
  The text of a new block starts with the line `[imported-untrusted]`, and its
  other lines are quoted with `> `.
- **Imported relations cannot tie older memories to a bundle.** A `supersedes` or
  `derived_from` relation between a memory that was already stored and one in the
  bundle is skipped, because erasing the imported memory with `cascade` would
  erase the older one too. A relation whose id or type is free text is refused.
- **Import-time knowledge time.** Unsigned bundle imports clamp SQLite
  `memory_lifecycle.known_from` and `memory_events.occurred_at` to
  the import time, so an untrusted bundle cannot backdate when the SQLite store
  learned a fact. `memories.created_at` preserves the original creation timestamp
  from the bundle; note that associative `bitemporal_ppr` filters on
  `record.created_at` rather than `memory_lifecycle.known_from`.
- **`trust_ledger=True` trusts the bundle's utility data.** It works without a
  signature (it is an explicit opt-in), so use it only for bundles you trust:
  imported utility aggregates and per-model decisions influence ranking and
  hiding.

## Physical erasure (`erase()`) — coverage and limits

- `erase()` rewrites the database without the selected exact-scope memories
  (plus the bidirectional `supersedes` component and all transitively derived
  descendants when `cascade=True`), rebuilds and optimizes
  the FTS5 index, runs `VACUUM`, checks `integrity_check`/`foreign_key_check`,
  fsyncs, scrubs the `<db>.hybrid.db` projection sidecar atomically before
  committing the main database swap, atomically replaces the file, and removes
  stale `-wal`/`-shm` sidecars. Regression tests scan the **raw file bytes**:
  a unique marker is present before `erase()` and absent after `erase()` +
  `VACUUM`, including in the FTS5 shadow tables (no erased content leaks
  through `VACUUM`).
- **Bidirectional `supersedes` and derived memories are part of the cascade.**
  With `cascade=True`, `erase()` removes the full bidirectional `supersedes`
  connected component **and** follows all transitively derived descendants
  downstream (both explicit `derived_from` relations in `memory_relations` and
  metadata-only `provenance.derived_from` links), so `remember_derived`
  summaries of erased content are not left behind. It refuses with "Erasure
  would leave dependent memories (supersession or derived); pass cascade=True"
  when supersession or derived dependents exist and `cascade=True` was not
  given. Erasing a derived summary does not pull in its sources.
- **`os.replace` does not wipe old disk blocks.** The atomic swap replaces the
  file, but the filesystem may keep the old file's blocks until they are
  overwritten; see `docs/FORGETTING.md`.
- **Windows, with the database open elsewhere.** Windows does not allow a file
  to be replaced while any process has it open. The finished rewrite is then
  written into the existing file in one SQLite transaction, followed by a
  truncating checkpoint. If another program is reading at that moment, `erase()`
  raises and says whether anything was changed.
- **Interrupted erasure.** A killed `erase()` can leave a temporary copy
  (`.<db>.erase-*.tmp`) that still holds the erased text. The next open or erase
  of the same database deletes it.
- **Memory blocks are scope-level and not covered by per-memory erasure.**
  `memory_blocks` / `memory_block_owners` are shared scope-wide prompt blocks,
  not per-memory records. They are intentionally **not** redacted by a
  per-memory `erase()`; they are only removed when `erase_blocks=True` is
  passed to `erase()` (all surfaces: `SQLiteMemoryStore`, `AgentMemory`,
  `SyncAgentMemory`, `MemorySession`) or explicitly via `delete_block()`. This
  is a documented design decision, not an oversight.
- **`read_only` blocks are immutable by design.** Once a block is stored with
  `read_only=True`, the write API refuses to modify or delete it; only
  `erase(..., erase_blocks=True)` removes it. Because an unsigned bundle may
  not author a `read_only` directive, restoring a scope that contains one
  requires `signing_key=` on both `export_bundle()` and `import_bundle()`; the
  import fails closed (atomically, without writing any memory) otherwise.
- **Cooperative sidecar lock.** Physical erasure holds `<db>.lock`
  (`database_operation_lock`). Raw SQLite clients that do not acquire this
  lock are outside the safety contract and must not access the database during
  erasure. On Windows, lock acquisition retries `EDEADLK` with exponential
  backoff from 50 ms up to 2 s plus jitter, for a bounded number of attempts;
  on POSIX it uses `fcntl.flock` and is unchanged.

## MCP outcome attribution

`memory_record_outcome` binds `model_id` to the session model identity (the
pinned `--model`, otherwise `clientInfo.name` from `initialize`). A `model_id`
that differs from it is rejected, and any `model_id` is rejected when the
session has no identity; omitting `model_id` records under the session model (empty if the session has no identity).

## Plain-text search rendering (`render_search_text()`, v8.0.0)

Compact `memory_search` responses render their text content as plain text inside
`<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>` / `<<<END_UNTRUSTED_STORED_CONTENT>>>`
frames. The search text answer follows its own rule: **original characters are
preserved** (e.g. `"10²"` stays `"10²"`, not `"102"`), invisible characters are
removed, and spoofed frames are replaced — so stored text cannot spoof `[N]`
headers, `[L1->2]` cross-references, or close the frame early. Spoofed frames
are recognised even with fullwidth characters, similar angle brackets,
combining marks, invisible characters, line breaks, and when the frame is
truncated. Ordinary text like `cat <<EOF`, `a << 2` and `«…»` is left alone.
The plain-text answer is not loss-free, and it is the whole answer: a compact
response has no `structuredContent`, since some clients would show the model
that instead. `response_format="full"` returns exact JSON.

Since 9.0 every MCP tool that returns stored text answers this way in the compact
format, and one rule (`escape_tags()` in `agent_memory/untrusted.py`) escapes the
tags that clients give a meaning, such as `<system-reminder>`, `</tool_result>`,
`<invoke>`, `<user>` and `<|im_start|>`, in MCP answers, the recall hook,
`session-brief`, `compile-context` and `suggest-update`. Other tags are left as
written. `response_format="full"` and the Python API return stored text unescaped:
escape it before a model reads it, for example with `render_compact()`. The list
covers known clients and is a second line of defence. It does not make stored text
trustworthy.

## Read-only `is_ready()` check (v8.0.0)

`recall_hook.is_ready()` delegates to `schema._is_up_to_date()` and never
writes to the database file during the check itself — this holds even in WAL
mode with uncheckpointed data, and was verified against 1,749 damaged or
unusual databases with zero byte changes. **Scope note:** this guarantee
applies only to the `is_ready()` check. The normal database opening that
follows can still change the journal mode (e.g. `DELETE` → WAL). A locked
database now reports "database is locked".

## Fail-closed `omitted_tail` (v8.0.0)

When the `max_total_chars` budget empties tail hits completely, compact
`memory_search` omits them from `results` and reports `omitted_tail` with the
count. Omission is fail-closed via the `_SAFE_OMIT_HIT_KEYS` allowlist: only
hits whose keys are a subset of `{id, kind, observed_at, valid_from,
created_at, score, content, content_length, content_truncated}` **and** that
carry `content_truncated` or `content_length` can be omitted. Any warning,
revision flag, quarantine, provenance, confidence, expiry, `later_related`
target, or future unknown key keeps the hit in the response. No safety-relevant
signal can ever be silently dropped.

## Security Best Practices for Users

- Do not commit secrets, credentials, or private data.
- Use environment variables for sensitive configuration.
- Rotate any credential immediately if accidental exposure is suspected.
- Keep dependencies and runtime images updated.

