# Observing derived-memory inputs

`observe_memory_inputs()` is a read-only batch API that tells an agent, a tool or
another system whether a derived memory is still valid, traceable and
sufficiently checked. It is part of the zero-dependency core and works with
MnemoCore alone. It makes no authorization or workflow decision. It returns
evidence that the caller's own policy interprets.

```python
from mnemocore.agent_memory import AgentMemory, MemoryKind, MemoryScope

scope = MemoryScope(tenant_id="acme", user_id="ops", agent_id="shift", project_id="p1")
async with await AgentMemory.open("memory.db", scope=scope) as memory:
    source = await memory.remember("Atlas listens on 8080.", kind=MemoryKind.FACT)
    note = await memory.remember_derived(
        "Probe Atlas on port 8080 before deploy.", source_memory_ids=[source.id]
    )
    batch = await memory.observe_memory_inputs([note.id])
    observation = batch[note.id]
    if observation.status not in {"current", "revalidated"}:
        ...  # hold, re-check or ask a person, using observation.reason_codes
    payload = batch.to_dict()  # stable JSON, schema "mnemocore.memory-input-observation/1"
```

The same method exists on `SyncAgentMemory`, `MemorySession` and
`SyncMemorySession`:

```text
observe_memory_inputs(memory_ids, *, max_depth=16) -> MemoryInputObservations
```

- `memory_ids` is a sequence of non-blank strings. It is stripped and
  deduplicated in order, and holds at most `MAX_OBSERVATION_IDS` (1,000)
  distinct ids. A bare string, bytes, a non-sequence or a blank id raises
  `ValidationError`.
- `max_depth` bounds the derivation walk (1 to 256, default 16). Supersession
  hops are not derivation hops and do not count towards it.
- A store without the capability raises `StorageError`. It never returns an
  empty or clean-looking result. `observe_memory_inputs` is an optional store
  method, not part of the `MemoryStore` protocol, so existing custom stores
  still conform.

## What one call guarantees

- **One snapshot.** The subject rows, the lineage, the supersession heads, the
  native verdict, the latest review, the eligibility history from the audit
  journal and the journal head are all read in one SQLite read transaction (one
  WAL snapshot). The result never stitches separate `get()` and
  `source_revisions()` calls together. `journal_seq` names that snapshot.
- **Read-only.** Nothing is written: not memories, events, history, lifecycle,
  relations, commitments or the audit journal. No trust is granted and no access
  counters move. The call works on a read-only connection.
- **Exact scope.** Only the bound scope is read. An id that has no row there gets
  the same opaque result whether it never existed, was erased or lives in another
  scope.
- **Unknown is never valid.** Every field that cannot be established is `null`
  and never `false`. The status is then `unknown` or worse, never `current`.

## Result

`MemoryInputObservations` (a batch) has `schema`, `journal_seq`, `max_depth`,
`observations` (in request order), `requested_count`, `available_count`,
`unavailable_ids`, `get(id)`, `[id]` and `to_dict()`. Record coverage (how many
requested ids were observable) lives here. It is never summed with the ancestor
counts of a single record.

### `MemoryInputObservation`

| Field | Meaning |
|---|---|
| `memory_id` | The requested id. |
| `available` | `false` for an id with no row in this scope. Every other field then keeps its default (`status="unknown"`, `reason_codes=["RECORD_UNAVAILABLE"]`). |
| `status` | Summary, highest severity first: `quarantined`, `inactive`, `revoked`, `conflict`, `unknown`, `revalidated`, `stale`, `current`. See [Status](#status). |
| `record_status` | The subject's own `MemoryStatus` (`active`, `superseded`, `contradicted`, `quarantined`, `forgotten`). Ancestors never mask it. |
| `current_revision_id` | Head of the subject's own supersession chain (itself when not superseded, `null` when forked or cyclic). |
| `derived` | Whether the record has any derivation source. |
| `origin_matches_current` | **Revision identity only.** `true` when every source the memory was derived from is still its own current head and the lineage is complete. `false` on any known mismatch, even when coverage is incomplete. Otherwise `null`. A quarantined source can still match. |
| `eligibility_changed_since_derivation` | Whether any source had a quarantine, restore or forget entry in the audit journal after this memory was minted. `null` when the journal cannot establish it (see [Limitations](#limitations)). `false` for a non-derived record. |
| `source_revised_since_derivation`, `stale_source_ids`, `unavailable_source_ids`, `revalidated` | The native `source_revisions()` verdict, unchanged and read from the same snapshot. `revalidated` is the native live review. |
| `review_recorded`, `review_ref` | Whether a `revalidate()` entry exists for this exact memory since its last erasure, and the opaque journal entry id of the latest one. History, not validity. |
| `review_current` | Strict review. `revalidated` is true, the lineage is complete, the record is active and `eligibility_changed_since_review` is `false`. |
| `eligibility_changed_since_review` | Whether the subject, a source or a source's current head had an eligibility entry after the latest review. `null` without a review, or when it cannot be established. |
| `eligibility_generation` | Count of the subject's own quarantine, restore and forget entries since it was minted. `null` when the mint is not journaled. |
| `lineage_complete` | `true` only when the walk did not hit `max_depth`, found no derivation cycle, and conclusively observed every source. |
| `required_count` | Distinct transitive sources. A diamond's shared node counts once. `null` when the set cannot be enumerated: the depth cap was hit, or a source has no row and so its own parents are unknown. |
| `checked_count` | Sources conclusively observed, including known negatives (revised, quarantined, forgotten, contradicted). |
| `unchecked_ids` | Sources without a conclusive observation: no row, or a forked or cyclic supersession chain. |
| `changed_ids` | Sources whose current head is a different revision. |
| `quarantined_ids`, `revoked_ids`, `conflicted_ids` | Sources whose current head is quarantined, forgotten or contradicted. |
| `truncated_at_ids` | Sources at `max_depth` whose parents were not explored. |
| `cycle_detected` | A derivation cycle was found. A diamond is not a cycle. |
| `quarantine_reason` | Allowlisted code for the subject when it is quarantined, otherwise for the first sorted quarantined source. One of `withdrawn`, `disputed`, `incorrect`, `expired`, `unsafe`, `security`, `privacy`, `unspecified`. Free-text reasons stay in the store and read as `unspecified`. |
| `origin_ref` | Opaque SHA-256 of the immutable source-id set the memory was derived from. It does not change when the memory is reviewed. `null` when the set cannot be enumerated. |
| `dependency_revision` | Opaque SHA-256 of the current heads of those sources, with their status and eligibility generation. Two notes that point at the same current heads share it. `null` unless `lineage_complete`. |
| `reason_codes` | Sorted, closed vocabulary (`REASON_CODES`). See [Reason codes](#reason-codes). |
| `sources` | One `SourceObservation` per transitive source, sorted by `source_id`. |

### `SourceObservation`

| Field | Meaning |
|---|---|
| `source_id` | The exact revision the memory was derived from. Memory ids are immutable revisions, so this is the original dependency identity. |
| `depth` | Shortest derivation distance from the subject (1 = direct source). |
| `present`, `status` | Whether the source has a row in the scope, and its own status. |
| `current_revision_id`, `current_revision_status` | Head of its supersession chain now, and that head's status. `null` when the source is absent or its chain is forked or cyclic. |
| `revision_matches` | `current_revision_id == source_id`, or `null` when unresolved. |
| `eligibility_generation` | Quarantine, restore and forget entries of the current head since it was minted, or `null`. |
| `eligibility_changed_since_derivation` | Eligibility entries on the source or its head after the subject was minted, or `null`. |
| `quarantine_reason` | Allowlisted code when the current head is quarantined. |
| `checked` | Conclusively observed. |

## Status

The summary applies these rules in order. The first rule that matches wins.

1. Unavailable record → `unknown`.
2. Subject quarantined → `quarantined`. Subject superseded, contradicted or forgotten → `inactive`.
3. A source's current head is quarantined → `quarantined`, forgotten → `revoked`, contradicted → `conflict`.
4. Lineage incomplete (gap, ambiguous head, cycle or depth cap) → `unknown`.
5. `review_current` → `revalidated`.
6. A revision changed, a source's eligibility changed since derivation, or the native verdict is stale → `stale`.
7. Eligibility history unknown → `unknown`.
8. Otherwise → `current`.

A known negative is never hidden by a gap. Status 3 wins over 4, and
`changed_ids`, `quarantined_ids` and `origin_matches_current=false` are kept
even when the status is `unknown`. Only `current` and `revalidated` say that
every source was conclusively checked and found acceptable at `journal_seq`.

## Reason codes

`RECORD_UNAVAILABLE`, `RECORD_QUARANTINED`, `RECORD_INACTIVE`,
`RECORD_ELIGIBILITY_CHANGED` (the active subject itself was quarantined and
restored at some point), `SOURCE_REVISED`, `SOURCE_QUARANTINED`,
`SOURCE_REVOKED`, `SOURCE_CONFLICTED`, `SOURCE_MISSING`,
`SOURCE_REVISION_AMBIGUOUS`, `SOURCE_ELIGIBILITY_CHANGED` (an active source had
eligibility changes after derivation, for example a quarantine followed by a
restore), `ELIGIBILITY_HISTORY_UNKNOWN`, `LINEAGE_DEPTH_EXCEEDED`,
`LINEAGE_CYCLE`, `REVIEW_NOT_CURRENT` (a review exists but no longer matches the
current heads) and `REVIEW_PREDATES_ELIGIBILITY_CHANGE`.

Codes are stable identifiers for programs and for translation. No message text
controls a branch.

## The four-row revalidation matrix

Hugging Face discussion #194015 asked how to tell four notes apart: written from
an older revision or from the current one, and reviewed or not. The legacy
`source_revisions()` tuple of the two reviewed notes is deliberately identical,
because it describes current validity. The observation adds the origin:

| Note | `status` | `origin_matches_current` | `revalidated` | `changed_ids` |
|---|---|---|---|---|
| Written from 8080 v1, source moved 8080 → 9090 → 8080, not reviewed | `stale` | `false` | `false` | `[v1]` |
| Same, reviewed | `revalidated` | `false` | `true` | `[v1]` |
| Written from 8080 v3 (the current head), not reviewed | `current` | `true` | `false` | `[]` |
| Same, reviewed | `revalidated` | `true` | `true` | `[]` |

Two identically worded notes, both reviewed, stay distinguishable through
`origin_matches_current`, `changed_ids`, `sources[].source_id` and `origin_ref`.
They share `dependency_revision` because they rely on the same current head.
Equal text is never used to infer the original revision, and a cleared stale
flag never rewrites the origin.

### Example

The two reviewed notes from the matrix after review. Ids are replaced by
readable labels and the second observation is abbreviated.

```json
{
  "schema": "mnemocore.memory-input-observation/1",
  "journal_seq": 7,
  "max_depth": 16,
  "requested_count": 2,
  "available_count": 2,
  "unavailable_ids": [],
  "observations": [
    {
      "memory_id": "note-old",
      "available": true,
      "status": "revalidated",
      "record_status": "active",
      "current_revision_id": "note-old",
      "derived": true,
      "origin_matches_current": false,
      "eligibility_changed_since_derivation": false,
      "source_revised_since_derivation": false,
      "stale_source_ids": [],
      "unavailable_source_ids": [],
      "revalidated": true,
      "review_recorded": true,
      "review_ref": "f349c81256244a268594506c7aa0bdf4",
      "review_current": true,
      "eligibility_changed_since_review": false,
      "eligibility_generation": 0,
      "lineage_complete": true,
      "required_count": 1,
      "checked_count": 1,
      "unchecked_ids": [],
      "changed_ids": ["src-v1-8080"],
      "quarantined_ids": [],
      "revoked_ids": [],
      "conflicted_ids": [],
      "truncated_at_ids": [],
      "cycle_detected": false,
      "quarantine_reason": null,
      "origin_ref": "f6663809143f7b66e24ab6d0e5169f407220fea2417bfb970a0ac36c72456ebd",
      "dependency_revision": "ab07af21f4db790e63ad4ffdaeb774f041208c0d5a24ba49b893544311fabe24",
      "reason_codes": ["SOURCE_REVISED"],
      "sources": [
        {
          "source_id": "src-v1-8080",
          "depth": 1,
          "present": true,
          "status": "superseded",
          "current_revision_id": "src-v3-8080",
          "current_revision_status": "active",
          "revision_matches": false,
          "eligibility_generation": 0,
          "eligibility_changed_since_derivation": false,
          "quarantine_reason": null,
          "checked": true
        }
      ]
    },
    {
      "memory_id": "note-fresh",
      "status": "revalidated",
      "origin_matches_current": true,
      "revalidated": true,
      "review_current": true,
      "changed_ids": [],
      "dependency_revision": "ab07af21f4db790e63ad4ffdaeb774f041208c0d5a24ba49b893544311fabe24",
      "reason_codes": [],
      "...": "remaining fields as above"
    }
  ]
}
```

## Quarantine and restore

Native MnemoCore semantics are preserved. After `quarantine()` and `restore()`
of a source, a review recorded before the quarantine matches the same heads
again, and `source_revisions()` reports `revalidated=True`. The observation
reports that native value in `revalidated`. It also reports
`eligibility_changed_since_derivation=true`, `eligibility_changed_since_review=true`,
`review_current=false` and status `stale`, so a strict consumer requires a fresh
review. Revision identity is untouched: `origin_matches_current` stays `true`,
because restore does not create a new revision. A review recorded after the
restore makes the note `revalidated` again. The eligibility history stays
visible. When the derived **note itself** is quarantined and restored after a
review, `review_current` becomes `false`, `eligibility_changed_since_review`
becomes `true` (`REVIEW_PREDATES_ELIGIBILITY_CHANGE`), and `status` becomes
`stale` so a strict consumer never treats the invalidated review as valid. A
never-reviewed restored note keeps `RECORD_ELIGIBILITY_CHANGED` and an
incremented `eligibility_generation`.

## Compatibility rules

- The API is additive. `source_revisions()`, `revalidate()`, receipts, context
  packs, cache-stable results, CLI and MCP output are unchanged.
  `SCHEMA_VERSION` stays 3: no tables, columns or indexes were added.
- The JSON shape is versioned by `schema`. Within
  `mnemocore.memory-input-observation/1`, fields are never removed or retyped,
  and the `status`, reason-code and quarantine-code vocabularies only grow.
  A consumer must treat an unknown status or code as not satisfying any
  requirement. A breaking change gets a new schema string.
- Every key is always present. Lists are sorted where the table says so.
  `to_dict()` is deterministic for an unchanged database.

## Limitations

- **Eligibility history comes from the audit journal.** It is complete for
  memories minted in this database. Rows imported from a bundle, and legacy rows
  written before the journal existed, have no per-memory mint entry, so their
  eligibility history before the import is `null` (`ELIGIBILITY_HISTORY_UNKNOWN`)
  and a derived record then reads `unknown` until it is reviewed again. No
  history is fabricated, and `updated_at` is never used to order events.
- **Imported/legacy `dependency_revision` across restore.** For a source with
  no mint entry in `audit_journal` (e.g., imported from a bundle),
  `eligibility_generation` stays `null` before and after a post-import
  `quarantine()` + `restore()`, so `dependency_revision` alone may not change.
  Consumers must also check `status` and `journal_seq`.
- **No review-policy generation.** A workflow policy change that should
  invalidate earlier reviews is the consumer's concern. MnemoCore has no such
  generation.
- **Present tense only.** The observation answers what holds now, at
  `journal_seq`. Historical as-of questions use `explain(valid_at=..., known_at=...)`
  and `history()`, which are unchanged. The observation does not take a
  timestamp, and no historical answer satisfies a present-tense requirement.
- **Snapshot, not a lease.** `journal_seq` identifies the state that was read. A
  write committed afterwards is not reflected. A consumer that acts later must
  re-observe, or compare `journal_seq`, inside its own transaction boundary.
  MnemoCore cannot hold a snapshot open across another database.
- **Tamper evidence is separate.** The observation trusts the database it reads,
  as `source_revisions()` does. Use `verify_chain()` (with the HMAC key, if one is
  configured) and `verify_commitments()` to detect tampering with the journal or
  the rows.
- **Cost.** One call walks only the requested lineage. It makes two ordered
  passes over the scope's audit journal (one for the native review, one for the
  eligibility history), so cost grows with the journal size of the scope as well.
  A local probe (Windows, Python 3.12, about 1,300 journal entries) measured a
  p50 of 3 ms for one note with 1 to 10 sources, 8 ms with 100 sources, 63 ms
  with 1,000 sources, 17 ms for a 16-level chain, 23 ms behind 100 revisions,
  and 47 ms for a batch of 100 notes. This is an indication, not a benchmark.
- **Not on CLI, MCP or REST yet.** The observation is a Python API. Exposing it
  through a tool protocol is a separate change.
