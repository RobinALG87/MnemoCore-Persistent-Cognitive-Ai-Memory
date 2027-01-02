# EU AI Act Article 12 (Record-Keeping) — Technical Capability Mapping

> **Important disclaimer:** This document is a technical mapping of MnemoCore capabilities to the engineering requirements referenced in Regulation (EU) 2024/1689 (EU AI Act) **Article 12 (Record-keeping)**. It is **not legal advice**, **not a conformity assessment**, and **not a certification** that any AI system using MnemoCore is compliant with the EU AI Act. Providers and deployers remain solely responsible for legal classification, Annex III conformity, human oversight, retention periods, and system-level logging.

---

## 1. Scope & Deployment Boundary

- **Covered surface:** Local/embedded single-machine `AgentMemory` / `SyncAgentMemory`, `mnemocore` CLI, `mnemocore-mcp` stdio server, and `mnemocore.portable/1` bundles backed by SQLite Schema v3.
- **Explicit boundary for HTTP / multi-tenant deployments:** Optional `mnemocore[server]` (`create_v3_app`) is a single-worker HTTP adapter requiring caller-supplied `ScopeAuthorizer` (for example `StaticTokenScopeAuthorizer`), TLS termination, and ingress controls. **Multi-tenant enterprise SaaS operation is NOT derived from local-first support and requires a separate architecture and security audit.**

---

## 2. Article 12 Requirement-to-Implementation Mapping

| Article 12 Engineering Concern | Shipped MnemoCore Capability | Code & Verification Evidence | Operator Responsibilities & Gaps |
| --- | --- | --- | --- |
| **Automatic recording of events over the lifecycle** (Art. 12(1)) | Append-only `memory_events` table and content-free `audit_journal` recording `remembered`, `superseded`, `quarantined`, `restored`, `forgotten`, `erased`, `block_written`, `block_deleted`, `revalidated`, and `bundle_imported` events with UTC timestamps. | `src/mnemocore/agent_memory/hashchain.py`, `sqlite_writes.py`, `blocks.py`; verified by `tests/agent_memory/test_hashchain_and_schema_v3.py`, `test_blocks_audit.py`. | MnemoCore logs **memory-store lifecycle events**, not external LLM prompts/completions, tool invocations outside MnemoCore, or application-level decisions. |
| **Tamper-evident integrity & traceability** (Art. 12(1)-(2)) | Per-scope hash-chained `audit_journal` (`verify_chain()`), SQLite `UPDATE`/`DELETE` immutability triggers (`REQUIRED_AUDIT_TRIGGERS`), salted 256-bit content/metadata/block commitments (`verify_commitments()`), and self-hashing `StoreManifest` (`manifest()`). | `src/mnemocore/agent_memory/hashchain.py`, `manifest.py`; `mnemocore verify` and `manifest`; verified by `test_commitment_verification.py`, `tests/test_security_and_core_properties.py`. | **Unkeyed chains only detect accidental corruption.** Against a DB writer attacker, operators **must** supply an `hmac_key` **and** persist external head anchors (`expected_head_seq` / `expected_head_hash`) out-of-band to detect tail truncation. |
| **Traceability of derived outputs & stale sources** (Art. 12(2)) | `remember_derived()` tracks monotonic taint (`SourceTrust`), `derived_from` lineage, and caveats; `source_revisions()` flags `source_revised_since_derivation` at read time across ABA revisions; `revalidate()` records content-free ancestry digests in `audit_journal`. | `src/mnemocore/agent_memory/provenance.py`, `sqlite_revision.py`, `context.py`; verified by `test_source_revision.py`, `benchmarks/source_revision_eval.py` (18/18). | Over HTTP, recall and `GET /v3/memories/{memory_id}` return staleness verdicts. Nothing stops a program from using a stale note: it has to read the verdict. |
| **Input / reference-database identification** (Art. 12(3)(b)-(d)) | Exact 5-tuple `MemoryScope` isolation (`tenant_id`, `user_id`, `agent_id`, `project_id`, `session_id`), bitemporal `[valid_from, valid_to)` and `known_at` queries (`history()`, `explain()`), and `mnemocore.portable/1` canonical SHA-256 + optional HMAC-SHA256 bundles. | `src/mnemocore/agent_memory/models.py`, `sqlite_explain.py`, `portable.py`; verified by `test_sqlite_timeline.py`, `test_portable_bundle.py`, `benchmarks/asi06_security_eval.py` (55/55). | Operators must maintain consistent scope assignment and signed bundle key management. |
| **GDPR erasure vs. audit continuity** | Physical `erase()` removes target rows, salts, FTS5 shadow rows, utility rows, and `<db>.hybrid.db` sidecar bytes via `VACUUM` + atomic swap while appending a content-free `erased` entry so `verify_chain()` stays valid. | `src/mnemocore/agent_memory/erasure.py`; verified by `test_erasure.py`, `benchmarks/asi06_security_eval.py`. | `os.replace` does not zero freed OS filesystem blocks; full-disk encryption and retention policies remain operator responsibilities (see [FORGETTING.md](../FORGETTING.md)). |
| **Human verification & access control** (Art. 12(3)(d)) | Read-only default `mnemocore-mcp`; `--memory-review assisted` proposals-only mode with out-of-band allowlists; REST `create_v3_app` fails closed (`503`/`403`) unless a `ScopeAuthorizer` returns exact `True`; optional `rate_limit_per_minute` and CSP/security headers. | `src/mnemocore/mcp/v3_stdio.py`, `src/mnemocore/api/v3_app.py`, `scope_authorization.py`; verified by `test_v3_api_security_audit.py`, `test_v3_http_hardening.py`. | MnemoCore does not provide an identity provider (OIDC/SAML/RBAC), centralized SIEM export, or multi-tenant enterprise isolation guarantees. |

---

## 3. Verification Commands

Run locally from a source checkout (`PYTHONPATH=src`):

```bash
mnemocore --db ./memory.db verify
mnemocore --db ./memory.db manifest --json
PYTHONPATH=src python benchmarks/asi06_security_eval.py
PYTHONPATH=src python benchmarks/source_revision_eval.py
```

See [SECURITY.md](../../SECURITY.md), [OPERATIONS_RUNBOOK.md](../OPERATIONS_RUNBOOK.md), and [DEPLOYMENT.md](../DEPLOYMENT.md) for operational controls and limits.
