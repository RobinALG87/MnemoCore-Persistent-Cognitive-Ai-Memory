# MnemoCore

**Local-first, zero-dependency, bitemporal SQLite memory engine for AI agents.**

<p align="left">
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml"><img src="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI/CD Pipeline" /></a>
  <a href="https://pypi.org/project/mnemocore/"><img src="https://img.shields.io/pypi/v/mnemocore?style=flat-square&logo=pypi&logoColor=white&color=0969DA&label=PyPI" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/mnemocore/"><img src="https://img.shields.io/pypi/dm/mnemocore?style=flat-square&logo=pypi&logoColor=white&color=0969DA&label=downloads" alt="PyPI downloads" /></a>
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/stargazers"><img src="https://img.shields.io/github/stars/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory?style=flat-square" alt="GitHub stars" /></a>
  <a href="https://registry.modelcontextprotocol.io/v0/servers?search=mnemocore"><img src="https://img.shields.io/badge/MCP%20Registry-io.github.RobinALG87%2Fmnemocore--mcp-111827?style=flat-square" alt="Official MCP Registry" /></a>
  <a href="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory"><img src="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/badges/score.svg" alt="Glama MCP" /></a>
  <a href="https://huggingface.co/spaces/Granis87/MnemoCore-Demo"><img src="https://img.shields.io/badge/%F0%9F%A7%A0%20Live%20Demo-Hugging%20Face%20Space-FFD21E?style=flat-square" alt="Interactive Hugging Face Demo" /></a>
  <a href="https://huggingface.co/spaces/memroi/memroi-leaderboard"><img src="https://img.shields.io/badge/MemROI%20v9%20(v7.5.0)-107.6%2F110%20%7C%20index%2023.56-0f766e?style=flat-square" alt="MemROI Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
</p>

[Install](#install) · [Quickstart](#quickstart) · [Status](#status) · [Docs](#documentation) · [Live demo](https://huggingface.co/spaces/Granis87/MnemoCore-Demo)

## What it is

MnemoCore gives an AI agent durable memory in a single SQLite file. There is no Docker, Redis or vector database, and the core engine has no runtime pip dependencies.

- **Exact-scope memory.** Every record belongs to one `MemoryScope` (tenant, user, agent, project, session). Scoping fails closed.
- **Bitemporal history.** Updates supersede instead of overwrite, so you can ask what was true at a time and what was known at a time.
- **Hybrid retrieval without an LLM — boosted by your running agent (v7.x).** SQLite FTS5 BM25 plus 256-bit binary vectors, with optional agent-supplied search `queries` and write-time `keywords` fused locally via RRF (local ONNX embeddings are an optional extra).
- **Short, dense search answers (v8.0.0).** The MCP server's `memory_search` returns compact plain-text answers by default: the first five results always show a passage within a 6,000-character budget, fail-closed `omitted_tail` counts budget-emptied tail hits, and frame-protected `render_search_text()` output preserves original characters. `response_format="full"` and `--max-total-chars 0` restore whole texts.
- **Auditable.** Hash-chained audit journal, content commitments, physical `erase()`, provenance tracking with quarantine, read-time flags on derived notes whose sources were revised, and portable hash-verified bundles.
- **Three ways in.** A Python API, the `mnemocore-v3` CLI, and a stdio MCP server (`mnemocore-mcp`, read-only tools by default). An optional FastAPI app is available. "Read-only" gates the *tool surface*: the store file is still opened for reading, so point `--db` at an existing database if you need a read-only mount.

Independent end-to-end benchmark ([MemROI `v9-season1`](https://huggingface.co/spaces/memroi/memroi-leaderboard), `mnemocore==7.5.0` as-shipped, 5 repeats, zero LLM/embedding calls, snapshot as of 2026-12-23 across 15 memory arms, [dataset](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1)):

| Metric | MnemoCore `v7.5.0` | Rank / Context (as of 2026-12-23, 15 memory arms) |
| --- | --- | --- |
| Judged fields | **107.6 / 110** (`97.8%`) | Rank **2 of 15** memory arms (`kyb_journal`: `109.0`; `raw_history` reference: `109.2`) |
| Literal fields (no judge) | **100.2 / 110** | Rank **1 of 15** memory arms |
| Manual audit | **107.2 / 110** (`W=2.8`, `U=0.0`) | Rank **3 of 15** memory arms (`kyb_journal`: `108.4`, `claude_mem`: `107.8`) |
| Build cost / MemROI Index (`λ=10, k=10`) | **$0.00** / **23.56** (`20.47–28.69`) | Rank **7 of 15** memory arms (`langmem`: `57.70`, `ledgermind`: `54.06`, `claude_mem`: `52.96`, `hindsight`: `46.55`, `kyb_journal`: `39.95`, `honcho`: `31.26`; `agent×=10.01`, untruncated payloads; `sqlite_fts5`: `−6.13`, rank 13 of 15) |

> *Honest note:* All figures above are published **`v7.5.0`**, whose `memory_search` defaulted to untruncated verbatim records (keeping `agent×` at `10.01×` `no_memory`). `W` is the mean number of incorrect fields per run (not a weight). `v8.0.0` switches `memory_search` defaults to response-budgeted excerpts (`max_total_chars=6,000`, with the first five results always showing a passage) and compact plain-text MCP output; no live MemROI measurement exists for `v8.0.0` yet, and no estimated index is published here.

Offline retrieval-only replays (`v7.1.0`, `mode=hybrid_fts5`, `embedder=None` — **retrieval-only, not QA accuracy**; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md)):

| Benchmark | Setting | Retrieval-only result |
| --- | --- | --- |
| LongMemEval-S (`n=500`) | `granularity=session`, no embedder | **88.6%** R@1 / **97.6%** R@5 (`10.3 ms` warm p50) |
| LongMemEval-S (`n=500`) | `granularity=turn`, baseline / cached `+MQ` | **75.8%** answer-turn@5; **90.4%** R@1 / **99.4%** R@5 with `+MQ` |
| Zero-overlap paraphrases (`n=48` / 247 turns) | `granularity=turn/fact`, keywords + multi-query | **0.0% → 95.8%** R@5 |

The full inventory, split into stable and experimental features, is in [docs/FEATURES.md](docs/FEATURES.md).

<p align="center">
  <img src="docs/assets/aba_demo.gif" alt="MnemoCore v7.5.0 ABA Bug Demo" width="820" />
</p>

Offline comparison subtest (`python -m benchmarks.aba_comparison_bench`, zero API keys): MnemoCore **6/6** (`6.11 ms` median local read) vs. naive `text_match` **1/6** and `latest_row_only` **1/6** across ABA (`8080 -> 9090 -> 8080`), unreviewed identical siblings, quarantined upstream sources, and `Review -> quarantine -> restore`.

## Who it is for

Developers building coding agents, assistants and agent frameworks who want memory that is local, inspectable and deletable, and who work with one process family and one machine at a time (Claude Code, Cursor and Codex through MCP, or your own agent through Python).

It is not a hosted service, not a multi-node store and not a general vector database.

### Why one SQLite file instead of a vector DB stack?

| Dimension | MnemoCore (single SQLite file) | Typical vector DB / hosted memory stack |
| --- | --- | --- |
| Runtime dependencies | Zero (Python stdlib + SQLite FTS5) | Docker, server daemon, vector index, & external embedder |
| Write cost | ~10 ms local SQLite write; zero API calls | Embedding + network hop per write |
| History & erasure | Bitemporal supersession + physical `erase()` & hash chain | In-place upsert/delete; stale derived notes linger |
| Taint & injection defense | Monotonic `SourceTrust`, `quarantine()`, staleness verdicts | Flat trust; derived notes can launder untrusted inputs |
| MCP default posture | Read-only stdio tools by default (`--allow-write` opt-in) | Broad read/write or daemon port exposure |

## Install

```bash
pip install mnemocore
uvx --from mnemocore mnemocore-mcp   # stdio MCP server (read-only by default; Claude Code, Codex, Cursor, Gemini)
```

Optional extras: `mnemocore[semantic]` (local ONNX embeddings), `mnemocore[server]` (FastAPI and Uvicorn), `mnemocore[mcp]` (official MCP SDK), `mnemocore[all]` (server and mcp), `mnemocore[dev]` (tests and tooling). From a source checkout use `pip install -e ".[dev]"`.

## Quickstart

### Python (zero runtime dependencies)

```python
from mnemocore import MemoryScope, SyncAgentMemory

with SyncAgentMemory.open("demo.db", scope=MemoryScope(user_id="dev", agent_id="demo")) as mem:
    mem.remember("Primary database runs PostgreSQL 16 on port 5432.")
    hits = mem.recall("PostgreSQL port")
    print(hits[0].memory.content)
```

`SyncAgentMemory.recall()` is plain full-text search. The CLI, the MCP server and the benchmark results above use the hybrid runtime, which adds vector similarity, time phrases and graph links on the same file:

```python
from mnemocore import MemoryScope, SyncHybridMemoryRuntime

scope = MemoryScope(user_id="dev", agent_id="demo")
with SyncHybridMemoryRuntime.open("demo.db", scope=scope) as rt:
    for hit in rt.recall(scope, "which ports does the database use?", limit=3):
        print(round(hit.score, 2), hit.memory.content)
```

### MCP Client (Claude Code, Codex, Cursor, Windsurf)

Read-only by default — pass `--allow-write --admission strict` only when you want the agent to persist new memories:

```bash
claude mcp add mnemocore -- uvx --from mnemocore mnemocore-mcp --db ./memory.db
codex mcp add mnemocore -- uvx --from mnemocore mnemocore-mcp --db ./memory.db
```

Or add the JSON config directly for Cursor / Windsurf:

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "uvx",
      "args": [
        "--from", "mnemocore", "mnemocore-mcp",
        "--db", "./memory.db",
        "--tenant", "local",
        "--user", "default",
        "--agent", "default"
      ]
    }
  }
}
```

Or from the shell: `mnemocore-v3 --db ./memory.db remember "Use WAL mode for SQLite."` and `mnemocore-v3 --db ./memory.db recall "SQLite journal mode"`. `mnemocore-v3` and `mnemocore-mcp` share the same scope defaults, so both operate on the same memories. See [docs/CLI.md](docs/CLI.md) and [docs/AGENT_MEMORY_INTEGRATIONS.md](docs/AGENT_MEMORY_INTEGRATIONS.md) for Claude Code, Codex, Cursor, and Windsurf configs.

<details>
<summary><strong>Advanced example: provenance, monotonic taint, quarantine &amp; prompt-cache-stable context</strong></summary>

```python
from mnemocore import (
    DecayConfig,
    HybridRetriever,
    MemoryKind,
    MemoryScope,
    SourceTrust,
    SyncAgentMemory,
    compile_cache_stable_context,
    measure_prefix_stability,
)
from mnemocore.hybrid import RetrievalRequest

scope = MemoryScope(tenant_id="acme", user_id="alice", agent_id="ops-bot")

with SyncAgentMemory.open("./memory.db", scope=scope) as memory:
    memory.upsert_block("rules", "Always run pytest before merge.", owner_agent_id="ops-bot")
    ext = memory.remember(
        "External webhook reported port 8080 timeout.",
        kind=MemoryKind.OBSERVATION,
    )  # plain remember() is stored as external_untrusted
    # Monotonic taint: derived summary stays external_untrusted even if USER_DIRECT is requested
    derived = memory.remember_derived(
        "Summary: port 8080 timeout reported.",
        source_memory_ids=[ext.id],
        requested_trust=SourceTrust.USER_DIRECT,
    )

    # Prompt-cache-stable prefix + dynamic per-turn tail
    turn1 = compile_cache_stable_context(memory.list(limit=100), blocks=memory.list_blocks())
    memory.remember("Confirmed root cause: firewall rule update.", kind=MemoryKind.FACT)
    turn2 = compile_cache_stable_context(memory.list(limit=100), blocks=memory.list_blocks())
    assert measure_prefix_stability(turn1, turn2)["is_append_only"] is True

    # Inspect downstream blast radius & quarantine/restore cleanly
    blast = memory.trace_downstream(ext.id)
    assert derived.id in blast.affected_ids
    memory.quarantine(ext.id, reason="unverified_webhook")
    memory.restore(ext.id, reason="confirmed_incident")

    # Kind-aware decay half-lives (observations decay in 14d; preferences stay at 1.0)
    retriever = HybridRetriever(fusion_mode="convex")
    response = retriever.retrieve_with_abstention(
        RetrievalRequest(scope=scope, query="firewall rule", limit=5),
        memory.list(limit=100),
        decay=DecayConfig.kind_aware(),
    )
```

</details>

## Status

MnemoCore `8.x` is classified as **Production/Stable** on PyPI for its stable surface and SQLite schema v3. Always keep backups of your SQLite store before upgrades; experimental modules under `mnemocore.experimental` are excluded from semantic-version guarantees (see [docs/BETA_POLICY.md](docs/BETA_POLICY.md) for historical beta caveats).

- **Released version:** 8.0.0 on GitHub Release, PyPI, Hugging Face Model/Space, and the Official MCP Registry (`io.github.RobinALG87/mnemocore-mcp`, synced via `mcp-registry-publish.yml` / `release-publish.yml`). See [docs/ROADMAP.md](docs/ROADMAP.md) for the change summary and release-channel status.
- **MemROI leaderboard (published `v7.5.0`, protocol v9 season 1, as of 2026-12-23):** MnemoCore `v7.5.0` ranks **7 of 15** memory arms with MemROI Index **23.56** (after `kyb_journal` was published on 2026-12-23 at `39.95`; leader: `langmem` at `57.70`). The `sqlite_fts5` baseline arm sits at **−6.13** (rank 13 of 15). MnemoCore's build cost is $0 (local, no API charge). **No live measurement of `v8.0.0` exists yet** — no estimated index is published, and official placement requires a live run and maintainer re-run.
- **Stable surface:** the 120 names exported from `mnemocore`, the CLI, the MCP server and the REST layer (for single-machine local/embedded use with explicit scopes and backups).
- **Experimental:** everything in `mnemocore.experimental` (36 names: dreamer model execution, ground-truth sleep, conformal risk control, contradiction detection, utility readers and verifier receipts, the deterministic retriever, tier and graph projections). These are implemented and tested but no shipped surface calls them. They are not covered by semantic versioning. The 17 of them that used to be in the top-level `mnemocore` namespace still import from there for one release and emit a `DeprecationWarning`; import everything from `mnemocore.experimental`. Details: [docs/FEATURES.md](docs/FEATURES.md).
- **Tests:** 2,750 offline tests collected in the CI `test-v3` selection on `v8.0.0` (`2,748 passed, 2 skipped` on Windows CPython 3.12; Linux CI verifies Python 3.10–3.13; up from 2,061 on `v7.5.0` `ed7af5e`, 1,805 on `v7.4.0`, 1,679 on `v7.2.0` and 1,594 on tagged `v7.1.0` `2b63d0e`, including 14 Hypothesis property/fuzz tests), collected with the command in [docs/TEST_LANES.md](docs/TEST_LANES.md). No external service or API key is needed.
- **Benchmarks:** the retrieval, consequence and source-revision benchmarks in `benchmarks/` are deterministic synthetic tests on small generated corpora (66 records for retrieval). They check behavior (scope isolation, bitemporal updates, abstention, packing, staleness of derived notes) and are not real-world accuracy numbers. Offline **retrieval-only** replays on LongMemEval-S (`n=500`, `session` and `turn` granularities, `hybrid_fts5` without embedder) and a zero-overlap paraphrase set (`n=48`) are recorded on `v7.1.0` (`2b63d0e`) in [docs/PERFORMANCE.md](docs/PERFORMANCE.md); the plain LongMemEval-S replay was repeated after `v7.4.0` with the same `hybrid_fts5` quality figures and can be run with [`benchmarks/longmemeval_retrieval.py`](benchmarks/README.md) — **retrieval-only, not QA accuracy**. **No end-to-end QA (LLM-judged) numbers exist yet.** The QA harnesses (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`) are verified offline only, and their prompts must be checked against the official repositories before any QA number is published. Latency figures live in one place: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
- **Known gaps:**
  - Core recall needs a SQLite build with FTS5.
  - By default a query must use the same word form as the memory. For Swedish and Norwegian, `--language nordic` (CLI, MCP) or `language="nordic"` (Python, REST) links word forms by rule and keeps `å/ä/ö/æ/ø` distinct; compounds and vowel changes are not covered. See [docs/V3_HYBRID_RUNTIME.md](docs/V3_HYBRID_RUNTIME.md).
  - The dreamer is plan-only from the CLI. Model execution is experimental.

Deterministic retrieval benchmark (synthetic, quality only, `v7.1.0` `2b63d0e`):

| Mode | Recall@1 | Recall@5 | MRR | Scope isolation | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% |
| `hybrid` | 93.8% | 100.0% | 0.969 | 100.0% | 75.0% |
| `hybrid_fts5` | 87.5% | 93.8% | 0.906 | 100.0% | 100.0% |

Reproduce with `PYTHONPATH=src python benchmarks/retrieval_eval.py`. Scores near 100% on a corpus this small and this clean say little about messy real data.

## Documentation

- [Quickstart](docs/AGENT_MEMORY_QUICKSTART.md) · [Features](docs/FEATURES.md) · [Architecture](docs/ARCHITECTURE.md) · [Hybrid runtime](docs/V3_HYBRID_RUNTIME.md)
- [API reference](docs/API.md) · [CLI reference](docs/CLI.md) · [Configuration](docs/CONFIGURATION.md) · [Deployment](docs/DEPLOYMENT.md) · [Operations runbook](docs/OPERATIONS_RUNBOOK.md) · [EU AI Act Art. 12 mapping](docs/compliance/article-12-mapping.md)
- [Forgetting and erasure](docs/FORGETTING.md) · [Event ledger and audit journal](docs/EVENTS.md) · [Glossary](docs/GLOSSARY.md)
- [Performance and benchmarks](docs/PERFORMANCE.md) · [Benchmark suite](benchmarks/README.md) · [Test lanes and CI](docs/TEST_LANES.md)
- [Bounded dreamer](docs/DREAM.md) · [Guided onboarding](docs/ONBOARDING.md)
- [Integrations](integrations/README.md) and [framework adapters](docs/AGENT_MEMORY_INTEGRATIONS.md). Live adapters ship in `src/mnemocore/integrations/` and `mnemocore.mcp`; the top-level `integrations/` directory holds client templates only.
- Optional REST API: `pip install "mnemocore[server]"`, then `mnemocore.api.create_v3_app(sqlite_path, scope_authorizer=...)`.
- Registry manifests: [server.json](server.json) (official MCP Registry, `io.github.RobinALG87/mnemocore-mcp`), [smithery.yaml](smithery.yaml), [glama.json](glama.json)
- [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Archived pre-v3 notes](docs/archive/README.md)
- [Full-system review, 2026-12-15](docs/reviews/2026-12-15-full-system-review.md): what was audited, every finding with its evidence, what was fixed and what was deliberately left as documented behaviour — 40 findings in pass 1 (§1-§12) plus 20 in the follow-up pass over the fixed state (§13)
- [Security policy](SECURITY.md) · [Beta policy](docs/BETA_POLICY.md) · [Contributing](CONTRIBUTING.md)

## Related Tools

- **[agent-evidence](https://github.com/RobinALG87/agent-evidence)** — Deterministic, zero-dependency trace verification, claim grounding, and fail-closed release gate for AI agents (CLI, Python, MCP, GitHub Action, in-toto DSSE). Pairs naturally with MnemoCore for end-to-end auditable agent workflows.
- **[agent-firewall](https://github.com/RobinALG87/agent-firewall)** — Deterministic, zero-dependency stdio MCP security proxy with tool pinning, durable taint tracking, and secret scrubbing.

Together they form a local-first, zero-dependency 3-layer stack: **MnemoCore** (memory) → **agent-firewall** (runtime proxy) → **agent-evidence** (trace & release gate).

If MnemoCore saves you from running a vector DB stack for local agent memory, consider starring the repository so others can find it.

## License

MIT, see [LICENSE](LICENSE).

<!-- mcp-name: io.github.RobinALG87/mnemocore-mcp -->
