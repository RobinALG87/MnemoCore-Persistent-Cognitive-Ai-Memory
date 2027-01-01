<p align="center">
  <img src="https://raw.githubusercontent.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/main/docs/assets/mnemocore_hero.png" alt="MnemoCore — Local-First, Zero-Dependency Bitemporal SQLite Memory for AI Agents" width="100%" />
</p>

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
  <a href="https://huggingface.co/spaces/memroi/memroi-leaderboard"><img src="https://img.shields.io/badge/MemROI%20v9%20(v8.4.0)-108.6%2F110%20%7C%20index%2052.65%20(%231%2F17%20k%3D1)-0f766e?style=flat-square" alt="MemROI Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Core%20Dependencies-Zero%20(stdlib)-2ea44f?style=flat-square" alt="Zero Core Dependencies" />
  <img src="https://img.shields.io/badge/Persistence-SQLite%20Bitemporal-003B57?style=flat-square" alt="SQLite Bitemporal" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
</p>

[Install](#install) · [Quickstart](#quickstart) · [Status](#status) · [Docs](#documentation) · [Live demo](https://huggingface.co/spaces/Granis87/MnemoCore-Demo)

## Try it locally

A staging service moves from port 8080 to 9090 and back to 8080. Two smoke-test checklists now say exactly the same thing. Which one was written against a source that has since changed?

[Run the example](examples/mnemocore_demo.py) from a checkout with Python 3.10+ and SQLite FTS5, preferably in a fresh virtual environment. It uses a temporary database and needs no agent or API key.

```sh
python -m pip install mnemocore==8.4.0
python examples/mnemocore_demo.py
```

The example reopens the database and checks the source of each checklist. The earlier checklist returns `True` for `source_revised_since_derivation`, the newer one returns `False`. This tells you which note to review. It requires explicit source links and cannot tell whether a note is factually wrong.

When using the editor plugin manifests (Claude Code, Codex, Gemini CLI), the MCP server starts in read-only mode by default; write your first memories via the CLI (`mnemocore`) or opt in to MCP writes with `--allow-write`.

## What it is

MnemoCore gives an AI agent durable memory in a single SQLite file. There is no Docker, Redis or vector database, and the core engine has no runtime pip dependencies.

- **Exact-scope memory.** Every record belongs to one `MemoryScope` (tenant, user, agent, project, session). Scoping fails closed.
- **Bitemporal history.** Updates supersede instead of overwrite, so you can ask what was true at a time and what was known at a time.
- **Hybrid retrieval without an LLM — boosted by your running agent (v7.x).** SQLite FTS5 BM25 plus 256-bit binary word fingerprints (`BinaryHDV`, not neural embeddings), with optional agent-supplied search `queries` and write-time `keywords` fused locally via RRF (local ONNX embeddings are an optional extra).
- **Short, dense search answers (v8.0.0).** The MCP server's `memory_search` returns compact plain-text answers by default: the first five results always show a passage within a 6,000-character budget, fail-closed `omitted_tail` counts budget-emptied tail hits, and frame-protected `render_search_text()` output preserves original characters. `response_format="full"` and `--max-total-chars 0` restore whole texts.
- **Session briefs, health checks & value history (v8.3.0).** Built-in `session-brief`, `doctor`, `list`, `history` / MCP `memory_history`, and `--workspace auto`. `supersede`, `forget`, and `quarantine` flag derived memories affected by the change, exact short hex IDs resolve cleanly among longer IDs, and dated searches run faster with improved English plural/singular recall.
- **Deep diagnostics, update previews, local embeddings & precision hints (v8.4.0).** Read-only `doctor --deep` and `suggest-update`, opt-in CLI/MCP `--semantic` local ONNX search, `weak_match` low-evidence flags, REST source-revision warnings, single-snapshot `session-brief`, and upgraded `later_related` / compact framed `recall-hook` with structural field-collision and abbreviation-aware splitting.
- **Auditable.** Hash-chained audit journal, content commitments, physical `erase()`, provenance tracking with quarantine, read-time flags on derived notes whose sources were revised, and portable hash-verified bundles.
- **Three ways in.** A Python API, the `mnemocore` CLI, and a stdio MCP server (`mnemocore-mcp`, read-only tools by default). An optional FastAPI app is available. "Read-only" gates the *tool surface*: the store file is still opened for reading, so point `--db` at an existing database if you need a read-only mount.

<p align="center">
  <img src="https://raw.githubusercontent.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/main/docs/assets/mnemocore_architecture.png" alt="MnemoCore Architecture — Zero-Dependency Local Memory Engine" width="100%" />
</p>

Independent end-to-end benchmark ([MemROI `v9-season1`](https://huggingface.co/spaces/memroi/memroi-leaderboard), `mnemocore==8.4.0`, [`sl4m3/memroi` `39e2fe1`](https://github.com/sl4m3/memroi/commit/39e2fe1), `semantic-judge-v2` 2026-12-31; `17` arms, `15` memory arms, `24` probes, `110` fields, `5` repeats/arm, `λ=10`, `R=323/24`, zero LLM/embedding calls, [dataset](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1)):

| Metric | MnemoCore `v8.4.0` | Rank / Context (2026-12-31, `17` arms / `15` memory arms) |
| --- | --- | --- |
| MemROI Index (`λ=10, k=1`) | **52.65** | **#1/17** arms (up `+16.2%` from `v8.1.0`: `45.31`, `v8.0.0`: `40.27`, `v7.5.0`: `23.56`) |
| MemROI Index (`λ=10, k=10`) | **52.65** | **#2/15** memory arms (`#2/17` overall; a scenario in which the memory model costs a tenth of the agent model, which changes nothing at `build×=0.00`; up from `v8.1.0`: `#3/17`, `v8.0.0`: `#5/17`) |
| Accuracy (`semantic-judge-v2`) | **108.6 / 110** (`98.7%`, `108–109` per repeat) | **#1/15** memory arms; `W=1.4`, `U=0.0`, `0` tool errors, `0` clamps |
| Literal fields (no judge) | **101.6 / 110** (`92.4%`) | **#1/15** memory arms (zero LLM judge) |
| Agent / build cost | **`agent×=2.75`** (`$0.0282`) / **`build×=0.00`** (`$0`) | Down from `v8.1.0`: `agent×=3.41` (`$0.0350`), `v8.0.0`: `3.77` (`$0.0387`), `v7.5.0`: `10.01`; tool-result tokens `~118–132k` (down from `~198–230k`) |

Selected live leaderboard comparison (`v9-season1`, 2026-12-31 `semantic-judge-v2`):

| Arm | `k=1` Index | `k=10` Index | Score (`/110`) | Literal (`/110`) | `agent×` | `build×` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mnemocore v8.4.0`** | **52.65** (`#1/17`) | **52.65** (`#2/17`) | **108.6** (`#1/15`) | **101.6** (`#1/15`) | 2.75 | **0.00** |
| `ledgermind 5.10.0` | 44.18 (`#2/17`) | **56.83** (`#1/17`) | 107.0 | 98.8 | 1.59 | 1.25 (`$0.1722`) |
| `kyb_journal` | 37.40 (`#3/17`) | 37.40 (`#6/17`) | 107.8 | 98.2 | 4.58 | 0.00 |
| `claude_mem` | 34.92 (`#4/17`) | 47.79 (`#3/17`) | 106.8 | 95.4 | 2.79 | 3.00 |
| `langmem` | 30.42 (`#5/17`) | 43.72 (`#4/17`) | 103.0 | 92.4 | 1.80 | 2.42 |
| `hindsight` | 29.52 (`#6/17`) | 42.00 (`#5/17`) | 89.6 | 82.2 | 1.27 | 1.64 |
| `raw_history` *(baseline)* | 19.02 (`#8/17`) | 19.02 (`#8/17`) | 109.2 | 102.6 | 23.77 | 0.00 |
| `sqlite_fts5` *(baseline)* | -6.13 (`#15/17`) | -6.13 (`#15/17`) | 76.2 | 73.0 | 1.98 | 0.00 |

> *Honest note:* **`k=1` vs `k=10`:** `k` is the price of the agent model divided by the price of the memory model. `k=1` is what was measured: one model at one price. There `mnemocore v8.4.0` ranks **`#1/17`** (`52.65`, ahead of `ledgermind 5.10.0` at `44.18`). `k=10` is a scenario in which building the memory is ten times cheaper per token. There `mnemocore v8.4.0` stays at `52.65` (**`#2/15`** memory arms / **`#2/17`** overall) because its build cost is already `$0`, trailing `ledgermind 5.10.0` (`56.83`) and ahead of `claude_mem` (`47.79`). Results come from **`24` probes and `5` repeats/arm** — treat small differences cautiously. `W` is the mean number of incorrect fields per run (not a weight); `U` is unanswered fields. Compared to `v8.1.0` (`45.31`, `P=108.2`, `W=1.8`, `agent×=3.41`, `$0.0350`, tool-result tokens `~198–230k`), `v8.4.0` gained `+7.34` (`+16.2%`) with `W=1.4`, `U=0.0`, `0` tool errors, `0` clamps, simulated agent cost `$0.0282` (`agent×=2.75`), and tool-result tokens down to `~118–132k`.

Offline retrieval-only replays (`mode=hybrid_fts5`, `embedder=None` — **retrieval-only, not QA accuracy**; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and [docs/SEARCH_EVALUATION.md](docs/SEARCH_EVALUATION.md)). The first two rows use the shipped `v8.3.0` / `v8.4.0` MCP/CLI defaults (with records at their real age; `v8.4.0` is 500/500 identical to `v8.3.0` at turn granularity); the last two were measured on `v7.1.0` without age decay or graph/PPR steps:

| Benchmark | Setting | Retrieval-only result |
| --- | --- | --- |
| LongMemEval-S (`n=500`) | one record per session, as shipped | **87.6%** R@1 / **97.8%** R@5 (`v8.2.0`: 88.0% / 97.4%) |
| LongMemEval-S (`n=500`) | one record per turn, as shipped | **86.8%** R@1 / **96.0%** R@5; **76.8%** answer-turn@5 (`v8.2.0`: 86.0% / 95.0%; 75.0%) |
| LongMemEval-S (`n=500`) | one record per turn, with cached reformulations (`queries`) | **90.4%** R@1 / **99.4%** R@5 |
| Zero-overlap paraphrases (`n=48` / 247 turns) | keywords + multi-query | **0.0% → 95.8%** R@5 |

The full inventory, split into stable and experimental features, is in [docs/FEATURES.md](docs/FEATURES.md).

<p align="center">
  <img src="https://raw.githubusercontent.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/main/docs/assets/aba_demo.gif" alt="MnemoCore ABA Bug Demo" width="820" />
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
```

To give Claude Code, Codex, Cursor or Windsurf a memory, see [MCP client](#mcp-client-claude-code-codex-cursor-windsurf). That needs only [`uv`](https://docs.astral.sh/uv/), not this install.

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

`SyncAgentMemory.recall()` is plain full-text search. The CLI, the MCP server and the benchmark results above use the hybrid runtime, which adds 256-bit binary word/trigram fingerprints (`BinaryHDV`, not neural embeddings by default) and time phrases on the same file:

```python
from mnemocore import MemoryScope, SyncHybridMemoryRuntime

scope = MemoryScope(user_id="dev", agent_id="demo")
with SyncHybridMemoryRuntime.open("demo.db", scope=scope) as rt:
    for hit in rt.recall(scope, "which ports does the database use?", limit=3):
        print(round(hit.score, 2), hit.memory.content)
```

### MCP Client (Claude Code, Codex, Cursor, Windsurf)

One memory for all your projects, which the agent can read and add to (omit `--allow-write` if you want read-only tools only):

```bash
claude mcp add -s user mnemocore -- uvx --from mnemocore mnemocore-mcp --db ~/.mnemocore/memory.db --allow-write --admission strict
codex mcp add mnemocore -- uvx --from mnemocore mnemocore-mcp --db ~/.mnemocore/memory.db --allow-write --admission strict
```

- **`--allow-write` lets the agent save, correct and forget memories.** Without it the server only reads, and a new database stays empty until you fill it with the CLI or Python. Leave it out when others, or text you do not trust, could steer the agent.
- **`--admission strict` refuses secrets, noise and duplicates** before they are saved.
- **A path like `./memory.db` depends on the folder the client starts in**, so each folder gets a database of its own. For one memory per project, run the first command in each project without `-s user`, and end it with `--workspace <project>` (with an explicit absolute path). Do not put `${CLAUDE_PROJECT_DIR}` inside a shell `claude mcp add` command — bash and PowerShell expand it to an empty string and point `--db` at `/memory.db`. `${CLAUDE_PROJECT_DIR}` only expands inside Claude Code's JSON hook/MCP config files. On Windows, quote paths containing spaces and prefer forward slashes (or escaped `\\`) inside JSON configs.

Or add the JSON config directly for Cursor / Windsurf:

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "uvx",
      "args": [
        "--from", "mnemocore", "mnemocore-mcp",
        "--db", "~/.mnemocore/memory.db",
        "--allow-write",
        "--admission", "strict"
      ]
    }
  }
}
```

Or from the shell: `mnemocore --db ~/.mnemocore/memory.db remember "Use WAL mode for SQLite."` and `mnemocore --db ~/.mnemocore/memory.db recall "SQLite journal mode"`. `mnemocore` and `mnemocore-mcp` share the same exact-scope defaults (`--agent default`), so with the same `--db`, and the same `--workspace` if you set one, CLI, MCP, and hooks all work on the same memories. See [docs/CLI.md](docs/CLI.md) and [docs/AGENT_MEMORY_INTEGRATIONS.md](docs/AGENT_MEMORY_INTEGRATIONS.md) for Claude Code, Codex, Cursor, and Windsurf configs.

### Automatic Recall Hook (Experimental, Opt-In)

`mnemocore recall-hook` reads a client's `UserPromptSubmit` JSON event on `stdin` and prints framed, read-only matching memories before the model starts — off by default until you wire it into your client settings. It requires **MnemoCore `8.0.0+`** (older versions exit with code `2`, which causes clients to reject prompts).

- **Cost & trust caveats:** This experimental, opt-in hook injects stored text into context without an explicit tool call (up to ~800 tokens per prompt with the CLI default `--max-chars 2500`, ~1,500–2,000 with the `6000` of the Codex example). Do not enable it on scopes writable by untrusted sources.
- **Paths & Windows:** Use the same `--db` path as your MCP server (the example uses `~/.mnemocore/memory.db`; `${CLAUDE_PROJECT_DIR}` only expands inside Claude Code's JSON config, not in shell commands). Direct hook execution on Windows requires the `pip`-installed `mnemocore-v3.exe` (not a `.cmd`/`.bat` wrapper); `uvx --from mnemocore mnemocore recall-hook ...` also works but adds cold-start latency inside the hook `timeout`.

See [docs/CLI.md#recall-hook](docs/CLI.md#recall-hook), [integrations/claude_code/README.md](integrations/claude_code/README.md#automatic-recall), and [integrations/codex/README.md](integrations/codex/README.md#automatic-recall).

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

    # Newer records first among equals; preferences do not age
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

- **Package version:** 8.4.0 (GitHub Release, PyPI, Hugging Face Model/Space, and the Official MCP Registry `io.github.RobinALG87/mnemocore-mcp`, published automatically by `release-publish.yml`; `mcp-registry-publish.yml` is manual fallback only). See [docs/ROADMAP.md](docs/ROADMAP.md) for the change summary and release-channel status.
- **MemROI leaderboard (`v8.4.0`, protocol `v9-season1`, 2026-12-31 `39e2fe1`, `semantic-judge-v2`):** MnemoCore `v8.4.0` ([`sl4m3/memroi` `39e2fe1`](https://github.com/sl4m3/memroi/commit/39e2fe1)) scores MemROI Index **52.65** (`k=1` **`#1/17`**; `k=10` **`#2/15`** memory arms / **`#2/17`** overall, up `+16.2%` from `v8.1.0`: `45.31`), Judged **108.6/110** (`98.7%`, `108–109` per repeat, **`#1/15`** memory arms, `W=1.4`, `U=0.0`, `0` tool errors, `0` clamps), and Literal **101.6/110** (`92.4%`, **`#1/15`** memory arms, zero LLM judge), with simulated agent cost **`$0.0282`** (`agent×=2.75`, down from `$0.0350` / `3.41×`), `build×=0.00` (`$0`), and tool-result tokens `~118–132k` (down from `~198–230k`) — up from `v8.1.0` (`45.31`), `v8.0.0` (`40.27`), and `v7.5.0` (`23.56`). At `k=10`, `ledgermind 5.10.0` leads (`56.83`, `44.18` `k=1`) and `claude_mem` is `#3` (`47.79`). The `sqlite_fts5` baseline sits at `-6.13`. Benchmark covers `24` probes / `5` repeats/arm (`λ=10`, `R=323/24`).
- **Stable surface:** the 119 names exported from `mnemocore`, the CLI, the MCP server and the REST layer (for single-machine local/embedded use with explicit scopes and backups).
- **Experimental:** everything in `mnemocore.experimental` (30 names: dreamer model execution, ground-truth sleep, conformal risk control, contradiction detection, utility readers and verifier receipts). These are implemented and tested but no shipped surface calls them. They are not covered by semantic versioning. Import them from `mnemocore.experimental`; the top-level package stopped resolving them in 9.0. Details: [docs/FEATURES.md](docs/FEATURES.md).
- **Tests:** 3,272 offline tests collected in the CI `test-v3` selection on `v8.4.0` (up from 3,130 on `v8.3.0`, 3,034 on `v8.2.0`, 2,838 on `v8.1.0`, 2,750 on `v8.0.0`, 2,061 on `v7.5.0` `ed7af5e`, 1,805 on `v7.4.0`, 1,679 on `v7.2.0` and 1,594 on tagged `v7.1.0` `2b63d0e`, including 14 Hypothesis property/fuzz tests), collected with the command in [docs/TEST_LANES.md](docs/TEST_LANES.md). No external service or API key is needed.
- **Benchmarks:** the retrieval, consequence and source-revision benchmarks in `benchmarks/` are deterministic synthetic tests on small generated corpora (66 records for retrieval). They check behavior (scope isolation, bitemporal updates, abstention, packing, staleness of derived notes) and are not real-world accuracy numbers. Offline **retrieval-only** replays on LongMemEval-S (`n=500`, `session` and `turn` granularities, `hybrid_fts5` without embedder) and a zero-overlap paraphrase set (`n=48`) are recorded on `v7.1.0` (`2b63d0e`) in [docs/PERFORMANCE.md](docs/PERFORMANCE.md); the plain LongMemEval-S replay was repeated after `v7.4.0` with the same `hybrid_fts5` quality figures, and for `v8.1.0`, `v8.3.0`, and `v8.4.0` (500/500 identical to `v8.3.0` at turn granularity) with the settings that ship. Additional offline search replays (`memroi_search_replay.py`, `swedish_search_eval.py`, `changed_values_eval.py`, `zero_overlap_replay.py`) are documented in [docs/SEARCH_EVALUATION.md](docs/SEARCH_EVALUATION.md). It can be run with [`benchmarks/longmemeval_retrieval.py`](benchmarks/README.md) — **retrieval-only, not QA accuracy**. **No end-to-end QA (LLM-judged) numbers exist yet.** The QA harnesses (`benchmarks/longmemeval_eval.py`, `benchmarks/locomo_eval.py`) are verified offline only, and their prompts must be checked against the official repositories before any QA number is published. Latency figures live in one place: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
- **Known gaps:**
  - Core recall needs a SQLite build with FTS5.
  - By default a query must use the same word form as the memory. For Swedish and Norwegian, `--language nordic` (CLI, MCP) or `language="nordic"` (Python, REST) links word forms by rule and keeps `å/ä/ö/æ/ø` distinct; compounds and vowel changes are not covered. See [docs/V3_HYBRID_RUNTIME.md](docs/V3_HYBRID_RUNTIME.md).
  - The dreamer is plan-only from the CLI. Model execution is experimental.

Deterministic retrieval benchmark (synthetic, quality only):

| Mode | Recall@1 | Recall@5 | MRR | Scope isolation | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% |
| `hybrid` | 93.8% | 100.0% | 0.969 | 100.0% | 75.0% |
| `hybrid_fts5` | 93.8% | 93.8% | 0.938 | 100.0% | 100.0% |

Reproduce with `PYTHONPATH=src python benchmarks/retrieval_eval.py`. Scores near 100% on a corpus this small and this clean say little about messy real data.

## Documentation

- [Quickstart](docs/AGENT_MEMORY_QUICKSTART.md) · [Features](docs/FEATURES.md) · [Architecture](docs/ARCHITECTURE.md) · [Hybrid runtime](docs/V3_HYBRID_RUNTIME.md)
- [API reference](docs/API.md) · [CLI reference](docs/CLI.md) · [Configuration](docs/CONFIGURATION.md) · [Deployment](docs/DEPLOYMENT.md) · [Operations runbook](docs/OPERATIONS_RUNBOOK.md) · [EU AI Act Art. 12 mapping](docs/compliance/article-12-mapping.md)
- [Forgetting and erasure](docs/FORGETTING.md) · [Event ledger and audit journal](docs/EVENTS.md) · [Glossary](docs/GLOSSARY.md)
- [Performance and benchmarks](docs/PERFORMANCE.md) · [Search evaluation](docs/SEARCH_EVALUATION.md) · [Benchmark suite](benchmarks/README.md) · [Test lanes and CI](docs/TEST_LANES.md)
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
