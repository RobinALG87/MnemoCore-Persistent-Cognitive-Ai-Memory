<p align="center">
  <img src="https://raw.githubusercontent.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/main/docs/assets/mnemocore_hero.png" alt="MnemoCore: local long-term memory for AI agents in one SQLite file" width="100%" />
</p>

# MnemoCore

**Long-term memory for coding agents, in one SQLite file on your machine.** It saves, finds, corrects and erases memories without calling a model, and the core needs only Python 3.10 or newer.

<p align="left">
  <a href="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml"><img src="https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" /></a>
  <a href="https://pypi.org/project/mnemocore/"><img src="https://img.shields.io/pypi/v/mnemocore?style=flat-square&logo=pypi&logoColor=white&color=0969DA&label=PyPI" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License" /></a>
  <a href="https://registry.modelcontextprotocol.io/v0/servers?search=mnemocore"><img src="https://img.shields.io/badge/MCP%20Registry-mnemocore--mcp-111827?style=flat-square" alt="Official MCP Registry" /></a>
  <a href="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory"><img src="https://glama.ai/mcp/servers/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/badges/score.svg" alt="Glama MCP" /></a>
  <a href="https://huggingface.co/spaces/memroi/memroi-leaderboard"><img src="https://img.shields.io/badge/MemROI%20(8.4.0)-1st%20at%20k%3D1%20%C2%B7%202nd%20at%20k%3D10-0f766e?style=flat-square" alt="MemROI, measured on 8.4.0: first at k=1, second at k=10" /></a>
</p>

[Install and connect](#install-and-connect) · [First use](#first-use) · [What makes it different](#what-makes-it-different) · [Results](#results) · [Limits](#limits) · [Documentation](#documentation) · [Live demo](https://huggingface.co/spaces/Granis87/MnemoCore-Demo)

Coming from version 8? Read [Migrating to MnemoCore 9](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory/blob/main/docs/MIGRATING_TO_9.md) first.

## Install and connect

The plugins and the MCP entry need [`uv`](https://docs.astral.sh/uv/), which fetches MnemoCore when the client first starts it.

### Plugins

**Claude Code**

```bash
claude plugin marketplace add RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
claude plugin install mnemocore@mnemocore
```

**Codex** (then open `/hooks` in Codex and trust the two hooks; it skips them until you do)

```bash
codex plugin marketplace add RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
codex plugin add mnemocore@mnemocore
```

**Gemini CLI**

```bash
gemini extensions install https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
```

**Cursor:** use the [MCP entry](#any-mcp-client) below. An entry that only reads is packed as a plugin in [`plugins/cursor`](plugins/cursor/mcp.json).

- **The agent can only read until you turn on saving.** In Claude Code, add `--config allow_write=true` to the install command, or change the setting later with `/plugin configure mnemocore@mnemocore`. For the others, use the MCP entry below, which turns it on.
- **Memories come with each prompt.** The plugins for Claude Code, Codex and Gemini CLI search for every prompt and give the model what matches, up to 2,500 characters that stay in the conversation (about 600 to 700 tokens of English, up to about 900 of code). In Claude Code and Codex, a session also starts with your [pinned blocks](docs/CLI.md#pinned-core-memory-blocks-blocks) and standing rules, if you have any. If you want the agent to decide when to search, use the MCP entry instead of the plugin.

### Any MCP client

```bash
claude mcp add -s user mnemocore "--" uvx --from mnemocore==9.0.0 python -I -m mnemocore mcp --allow-write --admission=strict
codex mcp add mnemocore "--" uvx --from mnemocore==9.0.0 python -I -m mnemocore mcp --allow-write --admission=strict
```

For Cursor (`~/.cursor/mcp.json`), Windsurf (`~/.codeium/windsurf/mcp_config.json`), Gemini CLI (`~/.gemini/settings.json`) and other clients:

```json
{
  "mcpServers": {
    "mnemocore": {
      "command": "uvx",
      "args": [
        "--from", "mnemocore==9.0.0", "python", "-I", "-m", "mnemocore", "mcp",
        "--allow-write", "--admission=strict"
      ]
    }
  }
}
```

- **`--allow-write`** lets the agent save, correct and forget memories. Leave it out for a server that only reads, for example when text you do not trust could steer the agent.
- **`--admission=strict`** refuses text that looks like a secret or a dump, and does not store the same thing twice.
- **`python -I`** keeps a folder named `mnemocore` in the open project from being loaded in place of the package.

### Command line

```bash
pip install mnemocore
mnemocore doctor
```

If Windows refuses to start `mnemocore`, use `python -m mnemocore` instead. It is the same command.

`doctor` shows which database is used and why. The plugins, the MCP entry and the command line use the same one: `~/.mnemocore/memory.db`, unless `--db` or the environment variable `MNEMOCORE_DB` names another. (Codex hands that variable to a server only if you [list it](docs/AGENT_MEMORY_INTEGRATIONS.md#2-plugins).) All your projects share it. To keep one project apart, add `--workspace NAME` to every command and server that should see it, or [`--workspace auto`](docs/CLI.md#global--scope-options) to name it after the Git repository.

## First use

A new memory is empty, so a search finds nothing until something is saved. Save from the command line, or turn on saving and ask the agent to remember something.

```console
$ mnemocore remember "The staging API listens on port 8080." --kind fact
Remembered a501d01e… [fact] (status=active): The staging API listens on port 8080.

$ mnemocore remember "The staging API listens on port 9090." --kind fact
Remembered 3f49f95f… [fact] (status=active): The staging API listens on port 9090.
Possible earlier value a501d01e… (2027-01-01): The staging API listens on port 8080.

$ mnemocore supersede a501d01e --replacement-id 3f49f95f
Superseded a501d01e… -> 5bdfb020…: The staging API listens on port 9090.

$ mnemocore recall "which port does staging use?"
5bdfb020… [fact] score=0.310: The staging API listens on port 9090.

$ mnemocore history 5bdfb020
  * 5bdfb020… [active]: The staging API listens on port 9090.
    a501d01e… [superseded]: The staging API listens on port 8080.
```

The output is shortened here: ids are longer, and `…` stands for the rest. A command takes the first 8 characters of an id. The corrected memory has an id of its own. From Python:

```python
from mnemocore import MemoryScope, SyncHybridMemoryRuntime

scope = MemoryScope(user_id="dev", agent_id="demo")
with SyncHybridMemoryRuntime.open("demo.db", scope=scope) as memory:
    memory.remember("The staging API listens on port 8080.")
    for hit in memory.recall(scope, "which port does staging use?", limit=3):
        print(round(hit.score, 2), hit.memory.content)
```

## What makes it different

- **No model builds the memory.** Saving, searching and correcting run on your machine, so a memory costs no tokens to build and can be searched at once. A test blocks the network while it saves and searches. Two things do use the network: `uvx` fetches the package, and `--semantic`, which is off by default, can fetch an embedding model.
- **A corrected value stops answering but can still be read.** Search gives the current value, and the history keeps the old one. The Python API can ask what was true, or what was known, at a given time.
- **It points to values that may be out of date.** Saving a fact names an older memory that gives the same thing another value, and a search result can point to a newer memory on the same subject. These are hints, and nothing is replaced by itself.
- **It follows sources.** A note that was derived from other memories is flagged when one of them has since been replaced, quarantined or forgotten, also if the value has changed back.
- **Stored text is treated as data, not as instructions.** By default it reaches the agent marked as data, without hidden characters or forged frame ends. Memories imported without a signature carry a mark.
- **You can check it and delete from it.** Every change is in a hash-chained journal that `mnemocore verify` checks. `mnemocore erase` removes the text from the file itself, and the journal stays valid.

## Results

### MemROI, measured on 8.4.0

[MemROI](https://huggingface.co/spaces/memroi/memroi-leaderboard) compares how many facts an agent gets right with a memory system, and what that costs. Another project runs it, and its maintainer also makes LedgerMind, the system that leads at k = 10. These results are from 2026-12-31 and MnemoCore **8.4.0**. **9.0 has not been measured.**

| MnemoCore 8.4.0, MemROI `v9-season1` | Result | Place among 15 memory systems |
| --- | ---: | --- |
| Correct fields | 108.6 of 110 | 1st (giving the agent the whole history: 109.2) |
| Index at k = 1 | 52.65 | 1st (2nd: LedgerMind 5.10.0, 44.18) |
| Index at k = 10 | 52.65 | 2nd (1st: LedgerMind 5.10.0, 56.83) |

**k is the price of the agent model divided by the price of the memory model.** At k = 1, both cost the same, as in the measurement. At k = 10, the setting that the page opens with, the memory model costs a tenth. MnemoCore uses no memory model, so its index stays the same, while systems that use one gain. All figures here use the page's default penalty for wrong answers. With it, MnemoCore is first up to a k of about 3. With half the penalty, LedgerMind is first already at k = 2. With twice the penalty, MnemoCore stays first.

The test has 24 tasks and five runs for each system, and its tasks are public. Single runs gave MnemoCore an index between 48.3 and 56.0, so small differences say little.

### LongMemEval-S, measured on 8.4.0

With 500 questions, one memory for each message and the default settings, the right conversation came first for **86.8%** of the questions and among the first five for **96.0%**. The message that holds the answer was among the first five for **76.8%**. This is **retrieval-only, not QA accuracy**: it says whether the text was found, not whether a model answered correctly.

<!-- LEAD: LongMemEval-S was not run again for 9.0. Replace these three numbers only with a run on the merged tree. -->

More numbers, with the way to repeat them, are in [Performance](docs/PERFORMANCE.md) and [Search evaluation](docs/SEARCH_EVALUATION.md).

<details>
<summary>Synthetic retrieval test (66 records, quality only)</summary>

| Mode | Recall@1 | Recall@5 | MRR | Scope isolation | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 93.8% | 100.0% | 0.969 | 100.0% | 100.0% |
| `hdv` | 93.8% | 96.9% | 0.969 | 100.0% | 75.0% |
| `hybrid` | 93.8% | 100.0% | 0.969 | 100.0% | 75.0% |
| `hybrid_fts5` | 93.8% | 93.8% | 0.938 | 100.0% | 100.0% |

Run it with `PYTHONPATH=src python benchmarks/retrieval_eval.py`. A corpus this small and clean says little about real data.

</details>

## Limits

- **It matches words, not meaning.** The agent can send other wordings with a search, and memories can carry extra keywords. For Swedish and Norwegian word forms, use `--language nordic`. Embeddings are optional: `pip install "mnemocore[semantic]"` and `--semantic`.
- **Japanese and Chinese are matched by pairs of characters,** without knowing where a word begins.
- **Hints can be wrong or missing.** No hint does not mean that nothing newer is stored.
- **It starts empty.** It does not read your old sessions.
- **One machine.** There is no sync, no account and no hosted service. Move memories with `mnemocore export` and `import`.
- **No proof that agents finish more work with it.** We have measured what it finds and what that costs, not whether coding tasks succeed more often.
- **Gemini CLI and Cursor are untested.** Their plugin files follow the documentation of those clients. The Claude Code and Codex plugins were installed and run with the real programs and a stand-in for the package download.
- **SQLite needs FTS5,** which the usual Python builds have. `mnemocore doctor` checks it.

## Documentation

- **Start:** [Quickstart](docs/AGENT_MEMORY_QUICKSTART.md) · [Clients and plugins](docs/AGENT_MEMORY_INTEGRATIONS.md) · [Migrating to 9](docs/MIGRATING_TO_9.md) · [Guided setup](docs/ONBOARDING.md) · [Runnable example](examples/mnemocore_demo.py)
- **Reference:** [Command line](docs/CLI.md) · [Python, MCP and HTTP](docs/API.md) · [Configuration](docs/CONFIGURATION.md) · [Features](docs/FEATURES.md) · [Glossary](docs/GLOSSARY.md)
- **How it works:** [Architecture](docs/ARCHITECTURE.md) · [Search](docs/V3_HYBRID_RUNTIME.md) · [Forgetting and erasing](docs/FORGETTING.md) · [Journal](docs/EVENTS.md) · [Dreamer](docs/DREAM.md)
- **Running it:** [Deployment and HTTP API](docs/DEPLOYMENT.md) · [Operations](docs/OPERATIONS_RUNBOOK.md) · [Security](SECURITY.md) · [EU AI Act Art. 12](docs/compliance/article-12-mapping.md)
- **Project:** [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Tests](docs/TEST_LANES.md) · [Benchmarks](benchmarks/README.md) · [Contributing](CONTRIBUTING.md)

**Package version:** 9.0.0. Semantic versioning covers the 119 names exported from `mnemocore`, the command line, the MCP server and the HTTP API. The 30 names in `mnemocore.experimental` can change in any release. Back up the database before you upgrade.

Related: [agent-evidence](https://github.com/RobinALG87/agent-evidence) checks what an agent claims against its trace, and [agent-firewall](https://github.com/RobinALG87/agent-firewall) is a security proxy for MCP servers.

## License

MIT, see [LICENSE](LICENSE).

<!-- mcp-name: io.github.RobinALG87/mnemocore-mcp -->
