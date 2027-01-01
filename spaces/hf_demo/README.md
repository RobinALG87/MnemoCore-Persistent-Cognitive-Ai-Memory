---
title: MnemoCore Interactive Demo
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Try MnemoCore 9.0.0, local memory for coding agents
---

# MnemoCore Interactive Demo

Try **[MnemoCore 9.0.0](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)**: long-term memory for coding agents, in one SQLite file. It saves, finds, corrects and erases memories without calling a model, and the core needs only Python 3.10 or newer.

This demo runs the real library. Each browser session has a database of its own in a temporary folder:

1. **Remember, replace and search.** A replaced value stops answering and stays in the history.
2. **Context for the prompt cache.** Pinned blocks and older notes keep their place, so the start of the prompt does not change between turns.
3. **Sources, quarantine and erasing.** Notes carry the trust of their sources, and `erase` removes the text from the file while the journal stays valid.
4. **Connect your agent.** Configurations to copy.

## Install

```bash
claude plugin marketplace add RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory
claude plugin install mnemocore@mnemocore
```

There are plugins for Codex, Gemini CLI and Cursor too. For any other MCP client:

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

For the command line and Python:

```bash
pip install mnemocore
mnemocore doctor
```

Everything uses one database, `~/.mnemocore/memory.db`, unless `--db` or `MNEMOCORE_DB` names another. Leave out `--allow-write` for a server that only reads.

- **Guide and limits:** [README](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory#readme)
- **PyPI:** [pypi.org/project/mnemocore](https://pypi.org/project/mnemocore/)
