---
title: MnemoCore Interactive Demo
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Try the ideas in MnemoCore 9.0.0, local agent memory
tags:
  - agent-memory
  - ai-agents
  - mcp
  - sqlite
  - bitemporal
  - owasp-asi06
  - zero-dependency
---

# MnemoCore Interactive Playground

A page that shows the ideas in **[MnemoCore 9.0.0](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)**: long-term memory for coding agents, in one SQLite file. It is a simulation in JavaScript. It runs in your browser and sends nothing anywhere. Install the package for the real thing.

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
- **Mirror of this project:** [huggingface.co/Granis87/MnemoCore](https://huggingface.co/Granis87/MnemoCore)
- **Test data:** [huggingface.co/datasets/Granis87/agent-memory-security-eval](https://huggingface.co/datasets/Granis87/agent-memory-security-eval)
