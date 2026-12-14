# MnemoCore Scripts

This directory contains operational utility scripts for MnemoCore.

## Directory Structure

| Directory | Purpose |
|-----------|---------|
| `ops/`    | Operational verification and release-smoke scripts |

## Scripts Overview

### Ops Scripts (`ops/`)

| Script | Description | Usage |
|--------|-------------|-------|
| `agent_memory_release_smoke.py` | Local-only release smoke exercising the stable `AgentMemory` API (`remember`, `recall`, `compile_context`, `supersede`, `forget`, `rebuild`, and reopen verification against a temporary SQLite store) | `python scripts/ops/agent_memory_release_smoke.py` |

## Usage Notes

- Run scripts from the project root directory (with `mnemocore` installed or `PYTHONPATH=src`).
- `scripts/ops/agent_memory_release_smoke.py` is self-contained, uses a temporary SQLite database, and requires no external services.
