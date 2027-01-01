# MnemoCore Test Lanes & CI Reference

MnemoCore runs all required tests offline with zero external services (no Docker, Redis, Qdrant, or LLM API keys). Performance benchmarks live under `benchmarks/` and remain opt-in outside the default test run, except for the fast deterministic contract tests (`benchmarks/test_agent_memory_baseline.py` and `benchmarks/test_source_revision_eval.py`). The offline tests for the LongMemEval and LoCoMo harnesses (`benchmarks/test_public_eval_harness.py` and `benchmarks/test_longmemeval_retrieval.py`) also run in CI.

---

## Required GitHub Actions CI Lanes (`.github/workflows/ci.yml`)

Every push and pull request targeting `main` or `develop` runs the following required jobs on `ubuntu-latest`:

| Job | Scope | Commands |
| --- | --- | --- |
| **Lint & Format Check** (`lint`) | `src`, `tests`, `benchmarks` and `scripts` (Python 3.11, tools installed from the `dev` extra so CI, local runs and `.pre-commit-config.yaml` use the same versions) | `ruff check src tests benchmarks scripts` (includes import sorting)<br>`ruff format --check --diff src tests benchmarks scripts` (line length 88, hard gate)<br>`mypy` (configuration in `[tool.mypy]` in `pyproject.toml`)<br>`python scripts/ops/check_links.py` (offline relative Markdown link check)<br>`PYTHONPATH=src python scripts/docs/gen_reference.py --check` (generated documentation blocks match the code) |
| **v3 Suite (Python 3.10, 3.11, 3.12, 3.13)** (`test-v3`) | Unit, integration, API, deployment, contract, fuzz and Hypothesis property suite (**3,272 collected** on `v8.4.0`; up from 3,130 on `v8.3.0`, 3,034 on `v8.2.0`, 2,838 on `v8.1.0`, 2,750 on `v8.0.0`, and 2,061 on `v7.5.0` `ed7af5e`) with coverage (`fail_under = 80` from `[tool.coverage.report]`) | `pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py tests/test_binary_hdv_properties.py tests/test_security_and_core_properties.py benchmarks/test_agent_memory_baseline.py benchmarks/test_public_eval_harness.py benchmarks/test_longmemeval_retrieval.py benchmarks/test_source_revision_eval.py benchmarks/test_asi06_security_eval.py benchmarks/test_wave2_evals.py benchmarks/test_aba_comparison_bench.py benchmarks/test_changed_values_eval.py --cov=src/mnemocore --cov-report=xml:coverage-v3.xml --tb=short -q` |
| **Packaging smoke** (`packaging-smoke`) | Wheel and sdist build, sdist content check, clean-venv install of both, import surface and version check, entry points, PEP 561 `py.typed` marker. Folded into `ci.yml`; there is no separate packaging workflow. | `python -m build`, then in fresh virtualenvs: `pip install dist/*.whl` and `pip install dist/*.tar.gz`, `mnemocore --version`, `mnemocore-cli --version`, `mnemocore-mcp --help`, `py.typed` present |
| **Security Scan** (`security`) | Static security analysis over `src/mnemocore` | `bandit -r src/mnemocore -ll --skip B101,B601,B608` |
| **Build Status** (`build-status`) | Aggregated gate requiring `lint`, `test-v3`, `packaging-smoke` and `security` | Uploads `coverage-v3.xml` to Codecov and fails if any upstream job did not pass |

The release workflow (`.github/workflows/release-publish.yml`) runs the same `tests/` selection plus the whole `tests/deployment` directory; it deliberately omits the two `benchmarks/` harness modules that `test-v3` runs, so a benchmark assertion that fails only in CI is not a publish blocker. The pre-publish smoke script `scripts/ops/agent_memory_release_smoke.py` is exercised by `tests/deployment/test_agent_memory_release_smoke.py`. There is no Docker image workflow.

---

## Test counts

Measured across `v8.4.0` and prior Linux CI baselines (`ubuntu-latest`, Python 3.10–3.13):

| Selection | Result / Total |
| --- | ---: |
| Tagged `v7.1.0` (`2b63d0e`) CI `test-v3` selection (including `benchmarks/test_source_revision_eval.py` and `tests/test_binary_hdv_properties.py`) | **1,594** (1,590 + 4 Hypothesis) |
| `v7.2.0` CI `test-v3` selection (measured on Windows 11, Python 3.12.10, 2026-12-18: adds JSONL export, `source_revisions_checked`, Wave 0-3 governance, property, fuzz, ops, HTTP-hardening, ASI06, duplicate-folding, multi-query tie-break, Nordic tokenization, preference eval, bitemporal relations, source-state ingestion, sidecar generation, and proposal-queue tests) | **1,679** (1,665 + 14 Hypothesis) |
| `v7.4.0` (`3a2aa7a`) Linux CI `test-v3` selection (adds `v7.3.0` `observe_memory_inputs()`, receipt `revalidated`, coverage counts, `unavailable_source_ids`, and `v7.4.0` post-review eligibility visibility, `ANCESTOR_NOT_CURRENT`, `prior_quarantine_reason`, single-snapshot reads, `_SnapshotConnection` hardening, `max_depth` parity, and CLI/MCP `observe-inputs`) | **1,805** (`1,801 passed, 4 skipped`, `87.49%` coverage) |
| `v7.5.0` (`ed7af5e`) Linux CI `test-v3` selection (adds recall completeness beyond candidate budget, repeatable ranking without random IDs, surface corrections `memory_supersede`, selectable Nordic profile, admission precision/secret fixes, shared-file Windows erasure, bundle fidelity, temporal phrase fixes, and `benchmarks/test_longmemeval_retrieval.py`) | **2,061** (`2,057 passed, 4 skipped`, `87.70%` coverage) |
| `v8.0.0` (`c69b1b77`) Linux CI `test-v3` selection (adds compact search, plain-text MCP rendering, `later_related` per-query anchors, `omitted_tail`, `recall-hook`, hardened snippet extraction, `benchmarks/test_changed_values_eval.py`, and `benchmarks/test_aba_comparison_bench.py`) | **2,750** (`2,745 passed, 5 skipped` Linux CI 3.10–3.13; `2,748 passed, 2 skipped` Windows) |
| `v8.1.0` (`0a9727dc`) Linux CI `test-v3` selection (run `51784056654`, adds repaired search defaults, server-enforced `max_total_chars` ceiling, import tombstone guard, CLI `erase`, non-`episode` supersession, MCP `source_ids`, and recall-hook/framing hardening) | **2,838** (`2,833 passed, 5 skipped`, Python 3.10–3.13) |
| `v8.2.0` `test-v3` selection (adds Swedish temporal phrases, `inherit_primary_period`, future-correction visibility, lock-free CAS refresh, value/negation-aware packing, erased relation-reason scrubbing, interval-overlap admission dedup, Unicode `ß`/NFC recall, and 196 new regression tests) | **3,034** (`3,032 passed, 2 skipped` Windows CPython 3.12) |
| `v8.3.0` `test-v3` selection (adds plural and age ranking, warm period indexes, `session-brief`, `doctor`, `list`, `history`, `memory_history`, short ids, downstream warnings, and the stricter `recall-hook`) | **3,130** (`3,128 passed, 2 skipped` Windows CPython 3.12) |
| Current `v8.4.0` `test-v3` selection (adds `doctor --deep`, `suggest-update`, CLI/MCP `--semantic`, `weak_match`, REST source revisions, `later_related` competing-attribute/typed-slot/abbreviation/overflow coverage, compact `recall-hook`, single-snapshot `session-brief`, same-tick timeline snapshot, and stable content tie-breaking) | **3,272** (Windows CPython 3.12; Linux CI Python 3.10–3.13) |

The Hypothesis property and fuzz tests live in `tests/test_binary_hdv_properties.py` (4), `tests/test_security_and_core_properties.py` (5 Hypothesis + 1 unit), and `tests/integrations/test_mcp_and_bundle_fuzz.py` (5 Hypothesis + 1 unit). Coverage gate: `fail_under = 80`.

---

## Running Test Lanes Locally

### Linux / macOS (bash / zsh)

```bash
# CI-equivalent test suite (3,272 collected on v8.4.0, Python 3.10-3.13)
PYTHONPATH=src python -m pytest \
  tests/agent_memory \
  tests/hybrid \
  tests/integrations \
  tests/api \
  tests/deployment \
  tests/test_version_contract.py \
  tests/test_binary_hdv_properties.py \
  tests/test_security_and_core_properties.py \
  benchmarks/test_agent_memory_baseline.py \
  benchmarks/test_public_eval_harness.py \
  benchmarks/test_longmemeval_retrieval.py \
  benchmarks/test_source_revision_eval.py \
  benchmarks/test_asi06_security_eval.py \
  benchmarks/test_wave2_evals.py \
  benchmarks/test_aba_comparison_bench.py \
  benchmarks/test_changed_values_eval.py \
  benchmarks/test_earlier_value_eval.py \
  benchmarks/test_recall_hook_eval.py \
  -q

# Lint, format, types, links, generated docs (the CI lint job)
ruff check src tests benchmarks scripts
ruff format --check --diff src tests benchmarks scripts
mypy
python scripts/ops/check_links.py
PYTHONPATH=src python scripts/docs/gen_reference.py --check

# Targeted module lanes
PYTHONPATH=src python -m pytest tests/agent_memory -q
PYTHONPATH=src python -m pytest tests/hybrid -q
PYTHONPATH=src python -m pytest tests/integrations -q
PYTHONPATH=src python -m pytest tests/api -q
PYTHONPATH=src python -m pytest tests/deployment -q
```

### Windows PowerShell 5.1+

```powershell
$env:PYTHONPATH = "src"

# Full local suite
python -m pytest tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py tests/test_binary_hdv_properties.py tests/test_security_and_core_properties.py benchmarks/test_agent_memory_baseline.py benchmarks/test_public_eval_harness.py benchmarks/test_longmemeval_retrieval.py benchmarks/test_source_revision_eval.py benchmarks/test_asi06_security_eval.py benchmarks/test_wave2_evals.py benchmarks/test_aba_comparison_bench.py benchmarks/test_changed_values_eval.py benchmarks/test_earlier_value_eval.py benchmarks/test_recall_hook_eval.py -q -p no:cacheprovider --basetemp="$env:TEMP\mnemocore-pytest"
```

> **Windows App Control / Hypothesis note**: On Windows environments where Windows App Control blocks `hypothesis`'s native `_native` extension DLL during plugin discovery, pass `-p no:hypothesispytest` and exclude the Hypothesis-only property file locally (Linux CI always runs `tests/test_binary_hdv_properties.py` in full across Python 3.10 to 3.13):
>
> ```powershell
> $env:PYTHONPATH = "src"
> python -m pytest -p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py benchmarks/test_agent_memory_baseline.py benchmarks/test_public_eval_harness.py benchmarks/test_longmemeval_retrieval.py benchmarks/test_source_revision_eval.py -q -p no:cacheprovider --basetemp="$env:TEMP\mnemocore-pytest"
> ```

---

## Optional Benchmark Runs

Benchmarks are deterministic, offline, and separate from the required PR test gate. They are synthetic tests, not real-world accuracy numbers; latencies are recorded in [PERFORMANCE.md](PERFORMANCE.md).

```bash
# Retrieval, scope isolation, bitemporal update, abstention, and context packing
PYTHONPATH=src python benchmarks/retrieval_eval.py

# Sleep-with-Ground-Truth synthetic consequence, poisoning, and cross-model benchmark
PYTHONPATH=src python benchmarks/consequence_eval.py

# Fresh-subprocess SQLite latency, WAL size, and memory baseline (fast smoke profile)
python -m benchmarks.agent_memory_baseline --smoke

# Offline pipeline check of the public-benchmark harnesses (no key, no network)
PYTHONPATH=src python benchmarks/longmemeval_eval.py --dry-run
PYTHONPATH=src python benchmarks/locomo_eval.py --dry-run
PYTHONPATH=src python benchmarks/longmemeval_retrieval.py --dry-run
```

See [benchmarks/README.md](../benchmarks/README.md) for all benchmark options.
