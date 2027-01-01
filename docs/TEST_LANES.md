# MnemoCore Test Lanes & CI Reference

MnemoCore runs all required tests offline with zero external services (no Docker, Redis, Qdrant, or LLM API keys). Performance benchmarks live under `benchmarks/` and remain opt-in. Their own tests (`benchmarks/test_*.py`) are short and offline, and run in CI with the rest.

---

## Required GitHub Actions CI Lanes (`.github/workflows/ci.yml`)

Every push and pull request targeting `main` or `develop` runs these jobs, on `ubuntu-latest` unless the table says otherwise:

| Job | Scope | Commands |
| --- | --- | --- |
| **Lint & Format Check** (`lint`) | `src`, `tests`, `benchmarks` and `scripts` (Python 3.11, tools installed from the `dev` extra so CI, local runs and `.pre-commit-config.yaml` use the same versions) | `ruff check src tests benchmarks scripts` (includes import sorting)<br>`ruff format --check --diff src tests benchmarks scripts` (line length 88, hard gate)<br>`mypy` (configuration in `[tool.mypy]` in `pyproject.toml`)<br>`python scripts/ops/check_links.py` (offline relative Markdown link check)<br>`PYTHONPATH=src python scripts/docs/gen_reference.py --check` (generated documentation blocks match the code) |
| **v3 Suite (Python 3.10, 3.11, 3.12, 3.13)** (`test-v3`) | Unit, integration, API, deployment, contract, fuzz and Hypothesis property tests, with coverage (`fail_under = 80` from `[tool.coverage.report]`) | The selection under [Running Test Lanes Locally](#running-test-lanes-locally), with `--cov=src/mnemocore --cov-report=xml:coverage-v3.xml --tb=short -q` |
| **Packaging smoke** (`packaging-smoke`) | Wheel and sdist build and metadata check, sdist content, the sdist's own deployment tests, clean-venv install of both (the wheel without a package index), import surface and version, entry points, PEP 561 `py.typed` marker, and a database that goes from 8.4.0 to this version and back | `python -m build`, `twine check dist/*`, then in fresh virtualenvs `pip install --no-index dist/*.whl` and `pip install dist/*.tar.gz`, `mnemocore --version`, `mnemocore-v3 --version`, `mnemocore-cli --version`, `mnemocore-mcp --help`, and `python scripts/ops/lts_compatibility.py` |
| **Security Scan** (`security`) | Static security analysis over `src/mnemocore` | `bandit -r src/mnemocore -ll --skip B101,B601,B608` |
| **Windows export and storage checks** (`windows-storage`) | On `windows-latest` with Python 3.12: file permissions of exports, long paths and WAL cleanup | The matching tests from `tests/agent_memory` and `tests/integrations` |
| **Build Status** (`build-status`) | Aggregated gate requiring `lint`, `test-v3`, `packaging-smoke`, `security` and `windows-storage` | Uploads `coverage-v3.xml` to Codecov and fails if any upstream job did not pass |

The release workflow (`.github/workflows/release-publish.yml`) runs the same tests as `test-v3` and the same check against 8.4.0 before it publishes. The pre-publish smoke script `scripts/ops/agent_memory_release_smoke.py` is exercised by `tests/deployment/test_agent_memory_release_smoke.py`. There is no Docker image workflow.

---

## Test counts

Tests in the `test-v3` selection. What each version added is in the [changelog](../CHANGELOG.md).

| Version | Collected | Result |
| --- | ---: | --- |
| `v9.0.0` (unreleased) | **4,388** | 4,384 passed, 4 skipped (Windows, CPython 3.12) |
| `v8.4.0` | 3,272 | 3,270 passed, 2 skipped (Windows, CPython 3.12) |
| `v8.3.0` | 3,130 | 3,128 passed, 2 skipped (Windows, CPython 3.12) |
| `v8.2.0` | 3,034 | 3,032 passed, 2 skipped (Windows, CPython 3.12) |
| `v8.1.0` | 2,838 | 2,833 passed, 5 skipped (Linux CI, Python 3.10 to 3.13) |
| `v8.0.0` | 2,750 | 2,745 passed, 5 skipped (Linux CI, Python 3.10 to 3.13) |
| `v7.5.0` | 2,061 | 2,057 passed, 4 skipped (Linux CI) |
| `v7.4.0` | 1,805 | 1,801 passed, 4 skipped (Linux CI) |
| `v7.2.0` | 1,679 | |
| `v7.1.0` | 1,594 | |

`tests/test_lazy_packages.py` (14 tests) is not in the selection yet. Run `python -m pytest tests benchmarks` to include it.

The Hypothesis property and fuzz tests live in `tests/test_binary_hdv_properties.py` (4), `tests/test_security_and_core_properties.py` (5 Hypothesis + 1 unit), and `tests/integrations/test_mcp_and_bundle_fuzz.py` (5 Hypothesis + 1 unit).

---

## Running Test Lanes Locally

### Linux / macOS (bash / zsh)

```bash
# The tests of the CI job test-v3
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
> python -m pytest -p no:hypothesispytest --ignore=tests/test_binary_hdv_properties.py tests/agent_memory tests/hybrid tests/integrations tests/api tests/deployment tests/test_version_contract.py benchmarks -q -p no:cacheprovider --basetemp="$env:TEMP\mnemocore-pytest"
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
