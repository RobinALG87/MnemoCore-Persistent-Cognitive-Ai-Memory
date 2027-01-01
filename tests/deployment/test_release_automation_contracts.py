"""Release-pipeline contracts kept independent of GitHub Actions execution."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_container_publish_workflow_only_exists_with_a_dockerfile() -> None:
    has_dockerfile = (ROOT / "Dockerfile").exists()
    has_workflow = (ROOT / ".github/workflows/docker-publish.yml").exists()

    assert has_dockerfile or not has_workflow


def test_ci_lints_with_ruff_only_and_gates_on_packaging_smoke() -> None:
    workflow = read(".github/workflows/ci.yml")

    assert "ruff check" in workflow
    assert "ruff format --check" in workflow
    for legacy_tool in ("black", "isort", "flake8"):
        assert legacy_tool not in workflow
    assert "tests/deployment" in workflow
    assert "packaging-smoke:" in workflow
    assert "needs.packaging-smoke.result" in workflow
    assert "needs.windows-storage.result" in workflow


@pytest.mark.parametrize("name", ["ci.yml", "release-publish.yml"])
def test_every_test_file_runs_in_ci_and_before_a_release(name: str) -> None:
    workflow = read(f".github/workflows/{name}")
    command = re.search(r"^ .*?\bpytest ((?:tests|benchmarks)\b.*)", workflow, re.M)
    assert command is not None
    chosen = [
        ROOT / word for word in re.findall(r"(?:tests|benchmarks)\S*", command[1])
    ]
    left_out = [
        path
        for folder in ("tests", "benchmarks")
        for path in (ROOT / folder).rglob("test_*.py")
        if not any(path.is_relative_to(place) for place in chosen)
    ]
    assert left_out == []
    assert "python scripts/ops/lts_compatibility.py" in workflow


def test_the_hugging_face_copy_holds_what_the_readme_links_to() -> None:
    workflow = read(".github/workflows/hf-sync.yml")
    lists = re.findall(r"for (?:file|dir)name in \((.*?)\):", workflow, re.S)
    copied = {"README.md", *re.findall(r'"([^"]+)"', "".join(lists))}
    links = re.findall(r"\]\(([^):#]+)(?:#[^)]*)?\)", read("README.md"))
    assert links
    assert {link.split("/")[0] for link in links} <= copied


def test_published_release_pipeline_builds_then_publishes_to_pypi_and_huggingface() -> (
    None
):
    workflow = read(".github/workflows/release-publish.yml")

    assert "release:" in workflow
    assert "python -m build" in workflow
    assert "twine check dist/*" in workflow
    assert "pypa/gh-action-pypi-publish" in workflow
    assert "secrets.PYPI_API_TOKEN" in workflow
    assert "Granis87/MnemoCore" in workflow
    assert "secrets.HF_TOKEN" in workflow
