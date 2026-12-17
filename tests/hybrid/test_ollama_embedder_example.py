"""Tests for the Ollama SemanticEmbedder example (mocked HTTP, no server)."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from ollama_embedder import OllamaEmbedder  # noqa: E402


def _fake_response(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def test_embed_returns_vector_and_sends_expected_request() -> None:
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _fake_response({"embedding": [0.1, -0.2, 0.3]})

    embedder = OllamaEmbedder(model="nomic-embed-text", timeout=5.0)
    with mock.patch("urllib.request.urlopen", fake_urlopen):
        vector = embedder.embed("hello")

    assert vector == (0.1, -0.2, 0.3)
    assert captured["url"] == "http://localhost:11434/api/embeddings"
    assert captured["body"] == {"model": "nomic-embed-text", "prompt": "hello"}
    assert captured["timeout"] == 5.0
    assert embedder.model_name == "nomic-embed-text"


def test_embed_unreachable_ollama_raises_clear_error() -> None:
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("Connection refused")

    embedder = OllamaEmbedder()
    with mock.patch("urllib.request.urlopen", fake_urlopen):
        with pytest.raises(ConnectionError, match="ollama serve"):
            embedder.embed("hello")


def test_embed_missing_embedding_suggests_pull() -> None:
    embedder = OllamaEmbedder(model="missing-model")
    with mock.patch(
        "urllib.request.urlopen", lambda request, timeout=None: _fake_response({})
    ):
        with pytest.raises(ValueError, match="ollama pull missing-model"):
            embedder.embed("hello")


def test_rejects_non_http_base_url() -> None:
    with pytest.raises(ValueError, match="http or https"):
        OllamaEmbedder(base_url="file:///etc/passwd")
