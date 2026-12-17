"""Ollama / OpenAI-compatible local SemanticEmbedder example.

MnemoCore's core is zero-dependency, but it can use dense vectors from a
local embedding model through the ``SemanticEmbedder`` protocol. This
example talks to a local Ollama server using only the standard library.

Usage:
    # 1. Start Ollama and pull an embedding model:
    #    ollama pull nomic-embed-text
    # 2. Run this file:
    PYTHONPATH=src python examples/ollama_embedder.py

To adapt this for an OpenAI-compatible ``/v1/embeddings`` endpoint,
change the request path and payload shape, and add an
``Authorization: Bearer <api_key>`` header if the endpoint needs one.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request


class OllamaEmbedder:
    """Embed text with a local Ollama server (stdlib only).

    Implements the ``SemanticEmbedder`` protocol: an ``embed(text)``
    method returning a non-empty sequence of floats, plus a stable
    ``model_name`` so MnemoCore can key its embedding cache correctly.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if urllib.parse.urlparse(base_url).scheme not in {"http", "https"}:
            raise ValueError("base_url must use http or https")
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def model_name(self) -> str:
        return self._model

    def embed(self, text: str) -> tuple[float, ...]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        payload = json.dumps({"model": self._model, "prompt": text}).encode()
        request = urllib.request.Request(
            f"{self._base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self._base_url} "
                f"({exc.reason}). Is `ollama serve` running?"
            ) from exc
        except TimeoutError as exc:
            raise ConnectionError(
                f"Ollama at {self._base_url} did not respond within "
                f"{self._timeout}s."
            ) from exc
        vector = body.get("embedding")
        if not vector:
            raise ValueError(
                f"Ollama returned no embedding for model {self._model!r}; "
                f"is it pulled? Try `ollama pull {self._model}`."
            )
        return tuple(float(value) for value in vector)


if __name__ == "__main__":
    embedder = OllamaEmbedder()
    vector = embedder.embed("MnemoCore remembers things locally.")
    print(f"model={embedder.model_name} dims={len(vector)} first3={vector[:3]}")
