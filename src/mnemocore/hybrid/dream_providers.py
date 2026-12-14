"""Zero-dependency transports for :mod:`mnemocore.hybrid.dream`.

Two providers cover both deployment shapes:

- :class:`OllamaDreamer` talks to a local Ollama daemon (``127.0.0.1:11434``),
  so a user with a local model pays nothing and sends nothing off-box.
- :class:`OpenAICompatibleDreamer` speaks the OpenAI ``/chat/completions``
  shape, which is also implemented by Mistral, OpenRouter, Groq, Together,
  llama.cpp's server and vLLM — one adapter, many vendors.

Both use ``urllib.request`` from the standard library: no new dependency, in
line with MnemoCore's zero-dependency promise. Both only *propose*; validation
and the deterministic gate live in :mod:`mnemocore.hybrid.dream`.

Prices in :data:`MODEL_CATALOG` are approximate list prices in USD per million
tokens, kept only so a run can be budgeted. Verify before relying on them.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .dream import Dreamer, DreamSettings, ModelProfile, NullDreamer

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 0.5
MAX_ERROR_BODY_CHARS = 300
MAX_RESPONSE_BYTES = 1_048_576
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
# 408/429 and 5xx are transient; any other HTTP status (401 bad key, 400 bad
# request, 3xx redirect) fails fast instead of re-sending a possibly billed call.
_RETRYABLE_HTTP_STATUS = frozenset({408, 429})

MODEL_CATALOG: Mapping[str, ModelProfile] = {
    # Hosted, cheap tiers (approximate list prices; verify before budgeting).
    "gpt-4.1-nano": ModelProfile("gpt-4.1-nano", 0.10, 0.40),
    "gpt-4o-mini": ModelProfile("gpt-4o-mini", 0.15, 0.60),
    "gemini-2.0-flash-lite": ModelProfile("gemini-2.0-flash-lite", 0.075, 0.30),
    "mistral-small-latest": ModelProfile("mistral-small-latest", 0.10, 0.30),
    "openrouter/auto:free": ModelProfile("openrouter/auto:free", 0.0, 0.0),
    # Local models: no per-token cost.
    "llama3.1:8b": ModelProfile("llama3.1:8b", 0.0, 0.0),
    "qwen2.5:7b": ModelProfile("qwen2.5:7b", 0.0, 0.0),
    "phi4:mini": ModelProfile("phi4:mini", 0.0, 0.0),
}


class DreamProviderError(RuntimeError):
    """Raised when a dream transport cannot produce a response.

    ``retryable`` is False for errors a retry cannot fix (client errors,
    refused redirects, disallowed URLs, oversized responses).
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Never follow redirects.

    urllib re-sends caller headers (including ``Authorization``) to whatever
    host a 301/302/303 points at, which would leak the API key off-origin.
    Returning ``None`` makes urllib raise the 3xx as an ``HTTPError``.
    """

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_RefuseRedirects)


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise DreamProviderError(
            f"dream provider URL must be http(s)://host, got scheme "
            f"{parsed.scheme or '(none)'!r}",
            retryable=False,
        )


def build_dreamer(
    settings: DreamSettings,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    host: str | None = None,
) -> Dreamer:
    """Construct the dreamer a :class:`DreamSettings` selects.

    Refuses to build anything while dreaming is disabled, so a billable
    transport can never exist by accident. ``provider="none"`` returns
    :class:`~mnemocore.hybrid.dream.NullDreamer` (a no-op proposer) instead of
    raising, but only when dreaming was explicitly enabled.
    """
    settings.ensure_enabled("build a dream provider")
    provider = settings.provider
    if provider == "none":
        return NullDreamer()
    if provider == "ollama":
        return OllamaDreamer(
            host=host or "http://127.0.0.1:11434",
            model=settings.model or "llama3.1:8b",
        )
    if provider == "openai-compat":
        return OpenAICompatibleDreamer(
            base_url=base_url or "https://api.openai.com/v1",
            model=settings.model or "gpt-4.1-nano",
            api_key=api_key,
        )
    raise DreamProviderError(
        f"unsupported provider {provider!r}; expected one of "
        "'none', 'ollama', 'openai-compat'"
    )


def resolve_model(
    name: str | None = None,
    *,
    catalog: Mapping[str, ModelProfile] = MODEL_CATALOG,
) -> ModelProfile:
    """Return the profile for *name*, defaulting to the cheapest remote tier."""
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise DreamProviderError("model name must be a non-empty string")
        if name in catalog:
            return catalog[name]
        # Unknown model: keep going with a conservative hosted-tier estimate.
        return ModelProfile(name, 0.15, 0.60)
    remote = [
        profile
        for profile in catalog.values()
        if profile.usd_per_mtok_input > 0 or profile.usd_per_mtok_output > 0
    ]
    if not remote:
        raise DreamProviderError("model catalog contains no billable profile")
    return min(
        remote,
        key=lambda profile: profile.usd_per_mtok_input + profile.usd_per_mtok_output,
    )


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    _validate_url(url)
    body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        # Scheme is restricted to http(s) by _validate_url above.
        with _OPENER.open(request, timeout=timeout) as response:  # nosec B310
            data = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(MAX_ERROR_BODY_CHARS).decode("utf-8", errors="replace")
        retryable = error.code in _RETRYABLE_HTTP_STATUS or error.code >= 500
        raise DreamProviderError(
            f"HTTP {error.code} from {url}: {detail}", retryable=retryable
        ) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DreamProviderError(f"request to {url} failed: {error}") from error
    if len(data) > MAX_RESPONSE_BYTES:
        raise DreamProviderError(
            f"response from {url} exceeds {MAX_RESPONSE_BYTES} bytes",
            retryable=False,
        )
    raw = data.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise DreamProviderError(f"non-JSON response from {url}") from error
    if not isinstance(parsed, dict):
        raise DreamProviderError(f"unexpected response shape from {url}")
    return parsed


@dataclass
class OpenAICompatibleDreamer:
    """Chat-completions dreamer for any OpenAI-compatible endpoint."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4.1-nano"
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = 0.0

    def _resolved_key(self) -> str:
        key = (
            self.api_key
            if self.api_key is not None
            else os.environ.get(self.api_key_env)
        )
        if not key:
            raise DreamProviderError(
                f"missing API key: pass api_key or set {self.api_key_env}"
            )
        return key

    def propose(self, prompt: str, *, max_output_tokens: int) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You consolidate memories and reply with JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": int(max_output_tokens),
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self._resolved_key()}"}
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = _post_json(
                    url, payload, headers=headers, timeout=self.timeout
                )
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise DreamProviderError("response has no choices")
                message = (
                    choices[0].get("message") if isinstance(choices[0], dict) else None
                )
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str):
                    raise DreamProviderError("response has no message content")
                return content
            except DreamProviderError as error:
                last_error = error
                if not error.retryable:
                    break
                if attempt < self.max_retries:
                    time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
        raise last_error or DreamProviderError("request failed")


@dataclass
class OllamaDreamer:
    """Local Ollama dreamer (default ``http://127.0.0.1:11434``)."""

    host: str = "http://127.0.0.1:11434"
    model: str = "llama3.1:8b"
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    def propose(self, prompt: str, *, max_output_tokens: int) -> str:
        url = self.host.rstrip("/") + "/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": int(max_output_tokens),
            },
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = _post_json(url, payload, timeout=self.timeout)
                content = response.get("response")
                if not isinstance(content, str):
                    raise DreamProviderError("ollama response has no 'response' text")
                return content
            except DreamProviderError as error:
                last_error = error
                if not error.retryable:
                    break
                if attempt < self.max_retries:
                    time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
        raise last_error or DreamProviderError("request failed")


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT_SECONDS",
    "DreamProviderError",
    "MAX_RESPONSE_BYTES",
    "MODEL_CATALOG",
    "OllamaDreamer",
    "build_dreamer",
    "OpenAICompatibleDreamer",
    "resolve_model",
]
