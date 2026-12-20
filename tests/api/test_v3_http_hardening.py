"""HTTP/REST security boundary, rate-limit, authorizer, and compliance tests (P0-6)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mnemocore.agent_memory import MemoryScope
from mnemocore.api import scope_authorization
from mnemocore.api.v3_app import create_v3_app

ROOT = Path(__file__).resolve().parents[2]


class _AllowAll:
    async def authorize(self, request: Any, scope: MemoryScope) -> bool:
        return True


def _scope_payload(**overrides: Any) -> dict[str, Any]:
    return {
        "tenant_id": "tenant-a",
        "user_id": "user-a",
        "agent_id": "agent-a",
        "project_id": "proj-a",
        **overrides,
    }


def test_rejects_conflicting_content_length_and_transfer_encoding_smuggling(
    tmp_path: Path,
) -> None:
    app = create_v3_app(tmp_path / "smuggle.sqlite", scope_authorizer=_AllowAll())

    async def _send_cl_te() -> tuple[int, dict[str, Any], dict[str, str]]:
        body_bytes = json.dumps({**_scope_payload(), "content": "hello"}).encode(
            "utf-8"
        )
        sent = False

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        status_code = 0
        headers: dict[str, str] = {}
        resp_body = bytearray()

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = msg["status"]
                for k, v in msg.get("headers", ()):
                    headers[k.decode("latin1").lower()] = v.decode("latin1")
            elif msg["type"] == "http.response.body":
                resp_body.extend(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v3/memories",
            "raw_path": b"/v3/memories",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
                (b"transfer-encoding", b"chunked"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        return status_code, json.loads(resp_body.decode("utf-8")), headers

    code, payload, headers = asyncio.run(_send_cl_te())
    assert code == 400
    assert "Transfer-Encoding" in payload["detail"]
    assert (
        headers.get("content-security-policy")
        == "default-src 'none'; frame-ancestors 'none'"
    )


def test_security_headers_include_csp_on_normal_responses(tmp_path: Path) -> None:
    client = TestClient(
        create_v3_app(tmp_path / "hdr.sqlite", scope_authorizer=_AllowAll())
    )
    resp = client.post(
        "/v3/memories",
        json={**_scope_payload(), "content": "security header check"},
    )
    assert resp.status_code == 201
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert (
        resp.headers["content-security-policy"]
        == "default-src 'none'; frame-ancestors 'none'"
    )


def test_static_token_scope_authorizer_enforces_exact_tenant_isolation(
    tmp_path: Path,
) -> None:
    auth_cls = getattr(scope_authorization, "StaticTokenScopeAuthorizer", None)
    assert auth_cls is not None, "StaticTokenScopeAuthorizer must be exported"

    scope_a = MemoryScope(
        tenant_id="tenant-a", user_id="user-a", agent_id="agent-a", project_id="proj-a"
    )
    scope_b = MemoryScope(
        tenant_id="tenant-b", user_id="user-b", agent_id="agent-b", project_id="proj-b"
    )
    authorizer = auth_cls(
        {
            "tok-tenant-a-secret-value-0001": scope_a,
            "tok-tenant-b-secret-value-0002": scope_b,
        }
    )
    client = TestClient(
        create_v3_app(tmp_path / "auth.sqlite", scope_authorizer=authorizer)
    )

    # Missing Authorization header -> 403 fail closed.
    r_missing = client.post(
        "/v3/memories",
        json={**_scope_payload(), "content": "no auth"},
    )
    assert r_missing.status_code == 403

    # Tenant A token with Tenant A scope -> 201.
    r_ok = client.post(
        "/v3/memories",
        json={**_scope_payload(), "content": "tenant A secret note"},
        headers={"Authorization": "Bearer tok-tenant-a-secret-value-0001"},
    )
    assert r_ok.status_code == 201

    # Tenant A token attempting Tenant B scope -> 403 cross-tenant denial.
    r_cross = client.post(
        "/v3/memories/recall",
        json={
            "tenant_id": "tenant-b",
            "user_id": "user-b",
            "agent_id": "agent-b",
            "project_id": "proj-b",
            "query": "secret",
        },
        headers={"Authorization": "Bearer tok-tenant-a-secret-value-0001"},
    )
    assert r_cross.status_code == 403

    # Wrong token -> 403.
    r_bad = client.post(
        "/v3/memories/recall",
        json={**_scope_payload(), "query": "secret"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert r_bad.status_code == 403


def test_optional_rate_limit_enforces_429_and_retry_after(tmp_path: Path) -> None:
    app = create_v3_app(
        tmp_path / "rl.sqlite",
        scope_authorizer=_AllowAll(),
        rate_limit_per_minute=2,
    )
    client = TestClient(app)

    for i in range(2):
        r = client.post(
            "/v3/memories",
            json={**_scope_payload(), "content": f"allowed item {i}"},
        )
        assert r.status_code == 201

    r_limited = client.post(
        "/v3/memories",
        json={**_scope_payload(), "content": "third item blocked"},
    )
    assert r_limited.status_code == 429
    assert "retry-after" in r_limited.headers
    assert int(r_limited.headers["retry-after"]) >= 1

    with pytest.raises(ValueError, match="rate_limit_per_minute"):
        create_v3_app(
            tmp_path / "rl_bad.sqlite",
            scope_authorizer=_AllowAll(),
            rate_limit_per_minute=0,
        )


def test_article_12_compliance_mapping_exists_and_states_limits() -> None:
    doc = ROOT / "docs/compliance/article-12-mapping.md"
    assert doc.is_file(), "docs/compliance/article-12-mapping.md is missing"
    text = doc.read_text(encoding="utf-8")
    assert "Article 12" in text
    assert "not legal advice" in text.lower()
    assert "verify_chain" in text
    assert "verify_commitments" in text
    assert "multi-tenant" in text.lower()
