"""Authorization boundary for v3 memory scopes.

Authentication integrations implement :class:`ScopeAuthorizer`.  They must
verify that the request's authenticated credentials authorize the complete
supplied exact :class:`~mnemocore.agent_memory.MemoryScope`.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from typing import Protocol

from fastapi import Request

from mnemocore.agent_memory import MemoryScope


class ScopeAuthorizer(Protocol):
    """Authorize an authenticated request for one exact memory scope.

    Implementations must return the exact boolean ``True`` to allow a request
    (any other value, including truthy non-bools, fails closed with HTTP 403)
    and should compare secrets in constant time across the full ``scope``.
    """

    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        """Return ``True`` iff credentials on ``request`` grant ``scope``."""


class StaticTokenScopeAuthorizer:
    """Reference constant-time Bearer-token authorizer bound to exact scopes.

    Each token maps to one exact :class:`MemoryScope` (never a wildcard or
    shared global key across tenants).  Intended for single-host / gateway-
    fronted deployments; multi-tenant enterprise deployments still require a
    dedicated security review, mTLS/OIDC/JWT verification, and external
    rate-limiting/WAF controls.
    """

    def __init__(self, token_scopes: Mapping[str, MemoryScope]) -> None:
        if not isinstance(token_scopes, Mapping) or not token_scopes:
            raise ValueError("token_scopes must be a non-empty mapping")
        entries: list[tuple[bytes, MemoryScope]] = []
        for raw_token, scope in token_scopes.items():
            if not isinstance(raw_token, str) or not raw_token.strip():
                raise ValueError("each token must be a non-empty string")
            if raw_token != raw_token.strip() or any(ch.isspace() for ch in raw_token):
                raise ValueError("tokens must not contain whitespace")
            if not isinstance(scope, MemoryScope):
                raise TypeError("each scope value must be a MemoryScope")
            entries.append((raw_token.encode("utf-8"), scope))
        self._entries: tuple[tuple[bytes, MemoryScope], ...] = tuple(entries)

    async def authorize(self, request: Request, scope: MemoryScope) -> bool:
        header = request.headers.get("authorization")
        if not header:
            return False
        scheme, sep, raw_token = header.partition(" ")
        if sep != " " or scheme.lower() != "bearer":
            return False
        token = raw_token.strip()
        if not token:
            return False
        candidate = token.encode("utf-8")
        matched_scope: MemoryScope | None = None
        for stored_token, allowed_scope in self._entries:
            if hmac.compare_digest(candidate, stored_token):
                matched_scope = allowed_scope
        return matched_scope is not None and matched_scope == scope
