# MnemoCore Beta Policy (Historical — pre-v7.0.1)

## Status

> **Historical notice:** Starting with `v7.0.1` (PyPI `Development Status :: 5 - Production/Stable`), the stable MnemoCore surface (`mnemocore.__all__`, `mnemocore-v3`, `mnemocore-mcp`, `create_v3_app`, `mnemocore.integrations`, `mnemocore.onboarding`, and SQLite schema v3) is governed by semantic versioning as documented in [FEATURES.md](FEATURES.md#stability-contract).
>
> This document is retained as the historical pre-`v7.0.1` beta caveat and still applies in full to **experimental modules under `mnemocore.experimental`**, which carry no semver or stability promise.

For `mnemocore.experimental` and any unverified deployment profile:
- No production readiness claim for experimental modules or unreviewed multi-tenant deployments.
- No availability, performance, or compatibility guarantees for `mnemocore.experimental`.
- Experimental APIs may change or be removed in any minor release.

## No Promises / No Warranty

MnemoCore is provided "as is" under the MIT license.

- We do not guarantee correctness for any specific use case.
- We do not guarantee fitness for business-critical workloads without your own validation.
- Experimental interfaces carry no long-term support commitment.

Always validate outputs independently before operational use.

## Recommended Operational Hygiene

- Keep backups of SQLite stores and configuration before upgrading.
- Pin exact package versions or commit hashes for reproducible evaluations.
- Treat `mnemocore.experimental` contracts as subject to change or removal.

## Production Adoption Guidance

Before production usage in your own environment, you should perform:
- Independent reliability testing.
- Security and privacy review.
- Capacity and failure-mode validation.
- Rollback planning and observability setup.

## Communication Principle

Public communication should state the exact release version, distinguish the **stable local-first surface** from **`mnemocore.experimental`**, label offline retrieval benchmarks explicitly as **retrieval-only, not QA accuracy**, and avoid claiming features or compliance mappings that are not shipped and verified.

## Contact

- General contact: Robin@veristatesystems.com
- Security disclosure: Robin@veristatesystems.com

