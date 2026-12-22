"""Admission must let ordinary notes and corrections in, and keep credentials out."""

from __future__ import annotations

import random
import string
from pathlib import Path

import pytest

from mnemocore import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.agent_memory import AgentMemory, MemoryStatus
from mnemocore.agent_memory.admission import (
    AdmissionConfig,
    AdmissionFilter,
    admit_or_skip,
    evaluate,
)
from mnemocore.agent_memory.conflicts import find_contradictions

SCOPE = MemoryScope(user_id="u", agent_id="a")
SHA = "34ecdf1f0c9b7a6d5e4f3a2b1c0d9e8f7a6b5c4d"


@pytest.mark.parametrize(
    "note",
    [
        "The ScopedEmbeddingCache class evicts entries in LRU order.",
        "The fix lives in handleUserAuthentication on the client.",
        "Import mnemocore.hybrid.projection_store.ScopedProjectionStore directly.",
        "See src/mnemocore/hybrid/retrieval.py:285 for the merge logic.",
        r"Config lives in C:\Users\dev\projects\MyApp\appsettings.json on Windows.",
        "Postgres data is stored in /var/lib/postgresql/16/main on the server.",
        "Image ghcr.io/acme/billing-api:v2.14.3 is deployed to staging.",
        "Use @tanstack/react-query-devtools@5.62.7 in dev builds.",
        "The outage started at 2026-12-21T10:15:30.123Z and lasted an hour.",
        "Read [the guide](https://example.com/docs/setup) before deploying.",
        f"Commit {SHA} fixes the API timeout.",
        "Säkerhetskopieringsrutinen körs varje natt klockan tre.",
        "Betalningspåminnelsetjänsten skickar brev på fredagar.",
        "Work happens on branch feature/task-queue-retry-with-backoff now.",
        "The disk-usage-monitoring-dashboard uses sk-learn-pipeline-helpers.",
        "The pypi-publish-workflow-trusted job runs on tags.",
        "Password: required for all admin accounts.",
        "Password: minimum 12 characters with one digit.",
        "The password is sha256-hashed before it is stored.",
        "The password is rotated every 90 days.",
        "Set access_token = settings.token_provider in the client setup.",
        "The secret: keep functions small and names long.",
        "PWD=/home/alice/projects/mnemocore",
        "PWD=/home/alice/projects/mnemocore/",
        "PWD=/home/alice/projects/mnemocore is the repo root",
        "pwd: /srv/mnemocore/data",
        "pwd: /srv/mnemocore/data is mounted read-only",
        "Password: use the SSO button on login.",
        "Lösenord: byt var 90e dag via portalen.",
        "Lösenord: kontakta IT-supporten vid problem.",
    ],
)
def test_ordinary_engineering_notes_are_admitted(note: str) -> None:
    assert evaluate(note).reason == "admitted"


@pytest.mark.parametrize(
    "note",
    [
        "DB_PASSWORD=Sommar2026!",
        "export MYSQL_ROOT_PASSWORD='fake-pass-9931'",
        "JWT_SECRET=notreal-7731-abc",
        "ACME_API_KEY=fake8812key",
        "dbPassword: Fake-Pass-7731",
        '{"user": "sa", "password": "Fake-Pass-7731"}',
        '{"api_key": "fake8812keyvalue"}',
        "The staging password is Fake-Pass-7731",
        "secret: Fake-Pass-7731",
        "pwd=Fake-Pass-7731",
        "lösenord: Fake-Pass-7731",
        "Lösenordet är Fake-Pass-7731",
        "passord: Fake-Pass-7731",
        "The token is x9k2m8p4q1z7",
        "password=never-gonna-give-you-up",
        "password=required-prod-pass",
        "password=1234hoursSecretPass!",
        "pwd=Fake-Pass-7731!",
    ],
)
def test_common_credential_formats_are_rejected(note: str) -> None:
    decision = evaluate(note)
    assert decision.reason == "contains_secret:generic_credential"
    assert "7731" not in repr(decision)


def test_random_keys_are_still_caught() -> None:
    rng = random.Random(7)
    alnum = string.ascii_letters + string.digits
    flt = AdmissionFilter()

    def caught(alphabet: str, length: int) -> float:
        texts = (
            f"Provisioned {''.join(rng.choices(alphabet, k=length))} for the worker"
            for _ in range(400)
        )
        return sum(not flt.evaluate_content(text).admitted for text in texts) / 400

    assert caught(alnum, 24) >= 0.99
    assert caught(alnum, 40) >= 0.99
    assert caught(string.ascii_letters, 24) >= 0.95


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Logs are kept for 30 days in the store", "Logs are kept for 90 days in the store"),
        ("The API runs on Python 3.11 in production", "The API runs on Python 3.12 in production"),
        ("Rate limiting is enabled for search", "Rate limiting is disabled for search"),
        ("Alice owns the billing service", "Marta owns the billing service"),
        ("The feature flag is no longer enabled", "The feature flag is enabled"),
        ("The clock offset is -5 seconds here", "The clock offset is 5 seconds here"),
        ("Redis replaced Memcached in the cache tier", "Memcached replaced Redis in the cache tier"),
        ("Kunden vill ha leverans vecka 12", "Kunden vill ha leverans vecka 14"),
        ("The payment gateway endpoint uses http for all internal traffic", "The payment gateway endpoint uses https for all internal traffic"),
        ("The upstream request timeout is 100ms in the gateway", "The upstream request timeout is 100m in the gateway"),
    ],
)  # fmt: skip
def test_a_correction_is_not_a_duplicate(old: str, new: str) -> None:
    assert evaluate(new, [("old", old)]).reason == "admitted"
    assert evaluate(old, [("old", new)]).reason == "admitted"


@pytest.mark.parametrize(
    "restated",
    [
        "logs are kept for 30 days in the central log store before deletion.",
        "Logs are kept for 30 days in the central log stores before deletion",
        "  Logs are kept for 30 days in  the central log store, before deletion!",
    ],
)
def test_a_restatement_is_still_a_duplicate(restated: str) -> None:
    stored = "Logs are kept for 30 days in the central log store before deletion"
    decision = evaluate(restated, [("old", stored)])
    assert decision.reason == "near_duplicate"
    assert decision.duplicate_of == "old"


def test_class_names_do_not_block_a_bundle_export(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "export.db", scope=SCOPE) as memory:
        memory.remember(
            "The ScopedEmbeddingCache class evicts entries in LRU order.",
            kind=MemoryKind.FACT,
        )
        assert memory.export_bundle() is not None


def test_settings_of_different_environments_do_not_contradict(tmp_path: Path) -> None:
    with SyncAgentMemory.open(tmp_path / "env.db", scope=SCOPE) as memory:
        staging = memory.remember(
            "The staging Redis cache cluster port is 6379", kind=MemoryKind.FACT
        )
    production = "The production Redis cache cluster port is 6380"
    changed = "The staging Redis cache cluster port is 6380"
    assert find_contradictions(production, [staging]) == ()
    assert [c.memory_id for c in find_contradictions(changed, [staging])] == [
        staging.id
    ]


@pytest.mark.parametrize(
    ("stored", "update"),
    [
        (
            "The Atlas server is local",
            "The Atlas server moved from local to production",
        ),
        (
            "The Atlas server runs in staging",
            "The Atlas server switched from staging to production.",
        ),
        (
            "The Atlas server is on Hetzner",
            "The Atlas server moved from Hetzner to staging",
        ),
        (
            "BillingService runs in staging",
            "BillingService moved from staging to prod-eu-1",
        ),
        (
            "BillingService runs in staging",
            "BillingService moved from staging to the production cluster",
        ),
        (
            "BillingService runs in staging",
            "BillingService upgraded from v1 to v2 and moved from staging to production",
        ),
        (
            "BillingService runs in staging",
            "BillingService promoted from staging to production",
        ),
    ],
)
async def test_a_move_between_environments_replaces_the_old_fact(
    tmp_path: Path, stored: str, update: str
) -> None:
    active_filter = AdmissionFilter(AdmissionConfig(auto_supersede=True))
    async with await AgentMemory.open(tmp_path / "move.db", scope=SCOPE) as memory:
        old = await memory.remember(stored, kind=MemoryKind.FACT)
        [conflict] = find_contradictions(update, [old])
        assert conflict.reason == "transition_update"
        result = await admit_or_skip(
            memory, SCOPE, update, kind=MemoryKind.FACT, admission_filter=active_filter
        )
        assert result.decision.superseded_ids == (old.id,)
        active = await memory.list(status=MemoryStatus.ACTIVE)
        assert [record.content for record in active] == [update]


@pytest.mark.parametrize(
    "update",
    [
        "The staging Atlas server moved from Hetzner to AWS",
        "The staging Atlas server on Hetzner moved from local to preview",
        "The Atlas server moved from staging to preview",
    ],
)
def test_a_move_in_another_environment_does_not_contradict(
    tmp_path: Path, update: str
) -> None:
    with SyncAgentMemory.open(tmp_path / "other.db", scope=SCOPE) as memory:
        production = memory.remember(
            "The production Atlas server is on Hetzner", kind=MemoryKind.FACT
        )
    assert find_contradictions(update, [production]) == ()
