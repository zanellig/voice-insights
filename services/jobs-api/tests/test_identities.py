"""Seam 1: the identity a Tenant gives a Voice (ADR-0016), and its policy about them (ADR-0015)."""

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg.errors import LockNotAvailable
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from jobs_api.db.models import Tenant, Voice, VoiceIdentity

from .harness import MATCHING, Harness, at, hear, voice
from .support import TenantClient, everything

# Nobody's, and with a word that nothing else in the database or the logs has.
NAME = "Ana Ejemplo"
MARKER = "Ejemplo"


def set_policy(sessions: sessionmaker[Session], tenant: str, allowed: bool) -> None:
    with sessions.begin() as session:
        session.merge(Tenant(id=tenant, quota=1, identities_allowed=allowed))


@pytest.fixture
def jobs(stack: TestClient, sessions: sessionmaker[Session]) -> Harness:
    """A Tenant of its own, with recognition on and a policy that allows identities."""
    del stack  # only for its migrated database
    jobs = Harness(sessions, MATCHING)
    set_policy(sessions, jobs.tenant, allowed=True)
    return jobs


@pytest.fixture
def acme(jobs: Harness, tenant: Callable[[str], TenantClient]) -> TenantClient:
    """The same Tenant, as it calls the API."""
    return tenant(jobs.tenant)


def identities(sessions: sessionmaker[Session], voice_id: UUID) -> int | None:
    with sessions() as session:
        return session.scalar(
            select(func.count()).where(VoiceIdentity.voice_id == voice_id)
        )


def everything_else(sessions: sessionmaker[Session], tenant: str) -> list[str]:
    """Every row about the Tenant's Jobs, Transcripts and Voices, without the identities."""
    of_tenant = ["jobs", "voices", "voice_embeddings", "speaker_voices"]
    of_job = ["segments", "step_results"]
    jobs = "SELECT id FROM jobs WHERE tenant_id = :tenant"
    queries = [
        f"SELECT t::text FROM {t} t WHERE tenant_id = :tenant" for t in of_tenant
    ]
    queries += [f"SELECT t::text FROM {t} t WHERE job_id IN ({jobs})" for t in of_job]
    with sessions() as session:
        found = [
            session.scalars(text(query), {"tenant": tenant}).all() for query in queries
        ]
    assert all(found)
    return [row for rows in found for row in sorted(rows)]


def test_a_tenant_gives_a_voice_an_identity_and_reads_it(
    jobs: Harness, acme: TenantClient
):
    voice_id = voice(hear(jobs, at(0)))
    assert acme.voice(voice_id).json() == {"voice_id": str(voice_id), "identity": None}

    assert acme.identify(voice_id, NAME).status_code == 204

    known = acme.voice(voice_id)
    assert (known.status_code, known.json()["identity"]) == (200, NAME)
    # The same voice in a later Job is that same Voice.
    assert voice(hear(jobs, at(1))) == voice_id


@pytest.mark.parametrize("policy", ["no row", "default", "refused"])
def test_a_tenant_without_permission_gets_403(
    jobs: Harness,
    acme: TenantClient,
    sessions: sessionmaker[Session],
    policy: str,
):
    voice_id = voice(hear(jobs, at(0)))
    with sessions.begin() as session:
        session.delete(session.get_one(Tenant, jobs.tenant))
        session.flush()
        if policy == "default":
            # As every row from before migration 0008, and as the operator creates one.
            session.execute(
                text("INSERT INTO tenants (id, quota) VALUES (:id, 1)"),
                {"id": jobs.tenant},
            )
    if policy == "refused":
        set_policy(sessions, jobs.tenant, allowed=False)

    refused = acme.identify(voice_id, NAME)

    assert refused.status_code == 403
    assert MARKER not in refused.text
    assert identities(sessions, voice_id) == 0


def test_deleting_an_identity_leaves_everything_else_untouched(
    jobs: Harness, acme: TenantClient, sessions: sessionmaker[Session]
):
    job = hear(jobs, at(0), at(90))
    voice_id, other = voice(job), voice(job, "SPEAKER_01")
    acme.identify(other, "C-10492")
    before = everything_else(sessions, jobs.tenant)
    acme.identify(voice_id, NAME)

    assert acme.delete_identity(voice_id).status_code == 204

    assert identities(sessions, voice_id) == 0
    assert everything_else(sessions, jobs.tenant) == before
    assert jobs.read(job.job_id) == job
    assert acme.voice(voice_id).json()["identity"] is None
    assert acme.voice(other).json()["identity"] == "C-10492"
    assert voice(hear(jobs, at(1))) == voice_id


def test_deleting_an_identity_again_changes_nothing(jobs: Harness, acme: TenantClient):
    voice_id = voice(hear(jobs, at(0)))
    acme.identify(voice_id, NAME)

    assert [acme.delete_identity(voice_id).status_code for _ in range(2)] == [204, 204]


@pytest.mark.parametrize("allowed", [True, False])
def test_another_tenants_voice_is_answered_as_one_that_does_not_exist(
    jobs: Harness,
    acme: TenantClient,
    tenant: Callable[[str], TenantClient],
    sessions: sessionmaker[Session],
    allowed: bool,
):
    voice_id = voice(hear(jobs, at(0)))
    acme.identify(voice_id, NAME)
    name = f"tenant-{uuid4()}"
    set_policy(sessions, name, allowed)
    other = tenant(name)

    def answers(asked: UUID) -> list[tuple[int, bytes, object]]:
        responses = [
            other.voice(asked),
            other.identify(asked, NAME),
            other.identify(asked, "C-10492"),
            other.delete_identity(asked),
        ]
        return [(r.status_code, r.content, r.headers) for r in responses]

    theirs = answers(voice_id)

    assert theirs == answers(uuid4())
    attached = 404 if allowed else 403
    assert [status for status, *_ in theirs] == [404, attached, attached, 404]
    assert acme.voice(voice_id).json()["identity"] == NAME


def test_the_database_refuses_an_identity_for_another_tenants_voice(
    jobs: Harness, sessions: sessionmaker[Session]
):
    voice_id = voice(hear(jobs, at(0)))

    with pytest.raises(IntegrityError) as refused, sessions.begin() as session:
        session.add(VoiceIdentity(voice_id=voice_id, tenant_id="other", identity=NAME))

    assert MARKER not in f"{refused.value} {refused.value!r}"


def test_another_identity_does_not_replace_the_first(jobs: Harness, acme: TenantClient):
    voice_id = voice(hear(jobs, at(0)))
    acme.identify(voice_id, NAME)

    assert acme.identify(voice_id, NAME).status_code == 204  # a retry
    taken = acme.identify(voice_id, "C-10492")

    assert taken.status_code == 409
    assert MARKER not in taken.text
    assert acme.voice(voice_id).json()["identity"] == NAME
    acme.delete_identity(voice_id)
    assert acme.identify(voice_id, "C-10492").status_code == 204


def test_of_two_identities_given_together_the_first_stays(
    jobs: Harness, acme: TenantClient, sessions: sessionmaker[Session]
):
    voice_id = voice(hear(jobs, at(0)))

    with ThreadPoolExecutor(1) as other:
        with sessions.begin() as first:
            first.get_one(Voice, voice_id, with_for_update={"key_share": True})
            row = VoiceIdentity(voice_id=voice_id, tenant_id=jobs.tenant, identity="1")
            first.add(row)
            first.flush()
            second = other.submit(acme.identify, voice_id, "2")
            jobs.wait_until_blocked(first, "the second identity")
        assert second.result(10).status_code == 409

    assert acme.voice(voice_id).json()["identity"] == "1"


def test_the_permission_cannot_be_withdrawn_while_an_identity_is_being_given(
    jobs: Harness, acme: TenantClient, sessions: sessionmaker[Session]
):
    voice_id = voice(hear(jobs, at(0)))

    with ThreadPoolExecutor(1) as other:
        with sessions.begin() as busy:
            busy.get_one(Voice, voice_id, with_for_update={"key_share": True})
            given = other.submit(acme.identify, voice_id, NAME)
            jobs.wait_until_blocked(busy, "the identity")
            with sessions() as policy:
                policy.execute(text("SET LOCAL lock_timeout = '200ms'"))
                withdrawal = update(Tenant).where(Tenant.id == jobs.tenant)
                with pytest.raises(OperationalError) as refused:
                    policy.execute(withdrawal.values(identities_allowed=False))
            assert isinstance(refused.value.orig, LockNotAvailable)
        assert given.result().status_code == 204

    set_policy(sessions, jobs.tenant, allowed=False)
    assert acme.voice(voice_id).json()["identity"] == NAME


def test_a_tenant_that_loses_permission_still_reads_and_deletes(
    jobs: Harness, acme: TenantClient, sessions: sessionmaker[Session]
):
    voice_id = voice(hear(jobs, at(0)))
    acme.identify(voice_id, NAME)
    with sessions.begin() as session:
        session.execute(
            update(Tenant)
            .where(Tenant.id == jobs.tenant)
            .values(identities_allowed=False)
        )

    assert acme.identify(voice_id, NAME).status_code == 403
    assert acme.voice(voice_id).json()["identity"] == NAME
    assert acme.delete_identity(voice_id).status_code == 204
    assert identities(sessions, voice_id) == 0


INVALID = {
    "object": json.dumps({"identity": {"name": NAME}}),
    "list": json.dumps({"identity": [NAME]}),
    "extra field": json.dumps({"identity": NAME, "name": NAME}),
    "name as a field": json.dumps({NAME: "name"}),
    "empty": json.dumps({"identity": ""}),
    "NUL": json.dumps({"identity": f"{NAME}\0"}),
    "half a character": json.dumps({"identity": f"{NAME}\ud800"}),
    "no object": json.dumps(NAME),
    "no JSON": f'{{"identity": "{NAME}',
}


@pytest.mark.parametrize("body", INVALID.values(), ids=INVALID)
def test_an_invalid_identity_is_refused_without_repeating_it(
    jobs: Harness,
    acme: TenantClient,
    sessions: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
    body: str,
):
    voice_id = voice(hear(jobs, at(0)))
    caplog.set_level(logging.DEBUG)

    refused = acme.put_identity(voice_id, body)

    assert refused.status_code == 422
    assert MARKER not in refused.text
    assert MARKER not in "\n".join(everything(record) for record in caplog.records)
    assert identities(sessions, voice_id) == 0


def test_only_its_table_and_its_tenant_get_an_identity(
    jobs: Harness,
    acme: TenantClient,
    sessions: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, "sqlalchemy.engine")  # logs every statement
    voice_id = voice(hear(jobs, at(0)))

    acme.identify(voice_id, NAME)
    acme.identify(voice_id, f"{NAME} 2")
    assert MARKER in acme.voice(voice_id).text
    job = hear(jobs, at(1))
    acme.delete_identity(voice_id)

    assert voice(job) == voice_id
    assert MARKER not in job.model_dump_json()
    assert MARKER not in str(everything_else(sessions, jobs.tenant))
    sent = [request.model_dump_json() for request in jobs.outbox.sent]
    assert len(sent) == 4  # both Jobs to the Transcriber, then to the Analyzer
    assert MARKER not in str(sent)
    logged = "\n".join(everything(record) for record in caplog.records)
    assert "INSERT INTO voice_identities" in logged
    assert MARKER not in logged
