"""Jobs whose step message or result was lost: sent again, then failed (ADR-0027)."""

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from threading import Thread
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, make_url, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from analyzer import worker
from contracts import (
    RESULTS_QUEUE,
    Analysis,
    AnalysisReady,
    AnalyzeRequested,
    Step,
    StepFailed,
)
from jobs_api import broker, http, results
from jobs_api.broker import CelerySender, celery_app
from jobs_api.db.models import Job, JobState
from jobs_api.lifecycle import Lifecycle
from jobs_api.settings import load
from jobs_api.voices import VoiceMatching

from .conftest import ALEMBIC_INI
from .harness import DEADLINE, Crash, Harness, Outbox, expire, ready
from .support import FakeSentiment, TenantClient, label, poll

# Celery reads the broker's URL from here before it looks at the app's own.
BROKER_URL = "CELERY_BROKER_WRITE_URL"
# No process listens here, as when Redis is down.
DEAD_BROKER = "redis://127.0.0.1:1/0"


def test_a_job_is_sent_again_only_after_its_deadline(jobs: Harness):
    job_id = jobs.create()

    jobs.check()
    assert jobs.sent() == [job_id]

    jobs.expire(job_id)
    jobs.check()
    jobs.check()  # its deadline counts from the last send
    assert jobs.sent() == [job_id, job_id]
    assert jobs.outbox.sent[0] == jobs.outbox.sent[1]


def forget_send(jobs: Harness, job_id: UUID) -> None:
    """Leave the Job as a process on the release before migration 0004 puts it in flight, three
    hours after it was created."""
    with jobs.sessions.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(sent_at=None, sends=0, created_at=func.now() - timedelta(hours=3))
        )


def test_a_job_without_a_send_time_gets_a_full_deadline(jobs: Harness):
    job_id = jobs.create()
    forget_send(jobs, job_id)

    jobs.check()  # its deadline counts from here
    jobs.check()
    assert jobs.sent() == [job_id]

    jobs.expire(job_id)
    jobs.check()
    assert jobs.sent() == [job_id, job_id]


@pytest.mark.parametrize("max_resends", [0, 3])
def test_the_send_of_a_process_on_the_old_release_counts(
    jobs: Harness, max_resends: int
):
    first, second = jobs.create(), jobs.create()
    forget_send(jobs, first)

    jobs.lifecycle.resend_unanswered(DEADLINE, max_resends)
    for _ in range(max_resends + 1):
        jobs.expire(first)
        jobs.lifecycle.resend_unanswered(DEADLINE, max_resends)

    assert jobs.states(first, second) == [JobState.FAILED, JobState.ANALYZING]
    assert jobs.sent() == [first] * (max_resends + 1) + [second]


@pytest.fixture
def before_0004(
    stack: TestClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[sessionmaker[Session]]:
    """A database of its own, as the release before migration 0004 left it."""
    del stack  # only for its Postgres
    name = f"migration_{uuid4().hex}"
    url = make_url(load().database_url)
    server = create_engine(url, isolation_level="AUTOCOMMIT")
    with server.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    engine = create_engine(url.set(database=name))
    monkeypatch.setenv("DATABASE_URL", engine.url.render_as_string(hide_password=False))
    command.upgrade(Config(ALEMBIC_INI), "0003")
    yield sessionmaker(engine)
    engine.dispose()
    with server.connect() as connection:
        # Alembic leaves its own connection open.
        connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
    server.dispose()


def test_a_job_in_flight_during_the_migration_gets_a_full_deadline(
    before_0004: sessionmaker[Session],
):
    jobs, job_id = Harness(before_0004), uuid4()
    with before_0004.begin() as session:
        session.execute(
            text(
                "INSERT INTO jobs (id, tenant_id, state, language, analyses, created_at)"
                " VALUES (:id, :tenant, 'analyzing', 'es', '[\"sentiment\"]',"
                " now() - interval '3 hours')"
            ),
            {"id": job_id, "tenant": jobs.tenant},
        )
    command.upgrade(Config(ALEMBIC_INI), "head")

    jobs.check()
    assert jobs.sent() == []

    jobs.expire(job_id)
    jobs.check()
    assert jobs.sent() == [job_id]


def test_a_crash_between_storing_a_job_and_sending_it(jobs: Harness):
    with pytest.raises(SystemExit):
        jobs.create(jobs.restart(Crash()))
    with jobs.sessions() as session:
        job_id = session.scalars(
            select(Job.id).where(Job.tenant_id == jobs.tenant)
        ).one()
    assert jobs.sent() == []

    jobs.expire(job_id)
    jobs.check()

    assert jobs.sent() == [job_id]


def test_a_crash_between_storing_a_result_and_sending_the_released_job(jobs: Harness):
    first, second = jobs.create(), jobs.create()
    with pytest.raises(SystemExit):
        jobs.restart(Crash()).record_result(ready(jobs, first))
    # Redis delivers the unacknowledged result again, which changes nothing.
    jobs.lifecycle.record_result(ready(jobs, first))
    assert jobs.states(first, second) == [JobState.DONE, JobState.ANALYZING]
    assert jobs.sent() == [first]

    jobs.expire(second)
    jobs.check()

    assert jobs.sent() == [first, second]


def test_a_crash_while_sending_again(jobs: Harness):
    job_id = jobs.create()
    jobs.expire(job_id)
    with pytest.raises(SystemExit):
        jobs.check(jobs.restart(Crash()))
    assert jobs.sent() == [job_id]

    jobs.expire(job_id)
    jobs.check()

    assert jobs.sent() == [job_id, job_id]


def test_a_late_first_result_and_the_one_of_the_resend_change_the_job_once(
    jobs: Harness,
):
    first, second, third = (jobs.create() for _ in range(3))
    jobs.expire(first)
    jobs.check()

    jobs.lifecycle.record_result(ready(jobs, first, "POS"))
    done = jobs.read(first)
    jobs.lifecycle.record_result(ready(jobs, first, "NEG"))

    assert (done.state, label(done)) == (JobState.DONE, "POS")
    assert jobs.read(first) == done
    # Only one result released a pending Job.
    assert jobs.states(second, third) == [JobState.ANALYZING, JobState.PENDING]


def test_a_job_never_answered_fails_and_releases_the_oldest_pending_one(jobs: Harness):
    first, second, third = (jobs.create() for _ in range(3))

    jobs.lose(first)

    lost = jobs.read(first)
    assert (lost.state, lost.error) == (
        JobState.FAILED,
        "Analysis did not finish after 3 attempts",
    )
    assert jobs.states(second, third) == [JobState.ANALYZING, JobState.PENDING]
    assert jobs.sent() == [first] * 3 + [second]


@pytest.mark.parametrize("kind", ["labels", "failure"])
def test_a_result_after_the_job_was_declared_lost_changes_nothing(
    jobs: Harness, kind: str
):
    first, second, third = (jobs.create() for _ in range(3))
    jobs.lose(first)
    lost = jobs.read(first)

    jobs.lifecycle.record_result(
        ready(jobs, first)
        if kind == "labels"
        else StepFailed(
            job_id=first,
            tenant_id=jobs.tenant,
            step=Step.ANALYZE,
            error="late",
            permanent=True,
        )
    )

    assert jobs.read(first) == lost
    assert jobs.states(second, third) == [JobState.ANALYZING, JobState.PENDING]
    jobs.expire(first)
    jobs.check()
    assert jobs.sent() == [first] * 3 + [second]


def test_finished_and_pending_jobs_are_never_sent_again(jobs: Harness):
    done, running, pending = (jobs.create() for _ in range(3))
    jobs.lifecycle.record_result(ready(jobs, done))
    jobs.expire(done)
    jobs.expire(pending)

    jobs.check()

    assert jobs.states(done, running, pending) == [
        JobState.DONE,
        JobState.ANALYZING,
        JobState.PENDING,
    ]
    assert jobs.sent() == [done, running]


def test_a_job_another_process_is_working_on_is_left_to_it(jobs: Harness):
    job_id = jobs.create()
    jobs.expire(job_id)

    with jobs.sessions.begin() as other:
        other.execute(select(Job).where(Job.id == job_id).with_for_update())
        jobs.check()
        assert jobs.sent() == [job_id]

    jobs.check()
    assert jobs.sent() == [job_id, job_id]


# From here on, through Redis: the consumer subprocess checks with its default settings.


@pytest.fixture
def acme(tenant: Callable[[str], TenantClient]) -> TenantClient:
    return tenant("acme")


def request_check() -> None:
    results.app.send_task(results.RESEND_UNANSWERED_TASK, queue=RESULTS_QUEUE)


def test_a_job_created_while_the_broker_is_down_completes(
    acme: TenantClient,
    model: FakeSentiment,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
):
    with monkeypatch.context() as patch:
        patch.setenv(BROKER_URL, DEAD_BROKER)
        offline = celery_app(DEAD_BROKER)
        assert offline.connection_for_write().port == 1
        sender = CelerySender(offline)
        patch.setattr(
            http, "lifecycle", Lifecycle(sessions, sender, 4, VoiceMatching())
        )
        created = acme.create()
    assert acme.read(created.job_id).state == JobState.ANALYZING
    assert model.calls == []

    expire(sessions, created.job_id)
    request_check()

    done = acme.wait(created.job_id, lambda j: j.state == JobState.DONE, "to be done")
    assert label(done) == "POS"
    assert len(model.calls) == 1


def test_a_send_gives_up_on_a_broker_that_never_answers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(broker, "SOCKET_TIMEOUT_SECONDS", 0.2)
    request = AnalyzeRequested(
        job_id=uuid4(),
        tenant_id="acme",
        language="es",
        analyses=[Analysis.SENTIMENT],
        segments=[],
    )
    # Accepts connections and reads nothing, as a half-open one looks from this side.
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"redis://127.0.0.1:{server.getsockname()[1]}/0"
        monkeypatch.setenv(BROKER_URL, url)
        send = Thread(
            target=CelerySender(celery_app(url)).send, args=[request], daemon=True
        )
        send.start()
        send.join(10)
        assert not send.is_alive()


def test_a_job_whose_result_was_never_published_completes(
    acme: TenantClient,
    model: FakeSentiment,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
):
    publish = worker.publish
    lost: list[object] = []

    def lose_first(message: AnalysisReady | StepFailed) -> None:
        if lost:
            return publish(message)
        lost.append(message)
        raise ConnectionError("broker unreachable")

    monkeypatch.setattr(worker, "publish", lose_first)
    created = acme.create()
    poll(lambda: len(lost), lambda n: n == 1, "the Analyzer to lose its result")
    assert acme.read(created.job_id).state == JobState.ANALYZING

    expire(sessions, created.job_id)
    request_check()

    acme.wait(created.job_id, lambda j: j.state == JobState.DONE, "to be done")
    assert len(model.calls) == 2


@pytest.fixture
def beat(tmp_path: Path) -> Iterator[None]:
    """`celery beat` as in production, except that it asks for a check every second."""
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "jobs_api.results",
            "beat",
            "--loglevel=WARNING",
        ],
        cwd=tmp_path,
        env={**os.environ, "STEP_DEADLINE_SECONDS": "10"},  # noqa: TID251 -- passed on to the child process
    )
    yield
    process.terminate()
    process.wait(10)
    # The image's user cannot write to its working directory.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("model", "beat")
def test_beat_has_the_consumer_check(
    acme: TenantClient, sessions: sessionmaker[Session]
):
    lost = Lifecycle(sessions, Outbox(), 4, VoiceMatching()).create_text_job(
        "acme", ["Hola"], "es", [Analysis.SENTIMENT]
    )

    expire(sessions, lost.job_id)

    acme.wait(lost.job_id, lambda j: j.state == JobState.DONE, "to be done")


def test_a_check_does_not_expire_while_it_waits_behind_other_results():
    [check] = results.app.conf.beat_schedule.values()

    assert check["options"] == {"queue": RESULTS_QUEUE}


def test_deadline_and_resends_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    assert (load().step_deadline_seconds, load().max_resends) == (7200, 3)
    monkeypatch.setenv("STEP_DEADLINE_SECONDS", "10800")
    monkeypatch.setenv("MAX_RESENDS", "1")
    assert (load().step_deadline_seconds, load().max_resends) == (10800, 1)
