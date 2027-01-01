"""Fixtures for the compose stack the Jobs API tests run against, its Tenants and the fake
model its in-process Analyzer uses."""

import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from celery.contrib.testing.worker import start_worker
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from analyzer import models
from analyzer.models import Predictor
from analyzer.worker import app as analyzer_app
from contracts import RESULTS_QUEUE, analyze_queue
from jobs_api import db
from jobs_api.db.models import Tenant
from jobs_api.http import app
from jobs_api.results import app as results_app
from jobs_api.settings import load

from .harness import Harness
from .support import FakeSentiment, TenantClient

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"


@pytest.fixture(scope="session")
def sessions() -> sessionmaker[Session]:
    return db.sessions(load().database_url)


@pytest.fixture(scope="session")
def stack(
    request: pytest.FixtureRequest, sessions: sessionmaker[Session]
) -> Iterator[TestClient]:
    """The Jobs API, its results consumer and a Spanish Analyzer on real Postgres and Redis.

    Needs `docker compose -f deploy/compose.yaml up -d --wait`. Skips without it, unless
    pytest runs with --require-integration (CI), where a missing service is a failure.
    """
    try:
        with sessions() as session:
            session.connection()
        # Drop messages an interrupted run left behind; the compose Redis is test-only. Going
        # through Celery's connection reaches the database Celery itself uses.
        with results_app.connection() as connection:
            connection.ensure_connection(max_retries=1)
            connection.default_channel.client.flushdb()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType] -- kombu types the generic channel; the Redis one has an untyped client
    except Exception as error:
        if request.config.getoption("--require-integration"):
            raise
        pytest.skip(
            f"Postgres or Redis not reachable, start deploy/compose.yaml: {error}"
        )

    command.upgrade(Config(ALEMBIC_INI), "head")
    # The results consumer runs as in production. The Analyzer runs in-process so tests can
    # swap its models; two in-process workers would share kombu's global event loop and hang.
    consumer = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "jobs_api.results",
            "worker",
            "-Q",
            RESULTS_QUEUE,
            "--pool=solo",
            "--loglevel=WARNING",
        ]
    )
    try:
        # Connects the Analyzer to the live Redis for good. It would otherwise do so on its first
        # message, which may arrive while a test points `CELERY_BROKER_WRITE_URL` elsewhere.
        assert analyzer_app.producer_pool
        with (
            start_worker(
                analyzer_app, queues=[analyze_queue("es")], perform_ping_check=False
            ),
            TestClient(app) as client,
        ):
            yield client
    finally:
        consumer.terminate()
        consumer.wait(10)


@pytest.fixture
def tenant(stack: TestClient) -> Callable[[str], TenantClient]:
    """A client for the named Tenant, which gets the default quota."""
    return lambda name: TenantClient(stack, name)


@pytest.fixture
def new_tenant(
    stack: TestClient, sessions: sessionmaker[Session]
) -> Callable[[int | None], TenantClient]:
    """A client for a Tenant no other test uses, with its own `tenants` row given a quota."""

    def create(quota: int | None) -> TenantClient:
        name = f"tenant-{uuid4()}"
        if quota is not None:
            # The operator's creation endpoint (#14) does not exist yet.
            with sessions.begin() as session:
                session.add(Tenant(id=name, quota=quota))
        return TenantClient(stack, name)

    return create


@pytest.fixture
def jobs(stack: TestClient, sessions: sessionmaker[Session]) -> Harness:
    """A Tenant of its own, whose step messages the test delivers itself."""
    del stack  # only for its migrated database
    return Harness(sessions)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSentiment]:
    fake = FakeSentiment()

    def load(*_: object) -> Predictor:
        return fake

    monkeypatch.setattr(models, "load", load)
    yield fake
    fake.release(100)  # never leave the worker blocked, or it cannot shut down
