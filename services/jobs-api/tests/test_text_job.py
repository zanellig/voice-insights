"""Seam 1: a text Job end to end in compose, with a fake Spanish sentiment model."""

from collections.abc import Callable

import pytest
from sqlalchemy import text, update
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import Session, sessionmaker

from contracts import Analysis
from jobs_api.db.models import Job, JobState
from jobs_api.http import app
from jobs_api.lifecycle import JobView

from .support import FakeSentiment, TenantClient, label

LABELS = {"Me encanta!": "POS", "Pésimo servicio.": "NEG", "Llegó el martes.": "NEU"}

Tenants = Callable[[str], TenantClient]


def done(job: JobView) -> bool:
    return job.state == JobState.DONE


def test_text_job_end_to_end(tenant: Tenants, model: FakeSentiment):
    acme = tenant("acme")
    model.labels = LABELS
    model.hold()

    created = acme.create(list(LABELS))

    assert acme.read(created.job_id).state == JobState.ANALYZING
    model.release()
    job = acme.wait(created.job_id, done, "to be done")
    assert [label(job, i) for i in range(len(job.segments))] == ["POS", "NEG", "NEU"]
    # One AnalyzeRequested per Job: the Analyzer saw every Segment in a single batch.
    assert model.calls == [list(LABELS)]


@pytest.mark.usefixtures("model")
def test_tenant_cannot_read_another_tenants_job(tenant: Tenants):
    acme = tenant("acme")
    created = acme.create()

    acme.wait(created.job_id, done, "to be done")

    assert tenant("globex").get(created.job_id).status_code == 404


@pytest.mark.usefixtures("model")
def test_job_runs_the_analyses_it_asks_for(tenant: Tenants):
    acme = tenant("acme")
    analyses = [Analysis.SENTIMENT, Analysis.EMOTION]

    created = acme.create(analyses=analyses)

    job = acme.wait(created.job_id, done, "to be done")
    assert [r.analysis for r in job.segments[0].results] == analyses
    assert acme.post(["Me encanta!"], analyses=[]).status_code == 422


@pytest.mark.usefixtures("model")
def test_an_analysis_asked_for_twice_counts_each_segment_once(tenant: Tenants):
    acme = tenant("acme")

    created = acme.create(analyses=[Analysis.SENTIMENT, Analysis.SENTIMENT])

    job = acme.wait(created.job_id, done, "to be done")
    assert job.aggregates.job[Analysis.SENTIMENT].counts == {"POS": 1}


@pytest.mark.usefixtures("model")
def test_a_state_is_stored_as_the_text_the_tenant_reads(
    tenant: Tenants, sessions: sessionmaker[Session]
):
    acme = tenant("acme")
    created = acme.create()
    acme.wait(created.job_id, done, "to be done")

    # Rows written before `JobState` hold the same text, so they need no migration.
    with sessions() as session:
        stored = session.scalar(
            text("SELECT state FROM jobs WHERE id = :id"), {"id": created.job_id}
        )
    assert stored == "done"


@pytest.mark.usefixtures("stack")
def test_a_string_that_is_no_state_is_not_written(sessions: sessionmaker[Session]):
    with sessions() as session, pytest.raises(StatementError, match="analysing"):
        session.execute(update(Job).values(state="analysing"))


def test_the_api_schema_lists_every_state():
    schema = app.openapi()["components"]["schemas"]["JobState"]

    assert schema["enum"] == [
        "pending",
        "transcribing",
        "analyzing",
        "done",
        "failed",
    ]
