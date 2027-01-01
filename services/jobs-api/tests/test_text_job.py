"""Seam 1: a text Job end to end in compose, with a fake Spanish sentiment model."""

from collections.abc import Callable

import pytest

from contracts import Analysis
from jobs_api.db.models import JobState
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
