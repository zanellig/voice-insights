"""Seam 1: redelivered results and failing analysis steps, as a Tenant sees them (ADR-0010)."""

from collections.abc import Callable

import pytest

from analyzer import Analyzer, worker
from contracts import (
    RESULTS_QUEUE,
    STORE_RESULT_TASK,
    Analysis,
    AnalysisReady,
    SegmentAnalyses,
    SequenceResult,
    Step,
    StepFailed,
)
from jobs_api.db.models import JobState
from jobs_api.lifecycle import JobView
from jobs_api.results import app

from .support import FakeSentiment, TenantClient, label


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("analyzer.worker.BACKOFF_SECONDS", 0.01)


@pytest.fixture
def acme(tenant: Callable[[str], TenantClient]) -> TenantClient:
    return tenant("acme")


def run_job(acme: TenantClient) -> JobView:
    created = acme.create()
    return acme.wait(
        created.job_id, lambda job: job.state != JobState.ANALYZING, "to end"
    )


def publish_result(message: AnalysisReady | StepFailed) -> None:
    app.send_task(
        STORE_RESULT_TASK, args=[message.model_dump(mode="json")], queue=RESULTS_QUEUE
    )


def late_failure(job: JobView) -> StepFailed:
    return StepFailed(
        job_id=job.job_id,
        tenant_id="acme",
        step=Step.ANALYZE,
        error="late",
        permanent=False,
    )


def late_result(job: JobView, label: str) -> AnalysisReady:
    result = SequenceResult(
        analysis=Analysis.SENTIMENT, label=label, probabilities={label: 1.0}
    )
    return AnalysisReady(
        job_id=job.job_id,
        tenant_id="acme",
        segments=[SegmentAnalyses(index=0, results=[result])],
    )


@pytest.mark.usefixtures("model")
def test_duplicate_results_change_nothing(acme: TenantClient):
    job = run_job(acme)
    publish_result(late_result(job, "NEG"))
    publish_result(late_failure(job))
    # `results` is consumed in order by one solo worker: once a later Job is done, so are both.
    run_job(acme)

    assert acme.read(job.job_id) == job
    assert job.state == JobState.DONE
    assert label(job) == "POS"


@pytest.mark.usefixtures("model")
def test_results_after_a_step_failed_change_nothing(
    acme: TenantClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(worker, "analyzer", Analyzer("en", "cpu"))
    job = run_job(acme)
    publish_result(late_failure(job))
    publish_result(late_result(job, "POS"))
    # `results` is consumed in order by one solo worker: once a later Job fails, both are in.
    run_job(acme)

    assert acme.read(job.job_id) == job
    assert job.state == JobState.FAILED
    assert job.error == "Language 'es' is not served by this Analyzer"
    assert job.segments[0].results == []


def test_transient_failure_recovers_within_retries(
    acme: TenantClient, model: FakeSentiment
):
    model.failures = 3

    job = run_job(acme)

    assert (job.state, job.error) == (JobState.DONE, None)
    assert label(job) == "POS"
    assert len(model.calls) == 4


def test_exhausted_retries_fail_the_job_with_its_error(
    acme: TenantClient, model: FakeSentiment
):
    model.failures = 99

    job = run_job(acme)

    assert job.state == JobState.FAILED
    assert job.error == "Analysis failed after 3 retries"
    assert job.segments[0].results == []
    assert len(model.calls) == 4  # the first attempt and 3 retries


def test_permanent_error_fails_the_job_without_retries(
    acme: TenantClient, model: FakeSentiment, monkeypatch: pytest.MonkeyPatch
):
    # This Analyzer listens on analyze.es but serves another language, as a misrouted Job would.
    monkeypatch.setattr(worker, "analyzer", Analyzer("en", "cpu"))

    job = run_job(acme)

    assert job.state == JobState.FAILED
    assert job.error == "Language 'es' is not served by this Analyzer"
    assert model.calls == []
