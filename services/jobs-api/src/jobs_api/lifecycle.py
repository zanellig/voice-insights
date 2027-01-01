"""A Job's lifecycle (ADR-0002). Text Jobs start in `analyzing`, or in `pending` while their
Tenant is at its in-flight quota (ADR-0017), and end in `done` or `failed`.
"""

from datetime import timedelta
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

import contracts
from contracts import (
    Analysis,
    AnalysisReady,
    AnalysisResult,
    AnalyzeRequested,
    Step,
    StepFailed,
)
from jobs_api.aggregates import Aggregates, aggregate
from jobs_api.db.models import Job, JobState, Segment, StepResult, Tenant

# States whose Job has a message in a queue and counts against its Tenant's quota.
IN_FLIGHT = frozenset({JobState.ANALYZING})


class Sender(Protocol):
    """Delivers a step request to the worker that runs it; `jobs_api.broker` has the Celery one.

    A request it cannot deliver is lost, not raised: `Lifecycle.resend_unanswered` sends it again.
    """

    def send(self, request: AnalyzeRequested) -> None: ...


class JobCreated(BaseModel):
    """What a Tenant reads when it creates a Job."""

    job_id: UUID
    state: JobState


class SegmentView(BaseModel):
    index: int
    text: str
    speaker: str | None = None
    results: list[AnalysisResult]


class JobView(BaseModel):
    """What a Tenant reads about one of its Jobs."""

    job_id: UUID
    state: JobState
    language: str
    segments: list[SegmentView]
    aggregates: Aggregates
    warnings: list[str]
    error: str | None = None


class Lifecycle:
    """Every Job's state, quota and results, stored through `sessions`; steps go out by `sender`.

    `default_quota` applies to a Tenant without a row in `tenants`. Every step is sent after its
    commit, so a crash in between, or anywhere until its result is stored, leaves the Job in
    flight and unanswered; `resend_unanswered` finds it (ADR-0027).
    """

    def __init__(
        self, sessions: sessionmaker[Session], sender: Sender, default_quota: int
    ):
        self._sessions = sessions
        self._sender = sender
        self._default_quota = default_quota

    def create_text_job(
        self, tenant: str, texts: list[str], lang: str, analyses: list[Analysis]
    ) -> JobCreated:
        """Store a Job with one Segment per text and send its single `AnalyzeRequested`
        (ADR-0006), or keep it `pending` while the Tenant is at its quota.
        """
        request = None
        with self._sessions.begin() as session:
            job = Job(
                tenant_id=tenant,
                state=JobState.PENDING,
                language=lang,
                analyses=[a.value for a in analyses],
                segments=[Segment(index=i, text=text) for i, text in enumerate(texts)],
            )
            session.add(job)
            session.flush()
            if self._has_room(session, tenant):
                request = _put_in_flight(job)
            created = JobCreated(job_id=job.id, state=job.state)
        if request is not None:
            self._sender.send(request)
        return created

    def read_job(self, tenant: str, job_id: UUID) -> JobView | None:
        """The Job with its per-Segment results and aggregates, or None when this Tenant has no such Job."""
        with self._sessions() as session:
            job = session.scalar(
                select(Job).where(Job.id == job_id, Job.tenant_id == tenant)
            )
            if job is None:
                return None
            key = (job_id, Step.ANALYZE.value)
            # A failed Job stored its StepFailed under this key instead of the labels.
            done = job.state is JobState.DONE
            stored = session.get(StepResult, key) if done else None
            analysis = AnalysisReady.model_validate(stored.payload) if stored else None
            results = (
                {s.index: s.results for s in analysis.segments} if analysis else {}
            )
            segments = [
                SegmentView(
                    index=s.index,
                    text=s.text,
                    speaker=s.speaker,
                    results=results.get(s.index, []),
                )
                for s in job.segments
            ]
            return JobView(
                job_id=job.id,
                state=job.state,
                language=job.language,
                segments=segments,
                aggregates=aggregate((s.speaker, s.results) for s in segments),
                warnings=analysis.warnings if analysis else [],
                error=job.error,
            )

    def record_result(self, message: AnalysisReady | StepFailed) -> None:
        """Store a worker's message and finish the Job: `done` with the labels, or `failed`
        with the error. Only the first message per `(job_id, step)` counts; a later one of
        either kind changes nothing (ADR-0010) and releases no pending Job.
        """
        error = message.error if isinstance(message, StepFailed) else None
        with self._sessions.begin() as session:
            stored = session.execute(
                insert(StepResult)
                .values(
                    job_id=message.job_id,
                    step=message.step.value,
                    payload=message.model_dump(mode="json"),
                )
                .on_conflict_do_nothing()
                .returning(StepResult.job_id)
            ).first()
            if not stored:
                return
            tenant = session.execute(
                update(Job)
                .where(Job.id == message.job_id)
                .values(
                    state=JobState.DONE if error is None else JobState.FAILED,
                    error=error,
                )
                .returning(Job.tenant_id)
            ).scalar_one()
            # The Job left the Tenant's quota: release its oldest pending Job, if there is room.
            if not self._has_room(session, tenant):
                return
            released = session.scalar(
                select(Job)
                .where(Job.tenant_id == tenant, Job.state == JobState.PENDING)
                .order_by(Job.created_at, Job.id)
                .limit(1)
            )
            if released is None:
                return
            request = _put_in_flight(released)
        self._sender.send(request)

    def resend_unanswered(self, deadline: timedelta, max_resends: int) -> None:
        """Send again the step of every Job in flight whose last send is older than `deadline`.

        A Job already sent again `max_resends` times fails instead, as a `StepFailed` would
        fail it. Several processes may run this at once: each Job is sent by one of them.
        """
        overdue = Job.state.in_(IN_FLIGHT) & (
            Job.sent_at.is_(None) | (Job.sent_at < func.now() - deadline)
        )
        with self._sessions() as session:
            job_ids = session.scalars(
                select(Job.id).where(overdue).order_by(Job.sent_at)
            ).all()
        for job_id in job_ids:
            with self._sessions.begin() as session:
                # None when its result, or another process running this, got to the Job first.
                job = session.scalar(
                    select(Job)
                    .where(Job.id == job_id, overdue)
                    .with_for_update(skip_locked=True)
                )
                if job is None:
                    continue
                if job.sent_at is None:
                    # Sent once by a process on the release before migration 0004, which does
                    # not say when: its deadline starts now.
                    job.sent_at, job.sends = func.now(), 1
                    continue
                message = (
                    _put_in_flight(job) if job.sends <= max_resends else _lost(job)
                )
            if isinstance(message, StepFailed):
                self.record_result(message)
            else:
                self._sender.send(message)

    def _has_room(self, session: Session, tenant: str) -> bool:
        """Whether one more of the Tenant's Jobs may go in flight.

        Holds a lock per Tenant until the transaction ends, so API replicas and results
        consumers count and decide one at a time; each later statement sees what the previous
        holder committed.
        """
        session.execute(select(func.pg_advisory_xact_lock(func.hashtext(tenant))))
        quota = session.scalar(select(Tenant.quota).where(Tenant.id == tenant))
        in_flight = session.scalar(
            select(func.count()).where(
                Job.tenant_id == tenant, Job.state.in_(IN_FLIGHT)
            )
        )
        return (in_flight or 0) < (self._default_quota if quota is None else quota)


def _put_in_flight(job: Job) -> AnalyzeRequested:
    """Count one more send of the Job's step; send the request once this is committed."""
    job.state = JobState.ANALYZING
    job.sent_at = func.now()
    job.sends += 1
    return AnalyzeRequested(
        job_id=job.id,
        tenant_id=job.tenant_id,
        language=job.language,
        analyses=[Analysis(a) for a in job.analyses],
        segments=[contracts.Segment(index=s.index, text=s.text) for s in job.segments],
    )


def _lost(job: Job) -> StepFailed:
    return StepFailed(
        job_id=job.id,
        tenant_id=job.tenant_id,
        step=Step.ANALYZE,
        error=f"Analysis did not finish after {job.sends} attempts",
        permanent=False,
    )
