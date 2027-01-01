"""A Job's lifecycle (ADR-0002). An audio Job goes through `transcribing` and `analyzing`, a text
Job through `analyzing` alone. Either waits in `pending` while its Tenant is at its in-flight
quota (ADR-0017), and ends in `done` or `failed`.
"""

import logging
from datetime import timedelta
from typing import Any, Protocol, get_args
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

import contracts
from contracts import (
    Analysis,
    AnalysisReady,
    AnalysisResult,
    AnalyzeRequested,
    Language,
    Step,
    StepFailed,
    TranscribeOptions,
    TranscribeRequested,
    TranscriptReady,
    Word,
)
from jobs_api.aggregates import Aggregates, aggregate
from jobs_api.db.models import Job, JobState, Segment, StepResult, Tenant
from jobs_api.voices import VoiceMatching, recognise

log = logging.getLogger(__name__)

# States whose Job has a message in a queue and counts against its Tenant's quota, each with the
# step it waits for and that step's name in the errors a Tenant reads.
_STEPS = {
    JobState.TRANSCRIBING: (Step.TRANSCRIBE, "Transcription"),
    JobState.ANALYZING: (Step.ANALYZE, "Analysis"),
}
IN_FLIGHT = frozenset(_STEPS)

StepRequest = TranscribeRequested | AnalyzeRequested


class Sender(Protocol):
    """Delivers a step request to the worker that runs it; `jobs_api.broker` has the Celery one.

    A request it cannot deliver is lost, not raised: `Lifecycle.resend_unanswered` sends it again.
    """

    def send(self, request: StepRequest) -> None: ...


class JobCreated(BaseModel):
    """What a Tenant reads when it creates a Job."""

    job_id: UUID
    state: JobState


class SegmentView(BaseModel):
    index: int
    text: str
    start: float | None = None
    end: float | None = None
    speaker: str | None = None
    words: list[Word] = []
    results: list[AnalysisResult]


class VoiceView(BaseModel):
    """The Voice of a Speaker, the same one in each of the Tenant's Jobs where it speaks."""

    voice_id: UUID
    similarity: float | None  # None for the Speaker the Voice was first heard from


class JobView(BaseModel):
    """What a Tenant reads about one of its Jobs."""

    job_id: UUID
    state: JobState
    language: str | None  # None until the audio is transcribed
    segments: list[SegmentView]
    aggregates: Aggregates
    voices: dict[str, VoiceView]  # by Speaker; one without a Voice has no entry
    warnings: list[str]
    error: str | None = None


class Lifecycle:
    """Every Job's state, quota and results, stored through `sessions`; steps go out by `sender`.

    `default_quota` applies to a Tenant without a row in `tenants`; `voices` says which Speakers
    of a Transcript get a Voice. Every step is sent after its commit, so a crash in between, or
    anywhere until its result is stored, leaves the Job in flight and unanswered;
    `resend_unanswered` finds it (ADR-0027).
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        sender: Sender,
        default_quota: int,
        voices: VoiceMatching,
    ):
        self._sessions = sessions
        self._sender = sender
        self._default_quota = default_quota
        self._voices = voices

    def create_text_job(
        self, tenant: str, texts: list[str], lang: str, analyses: list[Analysis]
    ) -> JobCreated:
        """Store a Job with one Segment per text and send its single `AnalyzeRequested`
        (ADR-0006), or keep it `pending` while the Tenant is at its quota.
        """
        return self._create(
            Job(
                tenant_id=tenant,
                state=JobState.PENDING,
                language=lang,
                analyses=[a.value for a in analyses],
                segments=[Segment(index=i, text=text) for i, text in enumerate(texts)],
            )
        )

    def create_audio_job(
        self,
        tenant: str,
        audio_uri: str,
        options: TranscribeOptions,
        analyses: list[Analysis],
    ) -> JobCreated:
        """Store a Job for an uploaded audio and send its `TranscribeRequested`, or keep it
        `pending` while the Tenant is at its quota. Its Transcript sends its `AnalyzeRequested`.
        """
        return self._create(
            Job(
                tenant_id=tenant,
                state=JobState.PENDING,
                audio_uri=audio_uri,
                transcribe_options=options.model_dump(mode="json"),
                analyses=[a.value for a in analyses],
            )
        )

    def _create(self, job: Job) -> JobCreated:
        request = None
        with self._sessions.begin() as session:
            session.add(job)
            session.flush()
            if self._has_room(session, job.tenant_id):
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
                    start=s.start,
                    end=s.end,
                    speaker=s.speaker,
                    words=[Word.model_validate(word) for word in s.words],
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
                voices={
                    link.speaker: VoiceView(
                        voice_id=link.voice_id, similarity=link.similarity
                    )
                    for link in job.voices
                },
                warnings=analysis.warnings if analysis else [],
                error=job.error,
            )

    def record_result(
        self, message: TranscriptReady | AnalysisReady | StepFailed
    ) -> None:
        """Store a worker's message and move its Job on: a Transcript to `analyzing`, labels to
        `done`, an error to `failed`. A message counts only while its Job waits for that step,
        and only if it names the Job's Tenant (ADR-0010). Any other one, whether repeated, early,
        late or sent to the wrong Job, changes nothing and releases no pending Job.
        """
        with self._sessions.begin() as session:
            job = session.get(Job, message.job_id, with_for_update={"key_share": True})
            refusal = "it does not exist" if job is None else _refusal(job, message)
            if job is None or refusal is not None:
                log.warning(
                    "Job %s: ignored a result of %s, because %s",
                    message.job_id,
                    message.step,
                    refusal,
                )
                return
            session.add(
                StepResult(
                    job_id=job.id, step=message.step.value, payload=_payload(message)
                )
            )
            match message:
                case TranscriptReady():
                    _store_transcript(job, message)
                    recognise(session, job, message.speaker_embeddings, self._voices)
                case AnalysisReady():
                    job.state = JobState.DONE
                case StepFailed():
                    job.state, job.error = JobState.FAILED, message.error
            if job.state in IN_FLIGHT:
                request = _put_in_flight(job)
            else:
                request = self._release_pending(session, job.tenant_id)
        if request is not None:
            self._sender.send(request)

    def _release_pending(self, session: Session, tenant: str) -> StepRequest | None:
        """Put the Tenant's oldest pending Job in flight, if it has one and there is room."""
        if not self._has_room(session, tenant):
            return None
        released = session.scalar(
            select(Job)
            .where(Job.tenant_id == tenant, Job.state == JobState.PENDING)
            .order_by(Job.created_at, Job.id)
            .limit(1)
        )
        return None if released is None else _put_in_flight(released)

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


def _put_in_flight(job: Job) -> StepRequest:
    """Count one more send of the Job's next step; send the request once this is committed."""
    state = JobState.TRANSCRIBING if job.language is None else JobState.ANALYZING
    job.sends = job.sends + 1 if job.state is state else 1
    job.state = state
    job.sent_at = func.now()
    if job.language is None:
        return TranscribeRequested.model_validate(
            {
                "job_id": job.id,
                "tenant_id": job.tenant_id,
                "audio_uri": job.audio_uri,
                "options": job.transcribe_options,
            }
        )
    return AnalyzeRequested(
        job_id=job.id,
        tenant_id=job.tenant_id,
        language=job.language,
        analyses=[Analysis(a) for a in job.analyses],
        # Text alone: the Analyzer needs no times, Speakers or words.
        segments=[contracts.Segment(index=s.index, text=s.text) for s in job.segments],
    )


def _refusal(
    job: Job, message: TranscriptReady | AnalysisReady | StepFailed
) -> str | None:
    """Why the message must not count for the Job, or None when it answers the step the Job is in."""
    if message.tenant_id != job.tenant_id:
        # Its words, labels or error may be about another Tenant's Job.
        return "it belongs to another Tenant"
    if job.state not in _STEPS or _STEPS[job.state][0] is not message.step:
        return f"it is {job.state}"
    return None


def _store_transcript(job: Job, transcript: TranscriptReady) -> None:
    """Give the Job its Transcript, and fail it when no Analyzer serves its language (ADR-0010)."""
    job.language = transcript.language
    job.segments = [
        Segment(
            index=s.index,
            text=s.text,
            start=s.start,
            end=s.end,
            speaker=s.speaker,
            words=[word.model_dump(mode="json") for word in s.words],
        )
        for s in transcript.segments
    ]
    if transcript.language not in get_args(Language):
        job.state = JobState.FAILED
        job.error = f"No Analysis is available for language '{transcript.language}'"


def _payload(message: TranscriptReady | AnalysisReady | StepFailed) -> dict[str, Any]:
    """What `step_results` keeps of a message. Of a Transcript, only its metadata: its Segments
    have their own rows, and its Speakers' embeddings are biometric data (ADR-0013), which must
    not stay in a second place that deleting a Voice does not reach.
    """
    transcript = {"segments", "speaker_embeddings"}
    return message.model_dump(
        mode="json",
        exclude=transcript if isinstance(message, TranscriptReady) else None,
    )


def _lost(job: Job) -> StepFailed:
    step, name = _STEPS[job.state]
    return StepFailed(
        job_id=job.id,
        tenant_id=job.tenant_id,
        step=step,
        error=f"{name} did not finish after {job.sends} attempts",
        permanent=False,
    )
