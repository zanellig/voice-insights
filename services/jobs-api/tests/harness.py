"""Jobs under a Lifecycle whose messages the test delivers, loses or repeats itself."""

from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, update
from sqlalchemy.orm import Session, sessionmaker

from contracts import (
    Analysis,
    AnalysisReady,
    SegmentAnalyses,
    SequenceResult,
    TranscribeOptions,
)
from jobs_api.db.models import Job, JobState
from jobs_api.lifecycle import JobView, Lifecycle, StepRequest
from jobs_api.voices import VoiceMatching

DEADLINE = timedelta(hours=2)
MAX_RESENDS = 2


class Outbox:
    """A `Sender` that keeps every request it is given, as a broker without workers would."""

    def __init__(self) -> None:
        self.sent: list[StepRequest] = []

    def send(self, request: StepRequest) -> None:
        self.sent.append(request)


class Crash:
    """A `Sender` of a process that dies between its commit and the send."""

    def send(self, request: StepRequest) -> None:
        raise SystemExit(f"killed before sending {request.job_id}")


class Harness:
    """One Tenant's Jobs in real Postgres, under a Lifecycle whose messages the test delivers."""

    def __init__(
        self, sessions: sessionmaker[Session], voices: VoiceMatching | None = None
    ):
        self.voices = voices or VoiceMatching()
        self.tenant = f"tenant-{uuid4()}"
        self.outbox = Outbox()
        self.sessions = sessions
        self.lifecycle = self.restart(self.outbox)

    def restart(self, sender: Outbox | Crash) -> Lifecycle:
        """Another process on the same database; the Tenant's quota is one Job in flight."""
        return Lifecycle(self.sessions, sender, default_quota=1, voices=self.voices)

    def create(self, lifecycle: Lifecycle | None = None) -> UUID:
        return (
            (lifecycle or self.lifecycle)
            .create_text_job(self.tenant, ["Hola"], "es", [Analysis.SENTIMENT])
            .job_id
        )

    def create_audio(self, *analyses: Analysis) -> UUID:
        """A Job for an audio already uploaded, with diarization on."""
        return self.lifecycle.create_audio_job(
            self.tenant,
            f"s3://audio/{uuid4()}",
            TranscribeOptions(),
            list(analyses) or [Analysis.SENTIMENT],
        ).job_id

    def read(self, job_id: UUID) -> JobView:
        job = self.lifecycle.read_job(self.tenant, job_id)
        assert job is not None
        return job

    def states(self, *job_ids: UUID) -> list[JobState]:
        return [self.read(job_id).state for job_id in job_ids]

    def expire(self, job_id: UUID) -> None:
        """Let the deadline of the Job's last send pass."""
        expire(self.sessions, job_id)

    def check(self, lifecycle: Lifecycle | None = None) -> None:
        (lifecycle or self.lifecycle).resend_unanswered(DEADLINE, MAX_RESENDS)

    def lose(self, job_id: UUID) -> None:
        """Leave the Job unanswered through every re-send, until it fails."""
        for _ in range(MAX_RESENDS + 1):
            self.expire(job_id)
            self.check()

    def sent(self) -> list[UUID]:
        return [request.job_id for request in self.outbox.sent]


def expire(sessions: sessionmaker[Session], job_id: UUID) -> None:
    with sessions.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(sent_at=func.now() - DEADLINE - timedelta(seconds=1))
        )


def ready(jobs: Harness, job_id: UUID, label: str = "POS") -> AnalysisReady:
    result = SequenceResult(
        analysis=Analysis.SENTIMENT, label=label, probabilities={label: 1.0}
    )
    return AnalysisReady(
        job_id=job_id,
        tenant_id=jobs.tenant,
        segments=[SegmentAnalyses(index=0, results=[result])],
    )
