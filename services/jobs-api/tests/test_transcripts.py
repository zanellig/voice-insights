"""Audio Jobs from their `TranscribeRequested` to their labels, with the Transcriber's messages
written by the test (ADR-0002, ADR-0008)."""

import json
from threading import Thread
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select, text

from contracts import (
    TRANSCRIBE_QUEUE,
    TRANSCRIBE_TASK,
    Analysis,
    AnalysisReady,
    AnalyzeRequested,
    Segment,
    SpeakerEmbedding,
    Step,
    StepFailed,
    TranscribeOptions,
    TranscribeRequested,
    TranscriptReady,
    Word,
)
from jobs_api import results
from jobs_api.broker import CelerySender
from jobs_api.db.models import Job, JobState, StepResult

from .harness import Harness, ready
from .support import poll

SPOKEN = [
    Segment(
        index=0,
        text="hola che",
        start=0.0,
        end=1.2,
        speaker="SPEAKER_00",
        words=[
            Word(text="hola", start=0.0, end=0.5, score=0.9, speaker="SPEAKER_00"),
            Word(text="che"),
        ],
    ),
    Segment(index=1, text="buenas", start=1.5, end=2.0),
]
# A value no other number in the database looks like.
EMBEDDING = SpeakerEmbedding(speaker="SPEAKER_00", vector=[0.7310731], seconds=12)


def transcript(
    jobs: Harness,
    job_id: UUID,
    language: str = "es",
    segments: list[Segment] | None = None,
) -> TranscriptReady:
    return TranscriptReady(
        job_id=job_id,
        tenant_id=jobs.tenant,
        language=language,
        language_probability=0.97,
        segments=SPOKEN if segments is None else segments,
        speaker_embeddings=[EMBEDDING],
    )


def failure(job_id: UUID, step: Step) -> StepFailed:
    return StepFailed(
        job_id=job_id, tenant_id="acme", step=step, error="corrupt", permanent=True
    )


def test_an_audio_job_is_transcribed_then_analyzed(jobs: Harness):
    job_id = jobs.create_audio(Analysis.SENTIMENT, Analysis.EMOTION)
    [asked] = jobs.outbox.sent
    assert isinstance(asked, TranscribeRequested)
    assert (asked.job_id, asked.options) == (job_id, TranscribeOptions())
    waiting = jobs.read(job_id)
    assert (waiting.state, waiting.language) == (JobState.TRANSCRIBING, None)

    jobs.lifecycle.record_result(transcript(jobs, job_id, "pt"))

    analyze = jobs.outbox.sent[1]
    assert isinstance(analyze, AnalyzeRequested)
    assert (analyze.language, analyze.analyses) == (
        "pt",
        [Analysis.SENTIMENT, Analysis.EMOTION],
    )
    assert [s.text for s in analyze.segments] == ["hola che", "buenas"]
    assert jobs.states(job_id) == [JobState.ANALYZING]

    jobs.lifecycle.record_result(ready(job_id, "NEG"))

    job = jobs.read(job_id)
    assert (job.state, job.language) == (JobState.DONE, "pt")
    stored = [s.model_dump(include=set(Segment.model_fields)) for s in job.segments]
    assert stored == [s.model_dump() for s in SPOKEN]
    assert job.aggregates.speakers["SPEAKER_00"][Analysis.SENTIMENT].dominant == "NEG"


def test_a_job_keeps_its_quota_slot_between_its_two_steps(jobs: Harness):
    first, second = jobs.create_audio(), jobs.create_audio()

    jobs.lifecycle.record_result(transcript(jobs, first))
    assert jobs.states(first, second) == [JobState.ANALYZING, JobState.PENDING]

    jobs.lifecycle.record_result(ready(first))
    assert jobs.states(first, second) == [JobState.DONE, JobState.TRANSCRIBING]


def test_a_repeated_transcript_changes_nothing(jobs: Harness):
    job_id = jobs.create_audio()
    jobs.lifecycle.record_result(transcript(jobs, job_id))
    before = jobs.read(job_id)

    jobs.lifecycle.record_result(
        transcript(jobs, job_id, "en", [Segment(index=0, text="hello")])
    )
    jobs.lifecycle.record_result(failure(job_id, Step.TRANSCRIBE))

    assert jobs.read(job_id) == before
    assert jobs.sent() == [job_id, job_id]  # one request per step


@pytest.mark.parametrize("step", list(Step))
def test_a_failed_step_fails_the_job(jobs: Harness, step: Step):
    job_id, waiting = jobs.create_audio(), jobs.create_audio()
    if step is Step.ANALYZE:
        jobs.lifecycle.record_result(transcript(jobs, job_id))

    jobs.lifecycle.record_result(failure(job_id, step))

    job = jobs.read(job_id)
    assert (job.state, job.error) == (JobState.FAILED, "corrupt")
    # The Transcript outlives a failed Analysis.
    assert len(job.segments) == (2 if step is Step.ANALYZE else 0)
    assert jobs.states(waiting) == [JobState.TRANSCRIBING]


def test_a_language_without_an_analyzer_fails_the_job_and_keeps_its_transcript(
    jobs: Harness,
):
    job_id = jobs.create_audio()

    jobs.lifecycle.record_result(transcript(jobs, job_id, "fr"))

    job = jobs.read(job_id)
    assert (job.state, job.language) == (JobState.FAILED, "fr")
    assert job.error == "No Analysis is available for language 'fr'"
    assert [s.text for s in job.segments] == ["hola che", "buenas"]
    assert jobs.sent() == [job_id]


def test_an_audio_where_nobody_speaks_ends_without_segments(jobs: Harness):
    job_id = jobs.create_audio()

    jobs.lifecycle.record_result(transcript(jobs, job_id, segments=[]))
    jobs.lifecycle.record_result(
        AnalysisReady(job_id=job_id, tenant_id=jobs.tenant, segments=[])
    )

    job = jobs.read(job_id)
    assert (job.state, job.segments, job.error) == (JobState.DONE, [], None)


def test_each_step_has_its_own_resends(jobs: Harness):
    job_id = jobs.create_audio()
    for _ in range(2):
        jobs.expire(job_id)
        jobs.check()
    assert jobs.sent() == [job_id] * 3

    jobs.lifecycle.record_result(transcript(jobs, job_id))
    jobs.lose(job_id)

    assert jobs.read(job_id).error == "Analysis did not finish after 3 attempts"
    assert jobs.sent() == [job_id] * 6


def test_a_transcript_after_the_job_was_declared_lost_changes_nothing(jobs: Harness):
    job_id = jobs.create_audio()
    jobs.lose(job_id)
    lost = jobs.read(job_id)
    assert lost.error == "Transcription did not finish after 3 attempts"

    jobs.lifecycle.record_result(transcript(jobs, job_id))

    assert jobs.read(job_id) == lost
    assert jobs.sent() == [job_id] * 3


def stored_steps(jobs: Harness, job_id: UUID) -> int | None:
    with jobs.sessions() as session:
        return session.scalar(select(func.count()).where(StepResult.job_id == job_id))


def test_a_result_for_a_step_its_job_does_not_wait_for_changes_nothing(jobs: Harness):
    audio, waiting = jobs.create_audio(), jobs.create()
    before = [jobs.read(audio), jobs.read(waiting)]

    # Too early, and for a Job that no worker has yet.
    jobs.lifecycle.record_result(ready(audio))
    jobs.lifecycle.record_result(failure(audio, Step.ANALYZE))
    jobs.lifecycle.record_result(ready(waiting))
    jobs.lifecycle.record_result(failure(waiting, Step.TRANSCRIBE))

    assert [jobs.read(audio), jobs.read(waiting)] == before
    assert jobs.sent() == [audio]
    assert stored_steps(jobs, audio) == stored_steps(jobs, waiting) == 0

    # The real ones still count.
    jobs.lifecycle.record_result(transcript(jobs, audio))
    jobs.lifecycle.record_result(ready(audio, "NEG"))
    assert jobs.states(audio, waiting) == [JobState.DONE, JobState.ANALYZING]
    assert len(jobs.read(audio).segments) == 2


def test_a_transcript_for_a_text_job_changes_nothing(jobs: Harness):
    job_id = jobs.create()
    before = jobs.read(job_id)

    jobs.lifecycle.record_result(transcript(jobs, job_id))
    jobs.lifecycle.record_result(failure(job_id, Step.TRANSCRIBE))

    assert jobs.read(job_id) == before


@pytest.mark.parametrize("step", list(Step))
def test_a_result_after_a_failure_does_not_undo_it(jobs: Harness, step: Step):
    failed, running, waiting = (jobs.create_audio() for _ in range(3))
    if step is Step.TRANSCRIBE:
        jobs.lifecycle.record_result(failure(failed, step))
    else:
        jobs.lifecycle.record_result(transcript(jobs, failed, "fr"))
    before = jobs.read(failed)
    assert before.state is JobState.FAILED

    jobs.lifecycle.record_result(transcript(jobs, failed))
    jobs.lifecycle.record_result(ready(failed))

    assert jobs.read(failed) == before
    # One failure frees one slot.
    assert jobs.states(running, waiting) == [JobState.TRANSCRIBING, JobState.PENDING]


def test_a_result_that_waits_for_its_job_sees_what_became_of_it(jobs: Harness):
    job_id = jobs.create()
    with jobs.sessions.begin() as other:
        job = other.get_one(Job, job_id, with_for_update=True)
        result = Thread(target=jobs.lifecycle.record_result, args=[ready(job_id)])
        result.start()
        with jobs.sessions() as session:
            poll(
                lambda: session.scalar(
                    text(
                        "SELECT count(*) FROM pg_locks WHERE NOT granted"
                        " AND pg_backend_pid() <> pid"
                    )
                ),
                bool,
                "the result to wait for the Job",
            )
        job.state, job.error = JobState.FAILED, "lost"
    result.join(10)

    assert not result.is_alive()
    job = jobs.read(job_id)
    assert (job.state, job.error) == (JobState.FAILED, "lost")


def test_a_transcript_of_another_tenant_changes_nothing(jobs: Harness):
    job_id = jobs.create_audio()
    before = jobs.read(job_id)
    message = transcript(jobs, job_id)

    jobs.lifecycle.record_result(message.model_copy(update={"tenant_id": "another"}))

    assert jobs.read(job_id) == before
    assert stored_steps(jobs, job_id) == 0
    jobs.lifecycle.record_result(message)
    assert jobs.states(job_id) == [JobState.ANALYZING]


def test_a_result_of_a_job_that_does_not_exist_is_ignored(jobs: Harness):
    jobs.lifecycle.record_result(ready(uuid4()))


def test_voice_embeddings_are_not_stored_with_the_transcript(jobs: Harness):
    job_id = jobs.create_audio()

    jobs.lifecycle.record_result(transcript(jobs, job_id))

    with jobs.sessions() as session:
        payload = session.scalar(
            text("SELECT payload::text FROM step_results WHERE job_id = :id"),
            {"id": job_id},
        )
    assert json.loads(payload or "")["language_probability"] == 0.97
    assert str(EMBEDDING.vector[0]) not in (payload or "")


def test_a_transcribe_request_goes_to_the_transcribers_queue(
    monkeypatch: pytest.MonkeyPatch, jobs: Harness
):
    sent: list[tuple[str, str, object]] = []

    def send_task(name: str, args: list[object], queue: str) -> None:
        sent.append((name, queue, args[0]))

    jobs.create_audio()
    monkeypatch.setattr(results.app, "send_task", send_task)
    CelerySender(results.app).send(jobs.outbox.sent[0])

    [(task, queue, message)] = sent
    assert (task, queue) == (TRANSCRIBE_TASK, TRANSCRIBE_QUEUE)
    assert TranscribeRequested.model_validate(message) == jobs.outbox.sent[0]


def test_the_results_queue_accepts_a_transcript(jobs: Harness):
    message = transcript(jobs, jobs.create_audio())

    assert results.RESULT.validate_python(message.model_dump(mode="json")) == message
