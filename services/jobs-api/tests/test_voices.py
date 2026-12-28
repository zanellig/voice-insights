"""The Voices that Transcripts with synthetic embeddings give each Speaker (ADR-0013, ADR-0018).

Every embedding here is `at(degrees)`, so the similarity of two of them is the cosine of the
angle between them.
"""

import random
from concurrent.futures import ThreadPoolExecutor
from math import cos, nan, radians, sin
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from contracts import Segment, SpeakerEmbedding, TranscriptReady
from jobs_api.db.models import (
    EMBEDDING_SIZE,
    SpeakerVoice,
    Tenant,
    Voice,
    VoiceEmbedding,
)
from jobs_api.lifecycle import JobView
from jobs_api.settings import load
from jobs_api.voices import VoiceMatching

from .harness import Harness, ready

MATCHING = VoiceMatching(threshold=0.9)  # up to 25 degrees


@pytest.fixture
def jobs(stack: TestClient, sessions: sessionmaker[Session]) -> Harness:
    """A Tenant of its own, with recognition on."""
    del stack  # only for its migrated database
    return Harness(sessions, MATCHING)


def at(degrees: float) -> list[float]:
    angle = radians(degrees)
    return [cos(angle), sin(angle)] + [0.0] * (EMBEDDING_SIZE - 2)


def transcript(
    job_id: UUID, *vectors: list[float], seconds: float = 60
) -> TranscriptReady:
    """A Transcript whose Speakers, in order, have these embeddings."""
    return TranscriptReady(
        job_id=job_id,
        tenant_id="acme",
        language="es",
        language_probability=1,
        segments=[Segment(index=0, text="hola", speaker="SPEAKER_00")],
        speaker_embeddings=[
            SpeakerEmbedding(speaker=f"SPEAKER_{i:02}", vector=vector, seconds=seconds)
            for i, vector in enumerate(vectors)
        ],
    )


def hear(jobs: Harness, *vectors: list[float], seconds: float = 60) -> JobView:
    """A Job of the Tenant after its Transcript, finished so that its next one can start."""
    job_id = jobs.create_audio()
    jobs.lifecycle.record_result(transcript(job_id, *vectors, seconds=seconds))
    jobs.lifecycle.record_result(ready(job_id))
    return jobs.read(job_id)


def voice(job: JobView, speaker: str = "SPEAKER_00") -> UUID:
    return job.voices[speaker].voice_id


def test_the_same_voice_in_two_jobs_is_one_voice(jobs: Harness):
    first, again = hear(jobs, at(0)), hear(jobs, at(10))

    assert voice(again) == voice(first)
    assert first.voices["SPEAKER_00"].similarity is None
    assert again.voices["SPEAKER_00"].similarity == pytest.approx(cos(radians(10)))


def test_a_new_voice_is_a_new_voice(jobs: Harness):
    first, other = hear(jobs, at(0)), hear(jobs, at(90))

    assert voice(other) != voice(first)
    assert other.voices["SPEAKER_00"].similarity is None


def test_each_speaker_of_a_job_gets_its_own_voice(jobs: Harness):
    before = hear(jobs, at(0), at(90))
    after = hear(jobs, at(91), at(180), at(1))

    assert voice(after, "SPEAKER_00") == voice(before, "SPEAKER_01")
    assert voice(after, "SPEAKER_02") == voice(before, "SPEAKER_00")
    assert len({link.voice_id for link in after.voices.values()}) == 3


def test_the_same_voice_in_two_tenants_is_two_voices(
    jobs: Harness, sessions: sessionmaker[Session]
):
    theirs = Harness(sessions, MATCHING)

    ours, other = hear(jobs, at(0)), hear(theirs, at(0))

    assert voice(ours) != voice(other)
    assert other.voices["SPEAKER_00"].similarity is None


@pytest.mark.parametrize("scanned", [20_000, 1], ids=["iterates", "gives-up"])
def test_closer_embeddings_of_another_tenant_hide_none_of_ours(
    jobs: Harness, sessions: sessionmaker[Session], scanned: int
):
    known = hear(jobs, at(20))
    # More than the 40 candidates the index looks at before it filters by Tenant.
    crowd = random.Random(17)
    with sessions.begin() as session:
        other = Voice(tenant_id=f"tenant-{uuid4()}")
        session.add(other)
        session.flush()
        session.add_all(
            VoiceEmbedding(
                tenant_id=other.tenant_id,
                voice_id=other.id,
                embedding=at(crowd.uniform(-5, 5)),
            )
            for _ in range(200)
        )
    # Postgres would sort a table this small instead of searching through its index.
    options = (
        f"-c enable_seqscan=off -c enable_sort=off -c hnsw.max_scan_tuples={scanned}"
    )
    engine = create_engine(load().database_url, connect_args={"options": options})
    through_index = Harness(sessionmaker(engine), MATCHING)
    through_index.tenant = jobs.tenant

    assert voice(hear(through_index, at(0))) == voice(known)
    engine.dispose()


def test_a_speaker_with_too_little_speech_gets_no_voice(jobs: Harness):
    assert hear(jobs, at(0), seconds=9.9).voices == {}

    # Nor is its embedding kept: the first Speaker with enough speech starts the Voice.
    assert hear(jobs, at(0), seconds=10).voices["SPEAKER_00"].similarity is None


@pytest.mark.usefixtures("stack")
@pytest.mark.parametrize(("threshold", "same"), [(0.75, True), (0.85, False)])
def test_the_threshold_decides_what_is_the_same_voice(
    sessions: sessionmaker[Session], threshold: float, same: bool
):
    jobs = Harness(sessions, VoiceMatching(threshold=threshold))
    first = hear(jobs, at(0))
    assert (voice(hear(jobs, at(37))) == voice(first)) is same  # similarity 0.8


@pytest.mark.usefixtures("stack")
@pytest.mark.parametrize(("kept", "same"), [(2, True), (1, False)])
def test_a_voice_matches_by_any_of_its_latest_embeddings(
    sessions: sessionmaker[Session], kept: int, same: bool
):
    jobs = Harness(sessions, VoiceMatching(threshold=0.9, max_embeddings=kept))
    first = hear(jobs, at(0))
    assert voice(hear(jobs, at(20))) == voice(first)

    # 10 degrees from the first embedding, 30 from the second.
    assert (voice(hear(jobs, at(-10))) == voice(first)) is same


@pytest.mark.usefixtures("stack")
def test_without_a_threshold_no_voice_is_recognised_or_stored(
    sessions: sessionmaker[Session],
):
    jobs = Harness(sessions)

    assert hear(jobs, at(0)).voices == {}

    with sessions() as session:
        assert not session.scalar(
            select(func.count()).where(VoiceEmbedding.tenant_id == jobs.tenant)
        )


def test_a_repeated_transcript_adds_no_embedding(
    jobs: Harness, sessions: sessionmaker[Session]
):
    job_id = jobs.create_audio()
    for _ in range(2):
        jobs.lifecycle.record_result(transcript(job_id, at(0)))

    with sessions() as session:
        assert 1 == session.scalar(
            select(func.count()).where(VoiceEmbedding.tenant_id == jobs.tenant)
        )


def test_jobs_that_finish_together_start_one_voice(
    jobs: Harness, sessions: sessionmaker[Session]
):
    with sessions.begin() as session:
        session.add(Tenant(id=jobs.tenant, quota=8))
    messages = [transcript(jobs.create_audio(), at(0)) for _ in range(8)]

    with ThreadPoolExecutor(8) as consumers:
        list(consumers.map(jobs.lifecycle.record_result, messages))

    assert len({voice(jobs.read(message.job_id)) for message in messages}) == 1


@pytest.mark.parametrize(
    "unusable",
    [at(0)[:-1], [0.0] * EMBEDDING_SIZE, [nan] * EMBEDDING_SIZE],
    ids=["size", "zeros", "nan"],
)
def test_an_unusable_embedding_loses_neither_the_transcript_nor_other_voices(
    jobs: Harness, unusable: list[float]
):
    job = hear(jobs, unusable, at(0))

    assert [segment.text for segment in job.segments] == ["hola"]
    assert list(job.voices) == ["SPEAKER_01"]


def test_the_database_refuses_a_voice_of_another_tenant(
    jobs: Harness, sessions: sessionmaker[Session]
):
    theirs = voice(hear(jobs, at(0)))
    job_id = Harness(sessions).create_audio()

    with pytest.raises(IntegrityError, match="voices"), sessions.begin() as session:
        session.add(
            SpeakerVoice(
                job_id=job_id, speaker="S", tenant_id="another", voice_id=theirs
            )
        )


def test_voice_matching_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://unused")
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://unused")
    assert load().voices == VoiceMatching(
        threshold=None, min_seconds=10, max_embeddings=20
    )
    monkeypatch.setenv("VOICES__THRESHOLD", "0.7")
    monkeypatch.setenv("VOICES__MIN_SECONDS", "5")
    monkeypatch.setenv("VOICES__MAX_EMBEDDINGS", "3")
    assert load().voices == VoiceMatching(
        threshold=0.7, min_seconds=5, max_embeddings=3
    )
    monkeypatch.setenv("VOICES__THRESHOLD", "70")
    with pytest.raises(ValidationError):
        load()
