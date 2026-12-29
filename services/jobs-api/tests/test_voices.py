"""The Voices that Transcripts with synthetic embeddings give each Speaker (ADR-0013, ADR-0018).

Every embedding here is `at(degrees)`, so the similarity of two of them is the cosine of the
angle between them.
"""

import random
from concurrent.futures import ThreadPoolExecutor
from math import cos, hypot, nan, radians, sin, sumprod
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, func, insert, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from contracts import Segment, SpeakerEmbedding, TranscriptReady
from jobs_api.db.models import (
    EMBEDDING_SIZE,
    Job,
    SpeakerVoice,
    Tenant,
    Voice,
    VoiceEmbedding,
)
from jobs_api.lifecycle import JobView
from jobs_api.settings import load
from jobs_api.voices import VoiceMatching, recognise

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
    jobs: Harness, job_id: UUID, *vectors: list[float], seconds: float = 60
) -> TranscriptReady:
    """A Transcript whose Speakers, in order, have these embeddings."""
    return TranscriptReady(
        job_id=job_id,
        tenant_id=jobs.tenant,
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
    jobs.lifecycle.record_result(transcript(jobs, job_id, *vectors, seconds=seconds))
    jobs.lifecycle.record_result(ready(jobs, job_id))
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


def add_voice(
    sessions: sessionmaker[Session], tenant: str, vectors: list[list[float]]
) -> UUID:
    with sessions.begin() as session:
        voice = Voice(tenant_id=tenant)
        session.add(voice)
        session.flush()
        session.execute(
            insert(VoiceEmbedding),
            [
                {"tenant_id": tenant, "voice_id": voice.id, "embedding": vector}
                for vector in vectors
            ],
        )
        return voice.id


def test_closer_embeddings_of_another_tenant_hide_none_of_ours(
    jobs: Harness, sessions: sessionmaker[Session]
):
    known = hear(jobs, at(20))
    add_voice(sessions, f"tenant-{uuid4()}", [at(i / 100) for i in range(200)])

    assert voice(hear(jobs, at(0))) == voice(known)


def test_only_the_tenants_own_embeddings_are_compared(
    jobs: Harness, sessions: sessionmaker[Session]
):
    add_voice(sessions, jobs.tenant, [at(20), at(21), at(22)])
    add_voice(sessions, f"tenant-{uuid4()}", [at(i / 100) for i in range(200)])
    job_id = jobs.create_audio()

    with sessions.begin() as session:
        session.execute(text("SET LOCAL track_functions = 'all'"))
        speaker = SpeakerEmbedding(speaker="SPEAKER_00", vector=at(0), seconds=60)
        recognise(session, session.get_one(Job, job_id), [speaker], MATCHING)
        comparisons = session.scalar(
            text(
                "SELECT calls FROM pg_stat_xact_user_functions"
                " WHERE funcname = 'cosine_distance'"
            )
        )

    assert comparisons == 3


@pytest.mark.usefixtures("stack")
def test_no_index_compares_the_embeddings_of_all_tenants(
    sessions: sessionmaker[Session],
):
    """Building a vector index compares every row with those around it, whoever owns them."""
    with sessions() as session:
        kinds = session.scalars(
            text(
                "SELECT DISTINCT amname FROM pg_index"
                " JOIN pg_class ON pg_class.oid = indexrelid"
                " JOIN pg_am ON pg_am.oid = relam"
                " WHERE indrelid = 'voice_embeddings'::regclass"
            )
        ).all()

    assert kinds == ["btree"]


def test_a_speaker_gets_the_most_similar_voice_there_is(
    jobs: Harness, sessions: sessionmaker[Session]
):
    pick = random.Random(17)

    def anyone() -> list[float]:
        return [pick.gauss(0, 1) for _ in range(EMBEDDING_SIZE)]

    def similarity(a: list[float], b: list[float]) -> float:
        return sumprod(a, b) / (hypot(*a) * hypot(*b))

    known = [anyone() for _ in range(1000)]
    voices = [add_voice(sessions, jobs.tenant, [vector]) for vector in known]
    # Postgres would use a vector index over these few rows only if it could not sort them.
    engine = create_engine(
        load().database_url,
        connect_args={"options": "-c enable_seqscan=off -c enable_sort=off"},
    )
    matching = VoiceMatching(threshold=-1)
    speakers = [anyone() for _ in range(20)]

    for speaker in speakers:
        with sessionmaker(
            engine
        )() as session:  # rolled back: each finds the same gallery
            job = Job(tenant_id=jobs.tenant, state="analyzing", analyses=[])
            session.add(job)
            session.flush()
            embedding = SpeakerEmbedding(speaker="S", vector=speaker, seconds=60)
            recognise(session, job, [embedding], matching)
            [link] = job.voices
            best = max(range(1000), key=lambda i: similarity(speaker, known[i]))
            assert link.voice_id == voices[best]
            assert link.similarity == pytest.approx(
                similarity(speaker, known[best]), abs=1e-5
            )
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
        jobs.lifecycle.record_result(transcript(jobs, job_id, at(0)))

    with sessions() as session:
        assert 1 == session.scalar(
            select(func.count()).where(VoiceEmbedding.tenant_id == jobs.tenant)
        )


def test_jobs_that_finish_together_start_one_voice(
    jobs: Harness, sessions: sessionmaker[Session]
):
    with sessions.begin() as session:
        session.add(Tenant(id=jobs.tenant, quota=8))
    messages = [transcript(jobs, jobs.create_audio(), at(0)) for _ in range(8)]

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


def test_a_repeated_speaker_label_loses_only_its_own_voice(
    jobs: Harness, sessions: sessionmaker[Session]
):
    job_id = jobs.create_audio()
    message = transcript(jobs, job_id, at(0), at(90), at(180))
    message.speaker_embeddings[2].speaker = "SPEAKER_00"

    jobs.lifecycle.record_result(message)

    job = jobs.read(job_id)
    assert [segment.text for segment in job.segments] == ["hola"]
    # Nobody can tell which of the two is SPEAKER_00, so neither is linked or kept.
    assert list(job.voices) == ["SPEAKER_01"]
    with sessions() as session:
        assert 1 == session.scalar(
            select(func.count()).where(VoiceEmbedding.tenant_id == jobs.tenant)
        )


def test_an_embedding_with_numbers_too_large_for_postgres_is_compared(jobs: Harness):
    first = hear(jobs, at(0))

    again = hear(jobs, [x * 1e50 for x in at(0)])

    assert voice(again) == voice(first)


def test_a_transcript_of_another_tenant_adds_nothing_to_its_voices(
    jobs: Harness, sessions: sessionmaker[Session]
):
    theirs, job_id = Harness(sessions, MATCHING), jobs.create_audio()

    jobs.lifecycle.record_result(transcript(theirs, job_id, at(0)))

    assert jobs.read(job_id).voices == {}
    with sessions() as session:
        owners = [jobs.tenant, theirs.tenant]
        assert not session.scalar(
            select(func.count()).where(VoiceEmbedding.tenant_id.in_(owners))
        )


@pytest.mark.parametrize("named", ["the Job's", "the Voice's"])
def test_the_database_refuses_a_link_between_two_tenants(
    jobs: Harness, sessions: sessionmaker[Session], named: str
):
    theirs = Harness(sessions, MATCHING)
    link = SpeakerVoice(
        job_id=jobs.create_audio(),
        speaker="SPEAKER_00",
        tenant_id=jobs.tenant if named == "the Job's" else theirs.tenant,
        voice_id=voice(hear(theirs, at(0))),
    )

    with pytest.raises(IntegrityError), sessions.begin() as session:
        session.add(link)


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
