"""The voice embeddings of a Transcript are biometric data (ADR-0013): whatever goes wrong with its
message, no log, error or Celery record shows their values."""

import logging
import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from kombu.transport import redis
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from jobs_api import results
from jobs_api.db.models import VoiceEmbedding
from jobs_api.voices import VoiceMatching

from .harness import Harness

VECTOR = [0.7310731] * 256
# What is left of one of its numbers where an error text cuts it short.
MARKER = "10731"


def transcript(**fields: object) -> dict[str, Any]:
    """A Transcript as it arrives, with these fields in place of valid ones."""
    speaker = {"speaker": "SPEAKER_00", "vector": VECTOR, "seconds": 60}
    return {
        "step": "transcribe",
        "job_id": str(uuid4()),
        "tenant_id": "acme",
        "language": "es",
        "language_probability": 0.97,
        "segments": [],
        "speaker_embeddings": [speaker],
        **fields,
    }


def refuse(_: object) -> None:
    """Fails as a database driver may, quoting the value it does not take."""
    try:
        raise ValueError(f"invalid vector: {VECTOR}")
    except ValueError as error:
        raise RuntimeError(f"INSERT failed, parameters: {VECTOR}") from error


def everything(record: logging.LogRecord) -> str:
    """All that a log handler could write of the record: its text, its fields and its errors."""
    # Without its times and ids: their digits match the marker now and then.
    numbers = {"created", "msecs", "relativeCreated", "thread", "process"}
    fields = {
        name: value for name, value in vars(record).items() if name not in numbers
    }
    parts = [logging.Formatter().format(record), repr(fields)]
    error = record.exc_info[1] if record.exc_info else None
    while error is not None:
        parts += [repr(error), *traceback.format_exception(error), repr(vars(error))]
        error = error.__cause__ or error.__context__
    return "\n".join(parts)


BAD_MESSAGES = {
    "value out of range": transcript(language_probability=2),
    "list for a number": transcript(language_probability=VECTOR),
    "vector of lists": transcript(
        speaker_embeddings=[{"speaker": "S", "vector": [VECTOR], "seconds": 1}]
    ),
    "vector as the Job id": transcript(job_id=VECTOR),
    "vector as a field name": transcript(**{str(VECTOR): 1}),
    "not an object": VECTOR,
}


@pytest.mark.parametrize("message", BAD_MESSAGES.values(), ids=BAD_MESSAGES)
def test_a_malformed_transcript_fails_without_showing_its_values(
    message: object, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    outcome = results.store_result.apply((message,))

    assert outcome.failed()
    assert MARKER not in repr(outcome.result)
    assert MARKER not in str(outcome.traceback)
    assert caplog.records
    for record in caplog.records:
        assert MARKER not in everything(record)


def test_an_error_while_storing_does_not_show_its_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(results.lifecycle, "record_result", refuse)
    message = transcript()

    outcome = results.store_result.apply((message,))

    assert outcome.failed()
    text = "\n".join(everything(record) for record in caplog.records)
    assert MARKER not in text
    # Enough to look into it: which Job, what kind of error and where.
    assert message["job_id"] in text
    assert "RuntimeError" in text and "ValueError" in text
    assert "in refuse" in text


@pytest.mark.parametrize("threshold", [None, 0.9], ids=["off", "on"])
def test_storing_a_transcript_shows_no_values(
    jobs: Harness,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    threshold: float | None,
):
    heard = Harness(jobs.sessions, VoiceMatching(threshold=threshold))
    monkeypatch.setattr(results, "lifecycle", heard.lifecycle)
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, "sqlalchemy.engine")  # logs every statement
    job_id = heard.create_audio()

    outcome = results.store_result.apply(
        (transcript(job_id=str(job_id), tenant_id=heard.tenant),)
    )

    assert outcome.successful()
    assert len(heard.read(job_id).voices) == (0 if threshold is None else 1)
    shown = "\n".join(everything(record) for record in caplog.records)
    assert "INSERT INTO step_results" in shown
    assert MARKER not in shown


def test_an_error_of_postgres_does_not_show_the_embedding(
    jobs: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Of the two texts, SQLAlchemy writes the parameters and Postgres quotes a bad value."""
    with pytest.raises(IntegrityError) as no_voice, jobs.sessions.begin() as session:
        session.add(
            VoiceEmbedding(tenant_id="acme", voice_id=uuid4(), embedding=VECTOR)
        )
    assert MARKER not in f"{no_voice.value} {no_voice.value!r}"

    def quote(_: object) -> None:
        with jobs.sessions() as session:
            session.execute(
                text("SELECT CAST(:vector AS vector)"), {"vector": f"{VECTOR} x"}
            )

    monkeypatch.setattr(results.lifecycle, "record_result", quote)
    outcome = results.store_result.apply((transcript(),))

    shown = "\n".join(everything(record) for record in caplog.records)
    assert outcome.failed()
    assert "DataError from InvalidTextRepresentation" in shown
    assert MARKER not in shown


def test_celery_records_no_message_contents():
    worker = subprocess.run(
        [sys.executable, "-m", f"{__package__}.watched_worker"],
        cwd=Path(__file__).parents[1],
        env={
            **os.environ,  # noqa: TID251 -- passed on to the child process
            "CELERY_BROKER_URL": "memory://",
            "DATABASE_URL": "postgresql+psycopg://nobody@127.0.0.1:1/none",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    recorded = worker.stdout + worker.stderr
    for expected in [
        "received",
        "raised unexpected",
        "Received unregistered task",
        "Can't decode message body",
        "Received and deleted unknown message",
        "Received invalid task message",
        "TaskPool: Apply",
        "EVENT task-received",
        "EVENT task-failed",
        "INSPECT {",
    ]:
        assert expected in recorded
    leaks = [line[:200] for line in recorded.splitlines() if MARKER in line]
    assert leaks == []


def test_a_message_redis_cannot_restore_is_not_logged(
    caplog: pytest.LogCaptureFixture,
):
    class NoRoute:
        connection_errors = ()

        def _lookup(self, *_: object) -> None:
            raise KeyError("no route")

    restore: Callable[..., None] = redis.Channel._do_restore_message  # pyright: ignore[reportAttributeAccessIssue, reportUnknownVariableType, reportUnknownMemberType] -- private, but nothing else runs this path without breaking Redis
    restore(NoRoute(), {"body": MARKER, "headers": {}}, "", "results", pipe=None)

    [record] = caplog.records
    assert "Could not restore message" in record.getMessage()
    assert MARKER not in everything(record)
