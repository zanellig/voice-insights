"""Celery transport and composition root: the consumer of the `results` queue.

Run it beside the HTTP server: `celery -A jobs_api.results worker -Q results`. Run one
`celery -A jobs_api.results beat` too, which has the consumer check for unanswered Jobs.
"""

import traceback
from datetime import timedelta
from uuid import UUID

from pydantic import ConfigDict, TypeAdapter, ValidationError

from contracts import (
    RESULTS_QUEUE,
    STORE_RESULT_TASK,
    AnalysisReady,
    StepFailed,
    TranscriptReady,
)
from jobs_api import db
from jobs_api.broker import CelerySender, celery_app
from jobs_api.lifecycle import Lifecycle
from jobs_api.settings import load as load_settings

settings = load_settings()
app = celery_app(settings.celery_broker_url)
lifecycle = Lifecycle(
    sessions=db.sessions(settings.database_url),
    sender=CelerySender(app),
    default_quota=settings.default_tenant_quota,
    voices=settings.voices,
)

# Unambiguous: each model forbids the fields only another one has.
RESULT = TypeAdapter[TranscriptReady | AnalysisReady | StepFailed](
    TranscriptReady | AnalysisReady | StepFailed,
    config=ConfigDict(hide_input_in_errors=True),
)

RESEND_UNANSWERED_TASK = "jobs_api.resend_unanswered"
app.conf.beat_schedule = {
    "resend-unanswered": {
        "task": RESEND_UNANSWERED_TASK,
        # A Job is found at most a tenth of its deadline late, plus the wait in `results`. Checks
        # must not expire there: behind a long queue, none would ever run.
        "schedule": settings.step_deadline_seconds / 10,
        "options": {"queue": RESULTS_QUEUE},
    }
}
# Keeps the schedule in memory. The default writes a file to the working directory, which the
# image's user cannot do; a restart only delays the next check.
app.conf.beat_scheduler = "celery.beat:Scheduler"


class ResultNotStored(Exception):
    """Why a message was not stored, without any of its values: they may be a voice embedding,
    and the original error, from validation or from Postgres, may quote them (ADR-0013)."""


@app.task(name=STORE_RESULT_TASK)
def store_result(message: object) -> None:
    reason = None
    try:
        lifecycle.record_result(RESULT.validate_python(message))
    except Exception as error:  # noqa: BLE001 -- any error may quote the message
        reason = _reason(message, error)
    # Raised out here, it does not carry the original error along.
    if reason is not None:
        raise ResultNotStored(reason)


def _reason(message: object, error: Exception) -> str:
    kinds: list[str] = []
    cause: BaseException | None = error
    while cause is not None:
        kinds.append(type(cause).__name__)
        cause = cause.__cause__ or cause.__context__
    what = " from ".join(kinds)
    if isinstance(error, ValidationError):
        what += f" {sorted({e['type'] for e in error.errors(include_input=False)})}"
    where = "".join(traceback.format_tb(error.__traceback__))
    return f"Job {_job_id(message)}: {what}\n{where}"


def _job_id(message: object) -> str:
    match message:
        case {"job_id": str(job_id)}:
            try:
                return str(UUID(job_id))
            except ValueError:
                pass
        case _:
            pass
    return "unknown"


@app.task(name=RESEND_UNANSWERED_TASK)
def resend_unanswered() -> None:
    lifecycle.resend_unanswered(
        deadline=timedelta(seconds=settings.step_deadline_seconds),
        max_resends=settings.max_resends,
    )
