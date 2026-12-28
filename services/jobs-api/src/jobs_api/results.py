"""Celery transport and composition root: the consumer of the `results` queue.

Run it beside the HTTP server: `celery -A jobs_api.results worker -Q results`. Run one
`celery -A jobs_api.results beat` too, which has the consumer check for unanswered Jobs.
"""

from datetime import timedelta
from typing import Any

from pydantic import TypeAdapter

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
    TranscriptReady | AnalysisReady | StepFailed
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


@app.task(name=STORE_RESULT_TASK)
def store_result(message: dict[str, Any]) -> None:
    lifecycle.record_result(RESULT.validate_python(message))


@app.task(name=RESEND_UNANSWERED_TASK)
def resend_unanswered() -> None:
    lifecycle.resend_unanswered(
        deadline=timedelta(seconds=settings.step_deadline_seconds),
        max_resends=settings.max_resends,
    )
