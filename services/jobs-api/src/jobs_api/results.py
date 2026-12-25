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
)

# Unambiguous: each model forbids the fields only another one has.
RESULT = TypeAdapter[TranscriptReady | AnalysisReady | StepFailed](
    TranscriptReady | AnalysisReady | StepFailed
)

RESEND_UNANSWERED_TASK = "jobs_api.resend_unanswered"
# A Job is found at most a tenth of its deadline late.
CHECK_SECONDS = settings.step_deadline_seconds / 10
app.conf.beat_schedule = {
    "resend-unanswered": {
        "task": RESEND_UNANSWERED_TASK,
        "schedule": CHECK_SECONDS,
        # On `results`, a check runs after the results already waiting there. It expires so that
        # checks do not pile up while no consumer runs.
        "options": {"queue": RESULTS_QUEUE, "expires": CHECK_SECONDS},
    }
}


@app.task(name=STORE_RESULT_TASK)
def store_result(message: dict[str, Any]) -> None:
    lifecycle.record_result(RESULT.validate_python(message))


@app.task(name=RESEND_UNANSWERED_TASK)
def resend_unanswered() -> None:
    lifecycle.resend_unanswered(
        deadline=timedelta(seconds=settings.step_deadline_seconds),
        max_resends=settings.max_resends,
    )
