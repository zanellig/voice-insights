"""Celery transport and composition root: the consumer of the `results` queue.

Run it beside the HTTP server: `celery -A jobs_api.results worker -Q results`.
"""

from typing import Any

from pydantic import TypeAdapter

from contracts import STORE_RESULT_TASK, AnalysisReady, StepFailed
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

# Unambiguous: both models forbid the fields only the other one has.
RESULT = TypeAdapter[AnalysisReady | StepFailed](AnalysisReady | StepFailed)


@app.task(name=STORE_RESULT_TASK)
def store_result(message: dict[str, Any]) -> None:
    lifecycle.record_result(RESULT.validate_python(message))
