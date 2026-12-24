"""Celery for the Jobs API (ADR-0014): the app it consumes `results` on, and the Lifecycle's
production `Sender`."""

import logging

from celery import Celery
from kombu.exceptions import OperationalError

from contracts import ANALYZE_TASK, AnalyzeRequested, analyze_queue

log = logging.getLogger(__name__)


def celery_app(broker_url: str) -> Celery:
    app = Celery("jobs_api", broker=broker_url)
    app.conf.update(
        task_acks_late=True, worker_prefetch_multiplier=1, task_ignore_result=True
    )
    return app


class CelerySender:
    """Sends each `AnalyzeRequested` to the Analyzer of its language."""

    def __init__(self, app: Celery):
        self._app = app

    def send(self, request: AnalyzeRequested) -> None:
        try:
            self._app.send_task(
                ANALYZE_TASK,
                args=[request.model_dump(mode="json")],
                queue=analyze_queue(request.language),
            )
        except OperationalError:
            log.exception("Job %s: broker unreachable, step not sent", request.job_id)
