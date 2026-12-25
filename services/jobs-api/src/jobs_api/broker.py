"""Celery for the Jobs API (ADR-0014): the app it consumes `results` on, and the Lifecycle's
production `Sender`."""

import logging

from celery import Celery
from kombu.exceptions import OperationalError

from contracts import (
    ANALYZE_TASK,
    TRANSCRIBE_QUEUE,
    TRANSCRIBE_TASK,
    AnalyzeRequested,
    TranscribeRequested,
    analyze_queue,
)

log = logging.getLogger(__name__)


def celery_app(broker_url: str) -> Celery:
    app = Celery("jobs_api", broker=broker_url)
    app.conf.update(
        task_acks_late=True, worker_prefetch_multiplier=1, task_ignore_result=True
    )
    return app


class CelerySender:
    """Sends audio to the Transcriber, and Segments to the Analyzer of their language."""

    def __init__(self, app: Celery):
        self._app = app

    def send(self, request: TranscribeRequested | AnalyzeRequested) -> None:
        match request:
            case TranscribeRequested():
                task, queue = TRANSCRIBE_TASK, TRANSCRIBE_QUEUE
            case AnalyzeRequested():
                task, queue = ANALYZE_TASK, analyze_queue(request.language)
        try:
            self._app.send_task(
                task, args=[request.model_dump(mode="json")], queue=queue
            )
        except OperationalError:
            log.exception("Job %s: broker unreachable, step not sent", request.job_id)
