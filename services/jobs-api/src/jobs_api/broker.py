"""Celery for the Jobs API (ADR-0014): the app it consumes `results` on, and the Lifecycle's
production `Sender`."""

from celery import Celery

from contracts import ANALYZE_TASK, AnalyzeRequested, analyze_queue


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
        self._app.send_task(
            ANALYZE_TASK,
            args=[request.model_dump(mode="json")],
            queue=analyze_queue(request.language),
        )
