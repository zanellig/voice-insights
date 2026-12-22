"""Celery for the Jobs API (ADR-0014): the app it consumes `results` on, and the Lifecycle's
production `Sender`, which knows the Analyzer's task and queue names."""

from celery import Celery

from contracts import AnalyzeRequested

ANALYZE = "analyzer.analyze"


def celery_app(broker_url: str) -> Celery:
    app = Celery("jobs_api", broker=broker_url)
    app.conf.update(
        task_acks_late=True, worker_prefetch_multiplier=1, task_ignore_result=True
    )
    return app


class CelerySender:
    """Sends each `AnalyzeRequested` to the Analyzer of its language, on `analyze.<lang>`."""

    def __init__(self, app: Celery):
        self._app = app

    def send(self, request: AnalyzeRequested) -> None:
        self._app.send_task(
            ANALYZE,
            args=[request.model_dump(mode="json")],
            queue=f"analyze.{request.language}",
        )
