"""Celery for the Jobs API (ADR-0014): the app it consumes `results` on, and the Lifecycle's
production `Sender`.

A Transcript carries voice embeddings, which are biometric data (ADR-0013), and Celery shows the
messages it gets in logs, events and replies to `celery inspect`. The app hides their contents in
all of them.
"""

import logging
from typing import Any

from celery import Celery
from celery.worker.request import Request
from kombu import Message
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

# Without one, a send waits forever on a Redis that keeps the connection open and never answers.
# Consumers wait up to 1 s for a message (kombu's `brpop_timeout`), so keep it well above that.
SOCKET_TIMEOUT_SECONDS = 5.0

_HIDDEN = "<hidden>"

# How the log messages of Celery and kombu that print a whole message begin.
_PRINT_CONTENTS = (
    "Can't decode message body",
    "Received and deleted unknown message",
    "Received unregistered task",
    "Received invalid task message",
    "TaskPool: Apply",
    "Could not restore message",
)
# The loggers that use them, and those that attach a task's arguments to their records.
_LOGGERS = [
    "celery.app.trace",
    "celery.pool",
    "celery.worker.consumer.consumer",
    "celery.worker.strategy",
    "kombu.transport.redis",
]


def _hide_contents(record: logging.LogRecord) -> bool:
    for start in _PRINT_CONTENTS:
        if str(record.msg).startswith(start):
            error = record.exc_info[0] if record.exc_info else None
            record.msg = "%s, contents hidden%s"
            record.args = (start, f": {error.__name__}" if error else "")
            record.exc_info = None
    context: dict[str, object] | None = getattr(record, "data", None)
    if context and "args" in context:
        hidden = {**context, "args": _HIDDEN, "kwargs": _HIDDEN}
        # Celery formats the text from the same fields.
        record.args = hidden
        record.data = hidden
    return True


class _Request(Request):
    """A received task whose arguments Celery neither prints nor sends in events or replies."""

    def __init__(
        self, message: Message, *args: Any, headers: dict[str, Any], **kwargs: Any
    ):
        hidden = {**headers, "argsrepr": _HIDDEN, "kwargsrepr": _HIDDEN}
        super().__init__(message, *args, headers=hidden, **kwargs)

    def info(self, safe: bool = False):
        # Celery passes False for `celery inspect`, which then shows the real arguments.
        del safe
        return super().info(safe=True)


def celery_app(broker_url: str) -> Celery:
    for name in _LOGGERS:
        logging.getLogger(name).addFilter(_hide_contents)
    app = Celery("jobs_api", broker=broker_url)
    app.Task.Request = f"{__name__}:{_Request.__name__}"
    app.conf.update(
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_ignore_result=True,
        broker_transport_options={
            "socket_timeout": SOCKET_TIMEOUT_SECONDS,
            "socket_connect_timeout": SOCKET_TIMEOUT_SECONDS,
        },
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
