"""Runs the results consumer on a broker in memory, gives it every kind of message it can fail on
or report, and prints all that Celery records: one line per log record, event and `inspect` reply.

`test_private_messages.py` runs it as a process of its own. A second worker inside pytest would
share kombu's global event loop with the Analyzer and hang.
"""

import json
import logging
import sys
import time
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from celery.contrib.testing.worker import start_worker
from celery.events.dispatcher import EventDispatcher
from kombu import Producer

from contracts import RESULTS_QUEUE, STORE_RESULT_TASK
from jobs_api import results

from .test_private_messages import VECTOR, everything, refuse, transcript

app = results.app


def show(kind: str, what: str) -> None:
    print(kind, what.replace("\n", "\\n"), flush=True)


class Show(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        show("LOG", everything(record))


send_event = EventDispatcher.send


def show_event(self: EventDispatcher, type: str, *args: Any, **fields: Any) -> object:
    show("EVENT", f"{type} {fields!r}")
    return send_event(self, type, *args, **fields)


def main() -> None:
    message = transcript(language_probability=2)
    with (
        patch.object(EventDispatcher, "send", show_event),
        patch.object(results.lifecycle, "record_result", refuse),
        start_worker(
            app,
            queues=[RESULTS_QUEUE],
            perform_ping_check=False,
            loglevel="DEBUG",
            task_events=True,
        ),
        app.connection_for_write() as connection,
    ):
        logging.getLogger().addHandler(Show())  # the worker sets its own at the start

        def publish(body: bytes | str, **headers: str) -> None:
            Producer(connection.channel()).publish(
                body,
                routing_key=RESULTS_QUEUE,
                headers=headers,
                content_type="application/json",
                content_encoding="utf-8",
            )

        def send(task: str, message: object, countdown: float | None = None) -> None:
            app.send_task(
                task, args=[message], queue=RESULTS_QUEUE, countdown=countdown
            )

        send(STORE_RESULT_TASK, message)
        send(STORE_RESULT_TASK, VECTOR)
        send(STORE_RESULT_TASK, transcript())  # valid, but it cannot be stored
        send(STORE_RESULT_TASK, transcript(), countdown=60)
        send("jobs_api.no_such_task", message)
        known = {"task": STORE_RESULT_TASK, "id": str(uuid4())}
        publish(json.dumps([[message], {}, {}])[:-9], **known)
        publish(json.dumps([[message]]).encode() + b"\xff", **known)
        publish(json.dumps(message))
        publish(json.dumps({**known, "args": [message], "kwargs": "none"}))
        time.sleep(3)
        show("INSPECT", repr(app.control.inspect(timeout=2).scheduled()))


if __name__ == "__main__":
    sys.exit(main())
