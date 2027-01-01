"""What the Jobs API tests drive and observe: a Tenant's client and a fake Spanish model."""

import json
import logging
import re
import threading
import time
import traceback
from collections.abc import Callable
from uuid import UUID

from fastapi.testclient import TestClient

from analyzer.models import Prediction
from contracts import Analysis, SequenceResult
from jobs_api.lifecycle import JobCreated, JobView


def poll[T](read: Callable[[], T], until: Callable[[T], bool], what: str) -> T:
    """The first value `read` returns that `until` accepts, polling for up to 10 s."""
    for _ in range(100):
        value = read()
        if until(value):
            return value
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {what}")


class TenantClient:
    """The Jobs API as one Tenant calls it from behind the gateway."""

    def __init__(self, client: TestClient, tenant: str):
        self._client = client
        self._headers = {"X-Consumer-Username": tenant}

    def post(self, texts: list[str], analyses: list[Analysis] | None = None):
        """POST /jobs for Spanish texts, with the API's default Analyses unless given."""
        body: dict[str, object] = {"texts": texts, "lang": "es"}
        if analyses is not None:
            body["analyses"] = analyses
        return self._client.post("/jobs", json=body, headers=self._headers)

    def create(
        self, texts: list[str] | None = None, analyses: list[Analysis] | None = None
    ) -> JobCreated:
        response = self.post(texts or ["Me encanta!"], analyses)
        assert response.status_code == 202, response.text
        return JobCreated.model_validate(response.json())

    def get(self, job_id: UUID):
        return self._client.get(f"/jobs/{job_id}", headers=self._headers)

    def read(self, job_id: UUID) -> JobView:
        response = self.get(job_id)
        assert response.status_code == 200, response.text
        return JobView.model_validate(response.json())

    def wait(
        self, job_id: UUID, until: Callable[[JobView], bool], what: str
    ) -> JobView:
        """The Job once `until` holds for it."""
        return poll(lambda: self.read(job_id), until, f"Job {job_id} {what}")

    def voice(self, voice_id: UUID):
        return self._client.get(f"/voices/{voice_id}", headers=self._headers)

    def identify(self, voice_id: UUID, identity: str):
        return self.put_identity(voice_id, json.dumps({"identity": identity}))

    def put_identity(self, voice_id: UUID, body: str):
        """PUT any text as the JSON body."""
        return self._client.put(
            f"/voices/{voice_id}/identity",
            content=body,
            headers={**self._headers, "Content-Type": "application/json"},
        )

    def delete_identity(self, voice_id: UUID):
        return self._client.delete(
            f"/voices/{voice_id}/identity", headers=self._headers
        )


def label(job: JobView, segment: int = 0) -> str:
    """The label of the Segment's first result, a single-label Analysis such as sentiment."""
    result = job.segments[segment].results[0]
    assert isinstance(result, SequenceResult), result
    return result.label


def words(error: str | None) -> list[str]:
    """To look for a value in a Job's error, however the sentence around it reads."""
    return re.findall(r"\w+", error or "")


class FakeSentiment:
    """The Analyzer's Spanish model for every Analysis: labels each text from `labels`, POS
    by default. It raises on its first `failures` calls, and after `hold()` each batch waits
    for a `release()`."""

    def __init__(self) -> None:
        self.labels: dict[str, str] = {}
        self.failures = 0
        self.calls: list[list[str]] = []
        self._gate: threading.Semaphore | None = None

    def hold(self) -> None:
        self._gate = threading.Semaphore(0)

    def release(self, batches: int = 1) -> None:
        if self._gate is not None:
            self._gate.release(batches)

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.calls.append(texts)
        if len(self.calls) <= self.failures:
            raise ConnectionError("model server unreachable")
        if self._gate is not None:
            assert self._gate.acquire(timeout=10)
        return [
            Prediction(output=label, probas={label: 0.9})
            for label in (self.labels.get(t, "POS") for t in texts)
        ]


def everything(record: logging.LogRecord) -> str:
    """All that a log handler could write of the record: its text, its fields and its errors."""
    # Without its times and ids: their digits match a number that a test looks for now and then.
    numbers = {"created", "msecs", "relativeCreated", "thread", "process"}
    fields = {
        name: value for name, value in vars(record).items() if name not in numbers
    }
    parts = [logging.Formatter().format(record), repr(fields)]
    error = record.exc_info[1] if record.exc_info else None
    while error is not None:
        parts += [repr(error), *traceback.format_exception(error), repr(vars(error))]
        error = error.__cause__ or error.__context__
    return "\n".join(parts)
