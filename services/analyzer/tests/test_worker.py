"""Seam 2: given an `AnalyzeRequested`, the worker publishes `AnalysisReady` or `StepFailed`."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest

from analyzer import Analyzer, models, worker
from analyzer.models import Prediction, Predictor, TokenPrediction, TokenPredictor
from contracts import (
    Analysis,
    AnalysisReady,
    AnalyzeRequested,
    MultiLabelResult,
    NerResult,
    PosResult,
    Segment,
    SequenceResult,
    Step,
    StepFailed,
)

TEXTS = ["Me encanta!", "Pésimo servicio.", "Pablo vive en Madrid."]
SEQUENCE: dict[Analysis, list[str] | list[list[str]]] = {
    Analysis.SENTIMENT: ["POS", "NEG", "NEU"],
    Analysis.EMOTION: ["joy", "anger", "others"],
    Analysis.IRONY: ["not ironic", "ironic", "not ironic"],
    Analysis.HATE_SPEECH: [[], ["aggressive"], []],
}

Message = dict[str, Any]
Published = list[Message]


@dataclass
class TokenLabels:
    tokens: list[str]
    labels: list[str]
    entities: list[dict[str, Any]] | None


class FakeSequence:
    def __init__(self, analysis: Analysis):
        self.analysis = analysis
        self.calls: list[list[str]] = []

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.calls.append(texts)
        labels = SEQUENCE[self.analysis]
        return [
            Prediction(output=labels[TEXTS.index(t)], probas={"x": 0.5}) for t in texts
        ]


class FakeTokens:
    def __init__(self, analysis: Analysis):
        self.analysis = analysis

    def predict(self, texts: list[str]) -> list[TokenPrediction]:
        out: list[TokenPrediction] = []
        for text in texts:
            tokens = text.split()
            entities = [{"type": "LOC", "text": "Madrid.", "start": 14, "end": 21}]
            ner = self.analysis is Analysis.NER and "Madrid." in tokens
            out.append(
                TokenLabels(
                    tokens=tokens,
                    labels=[("B-LOC" if t == "Madrid." else "O") for t in tokens],
                    entities=entities
                    if ner
                    else ([] if self.analysis is Analysis.NER else None),
                )
            )
        return out


def serve(
    monkeypatch: pytest.MonkeyPatch, model: Callable[[Analysis], Predictor]
) -> None:
    """Make `model` the Analyzer's sequence model for every language and device."""

    def load(analysis: Analysis, *_: object) -> Predictor:
        return model(analysis)

    monkeypatch.setattr(models, "load", load)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[Analysis, FakeSequence]:
    sequence = {a: FakeSequence(a) for a in SEQUENCE}

    def load_tokens(analysis: Analysis, *_: object) -> TokenPredictor:
        return FakeTokens(analysis)

    serve(monkeypatch, sequence.__getitem__)
    monkeypatch.setattr(models, "load_tokens", load_tokens)
    return sequence


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> Published:
    sent: Published = []

    def send_task(_name: str, args: list[Message]) -> None:
        sent.extend(args)

    monkeypatch.setattr(worker.app, "send_task", send_task)
    return sent


def request(language: str = "es", analyses: list[Analysis] | None = None) -> Message:
    return AnalyzeRequested(
        job_id=uuid4(),
        tenant_id="acme",
        language=language,
        analyses=list(Analysis) if analyses is None else analyses,
        segments=[Segment(index=i, text=t) for i, t in enumerate(TEXTS)],
    ).model_dump(mode="json")


def run(message: Message, published: Published) -> AnalysisReady:
    worker.analyze_job(message)
    [ready] = published
    return AnalysisReady.model_validate(ready)


def test_every_analysis_labels_every_segment_in_one_batch(
    fakes: dict[Analysis, FakeSequence], published: Published
):
    message = request()

    ready = run(message, published)

    assert str(ready.job_id) == message["job_id"]
    by_segment = [{r.analysis: r for r in s.results} for s in ready.segments]
    for i, results in enumerate(by_segment):
        for analysis in (Analysis.SENTIMENT, Analysis.EMOTION, Analysis.IRONY):
            result = results[analysis]
            assert isinstance(result, SequenceResult), result
            assert result.label == SEQUENCE[analysis][i]
        hate_speech = results[Analysis.HATE_SPEECH]
        assert isinstance(hate_speech, MultiLabelResult), hate_speech
        assert hate_speech.labels == SEQUENCE[Analysis.HATE_SPEECH][i]
        pos = results[Analysis.POS]
        assert isinstance(pos, PosResult), pos
        assert pos.tokens == TEXTS[i].split()
    ner = by_segment[2][Analysis.NER]
    assert isinstance(ner, NerResult), ner
    assert [e.type for e in ner.entities] == ["LOC"]
    assert ner.labels == ["O", "O", "O", "B-LOC"]
    assert all(model.calls == [TEXTS] for model in fakes.values())
    [skipped] = ready.warnings
    assert Analysis.TARGETED_SENTIMENT in skipped


@pytest.mark.usefixtures("fakes")
def test_analysis_missing_in_the_language_is_a_warning(
    published: Published, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(worker, "analyzer", Analyzer("it", "cpu"))

    ready = run(
        request("it", [Analysis.SENTIMENT, Analysis.NER, Analysis.POS]), published
    )

    labels = [
        (s.index, getattr(r, "label", None)) for s in ready.segments for r in s.results
    ]
    assert labels == list(enumerate(SEQUENCE[Analysis.SENTIMENT]))
    assert len(set(ready.warnings)) == 2
    for skipped in (Analysis.NER, Analysis.POS):
        assert any(skipped in warning for warning in ready.warnings)


@pytest.mark.usefixtures("fakes")
def test_a_repeated_message_gets_the_same_answer(published: Published):
    """Redis may deliver it twice (ADR-0010), so nothing of the first time may stay."""
    message = request()

    worker.analyze_job(message)
    worker.analyze_job(message)

    first, second = published
    assert first == second


def test_two_labels_from_a_model_that_should_give_one_fail_the_job(
    published: Published, monkeypatch: pytest.MonkeyPatch
):
    class TwoLabels:
        def predict(self, texts: list[str]) -> list[Prediction]:
            return [Prediction(output=["POS", "NEG"], probas={}) for _ in texts]

    serve(monkeypatch, lambda _: TwoLabels())

    worker.analyze_job.apply(args=(request(analyses=[Analysis.SENTIMENT]),))

    [failure] = published
    StepFailed.model_validate(failure)


class Broken:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.calls += 1
        raise ConnectionError(f"model server unreachable for {len(texts)} texts")


@pytest.fixture
def countdowns(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The countdown of every retry; eager execution runs them at once, ignoring it."""
    seen: list[float] = []
    retry = worker.analyze_job.retry

    def spy(**options: Any) -> Any:
        seen.append(options["countdown"])
        return retry(**options)

    monkeypatch.setattr(worker.analyze_job, "retry", spy)
    return seen


def test_publishes_step_failed_after_exhausting_retries(
    monkeypatch: pytest.MonkeyPatch, published: Published, countdowns: list[float]
):
    model = Broken()
    serve(monkeypatch, lambda _: model)
    message = request()

    # Eager: retries run inline, without the backoff.
    worker.analyze_job.apply(args=(message,))

    # Three retries, each after a longer wait (ADR-0010).
    assert model.calls == 4
    first, second, third = countdowns
    assert 0 < first < second < third
    [failure] = published
    failed = StepFailed.model_validate(failure)
    assert (str(failed.job_id), failed.tenant_id) == (message["job_id"], "acme")
    assert (failed.step, failed.permanent) == (Step.ANALYZE, False)
    # The Tenant reads this; what went wrong inside stays in the worker's log.
    assert failed.error and "unreachable" not in failed.error


# An unknown field, whose name a validation error repeats.
INTERNAL = "internal_detail"
# What the Jobs API gets in place of a Tenant that is missing or invalid (ADR-0010).
NO_TENANT = "unknown"


@pytest.mark.parametrize(
    ("message", "tenant"),
    [
        ({**request(), INTERNAL: 1}, "acme"),
        ({**request(language="en"), "tenant_id": "globex"}, "globex"),
        ({**request(), "tenant_id": 42, INTERNAL: 1}, NO_TENANT),
        ({"job_id": str(uuid4()), INTERNAL: 1}, NO_TENANT),
    ],
    ids=["malformed", "another language", "invalid Tenant", "no Tenant"],
)
def test_publishes_permanent_step_failed_without_retries(
    monkeypatch: pytest.MonkeyPatch,
    published: Published,
    countdowns: list[float],
    message: Message,
    tenant: str,
):
    model = Broken()
    serve(monkeypatch, lambda _: model)
    monkeypatch.setattr(worker, "analyzer", Analyzer("es", "cpu"))

    worker.analyze_job.apply(args=(message,))

    assert (model.calls, countdowns) == (0, [])
    [failure] = published
    failed = StepFailed.model_validate(failure)
    assert (str(failed.job_id), failed.tenant_id) == (message["job_id"], tenant)
    assert (failed.step, failed.permanent) == (Step.ANALYZE, True)
    assert failed.error and INTERNAL not in failed.error
