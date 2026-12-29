"""Seam 2: given an `AnalyzeRequested`, the worker publishes `AnalysisReady` or `StepFailed`."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest

from analyzer import Analyzer, models, worker
from analyzer.models import Prediction, Predictor, TokenPrediction, TokenPredictor
from contracts import (
    STORE_RESULT_TASK,
    Analysis,
    AnalysisReady,
    AnalyzeRequested,
    MultiLabelResult,
    NerResult,
    PosResult,
    Segment,
    SequenceResult,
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
Published = list[tuple[str, list[Message]]]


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

    def send_task(name: str, args: list[Message]) -> None:
        sent.append((name, args))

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
    [(name, [ready])] = published[-1:]
    assert name == STORE_RESULT_TASK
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
    assert ready.warnings == [
        "Analysis 'targeted_sentiment' needs a target, which Jobs do not carry; skipped"
    ]


@pytest.mark.usefixtures("fakes")
def test_analysis_missing_in_the_language_is_a_warning(
    published: Published, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(worker, "analyzer", Analyzer("it", "cpu"))

    ready = run(
        request("it", [Analysis.SENTIMENT, Analysis.NER, Analysis.POS]), published
    )

    assert [[r.analysis for r in s.results] for s in ready.segments] == [
        ["sentiment"]
    ] * 3
    assert ready.warnings == [
        "Analysis 'ner' is not available for 'it'; skipped",
        "Analysis 'pos' is not available for 'it'; skipped",
    ]


@pytest.mark.usefixtures("fakes")
def test_a_job_without_segments_gets_an_empty_result(published: Published):
    """An audio where nobody speaks has a Transcript without Segments."""
    ready = run({**request(), "segments": []}, published)

    assert ready.segments == []


@pytest.mark.usefixtures("fakes")
def test_repeated_message_gives_the_same_result(published: Published):
    message = request()

    first, second = run(message, published), run(message, published)

    assert first == second


def test_rejects_several_labels_for_a_single_label_analysis(
    monkeypatch: pytest.MonkeyPatch,
):
    class MultiLabel:
        def predict(self, texts: list[str]) -> list[Prediction]:
            return [
                Prediction(output=["hateful"], probas={"hateful": 1.0}) for _ in texts
            ]

    serve(monkeypatch, lambda _: MultiLabel())

    with pytest.raises(TypeError, match="several labels"):
        Analyzer("es", "cpu").analyze(
            [Segment(index=0, text="hola")], [Analysis.SENTIMENT]
        )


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

    assert model.calls == 1 + worker.MAX_RETRIES
    assert countdowns == [2.0, 4.0, 8.0]  # BACKOFF_SECONDS, doubling
    [(name, [failure])] = published
    assert name == STORE_RESULT_TASK
    assert StepFailed.model_validate(failure).model_dump(mode="json") == {
        "job_id": message["job_id"],
        "tenant_id": "acme",
        "step": "analyze",
        "error": "Analysis failed after 3 retries",
        "permanent": False,
    }


@pytest.mark.parametrize(
    "message, error",
    [
        ({**request(), "segments": "hola"}, "Malformed analysis request"),
        (request(language="en"), "Language 'en' is not served by this Analyzer"),
    ],
)
def test_publishes_permanent_step_failed_without_retries(
    monkeypatch: pytest.MonkeyPatch,
    published: Published,
    countdowns: list[float],
    message: Message,
    error: str,
):
    model = Broken()
    serve(monkeypatch, lambda _: model)
    monkeypatch.setattr(worker, "analyzer", Analyzer("es", "cpu"))

    worker.analyze_job.apply(args=(message,))

    assert (model.calls, countdowns) == (0, [])
    [(_, [failure])] = published
    failed = StepFailed.model_validate(failure)
    assert (str(failed.job_id), failed.permanent) == (message["job_id"], True)
    assert failed.error == error


@pytest.mark.parametrize("tenant_id", [None, 42])
def test_a_failure_without_a_valid_tenant_id_names_an_unknown_one(
    published: Published, tenant_id: int | None
):
    message = {k: v for k, v in request().items() if k != "tenant_id"}
    if tenant_id is not None:
        message["tenant_id"] = tenant_id

    worker.analyze_job.apply(args=(message,))

    [(_, [failure])] = published
    assert StepFailed.model_validate(failure).model_dump(mode="json") == {
        "job_id": message["job_id"],
        "tenant_id": worker.UNKNOWN_TENANT,
        "step": "analyze",
        "error": "Malformed analysis request",
        "permanent": True,
    }
