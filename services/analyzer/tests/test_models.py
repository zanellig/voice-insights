"""Seam 3: the real adapters on tiny, randomly initialised models built from a config.

No weights are downloaded. `torch.cuda.is_available` is forced to True so the test host
looks like a GPU host: anything that picked the GPU on its own would fail here.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from pysentimiento.analyzer import (  # pyright: ignore[reportMissingTypeStubs] -- pysentimiento ships no types
    AnalyzerForSequenceClassification,
    AnalyzerForTokenClassification,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertForTokenClassification,
    PreTrainedTokenizerFast,
)

from analyzer.models import Sequence, Tokens

TEXTS = ["me encanta el producto", "pésimo servicio", "pablo vive en madrid", "hola"]
CPU = torch.device("cpu")


def tokenizer() -> PreTrainedTokenizerFast:
    words = {w for t in TEXTS for w in t.split()}
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", *sorted(words)])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )


ProblemType = Literal["single_label_classification", "multi_label_classification"]


def config(
    labels: list[str], problem_type: ProblemType = "single_label_classification"
) -> BertConfig:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType] -- torch leaves `seed` untyped
    return BertConfig(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=8,
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
        problem_type=problem_type,
    )


def record_devices(model: torch.nn.Module) -> set[torch.device]:
    """Devices of every parameter and every input tensor seen by the forward pass."""
    seen: set[torch.device] = set()

    def hook(
        module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> None:
        seen.update(
            t.device for t in [*args, *kwargs.values()] if isinstance(t, torch.Tensor)
        )
        seen.update(p.device for p in module.parameters())

    model.register_forward_pre_hook(hook, with_kwargs=True)
    return seen


def sentiment(model: BertForSequenceClassification) -> Any:
    """pysentimiento's analyzer for `model`, as untyped as `create_analyzer` returns it."""
    return AnalyzerForSequenceClassification(
        model, tokenizer(), "sentiment", {"lang": "es"}
    )


def token_analyzer(
    model: BertForTokenClassification,
    vocabulary: PreTrainedTokenizerFast,
    task: str,
    chunk: bool,
) -> Any:
    """pysentimiento's NER or POS analyzer for `model`, as untyped as `create_analyzer`
    returns it."""
    return AnalyzerForTokenClassification(
        model, vocabulary, task, lang="es", chunk=chunk
    )


@pytest.fixture
def gpu_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[], None]:
    monkeypatch.chdir(tmp_path)  # pysentimiento's Trainer is given output_dir="."
    return lambda: monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.mark.parametrize(
    "problem_type", ["single_label_classification", "multi_label_classification"]
)
def test_sequence_forward_pass_matches_pysentimiento_on_the_configured_device(
    gpu_host: Callable[[], None], problem_type: ProblemType
):
    model = BertForSequenceClassification(
        config(["NEG", "NEU", "POS"], problem_type=problem_type)
    )
    reference = sentiment(model.eval())
    expected = reference.predict(TEXTS)
    seen = record_devices(model)
    gpu_host()

    predictions = Sequence(reference, CPU).predict(TEXTS)

    assert seen == {CPU}
    assert [p.output for p in predictions] == [e.output for e in expected]
    for p, e in zip(predictions, expected, strict=True):
        assert p.probas == pytest.approx(e.probas, abs=1e-5)


@pytest.mark.usefixtures("gpu_host")
def test_sequence_batches_long_jobs(monkeypatch: pytest.MonkeyPatch):
    model = BertForSequenceClassification(config(["NEG", "POS"])).eval()
    reference = sentiment(model)
    monkeypatch.setattr("analyzer.models.BATCH_SIZE", 3)
    calls: list[int] = []

    def count(
        _module: torch.nn.Module,
        _args: tuple[object, ...],
        kwargs: dict[str, torch.Tensor],
    ) -> None:
        calls.append(kwargs["input_ids"].shape[0])

    model.register_forward_pre_hook(count, with_kwargs=True)

    predictions = Sequence(reference, CPU).predict(TEXTS * 2)

    assert calls == [3, 3, 2] and len(predictions) == 8


@pytest.mark.parametrize("task, chunk", [("ner", True), ("pos", False)])
def test_token_model_runs_on_the_configured_device(
    gpu_host: Callable[[], None], task: str, chunk: bool
):
    model = BertForTokenClassification(config(["O", "B-PER", "I-PER", "B-LOC"])).eval()
    analyzer = token_analyzer(model, tokenizer(), task, chunk)
    seen = record_devices(model)
    gpu_host()

    predictions = Tokens(analyzer, CPU).predict(TEXTS)
    [single] = Tokens(analyzer, CPU).predict(TEXTS[:1])

    assert seen == {CPU}
    assert [p.tokens for p in predictions] == [t.split() for t in TEXTS]
    assert single.tokens == TEXTS[0].split()
    assert all(isinstance(p.entities, list) == chunk for p in predictions)
    assert Tokens(analyzer, CPU).predict([]) == []


LONG = "pablo vive en madrid y me encanta el producto pero pésimo servicio hola"


def every_token_a_person(task: str, max_length: int, chunk: bool) -> Any:
    """A token model that labels every token B-PER, behind a tokenizer limited to `max_length`."""
    words = {*LONG.split(), "jajajaja", "jaja"}
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", *sorted(words)])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    small = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    model = BertForTokenClassification(config(["O", "B-PER", "I-PER", "B-LOC"])).eval()
    model.classifier.bias.data[1] = 100.0
    analyzer = token_analyzer(model, small, task, chunk)
    small.model_max_length = max_length  # pysentimiento sets 128 in its constructor
    return analyzer


@pytest.mark.usefixtures("gpu_host")
@pytest.mark.parametrize("task, chunk", [("ner", True), ("pos", False)])
def test_texts_past_the_token_limit_get_every_word_labelled(task: str, chunk: bool):
    analyzer = every_token_a_person(task, max_length=5, chunk=chunk)

    [prediction] = Tokens(analyzer, CPU).predict([LONG])

    assert prediction.tokens == LONG.split()
    assert None not in prediction.labels and len(prediction.labels) == len(
        prediction.tokens
    )


@pytest.mark.usefixtures("gpu_host")
def test_entity_offsets_point_into_the_segment_text():
    analyzer = every_token_a_person("ner", max_length=5, chunk=True)

    [prediction] = Tokens(analyzer, CPU).predict([LONG])

    assert prediction.entities is not None
    assert [e["text"] for e in prediction.entities] == LONG.split()
    assert all(LONG[e["start"] : e["end"]] == e["text"] for e in prediction.entities)


@pytest.mark.usefixtures("gpu_host")
def test_entity_offsets_are_unknown_when_preprocessing_rewrote_the_text():
    analyzer = every_token_a_person("ner", max_length=512, chunk=True)

    [prediction] = Tokens(analyzer, CPU).predict(["jajajaja pablo"])

    assert prediction.entities and all(e["start"] is None for e in prediction.entities)
