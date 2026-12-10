"""Acceptance with real models: `analyze()` gives the labels the legacy `/analyze` service
gave for fixed texts, recorded in `legacy_labels.json` before that service was deleted (#12).

Downloads several GB of weights, so pytest deselects it by default. Run it on Codespaces,
RunPod or the RTX 3070 machine, with the offline flags off:

    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 uv run pytest -m real_models \
        services/analyzer/tests/test_real_models.py
"""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter

from analyzer import analyze
from contracts import (
    Analysis,
    Entity,
    MultiLabelResult,
    NerResult,
    PosResult,
    Segment,
    SequenceResult,
)

pytestmark = pytest.mark.real_models


class LegacyLabels(BaseModel):
    """What the legacy service returned for one text."""

    text: str
    sentiment: str
    emotion: str
    irony: str
    hate_speech: list[str]
    pos: list[str]
    ner: list[str]
    entities: list[Entity]


LEGACY = TypeAdapter(dict[str, list[LegacyLabels]]).validate_python(
    json.loads((Path(__file__).parent / "legacy_labels.json").read_text("utf-8"))
)
# targeted_sentiment needs a target that Jobs do not carry, so analyze() skips it.
ANALYSES = [a for a in Analysis if a is not Analysis.TARGETED_SENTIMENT]


@pytest.mark.parametrize("lang", list(LEGACY))
def test_same_labels_as_legacy_analyze(lang: str):
    legacy = LEGACY[lang]

    segments, warnings = analyze(
        [Segment(index=i, text=row.text) for i, row in enumerate(legacy)],
        ANALYSES,
        lang,
        "cpu",
    )

    assert warnings == []
    for row, segment in zip(legacy, segments, strict=True):
        ours = {r.analysis: r for r in segment.results}
        for analysis, label in (
            (Analysis.SENTIMENT, row.sentiment),
            (Analysis.EMOTION, row.emotion),
            (Analysis.IRONY, row.irony),
        ):
            result = ours[analysis]
            assert isinstance(result, SequenceResult), result
            assert result.label == label, (row.text, analysis)
        hate_speech = ours[Analysis.HATE_SPEECH]
        assert isinstance(hate_speech, MultiLabelResult), hate_speech
        assert hate_speech.labels == row.hate_speech, row.text
        pos = ours[Analysis.POS]
        assert isinstance(pos, PosResult), pos
        assert pos.labels == row.pos, row.text
        ner = ours[Analysis.NER]
        assert isinstance(ner, NerResult), ner
        assert (ner.labels, ner.entities) == (row.ner, row.entities), row.text
