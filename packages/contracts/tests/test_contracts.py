import subprocess
import sys
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from contracts import (
    AnalysisReady,
    AnalyzeRequested,
    SpeakerEmbedding,
    StepFailed,
    TranscribeRequested,
)

Fields = dict[str, object]


def hate_speech(**labels: object) -> Fields:
    """The fields of an `AnalysisReady` whose one result has these labels."""
    result: Fields = {"analysis": "hate_speech", "probabilities": {}, **labels}
    return {"segments": [{"index": 0, "results": [result]}]}


AUDIO: Fields = {"audio_uri": "s3://audio/1.wav"}
TEXTS: Fields = {"language": "es", "analyses": ["sentiment"], "segments": []}
FAILURE: Fields = {"step": "analyze", "error": "boom", "permanent": True}
# A message that one service may send another, and the same one with a mistake.
MISTAKES: dict[str, tuple[type[BaseModel], Fields, Fields]] = {
    "unknown field": (TranscribeRequested, AUDIO, {**AUDIO, "optoins": {}}),
    "audio to analyze": (TranscribeRequested, AUDIO, {**AUDIO, "step": "analyze"}),
    "texts to transcribe": (AnalyzeRequested, TEXTS, {**TEXTS, "step": "transcribe"}),
    "unknown Analysis": (AnalyzeRequested, TEXTS, {**TEXTS, "analyses": ["summary"]}),
    "another result's shape": (
        AnalysisReady,
        hate_speech(labels=["hateful"]),
        hate_speech(label="hateful"),
    ),
    "missing field": (StepFailed, FAILURE, {"step": "analyze", "error": "boom"}),
    "invalid Job id": (StepFailed, FAILURE, {**FAILURE, "job_id": "42"}),
}


@pytest.mark.parametrize(("model", "right", "wrong"), MISTAKES.values(), ids=MISTAKES)
def test_a_message_with_a_mistake_is_refused(
    model: type[BaseModel], right: Fields, wrong: Fields
):
    sent = {"job_id": str(uuid4()), "tenant_id": "acme"}
    model.model_validate({**sent, **right})

    with pytest.raises(ValidationError):
        model.model_validate({**sent, **wrong})


def test_no_text_of_a_voice_embedding_shows_its_values():
    """They are biometric data (ADR-0013)."""
    vector = [0.7310731, 0.7310731]
    embedding = SpeakerEmbedding(speaker="SPEAKER_00", vector=vector, seconds=12)
    assert "10731" not in f"{embedding} {embedding!r}"

    with pytest.raises(ValidationError) as refused:
        SpeakerEmbedding.model_validate(
            {"speaker": vector, "vector": [vector], "seconds": 12}
        )
    assert "10731" not in f"{refused.value} {refused.value!r}"


BLOCK_TORCH = """
import sys

class BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"contracts must not import {name}")

sys.meta_path.insert(0, BlockTorch())
import contracts
"""


def test_imports_without_torch():
    # The workspace venv has torch, so hide it from the import system in a fresh interpreter.
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_TORCH], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
