import subprocess
import sys
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from contracts import (
    ANALYZE_TASK,
    RESULTS_QUEUE,
    STORE_RESULT_TASK,
    TRANSCRIBE_QUEUE,
    TRANSCRIBE_TASK,
    Analysis,
    AnalysisReady,
    AnalyzeRequested,
    MultiLabelResult,
    NerResult,
    PosResult,
    Segment,
    SegmentAnalyses,
    SequenceResult,
    SpeakerEmbedding,
    Step,
    StepFailed,
    TranscribeRequested,
    TranscriptReady,
    Word,
    analyze_queue,
)

JOB_ID = uuid4()
AUDIO_SEGMENT = Segment(
    index=0,
    text="hola che",
    start=0.0,
    end=1.2,
    speaker="SPEAKER_00",
    words=[
        Word(text="hola", start=0.0, end=0.5, score=0.9, speaker="SPEAKER_00"),
        Word(text="che", start=0.6, end=1.2, score=0.8),
        # WhisperX leaves words it cannot align without times or score.
        Word(text="3"),
    ],
)
TEXT_SEGMENT = Segment(index=1, text="me encanta")

MESSAGES = [
    TranscribeRequested(job_id=JOB_ID, tenant_id="acme", audio_uri="s3://audio/1.wav"),
    TranscriptReady(
        job_id=JOB_ID,
        tenant_id="acme",
        language="es",
        language_probability=0.97,
        segments=[AUDIO_SEGMENT],
        speaker_embeddings=[
            SpeakerEmbedding(speaker="SPEAKER_00", vector=[0.1, -0.2], seconds=1.2)
        ],
    ),
    AnalyzeRequested(
        job_id=JOB_ID,
        tenant_id="acme",
        language="es",
        analyses=[Analysis.SENTIMENT, Analysis.NER, Analysis.POS],
        segments=[AUDIO_SEGMENT, TEXT_SEGMENT],
    ),
    AnalysisReady(
        job_id=JOB_ID,
        tenant_id="acme",
        segments=[
            SegmentAnalyses(
                index=0,
                results=[
                    SequenceResult(
                        analysis=Analysis.SENTIMENT,
                        label="POS",
                        probabilities={"POS": 0.9, "NEU": 0.08, "NEG": 0.02},
                    ),
                    MultiLabelResult(
                        analysis=Analysis.HATE_SPEECH,
                        labels=[],
                        probabilities={
                            "hateful": 0.1,
                            "targeted": 0.05,
                            "aggressive": 0.02,
                        },
                    ),
                    NerResult(
                        analysis=Analysis.NER,
                        tokens=["hola", "che"],
                        labels=["O", "O"],
                        entities=[],
                    ),
                    PosResult(
                        analysis=Analysis.POS,
                        tokens=["hola", "che"],
                        labels=["INTJ", "INTJ"],
                    ),
                ],
            )
        ],
        warnings=["targeted_sentiment is not available for en"],
    ),
    StepFailed(
        job_id=JOB_ID,
        tenant_id="acme",
        step=Step.TRANSCRIBE,
        error="corrupt audio",
        permanent=True,
    ),
]


@pytest.mark.parametrize("message", MESSAGES, ids=lambda m: type(m).__name__)
def test_message_round_trips_through_json(message: BaseModel):
    assert type(message).model_validate_json(message.model_dump_json()) == message


MALFORMED: list[tuple[type[BaseModel], dict[str, object]]] = [
    (TranscribeRequested, {"audio_uri": "s3://a", "extra": 1}),
    (TranscribeRequested, {"audio_uri": "s3://a", "step": "analyze"}),
    (TranscriptReady, {"language": "es", "language_probability": 1.5, "segments": []}),
    (AnalyzeRequested, {"language": "es", "analyses": ["summary"], "segments": []}),
    (
        AnalysisReady,
        {
            "segments": [
                {
                    "index": 0,
                    "results": [
                        {"analysis": "pos", "label": "POS", "probabilities": {}}
                    ],
                }
            ]
        },
    ),
    (
        AnalysisReady,
        {
            "segments": [
                {
                    "index": 0,
                    "results": [
                        {
                            "analysis": "hate_speech",
                            "label": "hateful",
                            "probabilities": {},
                        }
                    ],
                }
            ]
        },
    ),
    (StepFailed, {"step": "transcribe", "error": "boom"}),
]


@pytest.mark.parametrize(
    "model, payload", MALFORMED, ids=lambda x: getattr(x, "__name__", "")
)
def test_message_rejects_malformed_payload(
    model: type[BaseModel], payload: dict[str, object]
):
    with pytest.raises(ValidationError):
        model.model_validate({"job_id": str(uuid4()), "tenant_id": "acme", **payload})


def test_message_rejects_a_job_id_that_is_not_a_uuid():
    with pytest.raises(ValidationError):
        StepFailed.model_validate(
            {
                "job_id": "42",
                "tenant_id": "acme",
                "step": "analyze",
                "error": "x",
                "permanent": False,
            }
        )


def test_wire_names_do_not_change_by_accident():
    """Messages already in Redis carry these names, so a rename needs a planned deploy."""
    assert (TRANSCRIBE_TASK, ANALYZE_TASK, STORE_RESULT_TASK) == (
        "transcriber.transcribe",
        "analyzer.analyze",
        "jobs_api.store_result",
    )
    assert (TRANSCRIBE_QUEUE, analyze_queue("es"), RESULTS_QUEUE) == (
        "transcribe",
        "analyze.es",
        "results",
    )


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


@pytest.mark.parametrize("labels", [[], ["hateful", "aggressive"]])
def test_hate_speech_result_decodes_from_a_json_dict(labels: list[str]):
    payload = {
        "job_id": str(uuid4()),
        "tenant_id": "acme",
        "segments": [
            {
                "index": 0,
                "results": [
                    {
                        "analysis": "hate_speech",
                        "labels": labels,
                        "probabilities": {"hateful": 0.9},
                    }
                ],
            }
        ],
    }
    result = AnalysisReady.model_validate(payload).segments[0].results[0]
    assert isinstance(result, MultiLabelResult) and result.labels == labels
