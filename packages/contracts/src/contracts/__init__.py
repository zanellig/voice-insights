"""Messages the Jobs API and the workers exchange, one per step of a Job, and the names of the
tasks and queues that carry them.

Plain Pydantic data and strings, with no ML or Celery imports (ADR-0001): validation only,
unknown fields rejected.
"""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# The Celery task that consumes each message (ADR-0014). Renaming one, or a queue, strands the
# messages already in Redis and needs both sides deployed together.
TRANSCRIBE_TASK = "transcriber.transcribe"  # TranscribeRequested
ANALYZE_TASK = "analyzer.analyze"  # AnalyzeRequested
STORE_RESULT_TASK = "jobs_api.store_result"  # what every worker answers

TRANSCRIBE_QUEUE = "transcribe"
RESULTS_QUEUE = "results"  # every worker publishes here; the Jobs API consumes it


# The languages with an Analyzer, each on its own queue (ADR-0007).
Language = Literal["es", "en", "it", "pt"]


def analyze_queue(language: str) -> str:
    """The queue of the Analyzer that serves `language`, one of `Language`."""
    return f"analyze.{language}"


Probability = Annotated[float, Field(ge=0, le=1)]
Seconds = Annotated[float, Field(ge=0)]


class _Model(BaseModel):
    # A validation error would otherwise quote what it refuses, which may be a voice embedding.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Step(StrEnum):
    """A step of a Job's pipeline; results are stored per `(job_id, step)` (ADR-0010)."""

    TRANSCRIBE = "transcribe"
    ANALYZE = "analyze"


class Analysis(StrEnum):
    """One kind of NLP labelling run over Segments."""

    SENTIMENT = "sentiment"
    EMOTION = "emotion"
    HATE_SPEECH = "hate_speech"
    IRONY = "irony"
    NER = "ner"
    POS = "pos"
    TARGETED_SENTIMENT = "targeted_sentiment"


class Word(_Model):
    """A word of a Segment as aligned by WhisperX.

    Words WhisperX cannot align (numbers, symbols) come without times or score.
    """

    text: str
    start: Seconds | None = None
    end: Seconds | None = None
    score: Probability | None = None
    speaker: str | None = None


class Segment(_Model):
    """A stretch of a Transcript; the smallest thing an Analysis labels.

    Segments of text-only Jobs have no times, no Speaker and no words.
    """

    index: int = Field(ge=0, description="Position of the Segment within its Job")
    text: str
    start: Seconds | None = None
    end: Seconds | None = None
    speaker: str | None = Field(
        default=None, description="Speaker label, e.g. SPEAKER_00"
    )
    words: list[Word] = []


class SpeakerEmbedding(_Model):
    """Diarization embedding of one Speaker, matched against the Tenant's Voices (ADR-0013).

    Biometric data: no log, error text or Celery record may show its values. Celery copies the
    start of a task's arguments into its message's headers, so publish it with an `argsrepr`.
    """

    speaker: str
    vector: list[float] = Field(min_length=1, repr=False)
    seconds: Seconds = Field(
        description="Seconds of speech by this Speaker in the Transcript"
    )


class _Message(_Model):
    job_id: UUID
    tenant_id: str = Field(
        description="The Job's Tenant. A worker answers with the one it was sent: a result that"
        " names another is ignored, and its Job stays unanswered"
    )


class TranscribeOptions(_Model):
    diarize: bool = True
    language: str | None = Field(
        default=None, description="Language hint; detected when absent"
    )


class TranscribeRequested(_Message):
    """Jobs API asks the Transcriber to transcribe one audio."""

    step: Literal[Step.TRANSCRIBE] = Step.TRANSCRIBE
    audio_uri: str
    options: TranscribeOptions = TranscribeOptions()


class TranscriptReady(_Message):
    """The Transcriber's Transcript for a Job."""

    step: Literal[Step.TRANSCRIBE] = Step.TRANSCRIBE
    language: str
    language_probability: Probability
    segments: list[Segment]
    speaker_embeddings: list[SpeakerEmbedding] = Field(
        default=[], description="Empty when diarization is off"
    )


class AnalyzeRequested(_Message):
    """Jobs API asks the Analyzer to run Analyses over all Segments of a Job (ADR-0006)."""

    step: Literal[Step.ANALYZE] = Step.ANALYZE
    language: str
    analyses: list[Analysis] = Field(min_length=1)
    segments: list[Segment]


class SequenceResult(_Model):
    """A label for the whole Segment, with the probability of every label."""

    analysis: Literal[
        Analysis.SENTIMENT,
        Analysis.EMOTION,
        Analysis.IRONY,
        Analysis.TARGETED_SENTIMENT,
    ]
    label: str
    probabilities: dict[str, Probability]


class MultiLabelResult(_Model):
    """Every label that applies to the Segment (none when nothing applies), with all probabilities."""

    analysis: Literal[Analysis.HATE_SPEECH]
    labels: list[str]
    probabilities: dict[str, Probability]


class PosResult(_Model):
    """A part-of-speech label per token."""

    analysis: Literal[Analysis.POS]
    tokens: list[str]
    labels: list[str]


class Entity(_Model):
    type: str = Field(description="Entity type, e.g. PER, ORG, LOC")
    text: str
    # Unknown when pysentimiento's preprocessing rewrote the text it labelled.
    start: int | None = Field(
        None, ge=0, description="Start character offset in the Segment text"
    )
    end: int | None = Field(
        None, ge=0, description="End character offset in the Segment text"
    )


class NerResult(_Model):
    """An entity label per token, plus the entities they form."""

    analysis: Literal[Analysis.NER]
    tokens: list[str]
    labels: list[str]
    entities: list[Entity]


AnalysisResult = Annotated[
    SequenceResult | MultiLabelResult | PosResult | NerResult,
    Field(discriminator="analysis"),
]


class SegmentAnalyses(_Model):
    """The results of every Analysis run over one Segment."""

    index: int = Field(ge=0, description="Index of the Segment within its Job")
    results: list[AnalysisResult]


class AnalysisReady(_Message):
    """The Analyzer's labels for every Segment of a Job."""

    step: Literal[Step.ANALYZE] = Step.ANALYZE
    segments: list[SegmentAnalyses]
    warnings: list[str] = Field(
        default=[],
        description="E.g. an Analysis that does not exist for the language (ADR-0007)",
    )


class StepFailed(_Message):
    """A worker could not complete a step."""

    step: Step
    error: str
    permanent: bool = Field(description="Permanent errors are not retried (ADR-0010)")


__all__ = [
    "ANALYZE_TASK",
    "RESULTS_QUEUE",
    "STORE_RESULT_TASK",
    "TRANSCRIBE_QUEUE",
    "TRANSCRIBE_TASK",
    "Analysis",
    "AnalysisReady",
    "AnalysisResult",
    "AnalyzeRequested",
    "Entity",
    "Language",
    "MultiLabelResult",
    "NerResult",
    "PosResult",
    "Segment",
    "SegmentAnalyses",
    "SequenceResult",
    "SpeakerEmbedding",
    "Step",
    "StepFailed",
    "TranscribeOptions",
    "TranscribeRequested",
    "TranscriptReady",
    "Word",
    "analyze_queue",
]
