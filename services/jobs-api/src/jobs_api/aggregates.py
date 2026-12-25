"""The aggregates of a Job, computed from its Segments' labels on every read and never stored
(ADR-0006): changing a formula here needs no data migration."""

from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel

from contracts import Analysis, AnalysisResult, MultiLabelResult, SequenceResult


class LabelSummary(BaseModel):
    """One Analysis over a group of Segments."""

    counts: dict[str, int]  # how many Segments have each label
    # The label with most Segments; on a tie, the one with the highest total probability. None
    # when no Segment has a label, as in a Job without hate speech.
    dominant: str | None


class Aggregates(BaseModel):
    """Each Analysis that labels whole Segments, over the Job and over each of its Speakers.

    NER and POS label tokens, so they have no aggregate. Segments without a Speaker count for
    the Job alone. Both are empty until the Job is done.
    """

    job: dict[Analysis, LabelSummary]
    speakers: dict[str, dict[Analysis, LabelSummary]]


def aggregate(
    segments: Iterable[tuple[str | None, list[AnalysisResult]]],
) -> Aggregates:
    """The aggregates of these Segments, each given as its Speaker and its results."""
    job: dict[Analysis, list[_Labels]] = {}
    speakers: dict[str, dict[Analysis, list[_Labels]]] = {}
    for speaker, results in segments:
        # By Analysis: a Segment counts once even if one ran over it twice.
        for analysis, labels in {r.analysis: _labels(r) for r in results}.items():
            if labels is None:
                continue
            job.setdefault(analysis, []).append(labels)
            if speaker is not None:
                speakers.setdefault(speaker, {}).setdefault(analysis, []).append(labels)
    return Aggregates(
        job=_summaries(job),
        speakers={name: _summaries(group) for name, group in speakers.items()},
    )


# The labels one Segment got from one Analysis, each with its probability.
_Labels = dict[str, float]


def _labels(result: AnalysisResult) -> _Labels | None:
    """The labels that apply to the whole Segment, or None when the Analysis labels tokens."""
    match result:
        case SequenceResult():
            labels = [result.label]
        case MultiLabelResult():
            labels = result.labels
        case _:
            return None
    return {label: result.probabilities.get(label, 0) for label in labels}


def _summaries(group: dict[Analysis, list[_Labels]]) -> dict[Analysis, LabelSummary]:
    return {analysis: _summary(segments) for analysis, segments in group.items()}


def _summary(segments: list[_Labels]) -> LabelSummary:
    counts = Counter(label for labels in segments for label in labels)
    probability = {
        label: sum(labels.get(label, 0) for labels in segments) for label in counts
    }
    return LabelSummary(
        counts=dict(counts),
        dominant=max(counts, key=lambda x: (counts[x], probability[x]), default=None),
    )
