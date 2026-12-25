"""The aggregates of a Job (ADR-0006): their formulas, and how a Tenant reads them."""

from collections.abc import Callable

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from contracts import (
    Analysis,
    AnalysisReady,
    AnalysisResult,
    MultiLabelResult,
    PosResult,
    SegmentAnalyses,
    SequenceResult,
    Step,
)
from jobs_api.aggregates import LabelSummary, aggregate
from jobs_api.db.models import JobState, Segment, StepResult
from jobs_api.lifecycle import JobView

from .support import FakeSentiment, TenantClient

SENTIMENT, EMOTION = Analysis.SENTIMENT, Analysis.EMOTION
HATE_SPEECH = Analysis.HATE_SPEECH


def sentiment(label: str, probability: float = 0.9) -> AnalysisResult:
    return SequenceResult(
        analysis=SENTIMENT, label=label, probabilities={label: probability}
    )


def emotion(label: str) -> AnalysisResult:
    return SequenceResult(analysis=EMOTION, label=label, probabilities={label: 0.9})


def hate_speech(*labels: str) -> AnalysisResult:
    return MultiLabelResult(
        analysis=HATE_SPEECH,
        labels=list(labels),
        probabilities={"hateful": 0.6, "aggressive": 0.8},
    )


def test_labels_are_counted_per_job_and_per_speaker():
    aggregates = aggregate(
        [
            ("SPEAKER_00", [sentiment("NEG"), emotion("anger")]),
            ("SPEAKER_01", [sentiment("POS"), emotion("others")]),
            ("SPEAKER_00", [sentiment("NEG"), emotion("anger")]),
        ]
    )

    assert aggregates.job == {
        SENTIMENT: LabelSummary(counts={"NEG": 2, "POS": 1}, dominant="NEG"),
        EMOTION: LabelSummary(counts={"anger": 2, "others": 1}, dominant="anger"),
    }
    assert aggregates.speakers == {
        "SPEAKER_00": {
            SENTIMENT: LabelSummary(counts={"NEG": 2}, dominant="NEG"),
            EMOTION: LabelSummary(counts={"anger": 2}, dominant="anger"),
        },
        "SPEAKER_01": {
            SENTIMENT: LabelSummary(counts={"POS": 1}, dominant="POS"),
            EMOTION: LabelSummary(counts={"others": 1}, dominant="others"),
        },
    }


def test_segments_without_a_speaker_count_for_the_job_alone():
    aggregates = aggregate(
        [(None, [sentiment("POS")]), ("SPEAKER_00", [sentiment("NEG")])]
    )

    assert aggregates.job[SENTIMENT].counts == {"POS": 1, "NEG": 1}
    assert list(aggregates.speakers) == ["SPEAKER_00"]


def test_a_tie_goes_to_the_label_with_the_highest_total_probability():
    segments = [sentiment("POS", 0.6), sentiment("NEG", 0.9)]

    for results in (segments, segments[::-1]):
        aggregates = aggregate((None, [result]) for result in results)
        assert aggregates.job[SENTIMENT].dominant == "NEG"


def test_a_segment_counts_once_for_each_of_its_labels():
    aggregates = aggregate(
        [(None, [hate_speech("hateful", "aggressive")]), (None, [hate_speech()])]
    )

    assert aggregates.job[HATE_SPEECH] == LabelSummary(
        counts={"hateful": 1, "aggressive": 1}, dominant="aggressive"
    )


def test_an_analysis_that_found_nothing_has_no_dominant_label():
    aggregates = aggregate([(None, [hate_speech()])])

    assert aggregates.job[HATE_SPEECH] == LabelSummary(counts={}, dominant=None)


def test_analyses_that_label_tokens_have_no_aggregate():
    pos = PosResult(analysis=Analysis.POS, tokens=["hola"], labels=["INTJ"])

    aggregates = aggregate([("SPEAKER_00", [pos])])

    assert (aggregates.job, aggregates.speakers) == ({}, {})


def test_a_speaker_without_results_yet_has_no_entry():
    assert aggregate([("SPEAKER_00", [])]).speakers == {}


def test_a_segment_counts_once_when_an_analysis_ran_twice():
    aggregates = aggregate([("SPEAKER_00", [sentiment("POS"), sentiment("POS")])])

    assert aggregates.job[SENTIMENT].counts == {"POS": 1}
    assert aggregates.speakers["SPEAKER_00"][SENTIMENT].counts == {"POS": 1}


def done(job: JobView) -> bool:
    return job.state == JobState.DONE


def test_a_tenant_reads_the_aggregates_computed_from_the_labels_stored_now(
    tenant: Callable[[str], TenantClient],
    model: FakeSentiment,
    sessions: sessionmaker[Session],
):
    acme = tenant("acme")
    model.labels = {"Pésimo.": "NEG", "Horrible.": "NEG"}
    model.hold()
    created = acme.create(["Me encanta!", "Pésimo.", "Horrible."])
    waiting = acme.read(created.job_id)
    assert (waiting.aggregates.job, waiting.aggregates.speakers) == ({}, {})

    model.release()
    job = acme.wait(created.job_id, done, "to be done")
    # A text Job has no Speakers.
    assert job.aggregates.speakers == {}
    assert job.aggregates.job == {
        SENTIMENT: LabelSummary(counts={"POS": 1, "NEG": 2}, dominant="NEG")
    }

    # Change what is stored underneath: diarization's Speaker, and every label.
    relabelled = AnalysisReady(
        job_id=created.job_id,
        tenant_id="acme",
        segments=[
            SegmentAnalyses(index=i, results=[sentiment("NEU")]) for i in range(3)
        ],
    )
    with sessions.begin() as session:
        session.execute(
            update(Segment)
            .where(Segment.job_id == created.job_id, Segment.index == 0)
            .values(speaker="SPEAKER_00")
        )
        session.execute(
            update(StepResult)
            .where(
                StepResult.job_id == created.job_id,
                StepResult.step == Step.ANALYZE.value,
            )
            .values(payload=relabelled.model_dump(mode="json"))
        )

    job = acme.read(created.job_id)
    assert [s.speaker for s in job.segments] == ["SPEAKER_00", None, None]
    assert job.aggregates.job[SENTIMENT].counts == {"NEU": 3}
    assert job.aggregates.speakers["SPEAKER_00"][SENTIMENT].counts == {"NEU": 1}
