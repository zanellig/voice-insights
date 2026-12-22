"""The Analyzer: labels every Segment of a Job in one batch per Analysis (ADR-0006)."""

import torch

from analyzer import models
from contracts import (
    Analysis,
    AnalysisResult,
    Entity,
    MultiLabelResult,
    NerResult,
    PosResult,
    Segment,
    SegmentAnalyses,
    SequenceResult,
)


class Analyzer:
    """One deployment's Analyzer (ADR-0007): `lang`'s models on the torch `device`, such as
    `cpu` or `cuda:0`. Each model loads on first use and stays loaded for the process.

    Raises `RuntimeError` for a `device` torch cannot parse, before any Job arrives.
    """

    def __init__(self, lang: str, device: str):
        self._lang = lang
        self._device = torch.device(device)

    @property
    def lang(self) -> str:
        """The language this Analyzer serves."""
        return self._lang

    def analyze(
        self, segments: list[Segment], analyses: list[Analysis]
    ) -> tuple[list[SegmentAnalyses], list[str]]:
        """Return the results per Segment and the warnings for Analyses that were skipped."""
        results: dict[int, list[AnalysisResult]] = {
            segment.index: [] for segment in segments
        }
        warnings: list[str] = []
        texts = [segment.text for segment in segments]
        for analysis in analyses:
            # shortcut: pysentimiento's targeted_sentiment model labels a (text, target) pair
            # and Jobs carry no target; run it once the contracts say where targets come from.
            if analysis is Analysis.TARGETED_SENTIMENT:
                warnings.append(
                    f"Analysis '{analysis}' needs a target, which Jobs do not carry; skipped"
                )
                continue
            if not models.supports(analysis, self._lang):
                warnings.append(
                    f"Analysis '{analysis}' is not available for '{self._lang}'; skipped"
                )
                continue
            for segment, result in zip(
                segments, self._label(analysis, texts), strict=True
            ):
                results[segment.index].append(result)
        per_segment = [SegmentAnalyses(index=i, results=r) for i, r in results.items()]
        return per_segment, warnings

    def _label(self, analysis: Analysis, texts: list[str]) -> list[AnalysisResult]:
        """One result per text, in the contract shape of the Analysis."""
        lang, device = self._lang, self._device
        match analysis:
            case Analysis.NER:
                return [
                    NerResult(
                        analysis=analysis,
                        tokens=p.tokens,
                        labels=p.labels,
                        entities=[Entity.model_validate(e) for e in p.entities or []],
                    )
                    for p in models.load_tokens(analysis, lang, device).predict(texts)
                ]
            case Analysis.POS:
                return [
                    PosResult(analysis=analysis, tokens=p.tokens, labels=p.labels)
                    for p in models.load_tokens(analysis, lang, device).predict(texts)
                ]
            case Analysis.HATE_SPEECH:
                results: list[AnalysisResult] = []
                for p in models.load(analysis, lang, device).predict(texts):
                    if not isinstance(p.output, list):
                        raise TypeError(
                            f"{analysis} returned a single label: {p.output}"
                        )
                    results.append(
                        MultiLabelResult(
                            analysis=analysis, labels=p.output, probabilities=p.probas
                        )
                    )
                return results
            case _:
                results = []
                for p in models.load(analysis, lang, device).predict(texts):
                    if not isinstance(p.output, str):
                        raise TypeError(
                            f"{analysis} returned several labels: {p.output}"
                        )
                    results.append(
                        SequenceResult(
                            analysis=analysis, label=p.output, probabilities=p.probas
                        )
                    )
                return results
