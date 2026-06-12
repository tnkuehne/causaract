"""Shared guideline matching diagnostics for evaluation runs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from causaract.matching.models import GuidelineSearchResult, GuidelineSectionName


@dataclass(frozen=True, slots=True)
class GuidelineSearchTrace:
    primary_condition_cuis: list[str] | None
    expected_event_cuis: list[str] | None
    keywords: list[str] | None
    max_results: int
    result_guideline_ids: list[str]
    result_guideline_channels: dict[str, list[str]]
    channel_total_matches: dict[str, int]
    truncated_channels: list[str]


@dataclass(frozen=True, slots=True)
class GuidelineReadTrace:
    guideline_id: str
    section: GuidelineSectionName
    phase_names: list[str] | None
    phase_indexes: list[int] | None


@dataclass(slots=True)
class MatchingDiagnostics:
    searches: list[GuidelineSearchTrace]
    reads: list[GuidelineReadTrace]

    def __init__(self) -> None:
        self.searches = []
        self.reads = []

    def record_search(
        self,
        *,
        primary_condition_cuis: list[str] | None,
        expected_event_cuis: list[str] | None,
        keywords: list[str] | None,
        max_results: int,
        result: GuidelineSearchResult,
    ) -> None:
        self.searches.append(
            GuidelineSearchTrace(
                primary_condition_cuis=primary_condition_cuis,
                expected_event_cuis=expected_event_cuis,
                keywords=keywords,
                max_results=max_results,
                result_guideline_ids=result.guideline_ids,
                result_guideline_channels=guideline_channels(result),
                channel_total_matches={
                    group_key(group.channel, group.search_term): group.total_matches
                    for group in result.groups
                },
                truncated_channels=[
                    group_key(group.channel, group.search_term)
                    for group in result.groups
                    if group.truncated
                ],
            )
        )

    def record_read(
        self,
        *,
        guideline_id: str,
        section: GuidelineSectionName,
        phase_names: list[str] | None,
        phase_indexes: list[int] | None,
    ) -> None:
        self.reads.append(
            GuidelineReadTrace(
                guideline_id=guideline_id,
                section=section,
                phase_names=phase_names,
                phase_indexes=phase_indexes,
            )
        )

    def source_was_retrieved(self, guideline_id: str) -> bool:
        return any(guideline_id in search.result_guideline_ids for search in self.searches)

    def source_retrieval_channels(self, guideline_id: str) -> list[str]:
        channels: set[str] = set()
        for search in self.searches:
            channels.update(search.result_guideline_channels.get(guideline_id, []))
        return sorted(channels)

    def source_was_read(self, guideline_id: str) -> bool:
        return any(read.guideline_id == guideline_id for read in self.reads)

    def read_counts(self) -> dict[str, int]:
        return dict(Counter(read.guideline_id for read in self.reads))

    def model_dump(self, *, originating_guideline_id: str) -> dict[str, object]:
        return {
            "searches": [
                {
                    "primary_condition_cuis": search.primary_condition_cuis,
                    "expected_event_cuis": search.expected_event_cuis,
                    "keywords": search.keywords,
                    "max_results": search.max_results,
                    "result_guideline_ids": search.result_guideline_ids,
                    "result_guideline_channels": search.result_guideline_channels,
                    "channel_total_matches": search.channel_total_matches,
                    "truncated_channels": search.truncated_channels,
                }
                for search in self.searches
            ],
            "reads": [
                {
                    "guideline_id": read.guideline_id,
                    "section": read.section,
                    "phase_names": read.phase_names,
                    "phase_indexes": read.phase_indexes,
                }
                for read in self.reads
            ],
            "source_was_retrieved": self.source_was_retrieved(originating_guideline_id),
            "source_retrieval_channels": self.source_retrieval_channels(originating_guideline_id),
            "source_was_read": self.source_was_read(originating_guideline_id),
            "read_counts": self.read_counts(),
        }


def group_key(channel: str, search_term: str | None) -> str:
    return f"{channel}:{search_term}" if search_term is not None else channel


def guideline_channels(result: GuidelineSearchResult) -> dict[str, list[str]]:
    channels_by_guideline: dict[str, set[str]] = {}
    for group in result.groups:
        for match in group.matches:
            channels_by_guideline.setdefault(match.guideline_id, set()).add(group.channel)
    return {
        guideline_id: sorted(channels) for guideline_id, channels in channels_by_guideline.items()
    }
