"""Guideline library loading, search, and partial-read helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from causaract.guideline_parsing.models import (
    GuidelineConcept,
    GuidelineExpectedEvent,
    GuidelinePhase,
    GuidelineSummary,
)
from causaract.matching.models import (
    GuidelineEvidenceGroup,
    GuidelineMatchEvidence,
    GuidelineMatchEvidenceChannel,
    GuidelinePhaseRead,
    GuidelineReadResult,
    GuidelineSearchResult,
    GuidelineSectionName,
)

_DEFAULT_GUIDELINE_DIR = Path(__file__).resolve().parents[3] / "data" / "guidelines" / "ECRI-parsed"
_SEARCH_CHANNELS: tuple[GuidelineMatchEvidenceChannel, ...] = (
    "primary_condition",
    "phase_condition",
    "expected_event",
    "text",
)
_TEXT_FIELDS = (
    "title",
    "primary condition",
    "eligibility",
    "phase name",
    "phase condition",
    "expected event",
    "notes",
)


@dataclass(frozen=True, slots=True)
class _GuidelineEntry:
    guideline_id: str
    summary: GuidelineSummary
    searchable_fields: tuple[_SearchableField, ...]


@dataclass(frozen=True, slots=True)
class _SearchableField:
    name: str
    text: str
    original_text: str


class GuidelineLibrary:
    """In-memory view over parsed guideline summaries."""

    def __init__(
        self,
        root_dir: Path = _DEFAULT_GUIDELINE_DIR,
        *,
        allowed_guideline_ids: set[str] | None = None,
        expose_terminology: bool = True,
    ) -> None:
        self._root_dir = root_dir
        self._expose_terminology = expose_terminology
        self._entries = self._load_entries(root_dir, allowed_guideline_ids=allowed_guideline_ids)

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    def search(
        self,
        *,
        primary_condition_cuis: list[str] | None,
        expected_event_cuis: list[str] | None,
        keywords: list[str] | None,
        max_results: int,
        hierarchy_distance: Callable[[str, str], int | None],
    ) -> GuidelineSearchResult:
        """Return grouped retrieval evidence without applying a global relevance score."""
        primary_condition_matches: list[GuidelineMatchEvidence] = []
        phase_condition_matches: list[GuidelineMatchEvidence] = []
        expected_event_matches: list[GuidelineMatchEvidence] = []
        text_matches: list[GuidelineMatchEvidence] = []

        normalized_keywords = [
            keyword.strip().casefold() for keyword in keywords or [] if keyword.strip()
        ]

        for entry in self._entries.values():
            if self._expose_terminology:
                primary_condition_matches.extend(
                    self._match_primary_condition_cuis(
                        entry,
                        primary_condition_cuis=primary_condition_cuis or [],
                        hierarchy_distance=hierarchy_distance,
                    )
                )
                phase_condition_matches.extend(
                    self._match_phase_condition_cuis(
                        entry,
                        primary_condition_cuis=primary_condition_cuis or [],
                        hierarchy_distance=hierarchy_distance,
                    )
                )
                expected_event_matches.extend(
                    self._match_expected_event_cuis(
                        entry,
                        expected_event_cuis=expected_event_cuis or [],
                        hierarchy_distance=hierarchy_distance,
                    )
                )
            text_matches.extend(self._match_keywords(entry, normalized_keywords))

        groups = []
        if self._expose_terminology:
            groups.extend(
                [
                    _evidence_group(
                        channel="primary_condition",
                        matches=primary_condition_matches,
                        max_results=max_results,
                    ),
                    _evidence_group(
                        channel="phase_condition",
                        matches=phase_condition_matches,
                        max_results=max_results,
                    ),
                    _evidence_group(
                        channel="expected_event",
                        matches=expected_event_matches,
                        max_results=max_results,
                    ),
                ]
            )
        groups.extend(
            _evidence_group(
                channel="text",
                matches=[
                    match for match in text_matches if match.search_term == normalized_keyword
                ],
                max_results=max_results,
                search_term=normalized_keyword,
            )
            for normalized_keyword in normalized_keywords
        )
        guideline_ids = _unique_guideline_ids(groups)
        return GuidelineSearchResult(groups=groups, guideline_ids=guideline_ids)

    def read(
        self,
        guideline_id: str,
        *,
        section: GuidelineSectionName,
        phase_names: list[str] | None = None,
        phase_indexes: list[int] | None = None,
    ) -> GuidelineReadResult:
        """Return a full guideline or a selected section."""
        entry = self._entries.get(guideline_id)
        if entry is None:
            available = ", ".join(sorted(self._entries))
            msg = f"Unknown guideline_id '{guideline_id}'. Available guideline_ids: {available}"
            raise ValueError(msg)

        summary = entry.summary if self._expose_terminology else _without_terminology(entry.summary)
        selected_phases = self._select_phases(
            summary,
            phase_names=phase_names,
            phase_indexes=phase_indexes,
        )

        include_eligibility = section in {"eligibility", "full"}
        include_phases = section in {"phases", "full"}

        return GuidelineReadResult(
            guideline_id=guideline_id,
            section=section,
            metadata=summary.metadata,
            primary_condition=summary.primary_condition,
            eligibility_criteria=summary.eligibility_criteria if include_eligibility else None,
            phases=selected_phases if include_phases else None,
            notes=summary.notes if section == "full" else None,
        )

    def _select_phases(
        self,
        summary: GuidelineSummary,
        *,
        phase_names: list[str] | None,
        phase_indexes: list[int] | None,
    ) -> list[GuidelinePhaseRead]:
        if phase_names is None and phase_indexes is None:
            return [
                GuidelinePhaseRead(phase_index=index, phase=phase)
                for index, phase in enumerate(summary.phases)
            ]

        selected: list[GuidelinePhaseRead] = []
        normalized_names = {name.casefold() for name in phase_names or []}
        index_set = set(phase_indexes or [])

        for index, phase in enumerate(summary.phases):
            if index in index_set or phase.name.casefold() in normalized_names:
                selected.append(GuidelinePhaseRead(phase_index=index, phase=phase))

        return selected

    @staticmethod
    def _match_primary_condition_cuis(
        entry: _GuidelineEntry,
        *,
        primary_condition_cuis: list[str],
        hierarchy_distance: Callable[[str, str], int | None],
    ) -> list[GuidelineMatchEvidence]:
        summary = entry.summary
        guideline_cui = summary.primary_condition.terminology_code
        if guideline_cui is None:
            return []

        matches: list[GuidelineMatchEvidence] = []
        for patient_cui in primary_condition_cuis:
            distance = hierarchy_distance(guideline_cui, patient_cui)
            if distance is None:
                continue
            matches.append(
                _evidence(
                    entry,
                    channel="primary_condition",
                    distance=distance,
                    patient_cui=patient_cui,
                    guideline_cui=guideline_cui,
                    matched_field="primary condition",
                    matched_text=summary.primary_condition.text,
                )
            )
        return matches

    @staticmethod
    def _match_phase_condition_cuis(
        entry: _GuidelineEntry,
        *,
        primary_condition_cuis: list[str],
        hierarchy_distance: Callable[[str, str], int | None],
    ) -> list[GuidelineMatchEvidence]:
        matches: list[GuidelineMatchEvidence] = []
        for phase in entry.summary.phases:
            if phase.condition is None or phase.condition.terminology_code is None:
                continue
            for patient_cui in primary_condition_cuis:
                distance = hierarchy_distance(phase.condition.terminology_code, patient_cui)
                if distance is None:
                    continue
                matches.append(
                    _evidence(
                        entry,
                        channel="phase_condition",
                        distance=distance,
                        patient_cui=patient_cui,
                        guideline_cui=phase.condition.terminology_code,
                        matched_field=f'phase condition: "{phase.name}"',
                        matched_text=phase.condition.text,
                    )
                )
        return matches

    @staticmethod
    def _match_expected_event_cuis(
        entry: _GuidelineEntry,
        *,
        expected_event_cuis: list[str],
        hierarchy_distance: Callable[[str, str], int | None],
    ) -> list[GuidelineMatchEvidence]:
        matches: list[GuidelineMatchEvidence] = []

        for expected_event in _iter_expected_events(entry.summary):
            guideline_cui = expected_event.terminology_code
            if guideline_cui is None:
                continue
            for patient_cui in expected_event_cuis:
                distance = hierarchy_distance(guideline_cui, patient_cui)
                if distance is None:
                    continue
                matches.append(
                    _evidence(
                        entry,
                        channel="expected_event",
                        distance=distance,
                        patient_cui=patient_cui,
                        guideline_cui=guideline_cui,
                        matched_field="expected event",
                        matched_text=expected_event.text,
                    )
                )
        return matches

    @staticmethod
    def _match_keywords(
        entry: _GuidelineEntry,
        normalized_keywords: list[str],
    ) -> list[GuidelineMatchEvidence]:
        matches: list[GuidelineMatchEvidence] = []
        for keyword in normalized_keywords:
            for field in entry.searchable_fields:
                if keyword not in field.text:
                    continue
                matches.append(
                    GuidelineMatchEvidence(
                        guideline_id=entry.guideline_id,
                        title=entry.summary.metadata.title,
                        primary_condition=entry.summary.primary_condition.text,
                        channel="text",
                        relation="text",
                        hierarchy_distance=None,
                        patient_cui=None,
                        guideline_cui=None,
                        matched_field=field.name,
                        matched_text=field.original_text,
                        search_term=keyword,
                    )
                )
        return matches

    @staticmethod
    def _load_entries(
        root_dir: Path,
        *,
        allowed_guideline_ids: set[str] | None,
    ) -> dict[str, _GuidelineEntry]:
        entries: dict[str, _GuidelineEntry] = {}
        for path in sorted(root_dir.glob("*.json")):
            guideline_id = path.name.removesuffix(".parsed.json")
            if allowed_guideline_ids is not None and guideline_id not in allowed_guideline_ids:
                continue
            summary = GuidelineSummary.model_validate_json(path.read_text())
            entries[guideline_id] = _GuidelineEntry(
                guideline_id=guideline_id,
                summary=summary,
                searchable_fields=_build_searchable_fields(summary),
            )
        return entries


def _build_searchable_fields(summary: GuidelineSummary) -> tuple[_SearchableField, ...]:
    fields = [
        _field("title", summary.metadata.title),
        _field("primary condition", summary.primary_condition.text),
    ]
    fields.extend(_field("eligibility", criterion) for criterion in summary.eligibility_criteria)
    for phase in summary.phases:
        fields.append(_field("phase name", phase.name))
        if phase.condition is not None:
            fields.append(_field("phase condition", phase.condition.text))
        fields.extend(_field("expected event", event.text) for event in phase.expected_events)
    if summary.notes:
        fields.append(_field("notes", summary.notes))
    return tuple(fields)


def _field(name: str, text: str) -> _SearchableField:
    return _SearchableField(name=name, text=text.casefold(), original_text=text)


def _iter_expected_events(summary: GuidelineSummary) -> list[GuidelineExpectedEvent]:
    return [event for phase in summary.phases for event in phase.expected_events]


def _without_terminology(summary: GuidelineSummary) -> GuidelineSummary:
    return summary.model_copy(
        update={
            "primary_condition": _concept_without_terminology(summary.primary_condition),
            "phases": [_phase_without_terminology(phase) for phase in summary.phases],
        }
    )


def _concept_without_terminology(concept: GuidelineConcept) -> GuidelineConcept:
    return concept.model_copy(update={"terminology_code": None, "terminology_display": None})


def _phase_without_terminology(phase: GuidelinePhase) -> GuidelinePhase:
    return phase.model_copy(
        update={
            "condition": (
                _concept_without_terminology(phase.condition)
                if phase.condition is not None
                else None
            ),
            "expected_events": [
                event.model_copy(update={"terminology_code": None, "terminology_display": None})
                for event in phase.expected_events
            ],
        }
    )


def _evidence(
    entry: _GuidelineEntry,
    *,
    channel: GuidelineMatchEvidenceChannel,
    distance: int,
    patient_cui: str,
    guideline_cui: str,
    matched_field: str,
    matched_text: str,
) -> GuidelineMatchEvidence:
    return GuidelineMatchEvidence(
        guideline_id=entry.guideline_id,
        title=entry.summary.metadata.title,
        primary_condition=entry.summary.primary_condition.text,
        channel=channel,
        relation="exact" if distance == 0 else "hierarchy",
        hierarchy_distance=distance,
        patient_cui=patient_cui,
        guideline_cui=guideline_cui,
        matched_field=matched_field,
        matched_text=matched_text,
        search_term=None,
    )


def _evidence_group(
    *,
    channel: GuidelineMatchEvidenceChannel,
    matches: list[GuidelineMatchEvidence],
    max_results: int,
    search_term: str | None = None,
) -> GuidelineEvidenceGroup:
    ordered = sorted(matches, key=_evidence_sort_key)
    return GuidelineEvidenceGroup(
        channel=channel,
        search_term=search_term,
        total_matches=len(ordered),
        truncated=len(ordered) > max_results,
        matches=ordered[:max_results],
    )


def _evidence_sort_key(match: GuidelineMatchEvidence) -> tuple[int, str, str, str, str]:
    distance = 999 if match.hierarchy_distance is None else match.hierarchy_distance
    field_index = (
        _TEXT_FIELDS.index(match.matched_field) if match.matched_field in _TEXT_FIELDS else 999
    )
    return (
        distance,
        match.guideline_id,
        match.matched_field,
        match.search_term or "",
        str(field_index),
    )


def _unique_guideline_ids(groups: list[GuidelineEvidenceGroup]) -> list[str]:
    seen: set[str] = set()
    guideline_ids: list[str] = []
    for channel in _SEARCH_CHANNELS:
        for group in groups:
            if group.channel != channel:
                continue
            for match in group.matches:
                if match.guideline_id in seen:
                    continue
                seen.add(match.guideline_id)
                guideline_ids.append(match.guideline_id)
    return guideline_ids
