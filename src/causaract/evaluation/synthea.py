"""Evaluation helpers for generated Synthea clinical notes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from causaract.models import (
    ClinicalEvent,
    ExtractionResult,
    GuidelineMatchAssignment,
    ProcessResult,
    TemporalResult,
    TimelineRelationType,
)
from causaract.umls.repository import AssociativeRelationEvidence, UmlsLookup

UMLS_SOURCE_BY_FHIR_CODE_SYSTEM = {
    "http://snomed.info/sct": "SNOMEDCT_US",
    "http://loinc.org": "LNC",
    "http://www.nlm.nih.gov/research/umls/rxnorm": "RXNORM",
}

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class SyntheaSourceCode:
    narration_item_id: str
    item_role: str
    narrative_label: str
    resource_types: list[str]
    code_system: str
    code: str
    source_modules: list[str]
    source_states: list[str]
    first_timestamp: str | None
    last_timestamp: str | None


@dataclass(frozen=True)
class SyntheaEventAlignment:
    event_id: str
    text_span: str
    description: str
    terminology_code: str | None
    terminology_display: str | None
    gold_text_span: str | None
    gold_start_char: int | None
    gold_end_char: int | None
    span_overlap: float
    source_item_id: str | None
    source_codes: list[SyntheaSourceCode]
    expected_cuis: list[str]
    terminology_status: str
    hierarchy_distance: int | None
    associative_relations: list[AssociativeRelationEvidence]


@dataclass(frozen=True)
class _GoldSpanCandidate:
    gold_span: dict[str, Any]
    start_char: int
    end_char: int
    span_overlap: float
    source_item_id: str | None
    source_codes: list[SyntheaSourceCode]
    expected_cuis: list[str]
    terminology_status: str
    hierarchy_distance: int | None
    associative_relations: list[AssociativeRelationEvidence]
    ranking_score: float


@dataclass(frozen=True)
class SyntheaNoteEvaluation:
    note_path: str
    episode_artifact: str
    cohort: str
    patient_id: str
    extracted_event_count: int
    target_item_count: int
    covered_target_item_count: int
    context_item_count: int
    covered_context_item_count: int
    unmapped_event_count: int
    target_coverage: float
    context_coverage: float
    terminology_total_count: int
    terminology_exact_count: int
    terminology_hierarchy_related_count: int
    terminology_associative_related_count: int
    terminology_no_match_count: int
    terminology_missing_prediction_count: int
    terminology_missing_gold_mapping_count: int
    terminology_unsupported_gold_code_count: int
    terminology_accuracy_exact: float
    terminology_accuracy_exact_or_related: float
    terminology_accuracy_exact_or_any_related: float
    alignments: list[SyntheaEventAlignment]


@dataclass(frozen=True)
class SyntheaTemporalEvaluation:
    note_path: str
    cohort: str
    patient_id: str
    temporal_event_count: int
    aligned_temporal_event_count: int
    predicted_relation_count: int
    predicted_relation_evaluated_count: int
    gold_ordering_pairs: int
    ordering_consistent: int
    ordering_contradicted: int
    ordering_not_covered: int
    gold_same_day_pairs: int
    same_day_consistent: int
    same_day_contradicted: int
    same_day_not_covered: int
    gold_graph_backbone_ordering_pairs: int
    graph_backbone_ordering_consistent: int
    graph_backbone_ordering_contradicted: int
    graph_backbone_ordering_not_covered: int
    gold_graph_pairwise_ordering_pairs: int
    graph_pairwise_ordering_consistent: int
    graph_pairwise_ordering_contradicted: int
    graph_pairwise_ordering_not_covered: int
    predicted_order_relation_count: int
    predicted_order_relation_evaluated_count: int

    @property
    def ordering_accuracy(self) -> float:
        total = self.ordering_consistent + self.ordering_contradicted
        return self.ordering_consistent / total if total else 0.0

    @property
    def ordering_coverage(self) -> float:
        return (
            self.ordering_consistent / self.gold_ordering_pairs if self.gold_ordering_pairs else 0.0
        )

    @property
    def same_day_accuracy(self) -> float:
        total = self.same_day_consistent + self.same_day_contradicted
        return self.same_day_consistent / total if total else 0.0

    @property
    def same_day_coverage(self) -> float:
        return (
            self.same_day_consistent / self.gold_same_day_pairs if self.gold_same_day_pairs else 0.0
        )

    @property
    def graph_backbone_ordering_accuracy(self) -> float:
        total = self.graph_backbone_ordering_consistent + self.graph_backbone_ordering_contradicted
        return self.graph_backbone_ordering_consistent / total if total else 0.0

    @property
    def graph_backbone_ordering_coverage(self) -> float:
        return (
            self.graph_backbone_ordering_consistent / self.gold_graph_backbone_ordering_pairs
            if self.gold_graph_backbone_ordering_pairs
            else 0.0
        )

    @property
    def graph_pairwise_ordering_accuracy(self) -> float:
        total = self.graph_pairwise_ordering_consistent + self.graph_pairwise_ordering_contradicted
        return self.graph_pairwise_ordering_consistent / total if total else 0.0

    @property
    def graph_pairwise_ordering_coverage(self) -> float:
        return (
            self.graph_pairwise_ordering_consistent / self.gold_graph_pairwise_ordering_pairs
            if self.gold_graph_pairwise_ordering_pairs
            else 0.0
        )


@dataclass(frozen=True)
class SyntheaMatchingEvaluation:
    note_path: str
    cohort: str
    patient_id: str
    expected_guideline_ids: list[str]
    assignment_count: int
    assigned_event_count: int
    expected_assignment_count: int
    unexpected_assignment_count: int
    expected_guideline_ids_found: list[str]
    unexpected_guideline_ids_found: list[str]
    assignments: list[GuidelineMatchAssignment]

    @property
    def expected_assignment_rate(self) -> float:
        return (
            self.expected_assignment_count / self.assignment_count if self.assignment_count else 0.0
        )

    @property
    def unexpected_assignment_rate(self) -> float:
        return (
            self.unexpected_assignment_count / self.assignment_count
            if self.assignment_count
            else 0.0
        )


def read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def extraction_cache_path(note_path: Path, *, repo_root: Path | None = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    return (
        repo_root
        / "data"
        / "synthea"
        / "eval_cache"
        / note_path.parent.name
        / note_path.name.replace("_note.json", "_extraction.json")
    )


def temporal_cache_path(note_path: Path, *, repo_root: Path | None = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    return (
        repo_root
        / "data"
        / "synthea"
        / "eval_cache"
        / note_path.parent.name
        / note_path.name.replace("_note.json", "_temporal.json")
    )


def matching_cache_path(note_path: Path, *, repo_root: Path | None = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    return (
        repo_root
        / "data"
        / "synthea"
        / "eval_cache"
        / note_path.parent.name
        / note_path.name.replace("_note.json", "_matching.json")
    )


def save_extraction_cache(cache_path: Path, extraction: ExtractionResult) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(extraction.model_dump_json(indent=2))


def save_temporal_cache(cache_path: Path, temporal: TemporalResult) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(temporal.model_dump_json(indent=2))


def save_matching_cache(cache_path: Path, assignments: list[GuidelineMatchAssignment]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [assignment.model_dump(mode="json") for assignment in assignments]
    cache_path.write_text(json.dumps(payload, indent=2) + "\n")


def load_extraction_cache(cache_path: Path) -> ExtractionResult | None:
    if not cache_path.exists():
        return None
    return ExtractionResult.model_validate_json(cache_path.read_text())


def load_temporal_cache(cache_path: Path) -> TemporalResult | None:
    if not cache_path.exists():
        return None
    return TemporalResult.model_validate_json(cache_path.read_text())


def load_matching_cache(cache_path: Path) -> list[GuidelineMatchAssignment] | None:
    if not cache_path.exists():
        return None
    payload = json.loads(cache_path.read_text())
    if not isinstance(payload, list):
        raise TypeError(f"Expected list in {cache_path}")
    return [GuidelineMatchAssignment.model_validate(item) for item in payload]


def get_note_text(note_payload: dict[str, Any]) -> str:
    note = note_payload["note"]
    if not isinstance(note, dict):
        raise TypeError("Expected note to be a JSON object")
    note_text = note["note_text"]
    if not isinstance(note_text, str):
        raise TypeError("Expected note.note_text to be a string")
    return note_text


def get_event_spans(note_payload: dict[str, Any]) -> list[dict[str, Any]]:
    note = note_payload["note"]
    if not isinstance(note, dict):
        raise TypeError("Expected note to be a JSON object")
    event_spans = note["event_spans"]
    if not isinstance(event_spans, list):
        raise TypeError("Expected note.event_spans to be a list")
    return [entry for entry in event_spans if isinstance(entry, dict)]


def _as_string_list(raw_value: object) -> list[str]:
    if isinstance(raw_value, str):
        return [raw_value] if raw_value else []
    if isinstance(raw_value, list):
        return [value for value in raw_value if isinstance(value, str) and value]
    return []


def _source_code_for_item(item: dict[str, Any]) -> SyntheaSourceCode:
    return SyntheaSourceCode(
        narration_item_id=str(item["narration_item_id"]),
        item_role=str(item["item_role"]),
        narrative_label=str(item["narrative_label"]),
        resource_types=_as_string_list(item.get("resource_types")),
        code_system=str(item["code_system"]),
        code=str(item["code"]),
        source_modules=_as_string_list(item.get("source_modules")),
        source_states=_as_string_list(item.get("source_states")),
        first_timestamp=item.get("first_timestamp")
        if isinstance(item.get("first_timestamp"), str)
        else None,
        last_timestamp=item.get("last_timestamp")
        if isinstance(item.get("last_timestamp"), str)
        else None,
    )


def _umls_source_for_fhir_code_system(code_system: str) -> str | None:
    return UMLS_SOURCE_BY_FHIR_CODE_SYSTEM.get(code_system)


def build_item_map(episode_artifact: dict[str, Any]) -> dict[str, SyntheaSourceCode]:
    items = episode_artifact["narration_items"]
    if not isinstance(items, list):
        raise TypeError("Expected episode_artifact.narration_items to be a list")

    item_map: dict[str, SyntheaSourceCode] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        source_code = _source_code_for_item(item)
        item_map[source_code.narration_item_id] = source_code
    return item_map


def _find_span_offsets(text_span: str, note_text: str) -> tuple[int, int] | None:
    idx = note_text.find(text_span)
    if idx != -1:
        return idx, idx + len(text_span)
    idx = note_text.casefold().find(text_span.casefold())
    if idx != -1:
        return idx, idx + len(text_span)
    return None


def _find_span_offsets_after(text_span: str, note_text: str, start: int) -> tuple[int, int] | None:
    idx = note_text.find(text_span, start)
    if idx != -1:
        return idx, idx + len(text_span)
    idx = note_text.casefold().find(text_span.casefold(), start)
    if idx != -1:
        return idx, idx + len(text_span)
    return None


def _resolve_offsets_in_order(
    text_spans: list[str], note_text: str
) -> list[tuple[int, int] | None]:
    offsets: list[tuple[int, int] | None] = []
    cursor = 0
    for text_span in text_spans:
        span_offsets = _find_span_offsets_after(text_span, note_text, cursor)
        if span_offsets is None:
            span_offsets = _find_span_offsets(text_span, note_text)
        offsets.append(span_offsets)
        if span_offsets is not None:
            cursor = span_offsets[0]
    return offsets


def _gold_span_offsets_by_index(
    event_spans: list[dict[str, Any]], note_text: str
) -> dict[int, tuple[int, int]]:
    text_spans = [
        text_span if isinstance(text_span := event_span.get("text_span"), str) else ""
        for event_span in event_spans
    ]
    resolved_offsets = _resolve_offsets_in_order(text_spans, note_text)
    return {
        idx: span_offsets
        for idx, span_offsets in enumerate(resolved_offsets)
        if span_offsets is not None
    }


def _span_overlap_score(a_begin: int, a_end: int, b_begin: int, b_end: int) -> float:
    overlap = max(0, min(a_end, b_end) - max(a_begin, b_begin))
    if overlap == 0:
        return 0.0
    union = max(a_end, b_end) - min(a_begin, b_begin)
    return overlap / union if union else 0.0


def _tokens(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)}


def _text_similarity(a: str, b: str) -> float:
    a_tokens = _tokens(a)
    b_tokens = _tokens(b)
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    return intersection / union if union else 0.0


def _candidate_score(
    *,
    event: ClinicalEvent,
    source_codes: list[SyntheaSourceCode],
    span_overlap: float,
) -> float:
    labels = " ".join(source_code.narrative_label for source_code in source_codes)
    event_text = " ".join(
        value for value in (event.description, event.terminology_display, event.text_span) if value
    )
    label_similarity = _text_similarity(event_text, labels)
    return (span_overlap * 100.0) + label_similarity


def _candidate_for_gold_span(
    *,
    event: ClinicalEvent,
    event_begin: int,
    event_end: int,
    gold_span: dict[str, Any],
    gold_offsets: tuple[int, int],
    item_map: dict[str, SyntheaSourceCode],
    terminology_lookup: UmlsLookup,
) -> _GoldSpanCandidate | None:
    text_span = gold_span.get("text_span")
    if not isinstance(text_span, str):
        return None
    start_char, end_char = gold_offsets
    span_overlap = _span_overlap_score(event_begin, event_end, start_char, end_char)
    if span_overlap == 0.0:
        return None

    source_item_id = None
    if isinstance(gold_span.get("source_item_id"), str):
        source_item_id = str(gold_span["source_item_id"])
    source_codes = [item_map[source_item_id]] if source_item_id in item_map else []
    expected_cuis = _expected_cuis_for_source_codes(source_codes, terminology_lookup)
    hierarchy_distance = _hierarchy_distance(
        predicted_cui=event.terminology_code,
        expected_cuis=expected_cuis,
        terminology_lookup=terminology_lookup,
    )
    associative_relations = _associative_relations(
        predicted_cui=event.terminology_code,
        expected_cuis=expected_cuis,
        terminology_lookup=terminology_lookup,
    )
    terminology_status = _terminology_status(
        predicted_cui=event.terminology_code,
        source_codes=source_codes,
        expected_cuis=expected_cuis,
        terminology_lookup=terminology_lookup,
    )
    return _GoldSpanCandidate(
        gold_span=gold_span,
        start_char=start_char,
        end_char=end_char,
        span_overlap=span_overlap,
        source_item_id=source_item_id,
        source_codes=source_codes,
        expected_cuis=expected_cuis,
        terminology_status=terminology_status,
        hierarchy_distance=hierarchy_distance,
        associative_relations=associative_relations,
        ranking_score=_candidate_score(
            event=event,
            source_codes=source_codes,
            span_overlap=span_overlap,
        ),
    )


def _gold_span_candidates(
    *,
    event: ClinicalEvent,
    event_offsets: tuple[int, int] | None,
    event_spans: list[dict[str, Any]],
    gold_span_offsets: dict[int, tuple[int, int]],
    item_map: dict[str, SyntheaSourceCode],
    terminology_lookup: UmlsLookup,
) -> list[_GoldSpanCandidate]:
    if event_offsets is None:
        return []

    event_begin, event_end = event_offsets
    candidates: list[_GoldSpanCandidate] = []
    for gold_span_index, gold_span in enumerate(event_spans):
        gold_offsets = gold_span_offsets.get(gold_span_index)
        if gold_offsets is None:
            continue
        candidate = _candidate_for_gold_span(
            event=event,
            event_begin=event_begin,
            event_end=event_end,
            gold_span=gold_span,
            gold_offsets=gold_offsets,
            item_map=item_map,
            terminology_lookup=terminology_lookup,
        )
        if candidate is not None:
            candidates.append(candidate)
    return sorted(candidates, key=lambda candidate: candidate.ranking_score, reverse=True)


def _expected_cuis_for_source_codes(
    source_codes: list[SyntheaSourceCode], terminology_lookup: UmlsLookup
) -> list[str]:
    expected_cuis: list[str] = []
    seen: set[str] = set()
    for source_code in source_codes:
        umls_source = _umls_source_for_fhir_code_system(source_code.code_system)
        if umls_source is None or not source_code.code:
            continue
        for cui in terminology_lookup.cuis_for_source_code(umls_source, source_code.code):
            if cui in seen:
                continue
            seen.add(cui)
            expected_cuis.append(cui)
    return expected_cuis


def _has_supported_gold_code(source_codes: list[SyntheaSourceCode]) -> bool:
    return any(
        _umls_source_for_fhir_code_system(source_code.code_system) is not None
        and bool(source_code.code)
        for source_code in source_codes
    )


def _terminology_status(
    *,
    predicted_cui: str | None,
    source_codes: list[SyntheaSourceCode],
    expected_cuis: list[str],
    terminology_lookup: UmlsLookup,
) -> str:
    if not source_codes:
        return "unaligned"
    if predicted_cui is None:
        return "missing_prediction"
    if not _has_supported_gold_code(source_codes):
        return "unsupported_gold_code"
    if not expected_cuis:
        return "missing_gold_mapping"
    if predicted_cui in expected_cuis:
        return "exact"
    if any(
        terminology_lookup.are_hierarchically_related(predicted_cui, cui) for cui in expected_cuis
    ):
        return "hierarchy_related"
    if any(
        terminology_lookup.are_associatively_related(predicted_cui, cui) for cui in expected_cuis
    ):
        return "associative_related"
    return "no_match"


def _hierarchy_distance(
    *,
    predicted_cui: str | None,
    expected_cuis: list[str],
    terminology_lookup: UmlsLookup,
) -> int | None:
    if predicted_cui is None:
        return None
    distances = [
        distance
        for expected_cui in expected_cuis
        if (distance := terminology_lookup.hierarchy_distance(predicted_cui, expected_cui))
        is not None
    ]
    return min(distances) if distances else None


def _associative_relations(
    *,
    predicted_cui: str | None,
    expected_cuis: list[str],
    terminology_lookup: UmlsLookup,
) -> list[AssociativeRelationEvidence]:
    if predicted_cui is None:
        return []
    evidence: list[AssociativeRelationEvidence] = []
    seen: set[AssociativeRelationEvidence] = set()
    for expected_cui in expected_cuis:
        for relation in terminology_lookup.associative_relation_evidence(
            predicted_cui, expected_cui
        ):
            if relation in seen:
                continue
            seen.add(relation)
            evidence.append(relation)
    return evidence


def align_events_to_trace(
    events: list[ClinicalEvent],
    *,
    note_text: str,
    event_spans: list[dict[str, Any]],
    item_map: dict[str, SyntheaSourceCode],
    terminology_lookup: UmlsLookup,
) -> list[SyntheaEventAlignment]:
    alignments: list[SyntheaEventAlignment] = []
    used_source_item_ids: set[str] = set()
    event_offsets_by_id = dict(
        zip(
            [event.event_id for event in events],
            _resolve_offsets_in_order([event.text_span for event in events], note_text),
            strict=True,
        )
    )
    gold_span_offsets = _gold_span_offsets_by_index(event_spans, note_text)
    for event in events:
        candidates = _gold_span_candidates(
            event=event,
            event_offsets=event_offsets_by_id[event.event_id],
            event_spans=event_spans,
            gold_span_offsets=gold_span_offsets,
            item_map=item_map,
            terminology_lookup=terminology_lookup,
        )
        unused_candidates = [
            candidate
            for candidate in candidates
            if candidate.source_item_id is None
            or candidate.source_item_id not in used_source_item_ids
        ]
        best_span = (
            unused_candidates[0] if unused_candidates else candidates[0] if candidates else None
        )
        gold_span: dict[str, Any] | None = None
        gold_start_char = None
        gold_end_char = None
        span_overlap = 0.0
        source_item_id = None
        source_codes: list[SyntheaSourceCode] = []
        expected_cuis: list[str] = []
        terminology_status = "unaligned"
        hierarchy_distance = None
        associative_relations: list[AssociativeRelationEvidence] = []
        if best_span is not None:
            gold_span = best_span.gold_span
            gold_start_char = best_span.start_char
            gold_end_char = best_span.end_char
            span_overlap = best_span.span_overlap
            source_item_id = best_span.source_item_id
            source_codes = best_span.source_codes
            expected_cuis = best_span.expected_cuis
            terminology_status = best_span.terminology_status
            hierarchy_distance = best_span.hierarchy_distance
            associative_relations = best_span.associative_relations
            if source_item_id is not None:
                used_source_item_ids.add(source_item_id)
        alignments.append(
            SyntheaEventAlignment(
                event_id=event.event_id,
                text_span=event.text_span,
                description=event.description,
                terminology_code=event.terminology_code,
                terminology_display=event.terminology_display,
                gold_text_span=str(gold_span["text_span"]) if gold_span is not None else None,
                gold_start_char=gold_start_char,
                gold_end_char=gold_end_char,
                span_overlap=span_overlap,
                source_item_id=source_item_id,
                source_codes=source_codes,
                expected_cuis=expected_cuis,
                terminology_status=terminology_status,
                hierarchy_distance=hierarchy_distance,
                associative_relations=associative_relations,
            )
        )
    return alignments


def score_extraction_against_trace(
    *,
    note_path: Path,
    note_payload: dict[str, Any],
    episode_artifact: dict[str, Any],
    events: list[ClinicalEvent],
    terminology_lookup: UmlsLookup,
) -> SyntheaNoteEvaluation:
    note_text = get_note_text(note_payload)
    event_spans = get_event_spans(note_payload)
    item_map = build_item_map(episode_artifact)
    alignments = align_events_to_trace(
        events,
        note_text=note_text,
        event_spans=event_spans,
        item_map=item_map,
        terminology_lookup=terminology_lookup,
    )

    target_items = {
        item_id for item_id, source_code in item_map.items() if source_code.item_role == "target"
    }
    context_items = {
        item_id for item_id, source_code in item_map.items() if source_code.item_role == "context"
    }
    covered_items = {
        alignment.source_item_id for alignment in alignments if alignment.source_item_id is not None
    }
    covered_target_items = target_items & covered_items
    covered_context_items = context_items & covered_items
    unmapped_event_count = sum(alignment.source_item_id is None for alignment in alignments)
    terminology_scored_statuses = {
        "exact",
        "hierarchy_related",
        "associative_related",
        "no_match",
        "missing_prediction",
        "missing_gold_mapping",
    }
    terminology_total_count = sum(
        alignment.terminology_status in terminology_scored_statuses for alignment in alignments
    )
    terminology_exact_count = sum(
        alignment.terminology_status == "exact" for alignment in alignments
    )
    terminology_hierarchy_related_count = sum(
        alignment.terminology_status == "hierarchy_related" for alignment in alignments
    )
    terminology_associative_related_count = sum(
        alignment.terminology_status == "associative_related" for alignment in alignments
    )
    terminology_no_match_count = sum(
        alignment.terminology_status == "no_match" for alignment in alignments
    )
    terminology_missing_prediction_count = sum(
        alignment.terminology_status == "missing_prediction" for alignment in alignments
    )
    terminology_missing_gold_mapping_count = sum(
        alignment.terminology_status == "missing_gold_mapping" for alignment in alignments
    )
    terminology_unsupported_gold_code_count = sum(
        alignment.terminology_status == "unsupported_gold_code" for alignment in alignments
    )

    return SyntheaNoteEvaluation(
        note_path=str(note_path),
        episode_artifact=str(note_payload["episode_artifact"]),
        cohort=str(note_payload["cohort"]),
        patient_id=str(note_payload["patient_id"]),
        extracted_event_count=len(events),
        target_item_count=len(target_items),
        covered_target_item_count=len(covered_target_items),
        context_item_count=len(context_items),
        covered_context_item_count=len(covered_context_items),
        unmapped_event_count=unmapped_event_count,
        target_coverage=len(covered_target_items) / len(target_items) if target_items else 0.0,
        context_coverage=len(covered_context_items) / len(context_items) if context_items else 0.0,
        terminology_total_count=terminology_total_count,
        terminology_exact_count=terminology_exact_count,
        terminology_hierarchy_related_count=terminology_hierarchy_related_count,
        terminology_associative_related_count=terminology_associative_related_count,
        terminology_no_match_count=terminology_no_match_count,
        terminology_missing_prediction_count=terminology_missing_prediction_count,
        terminology_missing_gold_mapping_count=terminology_missing_gold_mapping_count,
        terminology_unsupported_gold_code_count=terminology_unsupported_gold_code_count,
        terminology_accuracy_exact=terminology_exact_count / terminology_total_count
        if terminology_total_count
        else 0.0,
        terminology_accuracy_exact_or_related=(
            terminology_exact_count + terminology_hierarchy_related_count
        )
        / terminology_total_count
        if terminology_total_count
        else 0.0,
        terminology_accuracy_exact_or_any_related=(
            terminology_exact_count
            + terminology_hierarchy_related_count
            + terminology_associative_related_count
        )
        / terminology_total_count
        if terminology_total_count
        else 0.0,
        alignments=alignments,
    )


async def run_or_load_extraction(
    note_path: Path,
    note_text: str,
    *,
    refresh: bool = False,
    rescore: bool = False,
) -> ExtractionResult:
    cache_path = extraction_cache_path(note_path)
    if not refresh:
        cached = load_extraction_cache(cache_path)
        if cached is not None:
            return cached
        if rescore:
            raise FileNotFoundError(f"No cached extraction found: {cache_path}")

    lookup = UmlsLookup()
    try:
        from causaract.extraction.agent import extraction_agent

        extraction = (await extraction_agent.run(note_text, deps=lookup)).output
    finally:
        lookup.close()
    save_extraction_cache(cache_path, extraction)
    return extraction


async def run_or_load_temporal(
    note_path: Path,
    note_text: str,
    extraction: ExtractionResult,
    *,
    refresh: bool = False,
    rescore: bool = False,
) -> TemporalResult:
    cache_path = temporal_cache_path(note_path)
    if not refresh:
        cached = load_temporal_cache(cache_path)
        if cached is not None:
            return cached
        if rescore:
            raise FileNotFoundError(f"No cached temporal result found: {cache_path}")

    prompt = "\n\n".join(
        [
            f"Clinical text:\n{note_text}",
            f"Extracted events:\n{extraction.model_dump_json(indent=2)}",
            "Document date: unknown",
        ]
    )
    from causaract.temporal.agent import temporal_agent

    temporal = (await temporal_agent.run(prompt)).output
    save_temporal_cache(cache_path, temporal)
    return temporal


async def run_or_load_matching(
    note_path: Path,
    note_text: str,
    extraction: ExtractionResult,
    temporal: TemporalResult,
    *,
    refresh: bool = False,
    rescore: bool = False,
) -> list[GuidelineMatchAssignment]:
    cache_path = matching_cache_path(note_path)
    if not refresh:
        cached = load_matching_cache(cache_path)
        if cached is not None:
            return cached
        if rescore:
            raise FileNotFoundError(f"No cached matching result found: {cache_path}")

    from causaract.matching.agent import run_guideline_matching

    terminology_lookup = UmlsLookup()
    try:
        process_result = ProcessResult(
            extraction=extraction,
            temporal=temporal,
            source_text=note_text,
        )
        assignments = await run_guideline_matching(
            process_result,
            terminology=terminology_lookup,
        )
    finally:
        terminology_lookup.close()
    save_matching_cache(cache_path, assignments)
    return assignments


async def run_extraction_evaluation(
    note_path: Path, *, refresh: bool = False, rescore: bool = False
) -> SyntheaNoteEvaluation:
    note_payload = read_json_object(note_path)
    episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
    note_text = get_note_text(note_payload)

    extraction = await run_or_load_extraction(
        note_path,
        note_text,
        refresh=refresh,
        rescore=rescore,
    )

    terminology_lookup = UmlsLookup()
    try:
        return score_extraction_against_trace(
            note_path=note_path,
            note_payload=note_payload,
            episode_artifact=episode_artifact,
            events=extraction.events,
            terminology_lookup=terminology_lookup,
        )
    finally:
        terminology_lookup.close()


def _parse_date(raw_timestamp: str | None) -> date | None:
    if raw_timestamp is None:
        return None
    return datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00")).date()


def _parse_datetime(raw_timestamp: str | None) -> datetime | None:
    if raw_timestamp is None:
        return None
    return datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00"))


def _transitive_closure_ordering(before: set[tuple[str, str]]) -> set[tuple[str, str]]:
    successors: dict[str, set[str]] = {}
    for event_a, event_b in before:
        successors.setdefault(event_a, set()).add(event_b)

    closed: set[tuple[str, str]] = set(before)
    for start in successors:
        visited: set[str] = set()
        stack = list(successors.get(start, set()))
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            closed.add((start, node))
            stack.extend(successors.get(node, set()))
    return closed


def _build_gold_event_dates(
    alignments: list[SyntheaEventAlignment],
) -> dict[str, date]:
    gold_dates: dict[str, date] = {}
    for alignment in alignments:
        if not alignment.source_codes:
            continue
        source_date = _parse_date(alignment.source_codes[0].first_timestamp)
        if source_date is None:
            continue
        gold_dates[alignment.event_id] = source_date
    return gold_dates


def _build_gold_event_instants(
    alignments: list[SyntheaEventAlignment],
) -> dict[str, datetime]:
    gold_instants: dict[str, datetime] = {}
    for alignment in alignments:
        if not alignment.source_codes:
            continue
        source_instant = _parse_datetime(alignment.source_codes[0].first_timestamp)
        if source_instant is None:
            continue
        gold_instants[alignment.event_id] = source_instant
    return gold_instants


def _build_gold_temporal_pairs(
    gold_dates: dict[str, date],
) -> tuple[set[tuple[str, str]], set[frozenset[str]]]:
    ordered: set[tuple[str, str]] = set()
    same_day: set[frozenset[str]] = set()
    event_ids = sorted(gold_dates)
    for idx, event_a in enumerate(event_ids):
        date_a = gold_dates[event_a]
        for event_b in event_ids[idx + 1 :]:
            date_b = gold_dates[event_b]
            if date_a == date_b:
                same_day.add(frozenset({event_a, event_b}))
            elif date_a < date_b:
                ordered.add((event_a, event_b))
            else:
                ordered.add((event_b, event_a))
    return ordered, same_day


def _build_gold_graph_pairwise_ordering_pairs(
    gold_instants: dict[str, datetime],
) -> set[tuple[str, str]]:
    ordered: set[tuple[str, str]] = set()
    event_ids = sorted(gold_instants)
    for idx, event_a in enumerate(event_ids):
        instant_a = gold_instants[event_a]
        for event_b in event_ids[idx + 1 :]:
            instant_b = gold_instants[event_b]
            if instant_a < instant_b:
                ordered.add((event_a, event_b))
            elif instant_b < instant_a:
                ordered.add((event_b, event_a))
    return ordered


def _build_gold_graph_backbone_ordering_groups(
    gold_instants: dict[str, datetime],
) -> list[tuple[set[str], set[str]]]:
    event_ids_by_instant: dict[datetime, set[str]] = {}
    for event_id, instant in gold_instants.items():
        event_ids_by_instant.setdefault(instant, set()).add(event_id)
    ordered_groups = [event_ids for _, event_ids in sorted(event_ids_by_instant.items())]
    return [
        (ordered_groups[idx], ordered_groups[idx + 1]) for idx in range(len(ordered_groups) - 1)
    ]


def _build_predicted_date_pairs(
    temporal: TemporalResult,
    valid_event_ids: set[str],
) -> tuple[set[tuple[str, str]], set[frozenset[str]]]:
    predicted_ordered: set[tuple[str, str]] = set()
    predicted_same_day: set[frozenset[str]] = set()
    predicted_dates = {
        event.event_id: event.timestamp
        for event in temporal.events
        if event.event_id in valid_event_ids and event.timestamp is not None
    }
    predicted_event_ids = sorted(predicted_dates)
    for idx, event_a in enumerate(predicted_event_ids):
        date_a = predicted_dates[event_a]
        for event_b in predicted_event_ids[idx + 1 :]:
            date_b = predicted_dates[event_b]
            if date_a == date_b:
                predicted_same_day.add(frozenset({event_a, event_b}))
            elif date_a < date_b:
                predicted_ordered.add((event_a, event_b))
            else:
                predicted_ordered.add((event_b, event_a))

    return (
        _transitive_closure_ordering(predicted_ordered),
        predicted_same_day,
    )


def _build_predicted_graph_ordering_pairs(
    temporal: TemporalResult,
    valid_event_ids: set[str],
) -> tuple[set[tuple[str, str]], int, int]:
    predicted_ordered: set[tuple[str, str]] = set()
    order_relation_count = 0
    evaluated = 0
    for relation in temporal.timeline_relations:
        order_relation_count += 1
        if relation.event_a not in valid_event_ids or relation.event_b not in valid_event_ids:
            continue
        evaluated += 1
        if relation.relation == TimelineRelationType.before:
            predicted_ordered.add((relation.event_a, relation.event_b))
        else:
            predicted_ordered.add((relation.event_b, relation.event_a))

    groups_by_id = {group.group_id: group for group in temporal.groups}
    for relation in temporal.group_timeline_relations:
        order_relation_count += 1
        group_a = groups_by_id.get(relation.group_a)
        group_b = groups_by_id.get(relation.group_b)
        if group_a is None or group_b is None:
            continue
        if relation.relation == TimelineRelationType.before:
            earlier_group = group_a
            later_group = group_b
        else:
            earlier_group = group_b
            later_group = group_a
        valid_pair_count = 0
        for event_a in earlier_group.member_event_ids:
            if event_a not in valid_event_ids:
                continue
            for event_b in later_group.member_event_ids:
                if event_b in valid_event_ids and event_a != event_b:
                    predicted_ordered.add((event_a, event_b))
                    valid_pair_count += 1
        if valid_pair_count:
            evaluated += 1
    return (
        _transitive_closure_ordering(predicted_ordered),
        order_relation_count,
        evaluated,
    )


def score_temporal_against_synthea(
    *,
    note_path: Path,
    note_payload: dict[str, Any],
    extraction_evaluation: SyntheaNoteEvaluation,
    temporal: TemporalResult,
) -> SyntheaTemporalEvaluation:
    gold_dates = _build_gold_event_dates(extraction_evaluation.alignments)
    gold_instants = _build_gold_event_instants(extraction_evaluation.alignments)
    gold_ordering, gold_same_day = _build_gold_temporal_pairs(gold_dates)
    gold_graph_pairwise_ordering = _build_gold_graph_pairwise_ordering_pairs(gold_instants)
    gold_graph_backbone_ordering = _build_gold_graph_backbone_ordering_groups(gold_instants)
    predicted_ordering, predicted_same_day = _build_predicted_date_pairs(
        temporal,
        set(gold_dates),
    )
    (
        predicted_graph_ordering,
        predicted_order_relation_count,
        predicted_order_relation_evaluated_count,
    ) = _build_predicted_graph_ordering_pairs(temporal, set(gold_instants))

    ordering_consistent = 0
    ordering_contradicted = 0
    ordering_not_covered = 0
    for event_a, event_b in gold_ordering:
        if (event_a, event_b) in predicted_ordering:
            ordering_consistent += 1
        elif (event_b, event_a) in predicted_ordering:
            ordering_contradicted += 1
        else:
            ordering_not_covered += 1

    same_day_consistent = 0
    same_day_contradicted = 0
    same_day_not_covered = 0
    for pair in gold_same_day:
        event_a, event_b = tuple(pair)
        if pair in predicted_same_day:
            same_day_consistent += 1
        elif (event_a, event_b) in predicted_ordering or (event_b, event_a) in predicted_ordering:
            same_day_contradicted += 1
        else:
            same_day_not_covered += 1

    graph_backbone_ordering_consistent = 0
    graph_backbone_ordering_contradicted = 0
    graph_backbone_ordering_not_covered = 0
    for earlier_group, later_group in gold_graph_backbone_ordering:
        if any(
            (event_a, event_b) in predicted_graph_ordering
            for event_a in earlier_group
            for event_b in later_group
        ):
            graph_backbone_ordering_consistent += 1
        elif any(
            (event_b, event_a) in predicted_graph_ordering
            for event_a in earlier_group
            for event_b in later_group
        ):
            graph_backbone_ordering_contradicted += 1
        else:
            graph_backbone_ordering_not_covered += 1

    graph_pairwise_ordering_consistent = 0
    graph_pairwise_ordering_contradicted = 0
    graph_pairwise_ordering_not_covered = 0
    for event_a, event_b in gold_graph_pairwise_ordering:
        if (event_a, event_b) in predicted_graph_ordering:
            graph_pairwise_ordering_consistent += 1
        elif (event_b, event_a) in predicted_graph_ordering:
            graph_pairwise_ordering_contradicted += 1
        else:
            graph_pairwise_ordering_not_covered += 1

    groups_by_id = {group.group_id: group for group in temporal.groups}
    return SyntheaTemporalEvaluation(
        note_path=str(note_path),
        cohort=str(note_payload["cohort"]),
        patient_id=str(note_payload["patient_id"]),
        temporal_event_count=len(temporal.events),
        aligned_temporal_event_count=len(gold_dates),
        predicted_relation_count=len(temporal.timeline_relations)
        + len(temporal.group_timeline_relations),
        predicted_relation_evaluated_count=sum(
            relation.event_a in gold_dates and relation.event_b in gold_dates
            for relation in temporal.timeline_relations
        )
        + sum(
            any(
                event_id in gold_dates
                for event_id in groups_by_id[relation.group_a].member_event_ids
            )
            and any(
                event_id in gold_dates
                for event_id in groups_by_id[relation.group_b].member_event_ids
            )
            for relation in temporal.group_timeline_relations
            if relation.group_a in groups_by_id and relation.group_b in groups_by_id
        ),
        gold_ordering_pairs=len(gold_ordering),
        ordering_consistent=ordering_consistent,
        ordering_contradicted=ordering_contradicted,
        ordering_not_covered=ordering_not_covered,
        gold_same_day_pairs=len(gold_same_day),
        same_day_consistent=same_day_consistent,
        same_day_contradicted=same_day_contradicted,
        same_day_not_covered=same_day_not_covered,
        gold_graph_backbone_ordering_pairs=len(gold_graph_backbone_ordering),
        graph_backbone_ordering_consistent=graph_backbone_ordering_consistent,
        graph_backbone_ordering_contradicted=graph_backbone_ordering_contradicted,
        graph_backbone_ordering_not_covered=graph_backbone_ordering_not_covered,
        gold_graph_pairwise_ordering_pairs=len(gold_graph_pairwise_ordering),
        graph_pairwise_ordering_consistent=graph_pairwise_ordering_consistent,
        graph_pairwise_ordering_contradicted=graph_pairwise_ordering_contradicted,
        graph_pairwise_ordering_not_covered=graph_pairwise_ordering_not_covered,
        predicted_order_relation_count=predicted_order_relation_count,
        predicted_order_relation_evaluated_count=predicted_order_relation_evaluated_count,
    )


async def run_temporal_evaluation(
    note_path: Path, *, refresh: bool = False, rescore: bool = False
) -> SyntheaTemporalEvaluation:
    note_payload = read_json_object(note_path)
    episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
    note_text = get_note_text(note_payload)

    extraction = await run_or_load_extraction(
        note_path,
        note_text,
        refresh=False,
        rescore=True,
    )
    terminology_lookup = UmlsLookup()
    try:
        extraction_evaluation = score_extraction_against_trace(
            note_path=note_path,
            note_payload=note_payload,
            episode_artifact=episode_artifact,
            events=extraction.events,
            terminology_lookup=terminology_lookup,
        )
    finally:
        terminology_lookup.close()
    temporal = await run_or_load_temporal(
        note_path,
        note_text,
        extraction,
        refresh=refresh,
        rescore=rescore,
    )
    return score_temporal_against_synthea(
        note_path=note_path,
        note_payload=note_payload,
        extraction_evaluation=extraction_evaluation,
        temporal=temporal,
    )


def score_guideline_matching(
    *,
    note_path: Path,
    note_payload: dict[str, Any],
    assignments: list[GuidelineMatchAssignment],
    expected_guideline_ids: set[str],
) -> SyntheaMatchingEvaluation:
    cohort = str(note_payload["cohort"])

    assigned_event_ids = {assignment.event_id for assignment in assignments}
    assigned_guideline_ids = {assignment.guideline_id for assignment in assignments}
    expected_assignments = [
        assignment
        for assignment in assignments
        if assignment.guideline_id in expected_guideline_ids
    ]
    unexpected_assignments = [
        assignment
        for assignment in assignments
        if assignment.guideline_id not in expected_guideline_ids
    ]

    return SyntheaMatchingEvaluation(
        note_path=str(note_path),
        cohort=cohort,
        patient_id=str(note_payload["patient_id"]),
        expected_guideline_ids=sorted(expected_guideline_ids),
        assignment_count=len(assignments),
        assigned_event_count=len(assigned_event_ids),
        expected_assignment_count=len(expected_assignments),
        unexpected_assignment_count=len(unexpected_assignments),
        expected_guideline_ids_found=sorted(assigned_guideline_ids & expected_guideline_ids),
        unexpected_guideline_ids_found=sorted(assigned_guideline_ids - expected_guideline_ids),
        assignments=assignments,
    )


async def run_matching_evaluation(
    note_path: Path,
    *,
    expected_guideline_ids: set[str],
    refresh: bool = False,
    rescore: bool = False,
) -> SyntheaMatchingEvaluation:
    note_payload = read_json_object(note_path)
    note_text = get_note_text(note_payload)
    extraction = await run_or_load_extraction(
        note_path,
        note_text,
        refresh=False,
        rescore=True,
    )
    temporal = load_temporal_cache(temporal_cache_path(note_path)) or TemporalResult(
        events=[],
        timeline_relations=[],
        document_date=None,
    )
    assignments = await run_or_load_matching(
        note_path,
        note_text,
        extraction,
        temporal,
        refresh=refresh,
        rescore=rescore,
    )
    return score_guideline_matching(
        note_path=note_path,
        note_payload=note_payload,
        assignments=assignments,
        expected_guideline_ids=expected_guideline_ids,
    )
