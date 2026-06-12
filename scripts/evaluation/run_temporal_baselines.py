"""Evaluate simple non-agentic temporal baselines on cached Synthea extractions."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from causaract.evaluation.synthea import (
    get_note_text,
    read_json_object,
    score_extraction_against_trace,
    score_temporal_against_synthea,
)
from causaract.models import (
    ClinicalEvent,
    ExtractionResult,
    TemporalEvent,
    TemporalResult,
    TimelineRelation,
    TimelineRelationType,
)
from causaract.umls.repository import UmlsLookup

_ISO_DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate document-order and nearest-date temporal baselines."
    )
    parser.add_argument(
        "repeat_cache_dir",
        type=Path,
        help="Directory containing Synthea repeat_*.json files from run_repeatability_probe.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path. Defaults to temporal_baselines.json in repeat_cache_dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repeat_paths = sorted(args.repeat_cache_dir.glob("*/*/repeat_*.json"))
    if not repeat_paths:
        raise FileNotFoundError(f"No repeat JSON files found below {args.repeat_cache_dir}")

    lookup = UmlsLookup()
    try:
        cases = [_evaluate_repeat(path, lookup=lookup) for path in repeat_paths]
    finally:
        lookup.close()

    payload = {
        "repeat_cache_dir": str(args.repeat_cache_dir),
        "case_count": len(cases),
        "baselines": {
            "document_order": _summarize_baseline(cases, "document_order"),
            "nearest_explicit_date": _summarize_baseline(cases, "nearest_explicit_date"),
        },
        "cases": cases,
    }
    output_path = args.output or args.repeat_cache_dir / "temporal_baselines.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["baselines"], indent=2))
    print(output_path)


def _evaluate_repeat(path: Path, *, lookup: UmlsLookup) -> dict[str, Any]:
    repeat = read_json_object(path)
    note_path = Path(str(repeat["note_path"]))
    note_payload = read_json_object(note_path)
    episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
    note_text = get_note_text(note_payload)
    extraction = ExtractionResult.model_validate(repeat["extraction"])
    extraction_eval = score_extraction_against_trace(
        note_path=note_path,
        note_payload=note_payload,
        episode_artifact=episode_artifact,
        events=extraction.events,
        terminology_lookup=lookup,
    )
    document_order = _score_baseline(
        note_path=note_path,
        note_payload=note_payload,
        extraction_eval=extraction_eval,
        temporal=_document_order_temporal(note_text, extraction.events),
    )
    nearest_date = _score_baseline(
        note_path=note_path,
        note_payload=note_payload,
        extraction_eval=extraction_eval,
        temporal=_nearest_explicit_date_temporal(note_text, extraction.events),
    )
    return {
        "case_id": repeat["case_id"],
        "cohort": repeat["cohort"],
        "repeat_path": str(path),
        "event_count": len(extraction.events),
        "target_coverage": repeat["extraction_eval"]["target_coverage"],
        "document_order": document_order,
        "nearest_explicit_date": nearest_date,
    }


def _score_baseline(
    *,
    note_path: Path,
    note_payload: dict[str, Any],
    extraction_eval: Any,
    temporal: TemporalResult,
) -> dict[str, Any]:
    evaluation = score_temporal_against_synthea(
        note_path=note_path,
        note_payload=note_payload,
        extraction_evaluation=extraction_eval,
        temporal=temporal,
    )
    payload = asdict(evaluation)
    payload["ordering_accuracy"] = evaluation.ordering_accuracy
    payload["ordering_coverage"] = evaluation.ordering_coverage
    payload["same_day_accuracy"] = evaluation.same_day_accuracy
    payload["same_day_coverage"] = evaluation.same_day_coverage
    payload["graph_backbone_ordering_accuracy"] = evaluation.graph_backbone_ordering_accuracy
    payload["graph_backbone_ordering_coverage"] = evaluation.graph_backbone_ordering_coverage
    payload["graph_pairwise_ordering_accuracy"] = evaluation.graph_pairwise_ordering_accuracy
    payload["graph_pairwise_ordering_coverage"] = evaluation.graph_pairwise_ordering_coverage
    return payload


def _document_order_temporal(note_text: str, events: list[ClinicalEvent]) -> TemporalResult:
    ordered_events = _events_in_document_order(note_text, events)
    relations = [
        TimelineRelation(
            event_a=event_a.event_id,
            event_b=event_b.event_id,
            relation=TimelineRelationType.before,
        )
        for event_a, event_b in zip(ordered_events, ordered_events[1:], strict=False)
    ]
    return TemporalResult(
        events=[TemporalEvent(event_id=event.event_id) for event in events],
        timeline_relations=relations,
    )


def _nearest_explicit_date_temporal(note_text: str, events: list[ClinicalEvent]) -> TemporalResult:
    date_mentions = _date_mentions(note_text)
    if not date_mentions:
        return TemporalResult(
            events=[TemporalEvent(event_id=event.event_id) for event in events],
            timeline_relations=[],
        )
    temporal_events: list[TemporalEvent] = []
    for event in events:
        event_center = _event_center(note_text, event)
        nearest_date = min(date_mentions, key=lambda mention: abs(mention[0] - event_center))[1]
        temporal_events.append(TemporalEvent(event_id=event.event_id, timestamp=nearest_date))
    return TemporalResult(events=temporal_events, timeline_relations=[])


def _events_in_document_order(note_text: str, events: list[ClinicalEvent]) -> list[ClinicalEvent]:
    offsets = _resolve_offsets_in_order([event.text_span for event in events], note_text)
    return [
        event
        for _, event in sorted(
            zip(offsets, events, strict=True),
            key=lambda item: (
                item[0][0] if item[0] is not None else len(note_text),
                item[1].event_id,
            ),
        )
    ]


def _event_center(note_text: str, event: ClinicalEvent) -> int:
    offsets = _find_span_offsets(event.text_span, note_text)
    if offsets is None:
        return len(note_text) // 2
    return (offsets[0] + offsets[1]) // 2


def _date_mentions(note_text: str) -> list[tuple[int, date]]:
    mentions: list[tuple[int, date]] = []
    for match in _ISO_DATE_PATTERN.finditer(note_text):
        mentions.append((match.start(), datetime.fromisoformat(match.group(0)).date()))
    return mentions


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
    text_spans: Iterable[str], note_text: str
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


def _summarize_baseline(cases: list[dict[str, Any]], baseline_name: str) -> dict[str, float | int]:
    rows = [case[baseline_name] for case in cases]
    return {
        "case_count": len(rows),
        "ordering_accuracy_mean": mean(row["ordering_accuracy"] for row in rows),
        "ordering_coverage_mean": mean(row["ordering_coverage"] for row in rows),
        "same_day_accuracy_mean": mean(row["same_day_accuracy"] for row in rows),
        "same_day_coverage_mean": mean(row["same_day_coverage"] for row in rows),
        "graph_backbone_ordering_accuracy_mean": mean(
            row["graph_backbone_ordering_accuracy"] for row in rows
        ),
        "graph_backbone_ordering_coverage_mean": mean(
            row["graph_backbone_ordering_coverage"] for row in rows
        ),
        "graph_pairwise_ordering_accuracy_mean": mean(
            row["graph_pairwise_ordering_accuracy"] for row in rows
        ),
        "graph_pairwise_ordering_coverage_mean": mean(
            row["graph_pairwise_ordering_coverage"] for row in rows
        ),
        "ordering_consistent": sum(row["ordering_consistent"] for row in rows),
        "ordering_contradicted": sum(row["ordering_contradicted"] for row in rows),
        "ordering_not_covered": sum(row["ordering_not_covered"] for row in rows),
        "same_day_consistent": sum(row["same_day_consistent"] for row in rows),
        "same_day_contradicted": sum(row["same_day_contradicted"] for row in rows),
        "same_day_not_covered": sum(row["same_day_not_covered"] for row in rows),
        "graph_backbone_ordering_consistent": sum(
            row["graph_backbone_ordering_consistent"] for row in rows
        ),
        "graph_backbone_ordering_contradicted": sum(
            row["graph_backbone_ordering_contradicted"] for row in rows
        ),
        "graph_backbone_ordering_not_covered": sum(
            row["graph_backbone_ordering_not_covered"] for row in rows
        ),
        "graph_pairwise_ordering_consistent": sum(
            row["graph_pairwise_ordering_consistent"] for row in rows
        ),
        "graph_pairwise_ordering_contradicted": sum(
            row["graph_pairwise_ordering_contradicted"] for row in rows
        ),
        "graph_pairwise_ordering_not_covered": sum(
            row["graph_pairwise_ordering_not_covered"] for row in rows
        ),
    }


if __name__ == "__main__":
    main()
