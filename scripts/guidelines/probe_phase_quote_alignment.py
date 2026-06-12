"""Probe phase-level quote alignment without modifying benchmark artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from causaract.guideline_cases.models import GuidelineDerivedCaseArtifact
from causaract.guideline_parsing.models import GuidelineSummary
from causaract.models import ClinicalEvent
from causaract.note_trace_alignment import NoteTraceSpan, align_events_to_trace_spans
from causaract.source_quotes import (
    best_quote_containment_coverage,
    best_quote_iou,
    closest_quote_distance,
    has_exact_quote_match,
    resolve_source_quotes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare generated-event source quotes with assigned parsed-phase source quotes. "
            "The script reads artifacts and prints a report; it writes only when --output is set."
        ),
    )
    parser.add_argument(
        "case_artifact",
        type=Path,
        help="Path to guideline-derived case_artifact.json.",
    )
    parser.add_argument(
        "pipeline_result",
        type=Path,
        help="Path to pipeline_result.json containing phase assignments.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
        help="Directory containing original guideline markdown files.",
    )
    parser.add_argument(
        "--markdown-suffix",
        default=".md",
        help="Filename suffix for guideline markdown files.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Directory containing parsed guideline JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON probe report.",
    )
    parser.add_argument(
        "--use-legacy-excerpts",
        action="store_true",
        help=(
            "Use old source_excerpt fields as single quotes when source_quotes is empty. "
            "This is only for inspecting old artifacts."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(
        case_artifact_path=args.case_artifact,
        pipeline_result_path=args.pipeline_result,
        markdown_dir=args.markdown_dir,
        markdown_suffix=str(args.markdown_suffix),
        parsed_dir=args.parsed_dir,
        use_legacy_excerpts=bool(args.use_legacy_excerpts),
    )
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


def build_report(
    *,
    case_artifact_path: Path,
    pipeline_result_path: Path,
    markdown_dir: Path,
    markdown_suffix: str = ".md",
    parsed_dir: Path,
    use_legacy_excerpts: bool = False,
) -> dict[str, Any]:
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(case_artifact_path.read_text())
    result = _read_json(pipeline_result_path)
    guideline_id = artifact.trajectory.originating_guideline_id
    markdown = (markdown_dir / f"{guideline_id}{markdown_suffix}").read_text()
    parsed = GuidelineSummary.model_validate_json(
        (parsed_dir / f"{guideline_id}.parsed.json").read_text()
    )

    generated_event_by_id = {event.event_id: event for event in artifact.trajectory.events}
    generated_links = {
        alignment.event_id: alignment
        for alignment in align_events_to_trace_spans(
            [ClinicalEvent.model_validate(event) for event in result["extraction"]["events"]],
            note_text=artifact.note.note_text,
            trace_spans=[
                NoteTraceSpan(
                    source_id=span.source_event_id,
                    text_span=span.text_span,
                )
                for span in artifact.note.event_spans
            ],
        )
    }

    rows: list[dict[str, Any]] = []
    for assignment in result["assignments"]:
        if str(assignment["guideline_id"]) != guideline_id:
            continue
        phase_index = assignment.get("phase_index")
        if phase_index is None:
            continue
        if not isinstance(phase_index, int) or phase_index < 0 or phase_index >= len(parsed.phases):
            continue

        extracted_event_id = str(assignment["event_id"])
        generated_link = generated_links.get(extracted_event_id)
        generated_quotes: list[str] = []
        if generated_link is not None and generated_link.source_id is not None:
            generated_event = generated_event_by_id[generated_link.source_id]
            generated_quotes = _event_quotes(
                generated_event.evidence.source_quotes,
                legacy_excerpt=generated_event.evidence.source_excerpt,
                use_legacy_excerpts=use_legacy_excerpts,
            )

        phase = parsed.phases[phase_index]
        phase_quotes = phase.source_quotes
        phase_with_event_quotes = [
            *phase.source_quotes,
            *(quote for event in phase.expected_events for quote in event.source_quotes),
        ]

        rows.append(
            _alignment_row(
                markdown=markdown,
                extracted_event_id=extracted_event_id,
                generated_event_id=(
                    generated_link.source_id if generated_link is not None else None
                ),
                generated_overlap_chars=(
                    generated_link.overlap_chars if generated_link is not None else 0
                ),
                phase_index=phase_index,
                phase_name=phase.name,
                generated_quotes=generated_quotes,
                phase_quotes=phase_quotes,
                phase_with_event_quotes=phase_with_event_quotes,
            )
        )

    return {
        "case_artifact": str(case_artifact_path),
        "pipeline_result": str(pipeline_result_path),
        "originating_guideline_id": guideline_id,
        "summary": _summary(rows),
        "rows": rows,
    }


def _event_quotes(
    source_quotes: list[str],
    *,
    legacy_excerpt: str | None,
    use_legacy_excerpts: bool,
) -> list[str]:
    if source_quotes:
        return source_quotes
    if use_legacy_excerpts and legacy_excerpt:
        return [legacy_excerpt]
    return []


def _alignment_row(
    *,
    markdown: str,
    extracted_event_id: str,
    generated_event_id: str | None,
    generated_overlap_chars: int,
    phase_index: int,
    phase_name: str,
    generated_quotes: list[str],
    phase_quotes: list[str],
    phase_with_event_quotes: list[str],
) -> dict[str, Any]:
    resolved_generated = resolve_source_quotes(markdown, generated_quotes)
    resolved_phase = resolve_source_quotes(markdown, phase_quotes)
    resolved_phase_with_events = resolve_source_quotes(markdown, phase_with_event_quotes)
    phase_distance = closest_quote_distance(resolved_generated, resolved_phase)
    phase_with_events_distance = closest_quote_distance(
        resolved_generated,
        resolved_phase_with_events,
    )
    phase_iou = best_quote_iou(resolved_generated, resolved_phase)
    phase_with_events_iou = best_quote_iou(resolved_generated, resolved_phase_with_events)
    phase_containment = best_quote_containment_coverage(resolved_generated, resolved_phase)
    phase_with_events_containment = best_quote_containment_coverage(
        resolved_generated,
        resolved_phase_with_events,
    )

    return {
        "extracted_event_id": extracted_event_id,
        "generated_event_id": generated_event_id,
        "generated_event_note_overlap_chars": generated_overlap_chars,
        "phase_index": phase_index,
        "phase_name": phase_name,
        "generated_quote_count": len(generated_quotes),
        "phase_quote_count": len(phase_quotes),
        "phase_with_expected_event_quote_count": len(phase_with_event_quotes),
        "generated_valid_quote_count": sum(quote.is_valid for quote in resolved_generated),
        "phase_valid_quote_count": sum(quote.is_valid for quote in resolved_phase),
        "phase_with_expected_event_valid_quote_count": sum(
            quote.is_valid for quote in resolved_phase_with_events
        ),
        "exact_phase_quote_match": has_exact_quote_match(generated_quotes, phase_quotes),
        "exact_phase_or_event_quote_match": has_exact_quote_match(
            generated_quotes,
            phase_with_event_quotes,
        ),
        "closest_phase_quote_distance_chars": phase_distance,
        "closest_phase_or_event_quote_distance_chars": phase_with_events_distance,
        "best_phase_quote_iou": phase_iou,
        "best_phase_or_event_quote_iou": phase_with_events_iou,
        "best_phase_quote_containment_coverage": phase_containment,
        "best_phase_or_event_quote_containment_coverage": phase_with_events_containment,
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    comparable_phase = [
        row
        for row in rows
        if row["generated_valid_quote_count"] > 0 and row["phase_valid_quote_count"] > 0
    ]
    comparable_phase_with_events = [
        row
        for row in rows
        if row["generated_valid_quote_count"] > 0
        and row["phase_with_expected_event_valid_quote_count"] > 0
    ]
    exact_phase = [row for row in rows if row["exact_phase_quote_match"]]
    exact_phase_with_events = [row for row in rows if row["exact_phase_or_event_quote_match"]]
    overlapping_phase = [
        row for row in comparable_phase if row["closest_phase_quote_distance_chars"] == 0
    ]
    overlapping_phase_with_events = [
        row
        for row in comparable_phase_with_events
        if row["closest_phase_or_event_quote_distance_chars"] == 0
    ]
    distances = [
        row["closest_phase_or_event_quote_distance_chars"]
        for row in comparable_phase_with_events
        if row["closest_phase_or_event_quote_distance_chars"] is not None
    ]
    ious = [
        row["best_phase_or_event_quote_iou"]
        for row in comparable_phase_with_events
        if row["best_phase_or_event_quote_iou"] is not None
    ]
    containment_coverages = [
        row["best_phase_or_event_quote_containment_coverage"]
        for row in comparable_phase_with_events
        if row["best_phase_or_event_quote_containment_coverage"] is not None
    ]

    return {
        "origin_phase_assignment_count": len(rows),
        "mapped_generated_event_count": sum(row["generated_event_id"] is not None for row in rows),
        "comparable_phase_quote_count": len(comparable_phase),
        "comparable_phase_or_event_quote_count": len(comparable_phase_with_events),
        "mapped_generated_event_rate": _rate(
            sum(row["generated_event_id"] is not None for row in rows),
            len(rows),
        ),
        "comparable_phase_quote_rate": _rate(len(comparable_phase), len(rows)),
        "comparable_phase_or_event_quote_rate": _rate(
            len(comparable_phase_with_events),
            len(rows),
        ),
        "exact_phase_quote_match_count": len(exact_phase),
        "exact_phase_or_event_quote_match_count": len(exact_phase_with_events),
        "overlapping_phase_quote_match_count": len(overlapping_phase),
        "overlapping_phase_or_event_quote_match_count": len(overlapping_phase_with_events),
        "source_overlap_rate": _rate(
            len(overlapping_phase_with_events),
            len(comparable_phase_with_events),
        ),
        "source_containment_rate": _rate(
            sum(coverage == 1.0 for coverage in containment_coverages),
            len(containment_coverages),
        ),
        "median_phase_or_event_quote_containment_coverage": _median_float(containment_coverages),
        "median_phase_or_event_distance_chars": _median_int(distances),
        "p75_phase_or_event_distance_chars": _percentile_int(distances, percentile=0.75),
        "max_phase_or_event_distance_chars": max(distances) if distances else None,
        "median_phase_or_event_quote_iou": _median_float(ious),
    }


def _median_int(values: list[int]) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) // 2


def _median_float(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile_int(values: list[int], *, percentile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


if __name__ == "__main__":
    main()
