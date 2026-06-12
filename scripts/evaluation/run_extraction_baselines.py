"""Evaluate deterministic event extraction baselines."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from causaract.evaluation.ground_truth import parse_xmi
from causaract.evaluation.scorer import score
from causaract.evaluation.synthea import (
    build_item_map,
    get_note_text,
    read_json_object,
    score_extraction_against_trace,
)
from causaract.extraction.baselines import (
    sentence_segmentation_baseline,
    terminology_mention_baseline,
)
from causaract.models import ExtractionResult, ProcessResult, TemporalResult
from causaract.umls.repository import UmlsLookup

BaselineFn = Callable[[str], ExtractionResult]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic sentence-segmentation and terminology event baselines.",
    )
    parser.add_argument(
        "--synthea-root",
        type=Path,
        default=Path("data/eval_cache/final_repeatability_3x/synthea"),
        help="Synthea repeatability root containing cached repeat_00.json files.",
    )
    parser.add_argument(
        "--e3c-root",
        type=Path,
        default=Path("data/eval_cache/final_repeatability_3x/e3c"),
        help="E3C repeatability root containing cached repeat_00.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_cache/extraction_baselines.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--skip-synthea",
        action="store_true",
        help="Do not score the Synthea extraction baselines.",
    )
    parser.add_argument(
        "--skip-e3c",
        action="store_true",
        help="Do not score the E3C extraction baselines.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.skip_synthea and args.skip_e3c:
        raise ValueError("At least one of Synthea or E3C must be scored.")
    baselines: dict[str, BaselineFn] = {
        "sentence_segmentation": sentence_segmentation_baseline,
        "terminology_mentions": terminology_mention_baseline,
    }
    payload = _read_json(args.output) if args.output.exists() else {}
    lookup = UmlsLookup()
    try:
        if not args.skip_synthea:
            payload["synthea"] = _score_synthea(args.synthea_root, baselines, lookup)
        if not args.skip_e3c:
            payload["e3c"] = _score_e3c(args.e3c_root, baselines, lookup)
    finally:
        lookup.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)
    print(json.dumps({track: data["summary"] for track, data in payload.items()}, indent=2))


def _score_synthea(
    root: Path,
    baselines: dict[str, BaselineFn],
    lookup: UmlsLookup,
) -> dict[str, Any]:
    rows_by_baseline: dict[str, list[dict[str, Any]]] = {name: [] for name in baselines}
    repeat_paths = sorted(root.glob("*/*/repeat_00.json"))
    if not repeat_paths:
        raise FileNotFoundError(f"No Synthea repeat_00.json files found under {root}")

    for repeat_path in repeat_paths:
        repeat = _read_json(repeat_path)
        note_path = Path(str(repeat["note_path"]))
        note_payload = read_json_object(note_path)
        episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
        note_text = get_note_text(note_payload)
        item_map = build_item_map(episode_artifact)
        target_count = sum(item.item_role == "target" for item in item_map.values())
        context_count = sum(item.item_role == "context" for item in item_map.values())
        gold_count = target_count + context_count

        for name, baseline in baselines.items():
            extraction = baseline(note_text)
            evaluation = score_extraction_against_trace(
                note_path=note_path,
                note_payload=note_payload,
                episode_artifact=episode_artifact,
                events=extraction.events,
                terminology_lookup=lookup,
            )
            true_positives = len(
                {
                    alignment.source_item_id
                    for alignment in evaluation.alignments
                    if alignment.source_item_id is not None
                }
            )
            rows_by_baseline[name].append(
                {
                    "case_id": str(repeat["case_id"]),
                    "cohort": str(repeat["cohort"]),
                    "predicted_event_count": len(extraction.events),
                    "gold_event_count": gold_count,
                    "true_positives": true_positives,
                    "false_positives": len(extraction.events) - true_positives,
                    "false_negatives": gold_count - true_positives,
                    "precision": _rate(true_positives, len(extraction.events)),
                    "recall": _rate(true_positives, gold_count),
                    "f1": _f1(
                        _rate(true_positives, len(extraction.events)),
                        _rate(true_positives, gold_count),
                    ),
                    "target_coverage": evaluation.target_coverage,
                    "context_coverage": evaluation.context_coverage,
                    "terminology_total_count": evaluation.terminology_total_count,
                    "terminology_exact_count": evaluation.terminology_exact_count,
                    "terminology_hierarchy_related_count": (
                        evaluation.terminology_hierarchy_related_count
                    ),
                    "terminology_associative_related_count": (
                        evaluation.terminology_associative_related_count
                    ),
                    "terminology_exact_rate": evaluation.terminology_accuracy_exact,
                    "terminology_exact_or_hierarchy_rate": (
                        evaluation.terminology_accuracy_exact_or_related
                    ),
                    "terminology_exact_or_any_related_rate": (
                        evaluation.terminology_accuracy_exact_or_any_related
                    ),
                }
            )

    return {
        "case_count": len(repeat_paths),
        "summary": {name: _summarize_rows(rows) for name, rows in rows_by_baseline.items()},
        "cases": rows_by_baseline,
    }


def _score_e3c(
    root: Path,
    baselines: dict[str, BaselineFn],
    lookup: UmlsLookup,
) -> dict[str, Any]:
    rows_by_baseline: dict[str, list[dict[str, Any]]] = {name: [] for name in baselines}
    repeat_paths = sorted(root.glob("*/repeat_00.json"))
    if not repeat_paths:
        raise FileNotFoundError(f"No E3C repeat_00.json files found under {root}")

    for repeat_path in repeat_paths:
        repeat = _read_json(repeat_path)
        doc = parse_xmi(Path(str(repeat["xmi_path"])))
        for name, baseline in baselines.items():
            extraction = baseline(doc.sofa_string)
            result = score(
                ProcessResult(
                    extraction=extraction,
                    temporal=TemporalResult(events=[], timeline_relations=[]),
                    source_text=doc.sofa_string,
                ),
                doc,
                hierarchy=lookup,
            )
            event_scores = result.event_scores
            rows_by_baseline[name].append(
                {
                    "case_id": str(repeat["case_id"]),
                    "predicted_event_count": len(extraction.events),
                    "gold_event_count": len(doc.events),
                    "true_positives": event_scores.true_positives,
                    "false_positives": event_scores.false_positives,
                    "false_negatives": event_scores.false_negatives,
                    "precision": event_scores.precision,
                    "recall": event_scores.recall,
                    "f1": event_scores.f1,
                    "terminology_total_count": event_scores.cui_total,
                    "terminology_exact_count": event_scores.cui_correct,
                    "terminology_hierarchy_related_count": event_scores.cui_related,
                    "terminology_associative_related_count": 0,
                    "terminology_exact_rate": event_scores.cui_accuracy,
                    "terminology_exact_or_hierarchy_rate": event_scores.cui_relaxed_accuracy,
                    "terminology_exact_or_any_related_rate": event_scores.cui_relaxed_accuracy,
                }
            )

    return {
        "case_count": len(repeat_paths),
        "summary": {name: _summarize_rows(rows) for name, rows in rows_by_baseline.items()},
        "cases": rows_by_baseline,
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_positives = _sum_int(rows, "true_positives")
    false_positives = _sum_int(rows, "false_positives")
    false_negatives = _sum_int(rows, "false_negatives")
    precision = _rate(true_positives, true_positives + false_positives)
    recall = _rate(true_positives, true_positives + false_negatives)
    summary = {
        "case_count": len(rows),
        "predicted_event_count": _sum_int(rows, "predicted_event_count"),
        "gold_event_count": _sum_int(rows, "gold_event_count"),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
    }
    if rows and "terminology_total_count" in rows[0]:
        terminology_total = _sum_int(rows, "terminology_total_count")
        terminology_exact = _sum_int(rows, "terminology_exact_count")
        terminology_hierarchy = _sum_int(rows, "terminology_hierarchy_related_count")
        terminology_associative = _sum_int(rows, "terminology_associative_related_count")
        summary.update(
            {
                "terminology_total_count": terminology_total,
                "terminology_exact_count": terminology_exact,
                "terminology_hierarchy_related_count": terminology_hierarchy,
                "terminology_associative_related_count": terminology_associative,
                "terminology_exact_rate": _rate(terminology_exact, terminology_total),
                "terminology_exact_or_hierarchy_rate": _rate(
                    terminology_exact + terminology_hierarchy,
                    terminology_total,
                ),
                "terminology_exact_or_any_related_rate": _rate(
                    terminology_exact + terminology_hierarchy + terminology_associative,
                    terminology_total,
                ),
            }
        )
    return summary


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row[key]) for row in rows)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


if __name__ == "__main__":
    main()
