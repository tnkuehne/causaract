"""Evaluate deterministic E3C temporal baselines on cached extractions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from causaract.evaluation.ground_truth import parse_xmi
from causaract.evaluation.scorer import score
from causaract.models import (
    ClinicalEvent,
    ExtractionResult,
    ProcessResult,
    TemporalEvent,
    TemporalResult,
    TimelineRelation,
    TimelineRelationType,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate document-order E3C temporal baseline on cached repeat outputs.",
    )
    parser.add_argument(
        "repeat_cache_dir",
        type=Path,
        help="E3C repeatability root containing */repeat_*.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path. Defaults to e3c_temporal_baselines.json in repeat_cache_dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repeat_paths = sorted(args.repeat_cache_dir.glob("*/repeat_*.json"))
    if not repeat_paths:
        raise FileNotFoundError(f"No E3C repeat JSON files found below {args.repeat_cache_dir}")
    cases = [_evaluate_repeat(path) for path in repeat_paths]
    payload = {
        "repeat_cache_dir": str(args.repeat_cache_dir),
        "case_count": len({case["case_id"] for case in cases}),
        "run_count": len(cases),
        "baselines": {
            "document_order": _summarize_baseline(cases),
        },
        "cases": cases,
    }
    output_path = args.output or args.repeat_cache_dir / "e3c_temporal_baselines.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["baselines"], indent=2))
    print(output_path)


def _evaluate_repeat(path: Path) -> dict[str, Any]:
    repeat = _read_json(path)
    doc = parse_xmi(Path(str(repeat["xmi_path"])))
    extraction = ExtractionResult.model_validate(repeat["extraction"])
    temporal = _document_order_temporal(doc.sofa_string, extraction.events)
    result = score(
        ProcessResult(extraction=extraction, temporal=temporal, source_text=doc.sofa_string),
        doc,
    )
    temporal_scores = result.temporal_scores
    correct = temporal_scores.ordering_consistent + temporal_scores.cotemporal_consistent
    wrong = temporal_scores.ordering_contradicted + temporal_scores.cotemporal_contradicted
    gold = temporal_scores.gold_ordering_pairs + temporal_scores.gold_cotemporal_pairs
    precision, recall, f1 = _precision_recall_f1(correct, wrong, gold)
    return {
        "repeat_path": str(path),
        "case_id": str(repeat["case_id"]),
        "repeat_index": int(repeat["repeat_index"]),
        "document_order": {
            "combined_temporal_consistent": correct,
            "combined_temporal_contradicted": wrong,
            "combined_temporal_not_covered": gold - correct,
            "combined_temporal_gold": gold,
            "combined_temporal_precision": precision,
            "combined_temporal_recall": recall,
            "combined_temporal_f1": f1,
            "ordering_consistent": temporal_scores.ordering_consistent,
            "ordering_contradicted": temporal_scores.ordering_contradicted,
            "ordering_not_covered": temporal_scores.ordering_not_covered,
            "gold_ordering_pairs": temporal_scores.gold_ordering_pairs,
            "cotemporal_consistent": temporal_scores.cotemporal_consistent,
            "cotemporal_contradicted": temporal_scores.cotemporal_contradicted,
            "cotemporal_not_covered": temporal_scores.cotemporal_not_covered,
            "gold_cotemporal_pairs": temporal_scores.gold_cotemporal_pairs,
        },
    }


def _document_order_temporal(note_text: str, events: list[ClinicalEvent]) -> TemporalResult:
    ordered_events = _events_in_document_order(note_text, events)
    return TemporalResult(
        events=[TemporalEvent(event_id=event.event_id, timestamp=None) for event in events],
        timeline_relations=[
            TimelineRelation(
                event_a=event_a.event_id,
                event_b=event_b.event_id,
                relation=TimelineRelationType.before,
            )
            for event_a, event_b in zip(ordered_events, ordered_events[1:], strict=False)
        ],
    )


def _events_in_document_order(note_text: str, events: list[ClinicalEvent]) -> list[ClinicalEvent]:
    lowered = note_text.casefold()

    def position(event: ClinicalEvent) -> int:
        exact_position = note_text.find(event.text_span)
        if exact_position >= 0:
            return exact_position
        return lowered.find(event.text_span.casefold())

    return sorted(events, key=lambda event: position(event) if position(event) >= 0 else 10**9)


def _summarize_baseline(cases: list[dict[str, Any]]) -> dict[str, float | int]:
    rows = [case["document_order"] for case in cases]
    correct = sum(int(row["combined_temporal_consistent"]) for row in rows)
    wrong = sum(int(row["combined_temporal_contradicted"]) for row in rows)
    gold = sum(int(row["combined_temporal_gold"]) for row in rows)
    precision, recall, f1 = _precision_recall_f1(correct, wrong, gold)
    return {
        "run_count": len(rows),
        "case_count": len({case["case_id"] for case in cases}),
        "combined_temporal_consistent": correct,
        "combined_temporal_contradicted": wrong,
        "combined_temporal_not_covered": sum(
            int(row["combined_temporal_not_covered"]) for row in rows
        ),
        "combined_temporal_gold": gold,
        "combined_temporal_precision": precision,
        "combined_temporal_recall": recall,
        "combined_temporal_f1": f1,
    }


def _precision_recall_f1(correct: int, wrong: int, gold: int) -> tuple[float, float, float]:
    precision = correct / (correct + wrong) if correct + wrong else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


if __name__ == "__main__":
    main()
