"""Render thesis-ready tables for Synthea evaluation results."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from causaract.evaluation.table_formatting import WinnerColumn, add_winner_bold

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_COHORT_ORDER = ("lung_cancer", "congestive_heart_failure")
_DISPLAY_NAMES = {
    "lung_cancer": "Lung cancer",
    "congestive_heart_failure": "Congestive heart failure",
    "overall": "Overall",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Synthea evaluation metrics as JSON, Markdown, and LaTeX.",
    )
    parser.add_argument(
        "--notes-root",
        type=Path,
        default=Path("data/synthea/generated_notes"),
        help="Root directory containing generated Synthea notes and evaluation JSON files.",
    )
    parser.add_argument(
        "--repeatability-root",
        type=Path,
        help=(
            "Root directory containing repeatability run JSON files. When provided, metrics are "
            "aggregated across repeated fixed-input runs instead of one canonical run per note."
        ),
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/synthea"),
        help="Directory for audit JSON/Markdown metric artifacts.",
    )
    parser.add_argument(
        "--tex-output-dir",
        type=Path,
        default=Path("thesis/generated/repeatability"),
        help="Directory for generated Synthea LaTeX table fragments.",
    )
    parser.add_argument(
        "--temporal-baselines",
        type=Path,
        help="Optional temporal baseline JSON for the aggregate temporal graph table.",
    )
    parser.add_argument(
        "--extraction-baselines",
        type=Path,
        help="Optional extraction baseline JSON for the aggregate extraction comparison table.",
    )
    parser.add_argument(
        "--extraction-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
        help="Optional extraction ablation repeatability root to add to the extraction table.",
    )
    parser.add_argument(
        "--temporal-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
        help="Optional temporal ablation repeatability root to add to the temporal table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    note_metrics = (
        _load_repeatability_metrics(args.repeatability_root)
        if args.repeatability_root is not None
        else _load_note_metrics(args.notes_root)
    )
    metrics = _build_metrics(note_metrics)
    extraction_ablations = _load_ablation_metrics(args.extraction_ablation)
    temporal_ablations = _load_ablation_metrics(args.temporal_ablation)
    context = _template_context(
        metrics,
        _load_temporal_baselines(args.temporal_baselines, args.repeatability_root),
        _load_extraction_baselines(args.extraction_baselines, args.repeatability_root),
        extraction_ablations,
        temporal_ablations,
    )

    args.data_output_dir.mkdir(parents=True, exist_ok=True)
    args.tex_output_dir.mkdir(parents=True, exist_ok=True)

    (args.data_output_dir / "synthea_eval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    (args.data_output_dir / "synthea_eval_metrics.md").write_text(
        _render_template("synthea_eval_metrics.md.j2", context) + "\n"
    )
    (args.tex_output_dir / "synthea_extraction_terminology.tex").write_text(
        _render_template("synthea_extraction_terminology.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "synthea_temporal.tex").write_text(
        _render_template("synthea_temporal.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "synthea_pool_matching.tex").write_text(
        _render_template("synthea_pool_matching.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "synthea_hierarchy_distance.tex").write_text(
        _render_template("synthea_hierarchy_distance.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "synthea_result_macros.tex").write_text(
        _render_template("synthea_result_macros.tex.j2", context) + "\n"
    )

    print(args.data_output_dir / "synthea_eval_metrics.json")
    print(args.data_output_dir / "synthea_eval_metrics.md")
    print(args.tex_output_dir / "synthea_extraction_terminology.tex")
    print(args.tex_output_dir / "synthea_temporal.tex")
    print(args.tex_output_dir / "synthea_pool_matching.tex")
    print(args.tex_output_dir / "synthea_hierarchy_distance.tex")
    print(args.tex_output_dir / "synthea_result_macros.tex")


def _load_note_metrics(notes_root: Path) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for note_path in sorted(notes_root.glob("*/*_note.json")):
        extraction_path = note_path.with_name(
            note_path.name.replace("_note.json", "_extraction_eval.json")
        )
        temporal_path = note_path.with_name(
            note_path.name.replace("_note.json", "_temporal_eval.json")
        )
        matching_path = note_path.with_name(
            note_path.name.replace("_note.json", "_matching_eval.json")
        )
        if not extraction_path.exists() or not temporal_path.exists() or not matching_path.exists():
            missing = [
                str(path)
                for path in (extraction_path, temporal_path, matching_path)
                if not path.exists()
            ]
            raise FileNotFoundError(f"Missing evaluation artifact(s) for {note_path}: {missing}")

        extraction = _read_json(extraction_path)
        temporal = _read_json(temporal_path)
        matching = _read_json(matching_path)
        metrics.append(_note_metrics(note_path, extraction, temporal, matching))
    return metrics


def _load_repeatability_metrics(repeatability_root: Path) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for repeat_path in sorted(repeatability_root.glob("*/*/repeat_*.json")):
        repeat = _read_json(repeat_path)
        extraction = repeat["extraction_eval"]
        temporal = repeat["temporal_eval"]
        matching = repeat["matching_eval"]
        if not isinstance(extraction, dict) or not isinstance(temporal, dict):
            raise TypeError(f"Invalid repeatability result in {repeat_path}")
        if not isinstance(matching, dict):
            matching = {
                "assignment_count": 0,
                "expected_assignment_count": 0,
                "unexpected_assignment_count": 0,
            }
        metrics.append(
            _note_metrics(
                Path(str(repeat["note_path"])),
                extraction,
                temporal,
                matching,
                temporal_result=repeat.get("temporal"),
                case_id=str(repeat["case_id"]),
                repeat_index=int(repeat["repeat_index"]),
                cache_source=str(repeat.get("cache_source", "repeatability")),
            )
        )
    return metrics


def _note_metrics(
    note_path: Path,
    extraction: dict[str, Any],
    temporal: dict[str, Any],
    matching: dict[str, Any],
    *,
    temporal_result: Any | None = None,
    case_id: str | None = None,
    repeat_index: int | None = None,
    cache_source: str | None = None,
) -> dict[str, Any]:
    terminology_exact = int(extraction["terminology_exact_count"])
    terminology_hierarchy = int(extraction["terminology_hierarchy_related_count"])
    terminology_associative = int(extraction["terminology_associative_related_count"])
    terminology_total = int(extraction["terminology_total_count"])
    assignment_count = int(matching["assignment_count"])
    expected_assignment_count = int(matching["expected_assignment_count"])
    unexpected_assignment_count = int(matching["unexpected_assignment_count"])
    predicted_event_count = int(extraction["extracted_event_count"])
    target_item_count = int(extraction["target_item_count"])
    context_item_count = int(extraction["context_item_count"])
    narrated_gold_count = target_item_count + context_item_count
    matched_narrated_item_count = len(
        {
            str(alignment["source_item_id"])
            for alignment in extraction["alignments"]
            if alignment.get("source_item_id") is not None
        }
    )
    event_precision = _rate(matched_narrated_item_count, predicted_event_count)
    event_recall = _rate(matched_narrated_item_count, narrated_gold_count)
    temporal_precision, temporal_recall, temporal_f1 = _precision_recall_f1(
        int(temporal["graph_pairwise_ordering_consistent"]),
        int(temporal["graph_pairwise_ordering_contradicted"]),
        int(temporal["gold_graph_pairwise_ordering_pairs"]),
    )
    date_accuracy, date_coverage, _ = _precision_recall_f1(
        int(temporal["ordering_consistent"]),
        int(temporal["ordering_contradicted"]),
        int(temporal["gold_ordering_pairs"]),
    )
    same_date_accuracy, same_date_coverage, _ = _precision_recall_f1(
        int(temporal["same_day_consistent"]),
        int(temporal["same_day_contradicted"]),
        int(temporal["gold_same_day_pairs"]),
    )
    temporal_structure = _temporal_structure(
        temporal_result if isinstance(temporal_result, dict) else None
    )

    hierarchy_distances = [
        int(alignment["hierarchy_distance"])
        for alignment in extraction["alignments"]
        if alignment["terminology_status"] == "hierarchy_related"
        and alignment.get("hierarchy_distance") is not None
    ]
    exact_or_hierarchy_distances = [
        0 if alignment["terminology_status"] == "exact" else int(alignment["hierarchy_distance"])
        for alignment in extraction["alignments"]
        if alignment["terminology_status"] in {"exact", "hierarchy_related"}
        and (
            alignment["terminology_status"] == "exact"
            or alignment.get("hierarchy_distance") is not None
        )
    ]

    return {
        "note_path": str(note_path),
        "case_id": case_id or note_path.name.removesuffix("_note.json"),
        "repeat_index": repeat_index,
        "cache_source": cache_source,
        "cohort": str(extraction["cohort"]),
        "event_true_positive": matched_narrated_item_count,
        "event_predicted": predicted_event_count,
        "event_gold": narrated_gold_count,
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": _f1(event_precision, event_recall),
        "target_covered": int(extraction["covered_target_item_count"]),
        "target_total": target_item_count,
        "event_coverage": _rate(int(extraction["covered_target_item_count"]), target_item_count),
        "terminology_total": terminology_total,
        "terminology_exact": terminology_exact,
        "terminology_hierarchy": terminology_hierarchy,
        "terminology_associative": terminology_associative,
        "terminology_exact_rate": _rate(terminology_exact, terminology_total),
        "terminology_hierarchy_rate": _rate(
            terminology_exact + terminology_hierarchy, terminology_total
        ),
        "terminology_any_related_rate": _rate(
            terminology_exact + terminology_hierarchy + terminology_associative,
            terminology_total,
        ),
        "temporal_consistent": int(temporal["graph_pairwise_ordering_consistent"]),
        "temporal_contradicted": int(temporal["graph_pairwise_ordering_contradicted"]),
        "temporal_gold": int(temporal["gold_graph_pairwise_ordering_pairs"]),
        "temporal_precision": temporal_precision,
        "temporal_recall": temporal_recall,
        "temporal_f1": temporal_f1,
        "date_consistent": int(temporal["ordering_consistent"]),
        "date_contradicted": int(temporal["ordering_contradicted"]),
        "date_gold": int(temporal["gold_ordering_pairs"]),
        "date_accuracy": date_accuracy,
        "date_coverage": date_coverage,
        "same_date_consistent": int(temporal["same_day_consistent"]),
        "same_date_contradicted": int(temporal["same_day_contradicted"]),
        "same_date_gold": int(temporal["gold_same_day_pairs"]),
        "same_date_accuracy": same_date_accuracy,
        "same_date_coverage": same_date_coverage,
        **temporal_structure,
        "assignment_count": assignment_count,
        "expected_assignment_count": expected_assignment_count,
        "unexpected_assignment_count": unexpected_assignment_count,
        "expected_assignment_rate": _rate(expected_assignment_count, assignment_count),
        "unexpected_assignment_rate": _rate(unexpected_assignment_count, assignment_count),
        "has_expected_pool": expected_assignment_count > 0,
        "has_unexpected_pool": unexpected_assignment_count > 0,
        "hierarchy_distances": hierarchy_distances,
        "exact_or_hierarchy_distances": exact_or_hierarchy_distances,
    }


def _build_metrics(note_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for note in note_metrics:
        by_cohort[str(note["cohort"])].append(note)

    return {
        "run_count": len(note_metrics),
        "case_count": len({str(note["case_id"]) for note in note_metrics}),
        "cohort_order": list(_COHORT_ORDER),
        "display_names": _DISPLAY_NAMES,
        "by_cohort": {
            cohort: _summarize_notes(by_cohort[cohort])
            for cohort in _COHORT_ORDER
            if cohort in by_cohort
        },
        "overall": _summarize_notes(note_metrics),
        "notes": note_metrics,
    }


def _summarize_notes(notes: list[dict[str, Any]]) -> dict[str, Any]:
    event_tp = _sum_int(notes, "event_true_positive")
    event_predicted = _sum_int(notes, "event_predicted")
    event_gold = _sum_int(notes, "event_gold")
    event_micro_precision = _rate(event_tp, event_predicted)
    event_micro_recall = _rate(event_tp, event_gold)
    target_covered = _sum_int(notes, "target_covered")
    target_total = _sum_int(notes, "target_total")
    term_exact = _sum_int(notes, "terminology_exact")
    term_hierarchy = _sum_int(notes, "terminology_hierarchy")
    term_associative = _sum_int(notes, "terminology_associative")
    term_total = _sum_int(notes, "terminology_total")
    temporal_consistent = _sum_int(notes, "temporal_consistent")
    temporal_contradicted = _sum_int(notes, "temporal_contradicted")
    temporal_gold = _sum_int(notes, "temporal_gold")
    date_consistent = _sum_int(notes, "date_consistent")
    date_contradicted = _sum_int(notes, "date_contradicted")
    date_gold = _sum_int(notes, "date_gold")
    same_date_consistent = _sum_int(notes, "same_date_consistent")
    same_date_contradicted = _sum_int(notes, "same_date_contradicted")
    same_date_gold = _sum_int(notes, "same_date_gold")
    assignments = _sum_int(notes, "assignment_count")
    expected_assignments = _sum_int(notes, "expected_assignment_count")
    unexpected_assignments = _sum_int(notes, "unexpected_assignment_count")
    hierarchy_distances = [distance for note in notes for distance in note["hierarchy_distances"]]
    exact_or_hierarchy_distances = [
        distance for note in notes for distance in note["exact_or_hierarchy_distances"]
    ]
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for note in notes:
        by_case[str(note["case_id"])].append(note)
    cases_with_expected_pool = sum(
        any(bool(note["has_expected_pool"]) for note in case_notes)
        for case_notes in by_case.values()
    )
    cases_with_unexpected_pool = sum(
        any(bool(note["has_unexpected_pool"]) for note in case_notes)
        for case_notes in by_case.values()
    )

    return {
        "note_count": len(notes),
        "case_count": len({str(note["case_id"]) for note in notes}),
        "event_precision": _rate_summary(
            event_tp, event_predicted, [float(note["event_precision"]) for note in notes]
        ),
        "event_recall": _rate_summary(
            event_tp, event_gold, [float(note["event_recall"]) for note in notes]
        ),
        "event_f1": _metric_summary(
            _f1(event_micro_precision, event_micro_recall),
            [float(note["event_f1"]) for note in notes],
        ),
        "event_coverage": _rate_summary(
            target_covered, target_total, [float(note["event_coverage"]) for note in notes]
        ),
        "terminology_exact": _rate_summary(
            term_exact, term_total, [float(note["terminology_exact_rate"]) for note in notes]
        ),
        "terminology_hierarchy": _rate_summary(
            term_exact + term_hierarchy,
            term_total,
            [float(note["terminology_hierarchy_rate"]) for note in notes],
        ),
        "terminology_any_related": _rate_summary(
            term_exact + term_hierarchy + term_associative,
            term_total,
            [float(note["terminology_any_related_rate"]) for note in notes],
        ),
        "temporal_precision": _rate_summary(
            temporal_consistent,
            temporal_consistent + temporal_contradicted,
            [float(note["temporal_precision"]) for note in notes],
        ),
        "temporal_recall": _rate_summary(
            temporal_consistent,
            temporal_gold,
            [float(note["temporal_recall"]) for note in notes],
        ),
        "temporal_f1": _metric_summary(
            _f1(
                _rate(temporal_consistent, temporal_consistent + temporal_contradicted),
                _rate(temporal_consistent, temporal_gold),
            ),
            [float(note["temporal_f1"]) for note in notes],
        ),
        "date_accuracy": _rate_summary(
            date_consistent,
            date_consistent + date_contradicted,
            [float(note["date_accuracy"]) for note in notes],
        ),
        "date_coverage": _rate_summary(
            date_consistent,
            date_gold,
            [float(note["date_coverage"]) for note in notes],
        ),
        "same_date_accuracy": _rate_summary(
            same_date_consistent,
            same_date_consistent + same_date_contradicted,
            [float(note["same_date_accuracy"]) for note in notes],
        ),
        "same_date_coverage": _rate_summary(
            same_date_consistent,
            same_date_gold,
            [float(note["same_date_coverage"]) for note in notes],
        ),
        "edges_per_event": _value_summary(_present_float_values(notes, "edges_per_event")),
        "components": _value_summary(_present_float_values(notes, "component_count")),
        "groups": _value_summary(_present_float_values(notes, "group_count")),
        "group_edges": _value_summary(_present_float_values(notes, "group_edge_count")),
        "expected_assignment": _rate_summary(
            expected_assignments,
            assignments,
            [float(note["expected_assignment_rate"]) for note in notes],
        ),
        "unexpected_assignment": _rate_summary(
            unexpected_assignments,
            assignments,
            [float(note["unexpected_assignment_rate"]) for note in notes],
        ),
        "notes_with_expected_pool": _count_summary(
            sum(bool(note["has_expected_pool"]) for note in notes), len(notes)
        ),
        "notes_with_unexpected_pool": _count_summary(
            sum(bool(note["has_unexpected_pool"]) for note in notes), len(notes)
        ),
        "cases_with_expected_pool": _count_summary(
            cases_with_expected_pool,
            len(by_case),
        ),
        "cases_with_unexpected_pool": _count_summary(
            cases_with_unexpected_pool,
            len(by_case),
        ),
        "hierarchy_only_distance": _distance_summary(hierarchy_distances),
        "exact_or_hierarchy_distance": _distance_summary(exact_or_hierarchy_distances),
    }


def _rate_summary(numerator: int, denominator: int, values: list[float]) -> dict[str, Any]:
    distribution = _distribution(values)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "micro_rate": _rate(numerator, denominator),
        **distribution,
    }


def _metric_summary(micro_value: float, values: list[float]) -> dict[str, Any]:
    return {"micro_rate": micro_value, **_distribution(values)}


def _value_summary(values: list[float]) -> dict[str, Any]:
    return {"micro_rate": mean(values) if values else 0.0, **_distribution(values)}


def _count_summary(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "rate": _rate(count, total)}


def _distance_summary(values: list[int]) -> dict[str, Any]:
    distribution = _distribution([float(value) for value in values])
    counts = Counter(values)
    return {
        "count": len(values),
        "counts": {str(key): counts[key] for key in sorted(counts)},
        **distribution,
    }


def _precision_recall_f1(correct: int, wrong: int, gold: int) -> tuple[float, float, float]:
    precision = _rate(correct, correct + wrong)
    recall = _rate(correct, gold)
    return precision, recall, _f1(precision, recall)


def _temporal_structure(temporal: dict[str, Any] | None) -> dict[str, float | None]:
    if temporal is None:
        return {
            "edges_per_event": None,
            "component_count": None,
            "group_count": None,
            "group_edge_count": None,
        }

    events = temporal.get("events", [])
    timeline_relations = temporal.get("timeline_relations", [])
    groups = temporal.get("groups", [])
    group_relations = temporal.get("group_timeline_relations", [])
    if not isinstance(events, list):
        events = []
    if not isinstance(timeline_relations, list):
        timeline_relations = []
    if not isinstance(groups, list):
        groups = []
    if not isinstance(group_relations, list):
        group_relations = []

    event_ids = [
        str(event["event_id"])
        for event in events
        if isinstance(event, dict) and event.get("event_id") is not None
    ]
    component_count = _temporal_component_count(
        event_ids, timeline_relations, groups, group_relations
    )
    return {
        "edges_per_event": (len(timeline_relations) + len(group_relations)) / len(event_ids)
        if event_ids
        else 0.0,
        "component_count": float(component_count),
        "group_count": float(len(groups)),
        "group_edge_count": float(len(group_relations)),
    }


def _temporal_component_count(
    event_ids: list[str],
    timeline_relations: list[Any],
    groups: list[Any],
    group_relations: list[Any],
) -> int:
    if not event_ids:
        return 0
    parent = {event_id: event_id for event_id in event_ids}

    def find(event_id: str) -> str:
        while parent[event_id] != event_id:
            parent[event_id] = parent[parent[event_id]]
            event_id = parent[event_id]
        return event_id

    def union(event_a: str, event_b: str) -> None:
        if event_a not in parent or event_b not in parent:
            return
        root_a = find(event_a)
        root_b = find(event_b)
        if root_a != root_b:
            parent[root_a] = root_b

    for relation in timeline_relations:
        if not isinstance(relation, dict):
            continue
        event_a = relation.get("event_a")
        event_b = relation.get("event_b")
        if event_a is not None and event_b is not None:
            union(str(event_a), str(event_b))

    groups_by_id: dict[str, list[str]] = {}
    for group in groups:
        if not isinstance(group, dict) or group.get("group_id") is None:
            continue
        members = [
            str(event_id)
            for event_id in group.get("member_event_ids", [])
            if str(event_id) in parent
        ]
        groups_by_id[str(group["group_id"])] = members
        for member in members[1:]:
            union(members[0], member)

    for relation in group_relations:
        if not isinstance(relation, dict):
            continue
        members_a = groups_by_id.get(str(relation.get("group_a")), [])
        members_b = groups_by_id.get(str(relation.get("group_b")), [])
        if members_a and members_b:
            union(members_a[0], members_b[0])

    return len({find(event_id) for event_id in event_ids})


def _present_float_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row.get(key) is not None]


def _distribution(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "mean": None,
            "sd": None,
            "median": None,
            "q1": None,
            "q3": None,
            "min": None,
            "max": None,
        }
    return {
        "mean": mean(values),
        "sd": stdev(values) if len(values) > 1 else 0.0,
        "median": median(values),
        "q1": _percentile(values, 0.25),
        "q3": _percentile(values, 0.75),
        "min": min(values),
        "max": max(values),
    }


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + ((ordered[upper] - ordered[lower]) * fraction)


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row[key]) for row in rows)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _runs_per_case(run_count: int, case_count: int) -> str:
    if not case_count:
        return "--"
    value = run_count / case_count
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _render_template(template_name: str, context: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(_TEMPLATE_DIR),
        autoescape=select_autoescape(default=False),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(template_name).render(**context).rstrip()


def _load_temporal_baselines(
    baseline_path: Path | None, repeatability_root: Path | None
) -> dict[str, Any] | None:
    candidates: list[Path] = []
    if baseline_path is not None:
        candidates.append(baseline_path)
    if repeatability_root is not None:
        candidates.extend(
            [
                repeatability_root / "temporal_baselines.json",
                repeatability_root.parent.parent / "temporal_baselines.json",
            ]
        )
    for path in candidates:
        if path.exists():
            return _read_json(path)
    return None


def _load_extraction_baselines(
    baseline_path: Path | None, repeatability_root: Path | None
) -> dict[str, Any] | None:
    candidates: list[Path] = []
    if baseline_path is not None:
        candidates.append(baseline_path)
    if repeatability_root is not None:
        candidates.extend(
            [
                repeatability_root / "extraction_baselines.json",
                repeatability_root.parent.parent / "extraction_baselines.json",
            ]
        )
    for path in candidates:
        if path.exists():
            payload = _read_json(path)
            synthea = payload.get("synthea")
            return synthea if isinstance(synthea, dict) else None
    return None


def _load_ablation_metrics(specs: list[str]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for spec in specs:
        label, root = _parse_label_path(spec)
        rows.append((label, _build_metrics(_load_repeatability_metrics(root))))
    return rows


def _parse_label_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
    label, raw_path = spec.split("=", maxsplit=1)
    if not label or not raw_path:
        raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
    return label, Path(raw_path)


def _template_context(
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    extraction_baseline_metrics: dict[str, Any] | None,
    extraction_ablation_metrics: list[tuple[str, dict[str, Any]]],
    temporal_ablation_metrics: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    overall = _template_row(_DISPLAY_NAMES["overall"], metrics["overall"])
    cohort_rows = [
        _indented_table_row(_template_row(_DISPLAY_NAMES[cohort], metrics["by_cohort"][cohort]))
        for cohort in _COHORT_ORDER
        if cohort in metrics["by_cohort"]
    ]
    rows = [overall, *cohort_rows]
    extraction_ablation_rows = [
        _template_row(label, ablation["overall"]) for label, ablation in extraction_ablation_metrics
    ]
    extraction_baseline_rows = _extraction_baseline_rows(
        metrics["overall"], extraction_baseline_metrics
    )
    rows, extraction_ablation_rows, extraction_baseline_rows = _add_extraction_winner_formatting(
        rows,
        extraction_ablation_rows,
        extraction_baseline_rows,
    )
    return {
        "rows": rows,
        "extraction_ablation_rows": extraction_ablation_rows,
        "extraction_baseline_rows": extraction_baseline_rows,
        "temporal_aggregate_rows": _temporal_aggregate_rows(
            metrics["overall"], baseline_metrics, temporal_ablation_metrics
        ),
        "overall": overall,
        "lung_cancer": _template_row(
            _DISPLAY_NAMES["lung_cancer"], metrics["by_cohort"]["lung_cancer"]
        ),
        "congestive_heart_failure": _template_row(
            _DISPLAY_NAMES["congestive_heart_failure"],
            metrics["by_cohort"]["congestive_heart_failure"],
        ),
    }


def _indented_table_row(row: dict[str, Any]) -> dict[str, Any]:
    table_row = dict(row)
    table_row["cohort_tex"] = r"\quad " + str(row["cohort_tex"])
    table_row["cohort_md"] = "  " + str(row["cohort_md"])
    return table_row


def _extraction_baseline_rows(
    overall: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if baseline_metrics is None:
        return rows
    summaries = baseline_metrics.get("summary")
    if not isinstance(summaries, dict):
        return rows
    for method, label in (
        ("sentence_segmentation", "sentence segmentation"),
        ("terminology_mentions", r"\Gls{umls} mention matching"),
    ):
        summary = summaries.get(method)
        if isinstance(summary, dict):
            rows.append(_baseline_extraction_row(label, summary))
    return rows


def _baseline_extraction_row(label: str, summary: dict[str, Any]) -> dict[str, Any]:
    event_precision = float(summary.get("precision", 0.0))
    event_recall = float(summary.get("recall", 0.0))
    event_f1 = float(summary.get("f1", 0.0))
    terminology_exact = float(summary.get("terminology_exact_rate", 0.0))
    terminology_hierarchy = float(summary.get("terminology_exact_or_hierarchy_rate", 0.0))
    terminology_any_related = float(summary.get("terminology_exact_or_any_related_rate", 0.0))
    return {
        "cohort_tex": _tex(label),
        "runs": "--",
        "runs_per_case": "--",
        "cases": str(int(summary.get("case_count", 0))),
        "event_precision_value": event_precision,
        "event_precision_tex": _tex_percent(event_precision),
        "event_recall_value": event_recall,
        "event_recall_tex": _tex_percent(event_recall),
        "event_f1_value": event_f1,
        "event_f1_tex": _tex_percent(event_f1),
        "terminology_exact_value": terminology_exact,
        "terminology_exact_tex": _tex_percent(terminology_exact),
        "terminology_hierarchy_value": terminology_hierarchy,
        "terminology_hierarchy_tex": _tex_percent(terminology_hierarchy),
        "terminology_any_related_value": terminology_any_related,
        "terminology_any_related_tex": _tex_percent(terminology_any_related),
    }


def _add_extraction_winner_formatting(
    rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    combined_rows = add_winner_bold(
        [*rows, *ablation_rows, *baseline_rows],
        [
            WinnerColumn("event_precision_value", "event_precision_tex"),
            WinnerColumn("event_recall_value", "event_recall_tex"),
            WinnerColumn("event_f1_value", "event_f1_tex"),
            WinnerColumn("terminology_exact_value", "terminology_exact_tex"),
            WinnerColumn("terminology_hierarchy_value", "terminology_hierarchy_tex"),
            WinnerColumn("terminology_any_related_value", "terminology_any_related_tex"),
        ],
    )
    rows_end = len(rows)
    ablations_end = rows_end + len(ablation_rows)
    return (
        combined_rows[:rows_end],
        combined_rows[rows_end:ablations_end],
        combined_rows[ablations_end:],
    )


def _temporal_aggregate_rows(
    overall: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    temporal_ablation_metrics: list[tuple[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = [_agent_temporal_aggregate_row("standard", overall)]
    rows.extend(
        _agent_temporal_aggregate_row(label, ablation["overall"])
        for label, ablation in temporal_ablation_metrics
    )
    if baseline_metrics is None:
        return _add_temporal_winner_formatting(rows)
    baselines = baseline_metrics.get("baselines")
    if not isinstance(baselines, dict):
        return _add_temporal_winner_formatting(rows)
    if isinstance(baselines.get("document_order"), dict):
        rows.append(_synthea_baseline_row("document_order", baselines["document_order"]))
    if isinstance(baselines.get("nearest_explicit_date"), dict):
        rows.append(_synthea_baseline_row("nearest_date", baselines["nearest_explicit_date"]))
    return _add_temporal_winner_formatting(rows)


def _add_temporal_winner_formatting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return add_winner_bold(
        rows,
        [
            WinnerColumn("precision_value", "precision", "precision_md"),
            WinnerColumn("recall_value", "recall", "recall_md"),
            WinnerColumn("f1_value", "f1", "f1_md"),
            WinnerColumn("date_cov_value", "date_cov", "date_cov_md"),
            WinnerColumn("date_acc_value", "date_acc", "date_acc_md"),
            WinnerColumn("same_date_cov_value", "same_date_cov", "same_date_cov_md"),
            WinnerColumn("same_date_acc_value", "same_date_acc", "same_date_acc_md"),
        ],
    )


def _agent_temporal_aggregate_row(label: str, overall: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": label,
        "method_tex": _tex(label),
        "target_cov": _tex_percent_mean_sd(overall["event_coverage"]),
        "precision_value": _summary_mean(overall["temporal_precision"]),
        "precision": _tex_percent_mean_sd(overall["temporal_precision"]),
        "precision_md": _percent_mean_sd(overall["temporal_precision"]),
        "recall_value": _summary_mean(overall["temporal_recall"]),
        "recall": _tex_percent_mean_sd(overall["temporal_recall"]),
        "recall_md": _percent_mean_sd(overall["temporal_recall"]),
        "f1_value": _summary_mean(overall["temporal_f1"]),
        "f1": _tex_percent_mean_sd(overall["temporal_f1"]),
        "f1_md": _percent_mean_sd(overall["temporal_f1"]),
        "edges_per_event": _optional_mean_sd_decimal(overall["edges_per_event"]),
        "components": _optional_mean_sd_decimal(overall["components"], digits=1),
        "groups": _optional_mean_sd_decimal(overall["groups"], digits=1),
        "group_edges": _optional_mean_sd_decimal(overall["group_edges"], digits=1),
        "date_cov_value": _summary_mean(overall["date_coverage"]),
        "date_cov": _tex_percent_mean_sd(overall["date_coverage"]),
        "date_cov_md": _percent_mean_sd(overall["date_coverage"]),
        "date_acc_value": _summary_mean(overall["date_accuracy"]),
        "date_acc": _tex_percent_mean_sd(overall["date_accuracy"]),
        "date_acc_md": _percent_mean_sd(overall["date_accuracy"]),
        "same_date_cov_value": _summary_mean(overall["same_date_coverage"]),
        "same_date_cov": _tex_percent_mean_sd(overall["same_date_coverage"]),
        "same_date_cov_md": _percent_mean_sd(overall["same_date_coverage"]),
        "same_date_acc_value": _summary_mean(overall["same_date_accuracy"]),
        "same_date_acc": _tex_percent_mean_sd(overall["same_date_accuracy"]),
        "same_date_acc_md": _percent_mean_sd(overall["same_date_accuracy"]),
    }


def _synthea_baseline_row(method: str, baseline: dict[str, Any]) -> dict[str, Any]:
    correct = int(baseline.get("graph_pairwise_ordering_consistent", 0))
    wrong = int(baseline.get("graph_pairwise_ordering_contradicted", 0))
    missed = int(baseline.get("graph_pairwise_ordering_not_covered", 0))
    precision, recall, f1 = _precision_recall_f1(correct, wrong, correct + wrong + missed)
    date_cov = float(baseline.get("ordering_coverage_mean", 0.0))
    date_acc = float(baseline.get("ordering_accuracy_mean", 0.0))
    same_date_cov = float(baseline.get("same_day_coverage_mean", 0.0))
    same_date_acc = float(baseline.get("same_day_accuracy_mean", 0.0))
    return {
        "method": method,
        "method_tex": _tex(method),
        "target_cov": "",
        "precision_value": precision,
        "precision": _tex_percent(precision),
        "precision_md": _percent(precision),
        "recall_value": recall,
        "recall": _tex_percent(recall),
        "recall_md": _percent(recall),
        "f1_value": f1,
        "f1": _tex_percent(f1),
        "f1_md": _percent(f1),
        "edges_per_event": "",
        "components": "",
        "groups": "0.0",
        "group_edges": "0.0",
        "date_cov_value": date_cov,
        "date_cov": _tex_percent(date_cov),
        "date_cov_md": _percent(date_cov),
        "date_acc_value": date_acc,
        "date_acc": _tex_percent(date_acc),
        "date_acc_md": _percent(date_acc),
        "same_date_cov_value": same_date_cov,
        "same_date_cov": _tex_percent(same_date_cov),
        "same_date_cov_md": _percent(same_date_cov),
        "same_date_acc_value": same_date_acc,
        "same_date_acc": _tex_percent(same_date_acc),
        "same_date_acc_md": _percent(same_date_acc),
    }


def _template_row(cohort_name: str, row: dict[str, Any]) -> dict[str, Any]:
    hierarchy_only = row["hierarchy_only_distance"]
    exact_hierarchy = row["exact_or_hierarchy_distance"]
    template_row = {
        "cohort_tex": _tex(cohort_name),
        "cohort_md": cohort_name,
        "runs": str(row["note_count"]),
        "runs_per_case": _runs_per_case(int(row["note_count"]), int(row["case_count"])),
        "cases": str(row["case_count"]),
        **_rate_template_fields("event_precision", row["event_precision"]),
        **_rate_template_fields("event_recall", row["event_recall"]),
        **_metric_template_fields("event_f1", row["event_f1"]),
        **_rate_template_fields("event_coverage", row["event_coverage"]),
        **_rate_template_fields("terminology_exact", row["terminology_exact"]),
        **_rate_template_fields("terminology_hierarchy", row["terminology_hierarchy"]),
        **_rate_template_fields("terminology_any_related", row["terminology_any_related"]),
        **_rate_template_fields("temporal_precision", row["temporal_precision"]),
        **_rate_template_fields("temporal_recall", row["temporal_recall"]),
        **_metric_template_fields("temporal_f1", row["temporal_f1"]),
        **_rate_template_fields("date_accuracy", row["date_accuracy"]),
        **_rate_template_fields("date_coverage", row["date_coverage"]),
        **_rate_template_fields("same_date_accuracy", row["same_date_accuracy"]),
        **_rate_template_fields("same_date_coverage", row["same_date_coverage"]),
        **_rate_template_fields("expected_assignment", row["expected_assignment"]),
        **_rate_template_fields("unexpected_assignment", row["unexpected_assignment"]),
        "notes_with_expected_pool_tex": _tex_binary_count_rate(row["notes_with_expected_pool"]),
        "notes_with_expected_pool_md": _binary_count_rate(row["notes_with_expected_pool"]),
        "notes_with_unexpected_pool_tex": _tex_binary_count_rate(row["notes_with_unexpected_pool"]),
        "notes_with_unexpected_pool_md": _binary_count_rate(row["notes_with_unexpected_pool"]),
        "cases_with_expected_pool_tex": _tex_binary_count_rate(row["cases_with_expected_pool"]),
        "cases_with_expected_pool_md": _binary_count_rate(row["cases_with_expected_pool"]),
        "cases_with_unexpected_pool_tex": _tex_binary_count_rate(row["cases_with_unexpected_pool"]),
        "cases_with_unexpected_pool_md": _binary_count_rate(row["cases_with_unexpected_pool"]),
        "hierarchy_only_n": str(hierarchy_only["count"]),
        "hierarchy_only_mean_sd_tex": _tex_mean_sd(hierarchy_only),
        "hierarchy_only_mean_sd_md": _mean_sd(hierarchy_only),
        "hierarchy_only_median_iqr_tex": _tex_median_iqr(hierarchy_only),
        "hierarchy_only_median_iqr_md": _median_iqr(hierarchy_only),
        "hierarchy_distance_1": str(hierarchy_only["counts"].get("1", 0)),
        "hierarchy_distance_2": str(hierarchy_only["counts"].get("2", 0)),
        "exact_hierarchy_mean_sd_tex": _tex_mean_sd(exact_hierarchy),
        "exact_hierarchy_mean_sd_md": _mean_sd(exact_hierarchy),
        "exact_hierarchy_median_iqr_tex": _tex_median_iqr(exact_hierarchy),
        "exact_hierarchy_median_iqr_md": _median_iqr(exact_hierarchy),
    }
    template_row.update(
        {
            "event_precision_value": _summary_mean(row["event_precision"]),
            "event_precision_tex": template_row["event_precision_mean_sd_percent_tex"],
            "event_recall_value": _summary_mean(row["event_recall"]),
            "event_recall_tex": template_row["event_recall_mean_sd_percent_tex"],
            "event_f1_value": _summary_mean(row["event_f1"]),
            "event_f1_tex": template_row["event_f1_mean_sd_percent_tex"],
            "terminology_exact_value": _summary_mean(row["terminology_exact"]),
            "terminology_exact_tex": template_row["terminology_exact_mean_sd_percent_tex"],
            "terminology_hierarchy_value": _summary_mean(row["terminology_hierarchy"]),
            "terminology_hierarchy_tex": template_row["terminology_hierarchy_mean_sd_percent_tex"],
            "terminology_any_related_value": _summary_mean(row["terminology_any_related"]),
            "terminology_any_related_tex": template_row[
                "terminology_any_related_mean_sd_percent_tex"
            ],
        }
    )
    return template_row


def _rate_template_fields(prefix: str, summary: dict[str, Any]) -> dict[str, str]:
    return {
        f"{prefix}_rate_tex": _tex_percent(summary["micro_rate"]),
        f"{prefix}_rate_md": _percent(summary["micro_rate"]),
        f"{prefix}_mean_rate_tex": _format_optional_percent(summary["mean"]).replace("%", r"\%"),
        f"{prefix}_mean_rate_md": _format_optional_percent(summary["mean"]),
        f"{prefix}_mean_sd_percent_tex": _tex_percent_mean_sd(summary),
        f"{prefix}_mean_sd_percent_md": _percent_mean_sd(summary),
        f"{prefix}_micro_tex": _tex_count_rate(summary),
        f"{prefix}_micro_md": _count_rate(summary),
        f"{prefix}_dist_tex": _tex_distribution(summary),
        f"{prefix}_dist_md": _distribution_text(summary),
        f"{prefix}_mean_sd_tex": _tex_mean_sd(summary),
        f"{prefix}_median_iqr_tex": _tex_median_iqr(summary),
        f"{prefix}_cell_tex": _tex_rate_distribution_cell(summary),
        f"{prefix}_cell_md": f"{_count_rate(summary)}; {_distribution_text(summary)}",
    }


def _metric_template_fields(prefix: str, summary: dict[str, Any]) -> dict[str, str]:
    return {
        f"{prefix}_micro_tex": _tex_percent(summary["micro_rate"]),
        f"{prefix}_micro_md": _percent(summary["micro_rate"]),
        f"{prefix}_mean_rate_tex": _format_optional_percent(summary["mean"]).replace("%", r"\%"),
        f"{prefix}_mean_rate_md": _format_optional_percent(summary["mean"]),
        f"{prefix}_mean_sd_percent_tex": _tex_percent_mean_sd(summary),
        f"{prefix}_mean_sd_percent_md": _percent_mean_sd(summary),
        f"{prefix}_dist_tex": _tex_distribution(summary),
        f"{prefix}_dist_md": _distribution_text(summary),
        f"{prefix}_mean_sd_tex": _tex_mean_sd(summary),
        f"{prefix}_median_iqr_tex": _tex_median_iqr(summary),
        f"{prefix}_cell_tex": (
            r"\makecell[r]{"
            f"{_tex_percent(summary['micro_rate'])}"
            r"\\"
            f"{_tex_mean_sd(summary)}"
            r"\\"
            f"{_tex_median_iqr(summary)}"
            r"}"
        ),
        f"{prefix}_cell_md": f"{_percent(summary['micro_rate'])}; {_distribution_text(summary)}",
    }


def _count_rate(summary: dict[str, Any]) -> str:
    return f"{summary['numerator']}/{summary['denominator']} ({_percent(summary['micro_rate'])})"


def _tex_count_rate(summary: dict[str, Any]) -> str:
    return (
        f"{summary['numerator']}/{summary['denominator']} ({_tex_percent(summary['micro_rate'])})"
    )


def _tex_rate_distribution_cell(summary: dict[str, Any]) -> str:
    return (
        r"\makecell[r]{"
        f"{_tex_count_rate(summary)}"
        r"\\"
        f"{_tex_mean_sd(summary)}"
        r"\\"
        f"{_tex_median_iqr(summary)}"
        r"}"
    )


def _binary_count_rate(summary: dict[str, Any]) -> str:
    return f"{summary['count']}/{summary['total']} ({_percent(summary['rate'])})"


def _tex_binary_count_rate(summary: dict[str, Any]) -> str:
    return f"{summary['count']}/{summary['total']} ({_tex_percent(summary['rate'])})"


def _optional_decimal(value: float | None, *, digits: int = 3) -> str:
    return "" if value is None else _decimal(value, digits=digits)


def _optional_mean_sd_decimal(summary: dict[str, Any], *, digits: int = 3) -> str:
    mean_value = summary.get("mean")
    sd_value = summary.get("sd")
    if mean_value is None:
        return ""
    return f"{float(mean_value):.{digits}f} ({float(sd_value or 0.0):.{digits}f})"


def _summary_mean(summary: dict[str, Any]) -> float | None:
    mean_value = summary.get("mean")
    return None if mean_value is None else float(mean_value)


def _decimal(value: float, *, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _distribution_text(summary: dict[str, Any]) -> str:
    return f"{_mean_sd(summary)}; {_median_iqr(summary)}"


def _tex_distribution(summary: dict[str, Any]) -> str:
    return f"{_tex_mean_sd(summary)}; {_tex_median_iqr(summary)}"


def _mean_sd(summary: dict[str, Any]) -> str:
    return f"{_format_optional(summary['mean'])} ({_format_optional(summary['sd'])})"


def _tex_mean_sd(summary: dict[str, Any]) -> str:
    return _mean_sd(summary)


def _percent_mean_sd(summary: dict[str, Any]) -> str:
    mean_value = _format_optional_percent(summary["mean"])
    sd_value = _format_optional_percent(summary["sd"])
    return f"{mean_value} ({sd_value})"


def _tex_percent_mean_sd(summary: dict[str, Any]) -> str:
    return _percent_mean_sd(summary).replace("%", r"\%")


def _median_iqr(summary: dict[str, Any]) -> str:
    return (
        f"{_format_optional(summary['median'])} "
        f"[{_format_optional(summary['q1'])}-{_format_optional(summary['q3'])}]"
    )


def _tex_median_iqr(summary: dict[str, Any]) -> str:
    return _median_iqr(summary)


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _tex_percent(value: float) -> str:
    return f"{100 * value:.1f}\\%"


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _format_optional_percent(value: float | None) -> str:
    return "n/a" if value is None else _percent(value)


def _tex(value: str) -> str:
    return value.replace("_", r"\_")


if __name__ == "__main__":
    main()
