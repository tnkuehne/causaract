"""Render thesis-ready tables for E3C repeatability evaluation results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from causaract.evaluation.table_formatting import WinnerColumn, add_winner_bold

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render E3C repeatability metrics as JSON, Markdown, and LaTeX.",
    )
    parser.add_argument(
        "--repeatability-root",
        type=Path,
        default=Path("data/eval_cache/final_repeatability_3x/e3c"),
        help="Root directory containing E3C repeatability run JSON files.",
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/eval_cache/repeatability"),
        help="Directory for audit JSON/Markdown metric artifacts.",
    )
    parser.add_argument(
        "--tex-output-dir",
        type=Path,
        default=Path("thesis/generated/repeatability"),
        help="Directory for generated LaTeX table fragments.",
    )
    parser.add_argument(
        "--temporal-baselines",
        type=Path,
        help="Optional E3C temporal baseline JSON for the aggregate temporal graph table.",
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
    run_metrics = _load_run_metrics(args.repeatability_root)
    metrics = _build_metrics(run_metrics)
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

    (args.data_output_dir / "e3c_eval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    (args.data_output_dir / "e3c_eval_metrics.md").write_text(
        _render_template("e3c_eval_metrics.md.j2", context) + "\n"
    )
    (args.tex_output_dir / "e3c_event_extraction.tex").write_text(
        _render_template("e3c_event_extraction.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "e3c_temporal.tex").write_text(
        _render_template("e3c_temporal.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "e3c_result_macros.tex").write_text(
        _render_template("e3c_result_macros.tex.j2", context) + "\n"
    )

    print(args.data_output_dir / "e3c_eval_metrics.json")
    print(args.data_output_dir / "e3c_eval_metrics.md")
    print(args.tex_output_dir / "e3c_event_extraction.tex")
    print(args.tex_output_dir / "e3c_temporal.tex")
    print(args.tex_output_dir / "e3c_result_macros.tex")


def _load_run_metrics(repeatability_root: Path) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for repeat_path in sorted(repeatability_root.glob("*/repeat_*.json")):
        repeat = _read_json(repeat_path)
        evaluation = repeat["evaluation"]
        if not isinstance(evaluation, dict):
            raise TypeError(f"Invalid E3C repeatability result in {repeat_path}")
        event_scores = evaluation["event_scores"]
        temporal_scores = evaluation["temporal_scores"]
        if not isinstance(event_scores, dict) or not isinstance(temporal_scores, dict):
            raise TypeError(f"Invalid E3C scores in {repeat_path}")
        temporal_precision, temporal_recall, temporal_f1 = _temporal_graph_metrics(temporal_scores)
        temporal_structure = _temporal_structure(
            repeat["temporal"] if isinstance(repeat.get("temporal"), dict) else None
        )
        metrics.append(
            {
                "case_id": str(repeat["case_id"]),
                "repeat_index": int(repeat["repeat_index"]),
                "event_count": len(repeat.get("extraction", {}).get("events", []))
                if isinstance(repeat.get("extraction"), dict)
                else 0,
                "gold_event_count": int(repeat["gold_event_count"]),
                "gold_temporal_link_count": int(repeat["gold_temporal_link_count"]),
                "event_true_positives": int(event_scores["true_positives"]),
                "event_false_positives": int(event_scores["false_positives"]),
                "event_false_negatives": int(event_scores["false_negatives"]),
                "event_precision": float(event_scores["precision"]),
                "event_recall": float(event_scores["recall"]),
                "event_f1": float(event_scores["f1"]),
                "assertion_correct": int(event_scores["assertion_correct"]),
                "assertion_total": int(event_scores["assertion_total"]),
                "assertion_accuracy": float(event_scores["assertion_accuracy"]),
                "cui_correct": int(event_scores["cui_correct"]),
                "cui_related": int(event_scores["cui_related"]),
                "cui_total": int(event_scores["cui_total"]),
                "cui_accuracy": float(event_scores["cui_accuracy"]),
                "cui_relaxed_accuracy": float(event_scores["cui_relaxed_accuracy"]),
                "temporal_consistent": int(temporal_scores["ordering_consistent"])
                + int(temporal_scores["cotemporal_consistent"]),
                "temporal_contradicted": int(temporal_scores["ordering_contradicted"])
                + int(temporal_scores["cotemporal_contradicted"]),
                "temporal_gold": int(temporal_scores["gold_ordering_pairs"])
                + int(temporal_scores["gold_cotemporal_pairs"]),
                "temporal_precision": temporal_precision,
                "temporal_recall": temporal_recall,
                "temporal_f1": temporal_f1,
                **temporal_structure,
            }
        )
    return metrics


def _build_metrics(run_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_metrics:
        by_case[str(row["case_id"])].append(row)

    case_order = sorted(by_case)
    return {
        "run_count": len(run_metrics),
        "case_count": len(by_case),
        "case_order": case_order,
        "by_case": {case_id: _summarize_runs(by_case[case_id]) for case_id in case_order},
        "overall": _summarize_runs(run_metrics),
        "runs": run_metrics,
    }


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    event_tp = _sum_int(runs, "event_true_positives")
    event_fp = _sum_int(runs, "event_false_positives")
    event_fn = _sum_int(runs, "event_false_negatives")
    assertion_correct = _sum_int(runs, "assertion_correct")
    assertion_total = _sum_int(runs, "assertion_total")
    cui_correct = _sum_int(runs, "cui_correct")
    cui_related = _sum_int(runs, "cui_related")
    cui_total = _sum_int(runs, "cui_total")
    temporal_consistent = _sum_int(runs, "temporal_consistent")
    temporal_contradicted = _sum_int(runs, "temporal_contradicted")
    temporal_gold = _sum_int(runs, "temporal_gold")

    precision = _rate(event_tp, event_tp + event_fp)
    recall = _rate(event_tp, event_tp + event_fn)
    return {
        "run_count": len(runs),
        "case_count": len({str(run["case_id"]) for run in runs}),
        "gold_event_count": _representative_int(runs, "gold_event_count"),
        "gold_temporal_link_count": _representative_int(runs, "gold_temporal_link_count"),
        "event_precision": _summary_rate(
            event_tp,
            event_tp + event_fp,
            [float(run["event_precision"]) for run in runs],
        ),
        "event_recall": _summary_rate(
            event_tp,
            event_tp + event_fn,
            [float(run["event_recall"]) for run in runs],
        ),
        "event_f1": _summary_value(
            _rate((2 * precision * recall), precision + recall) if precision + recall else 0.0,
            [float(run["event_f1"]) for run in runs],
        ),
        "assertion_accuracy": _summary_rate(
            assertion_correct,
            assertion_total,
            [float(run["assertion_accuracy"]) for run in runs],
        ),
        "cui_accuracy": _summary_rate(
            cui_correct,
            cui_total,
            [float(run["cui_accuracy"]) for run in runs],
        ),
        "cui_relaxed_accuracy": _summary_rate(
            cui_correct + cui_related,
            cui_total,
            [float(run["cui_relaxed_accuracy"]) for run in runs],
        ),
        "temporal_precision": _summary_rate(
            temporal_consistent,
            temporal_consistent + temporal_contradicted,
            [float(run["temporal_precision"]) for run in runs],
        ),
        "temporal_recall": _summary_rate(
            temporal_consistent,
            temporal_gold,
            [float(run["temporal_recall"]) for run in runs],
        ),
        "temporal_f1": _summary_value(
            _f1(
                _rate(temporal_consistent, temporal_consistent + temporal_contradicted),
                _rate(temporal_consistent, temporal_gold),
            ),
            [float(run["temporal_f1"]) for run in runs],
        ),
        "edges_per_event": _summary_value(0.0, _present_float_values(runs, "edges_per_event")),
        "components": _summary_value(0.0, _present_float_values(runs, "component_count")),
        "groups": _summary_value(0.0, _present_float_values(runs, "group_count")),
        "group_edges": _summary_value(0.0, _present_float_values(runs, "group_edge_count")),
        "event_count": _summary_value(0.0, _present_float_values(runs, "event_count")),
    }


def _summary_rate(numerator: int, denominator: int, values: list[float]) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "micro": _rate(numerator, denominator),
        **_distribution(values),
    }


def _summary_value(micro: float, values: list[float]) -> dict[str, Any]:
    return {"micro": mean(values) if micro == 0.0 and values else micro, **_distribution(values)}


def _temporal_graph_metrics(temporal_scores: dict[str, Any]) -> tuple[float, float, float]:
    if "temporal_precision" in temporal_scores:
        return (
            float(temporal_scores["temporal_precision"]),
            float(temporal_scores["temporal_recall"]),
            float(temporal_scores["temporal_f1"]),
        )
    correct = int(temporal_scores["ordering_consistent"]) + int(
        temporal_scores["cotemporal_consistent"]
    )
    wrong = int(temporal_scores["ordering_contradicted"]) + int(
        temporal_scores["cotemporal_contradicted"]
    )
    gold = int(temporal_scores["gold_ordering_pairs"]) + int(
        temporal_scores["gold_cotemporal_pairs"]
    )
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
    return {
        "edges_per_event": (len(timeline_relations) + len(group_relations)) / len(event_ids)
        if event_ids
        else 0.0,
        "component_count": float(
            _temporal_component_count(event_ids, timeline_relations, groups, group_relations)
        ),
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
        if isinstance(relation, dict) and relation.get("event_a") and relation.get("event_b"):
            union(str(relation["event_a"]), str(relation["event_b"]))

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
        return {"mean": None, "sd": None, "median": None, "q1": None, "q3": None}
    return {
        "mean": mean(values),
        "sd": stdev(values) if len(values) > 1 else 0.0,
        "median": median(values),
        "q1": _percentile(values, 0.25),
        "q3": _percentile(values, 0.75),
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


def _representative_int(rows: list[dict[str, Any]], key: str) -> int:
    values = {int(row[key]) for row in rows}
    return values.pop() if len(values) == 1 else sum(values)


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row[key]) for row in rows)


def _rate(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _runs_per_case(run_count: int, case_count: int) -> str:
    if not case_count:
        return "--"
    value = run_count / case_count
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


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


def _template_context(
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    extraction_baseline_metrics: dict[str, Any] | None,
    extraction_ablation_metrics: list[tuple[str, dict[str, Any]]],
    temporal_ablation_metrics: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    rows = [
        _template_row(case_id, metrics["by_case"][case_id]) for case_id in metrics["case_order"]
    ]
    overall = _template_row("Overall", metrics["overall"])
    rows.append(overall)
    return {
        "rows": rows,
        "extraction_baseline_rows": _extraction_baseline_rows(
            metrics["overall"], extraction_baseline_metrics, extraction_ablation_metrics
        ),
        "temporal_aggregate_rows": _temporal_aggregate_rows(
            metrics["overall"], baseline_metrics, temporal_ablation_metrics
        ),
        "overall": overall,
        "macros": _macro_context(metrics["overall"]),
    }


def _load_ablation_metrics(specs: list[str]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for spec in specs:
        label, root = _parse_label_path(spec)
        rows.append((label, _build_metrics(_load_run_metrics(root))))
    return rows


def _parse_label_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
    label, raw_path = spec.split("=", maxsplit=1)
    if not label or not raw_path:
        raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
    return label, Path(raw_path)


def _load_extraction_baselines(
    baseline_path: Path | None, repeatability_root: Path
) -> dict[str, Any] | None:
    candidates: list[Path] = []
    if baseline_path is not None:
        candidates.append(baseline_path)
    candidates.extend(
        [
            repeatability_root / "extraction_baselines.json",
            repeatability_root.parent.parent / "extraction_baselines.json",
        ]
    )
    for path in candidates:
        if path.exists():
            payload = _read_json(path)
            e3c = payload.get("e3c")
            return e3c if isinstance(e3c, dict) else None
    return None


def _extraction_baseline_rows(
    overall: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    extraction_ablation_metrics: list[tuple[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = [_agent_extraction_baseline_row(overall)]
    rows.extend(
        _agent_extraction_baseline_row(ablation["overall"], label=label)
        for label, ablation in extraction_ablation_metrics
    )
    if baseline_metrics is None:
        return _add_extraction_winner_formatting(rows)
    summaries = baseline_metrics.get("summary")
    if not isinstance(summaries, dict):
        return _add_extraction_winner_formatting(rows)
    for method, label in (
        ("sentence_segmentation", "sentence segmentation"),
        ("terminology_mentions", r"\Gls{umls} mention matching"),
    ):
        summary = summaries.get(method)
        if isinstance(summary, dict):
            rows.append(_baseline_extraction_row(label, summary))
    return _add_extraction_winner_formatting(rows)


def _add_extraction_winner_formatting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return add_winner_bold(
        rows,
        [
            WinnerColumn("event_precision_value", "event_precision_rate_tex"),
            WinnerColumn("event_recall_value", "event_recall_rate_tex"),
            WinnerColumn("event_f1_value", "event_f1_rate_tex"),
            WinnerColumn("terminology_exact_value", "terminology_exact_rate_tex"),
            WinnerColumn("terminology_hierarchy_value", "terminology_hierarchy_rate_tex"),
        ],
    )


def _agent_extraction_baseline_row(
    overall: dict[str, Any], *, label: str = "standard"
) -> dict[str, Any]:
    return {
        "method_tex": _tex(label),
        "predicted": str(int(overall["event_precision"]["denominator"])),
        "gold": str(int(overall["event_recall"]["denominator"])),
        "event_precision_value": _summary_mean(overall["event_precision"]),
        "event_precision_rate_tex": _tex_percent_mean_sd(overall["event_precision"]),
        "event_recall_value": _summary_mean(overall["event_recall"]),
        "event_recall_rate_tex": _tex_percent_mean_sd(overall["event_recall"]),
        "event_f1_value": _summary_mean(overall["event_f1"]),
        "event_f1_rate_tex": _tex_percent_mean_sd(overall["event_f1"]),
        "terminology_exact_value": _summary_mean(overall["cui_accuracy"]),
        "terminology_exact_rate_tex": _tex_percent_mean_sd(overall["cui_accuracy"]),
        "terminology_hierarchy_value": _summary_mean(overall["cui_relaxed_accuracy"]),
        "terminology_hierarchy_rate_tex": _tex_percent_mean_sd(overall["cui_relaxed_accuracy"]),
    }


def _baseline_extraction_row(label: str, summary: dict[str, Any]) -> dict[str, Any]:
    precision = float(summary.get("precision", 0.0))
    recall = float(summary.get("recall", 0.0))
    f1 = float(summary.get("f1", 0.0))
    terminology_exact = float(summary.get("terminology_exact_rate", 0.0))
    terminology_hierarchy = float(summary.get("terminology_exact_or_hierarchy_rate", 0.0))
    return {
        "method_tex": _tex(label),
        "predicted": str(int(summary.get("predicted_event_count", 0))),
        "gold": str(int(summary.get("gold_event_count", 0))),
        "event_precision_value": precision,
        "event_precision_rate_tex": _tex_percent(precision),
        "event_recall_value": recall,
        "event_recall_rate_tex": _tex_percent(recall),
        "event_f1_value": f1,
        "event_f1_rate_tex": _tex_percent(f1),
        "terminology_exact_value": terminology_exact,
        "terminology_exact_rate_tex": _tex_percent(terminology_exact),
        "terminology_hierarchy_value": terminology_hierarchy,
        "terminology_hierarchy_rate_tex": _tex_percent(terminology_hierarchy),
    }


def _template_row(name: str, row: dict[str, Any]) -> dict[str, str]:
    return {
        "name_tex": _tex(name),
        "name_md": name,
        "runs": str(row["run_count"]),
        "runs_per_case": _runs_per_case(int(row["run_count"]), int(row["case_count"])),
        "cases": str(row["case_count"]),
        "gold_events": str(row["gold_event_count"]),
        "gold_links": str(row["gold_temporal_link_count"]),
        **_rate_fields("event_precision", row["event_precision"]),
        **_rate_fields("event_recall", row["event_recall"]),
        **_rate_fields("event_f1", row["event_f1"]),
        **_rate_fields("assertion_accuracy", row["assertion_accuracy"]),
        **_rate_fields("cui_accuracy", row["cui_accuracy"]),
        **_rate_fields("cui_relaxed_accuracy", row["cui_relaxed_accuracy"]),
        **_rate_fields("temporal_precision", row["temporal_precision"]),
        **_rate_fields("temporal_recall", row["temporal_recall"]),
        **_rate_fields("temporal_f1", row["temporal_f1"]),
    }


def _rate_fields(prefix: str, summary: dict[str, Any]) -> dict[str, str]:
    return {
        f"{prefix}_micro_tex": _tex_count_rate(summary),
        f"{prefix}_micro_md": _count_rate(summary),
        f"{prefix}_count_tex": _tex_count(summary),
        f"{prefix}_count_md": _count(summary),
        f"{prefix}_rate_tex": _tex_percent(float(summary["micro"])),
        f"{prefix}_rate_md": _percent(float(summary["micro"])),
        f"{prefix}_mean_sd_tex": _mean_sd(summary),
        f"{prefix}_mean_sd_md": _mean_sd(summary),
        f"{prefix}_median_iqr_tex": _median_iqr(summary),
        f"{prefix}_median_iqr_md": _median_iqr(summary),
    }


def _load_temporal_baselines(
    baseline_path: Path | None, repeatability_root: Path
) -> dict[str, Any] | None:
    candidates: list[Path] = []
    if baseline_path is not None:
        candidates.append(baseline_path)
    candidates.extend(
        [
            repeatability_root / "e3c_temporal_baselines.json",
            repeatability_root.parent.parent / "e3c_temporal_baselines.json",
        ]
    )
    for path in candidates:
        if path.exists():
            return _read_json(path)
    return None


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
        rows.append(_e3c_baseline_row("document_order", baselines["document_order"], overall))
    return _add_temporal_winner_formatting(rows)


def _add_temporal_winner_formatting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return add_winner_bold(
        rows,
        [
            WinnerColumn("precision_value", "precision", "precision_md"),
            WinnerColumn("recall_value", "recall", "recall_md"),
            WinnerColumn("f1_value", "f1", "f1_md"),
        ],
    )


def _agent_temporal_aggregate_row(label: str, overall: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": label,
        "method_tex": _tex(label),
        "target_cov": _tex_percent_mean_sd(overall["event_recall"]),
        "precision_value": _summary_mean(overall["temporal_precision"]),
        "precision": _tex_percent_mean_sd(overall["temporal_precision"]),
        "precision_md": _percent_mean_sd(overall["temporal_precision"]),
        "recall_value": _summary_mean(overall["temporal_recall"]),
        "recall": _tex_percent_mean_sd(overall["temporal_recall"]),
        "recall_md": _percent_mean_sd(overall["temporal_recall"]),
        "f1_value": _summary_mean(overall["temporal_f1"]),
        "f1": _tex_percent_mean_sd(overall["temporal_f1"]),
        "f1_md": _percent_mean_sd(overall["temporal_f1"]),
        "edges_per_event": _mean_sd_decimal(overall["edges_per_event"]),
        "components": _mean_sd_decimal(overall["components"], digits=1),
        "groups": _mean_sd_decimal(overall["groups"], digits=1),
        "group_edges": _mean_sd_decimal(overall["group_edges"], digits=1),
        "date_cov": "n/a",
        "date_acc": "n/a",
        "same_date_cov": "n/a",
        "same_date_acc": "n/a",
    }


def _e3c_baseline_row(
    method: str, baseline: dict[str, Any], overall: dict[str, Any]
) -> dict[str, Any]:
    precision = float(baseline.get("combined_temporal_precision", 0.0))
    recall = float(baseline.get("combined_temporal_recall", 0.0))
    f1 = float(baseline.get("combined_temporal_f1", 0.0))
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
        "edges_per_event": _baseline_edges_per_event(method, overall),
        "components": _baseline_components(method, overall),
        "groups": "0.0",
        "group_edges": "0.0",
        "date_cov": "n/a",
        "date_acc": "n/a",
        "same_date_cov": "n/a",
        "same_date_acc": "n/a",
    }


def _baseline_edges_per_event(method: str, overall: dict[str, Any]) -> str:
    if method == "document_order":
        event_count = float(overall["event_count"]["mean"] or 0.0)
        return _decimal((event_count - 1) / event_count) if event_count else ""
    return "0.000"


def _baseline_components(method: str, overall: dict[str, Any]) -> str:
    if method == "document_order":
        return "1.0"
    return _decimal(float(overall["event_count"]["mean"] or 0.0), digits=1)


def _macro_context(overall: dict[str, Any]) -> dict[str, str]:
    return {
        "case_count": str(overall["case_count"]),
        "run_count": str(overall["run_count"]),
        "runs_per_case": _runs_per_case(int(overall["run_count"]), int(overall["case_count"])),
        "event_precision_rate": _tex_optional_percent(overall["event_precision"]["mean"]),
        "event_recall_rate": _tex_optional_percent(overall["event_recall"]["mean"]),
        "event_f1_mean": _tex_optional_percent(overall["event_f1"]["mean"]),
        "assertion_accuracy_rate": _tex_percent(overall["assertion_accuracy"]["micro"]),
        "exact_cui_rate": _tex_optional_percent(overall["cui_accuracy"]["mean"]),
        "exact_hierarchy_rate": _tex_optional_percent(overall["cui_relaxed_accuracy"]["mean"]),
        "temporal_precision_rate": _tex_optional_percent(overall["temporal_precision"]["mean"]),
        "temporal_recall_rate": _tex_optional_percent(overall["temporal_recall"]["mean"]),
        "temporal_f1_mean": _tex_optional_percent(overall["temporal_f1"]["mean"]),
    }


def _count_rate(summary: dict[str, Any]) -> str:
    if "numerator" not in summary:
        return _percent(float(summary["micro"]))
    return f"{summary['numerator']}/{summary['denominator']} ({_percent(summary['micro'])})"


def _tex_count_rate(summary: dict[str, Any]) -> str:
    return _count_rate(summary).replace("%", r"\%")


def _count(summary: dict[str, Any]) -> str:
    if "numerator" not in summary:
        return "--"
    return f"{summary['numerator']}/{summary['denominator']}"


def _tex_count(summary: dict[str, Any]) -> str:
    return _count(summary)


def _decimal(value: float, *, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _mean_sd_decimal(summary: dict[str, Any], *, digits: int = 3) -> str:
    mean_value = summary.get("mean")
    sd_value = summary.get("sd")
    if mean_value is None:
        return ""
    return f"{float(mean_value):.{digits}f} ({float(sd_value or 0.0):.{digits}f})"


def _summary_mean(summary: dict[str, Any]) -> float | None:
    mean_value = summary.get("mean")
    return None if mean_value is None else float(mean_value)


def _mean_sd(summary: dict[str, Any]) -> str:
    return f"{_format_optional(summary['mean'])} ({_format_optional(summary['sd'])})"


def _tex_percent_mean_sd(summary: dict[str, Any]) -> str:
    return _percent_mean_sd(summary).replace("%", r"\%")


def _percent_mean_sd(summary: dict[str, Any]) -> str:
    return (
        f"{_format_optional_percent(summary['mean'])} ({_format_optional_percent(summary['sd'])})"
    )


def _median_iqr(summary: dict[str, Any]) -> str:
    return (
        f"{_format_optional(summary['median'])} "
        f"[{_format_optional(summary['q1'])}-{_format_optional(summary['q3'])}]"
    )


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _tex_percent(value: float) -> str:
    return _percent(value).replace("%", r"\%")


def _tex_optional_percent(value: float | None) -> str:
    return _format_optional_percent(value).replace("%", r"\%")


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _format_optional_percent(value: float | None) -> str:
    return "n/a" if value is None else _percent(value)


def _tex(value: str) -> str:
    return value.replace("_", r"\_")


if __name__ == "__main__":
    main()
