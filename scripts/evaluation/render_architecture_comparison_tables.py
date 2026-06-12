"""Render thesis-ready architecture comparison tables from repeatability caches."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_BACKEND_ORDER = ("sequential", "monolithic")
_WINNER_METRICS = (
    ("synthea", "event_f1", "synthea_event_f1"),
    ("synthea", "temporal_f1", "synthea_temporal_f1"),
    ("synthea", "expected_assignment_rate", "synthea_expected_assignment"),
    ("guideline_derived", "exact_recovery_rate", "guideline_recovery"),
    ("guideline_derived", "stable_recovery_rate", "guideline_stable_recovery"),
    ("e3c", "event_f1", "e3c_event_f1"),
    ("e3c", "temporal_f1", "e3c_temporal_f1"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render backend comparison metrics as JSON, Markdown, and LaTeX.",
    )
    parser.add_argument(
        "--repeatability-root",
        type=Path,
        default=Path("data/eval_cache/repeatability"),
        help="Root directory containing backend-separated repeatability run JSON files.",
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/eval_cache/repeatability"),
        help="Directory for audit JSON/Markdown comparison artifacts.",
    )
    parser.add_argument(
        "--tex-output-dir",
        type=Path,
        default=Path("thesis/generated/repeatability"),
        help="Directory for generated LaTeX table fragments.",
    )
    parser.add_argument(
        "--guideline-pool-file",
        type=Path,
        default=Path("data/guidelines/mesh_guideline_pools.json"),
        help="Guideline pool artifact used to derive the agent-visible guideline count.",
    )
    parser.add_argument(
        "--parsed-guideline-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Parsed guideline summaries available for matching.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = _build_metrics(args.repeatability_root)
    guideline_library_metrics = _build_guideline_library_metrics(
        pool_file=args.guideline_pool_file,
        parsed_guideline_dir=args.parsed_guideline_dir,
    )
    context = _template_context(metrics)

    args.data_output_dir.mkdir(parents=True, exist_ok=True)
    args.tex_output_dir.mkdir(parents=True, exist_ok=True)

    (args.data_output_dir / "architecture_comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    (args.data_output_dir / "architecture_comparison_metrics.md").write_text(
        _render_template("architecture_comparison.md.j2", context) + "\n"
    )
    (args.tex_output_dir / "architecture_comparison.tex").write_text(
        _render_template("architecture_comparison.tex.j2", context) + "\n"
    )
    (args.data_output_dir / "guideline_library_metrics.json").write_text(
        json.dumps(guideline_library_metrics, indent=2) + "\n"
    )
    (args.tex_output_dir / "guideline_library_metrics.tex").write_text(
        _guideline_library_metrics_tex(guideline_library_metrics) + "\n"
    )

    print(args.data_output_dir / "architecture_comparison_metrics.json")
    print(args.data_output_dir / "architecture_comparison_metrics.md")
    print(args.tex_output_dir / "architecture_comparison.tex")
    print(args.data_output_dir / "guideline_library_metrics.json")
    print(args.tex_output_dir / "guideline_library_metrics.tex")


def _build_metrics(root: Path) -> dict[str, Any]:
    synthea = _matched_case_repeat_rows(_load_track(root, "synthea"))
    guideline = _load_track(root, "guideline_derived")
    e3c = _load_track(root, "e3c")
    backends = sorted(
        {row["backend"] for row in synthea + guideline + e3c},
        key=_backend_sort_key,
    )
    return {
        "backend_order": backends,
        "by_backend": {
            backend: {
                "synthea": _summarize_synthea(_filter_backend(synthea, backend)),
                "guideline_derived": _summarize_guideline(_filter_backend(guideline, backend)),
                "e3c": _summarize_e3c(_filter_backend(e3c, backend)),
            }
            for backend in backends
        },
    }


def _load_track(root: Path, track: str) -> list[dict[str, Any]]:
    backend_rows: list[dict[str, Any]] = []
    for backend_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        track_dir = backend_dir / track
        if not track_dir.exists():
            continue
        for repeat_path in sorted(track_dir.rglob("repeat_*.json")):
            row = _read_json(repeat_path)
            row["backend"] = str(row.get("backend", backend_dir.name))
            backend_rows.append(row)
    if backend_rows:
        return backend_rows

    legacy_dir = root / track
    if not legacy_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for repeat_path in sorted(legacy_dir.rglob("repeat_*.json")):
        row = _read_json(repeat_path)
        row["backend"] = str(row.get("backend", "sequential"))
        rows.append(row)
    return rows


def _build_guideline_library_metrics(
    *,
    pool_file: Path,
    parsed_guideline_dir: Path,
) -> dict[str, Any]:
    parsed_guideline_ids = {
        path.name.removesuffix(".parsed.json")
        for path in parsed_guideline_dir.glob("*.parsed.json")
    }
    pool_data = _read_json(pool_file)
    pool_counts: dict[str, int] = {}
    pooled_guideline_ids: set[str] = set()
    pooled_membership_count = 0
    for pool in pool_data["pools"]:
        pool_id = str(pool["definition"]["pool_id"])
        pool_guideline_ids = {
            str(member["guideline_id"])
            for member in pool["members"]
            if str(member["guideline_id"]) in parsed_guideline_ids
        }
        pool_counts[pool_id] = len(pool_guideline_ids)
        pooled_guideline_ids.update(pool_guideline_ids)
        pooled_membership_count += len(pool_guideline_ids)

    return {
        "parsed_guideline_count": len(parsed_guideline_ids),
        "pooled_guideline_count": len(pooled_guideline_ids),
        "pool_count": len(pool_counts),
        "pooled_membership_count": pooled_membership_count,
        "pool_counts": dict(sorted(pool_counts.items())),
    }


def _summarize_synthea(rows: list[dict[str, Any]]) -> dict[str, Any]:
    event_true_positive = 0
    event_predicted = 0
    event_gold = 0
    temporal_consistent = 0
    temporal_contradicted = 0
    temporal_gold = 0
    expected_assignments = 0
    assignments = 0
    case_ids: set[str] = set()
    for row in rows:
        case_ids.add(str(row["case_id"]))
        extraction = row["extraction_eval"]
        temporal = row["temporal_eval"]
        matching = row["matching_eval"]
        _require_synthea_temporal_graph_metrics(temporal, row)
        event_true_positive += len(
            {
                str(alignment["source_item_id"])
                for alignment in extraction["alignments"]
                if alignment.get("source_item_id") is not None
            }
        )
        event_predicted += int(extraction["extracted_event_count"])
        event_gold += int(extraction["target_item_count"]) + int(extraction["context_item_count"])
        temporal_consistent += int(temporal["graph_pairwise_ordering_consistent"])
        temporal_contradicted += int(temporal["graph_pairwise_ordering_contradicted"])
        temporal_gold += int(temporal["gold_graph_pairwise_ordering_pairs"])
        expected_assignments += int(matching["expected_assignment_count"])
        assignments += int(matching["assignment_count"])

    event_precision = _rate(event_true_positive, event_predicted)
    event_recall = _rate(event_true_positive, event_gold)
    return {
        "run_count": len(rows),
        "case_count": len(case_ids),
        "event_f1": _f1(event_precision, event_recall),
        "temporal_f1": _f1(
            _rate(temporal_consistent, temporal_consistent + temporal_contradicted),
            _rate(temporal_consistent, temporal_gold),
        ),
        "expected_assignment_rate": _rate(expected_assignments, assignments),
    }


def _matched_case_repeat_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only case/repeat pairs present for every backend in this track."""
    backends = {str(row["backend"]) for row in rows}
    if len(backends) < 2:
        return rows

    backends_by_case_repeat: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in rows:
        key = (str(row["case_id"]), int(row["repeat_index"]))
        backends_by_case_repeat[key].add(str(row["backend"]))

    matched_keys = {
        key for key, key_backends in backends_by_case_repeat.items() if key_backends == backends
    }
    return [row for row in rows if (str(row["case_id"]), int(row["repeat_index"])) in matched_keys]


def _require_synthea_temporal_graph_metrics(temporal: dict[str, Any], row: dict[str, Any]) -> None:
    required = {
        "graph_pairwise_ordering_consistent",
        "graph_pairwise_ordering_contradicted",
        "gold_graph_pairwise_ordering_pairs",
    }
    missing = sorted(required - temporal.keys())
    if missing:
        msg = (
            "Architecture comparison requires regenerated Synthea temporal graph metrics. "
            f"Missing {missing} for case={row.get('case_id')} repeat={row.get('repeat_index')}."
        )
        raise ValueError(msg)


def _summarize_guideline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[str(row["case_id"])].append(row)
    stable_recovered = sum(
        1
        for case_rows in by_case.values()
        if case_rows and all(row["recovered_originating_guideline"] for row in case_rows)
    )
    recovered = sum(bool(row["recovered_originating_guideline"]) for row in rows)
    return {
        "run_count": len(rows),
        "case_count": len(by_case),
        "exact_recovery_rate": _rate(recovered, len(rows)),
        "stable_recovery_rate": _rate(stable_recovered, len(by_case)),
    }


def _summarize_e3c(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_positive = 0
    false_positive = 0
    false_negative = 0
    temporal_consistent = 0
    temporal_contradicted = 0
    temporal_gold = 0
    case_ids: set[str] = set()
    for row in rows:
        case_ids.add(str(row["case_id"]))
        event_scores = row["evaluation"]["event_scores"]
        temporal_scores = row["evaluation"]["temporal_scores"]
        true_positive += int(event_scores["true_positives"])
        false_positive += int(event_scores["false_positives"])
        false_negative += int(event_scores["false_negatives"])
        temporal_consistent += int(temporal_scores["ordering_consistent"]) + int(
            temporal_scores["cotemporal_consistent"]
        )
        temporal_contradicted += int(temporal_scores["ordering_contradicted"]) + int(
            temporal_scores["cotemporal_contradicted"]
        )
        temporal_gold += int(temporal_scores["gold_ordering_pairs"]) + int(
            temporal_scores["gold_cotemporal_pairs"]
        )
    precision = _rate(true_positive, true_positive + false_positive)
    recall = _rate(true_positive, true_positive + false_negative)
    return {
        "run_count": len(rows),
        "case_count": len(case_ids),
        "event_f1": _f1(precision, recall),
        "temporal_f1": _f1(
            _rate(temporal_consistent, temporal_consistent + temporal_contradicted),
            _rate(temporal_consistent, temporal_gold),
        ),
    }


def _filter_backend(rows: list[dict[str, Any]], backend: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["backend"] == backend]


def _backend_sort_key(backend: str) -> tuple[int, str]:
    if backend in _BACKEND_ORDER:
        return (_BACKEND_ORDER.index(backend), backend)
    return (len(_BACKEND_ORDER), backend)


def _template_context(metrics: dict[str, Any]) -> dict[str, Any]:
    winner_fields = _winner_fields(metrics)
    rows = [
        _template_row(
            backend,
            metrics["by_backend"][backend],
            winner_fields.get(backend, set()),
        )
        for backend in metrics["backend_order"]
    ]
    return {
        "architecture_macros": _architecture_macros(metrics),
        "rows": rows,
    }


def _architecture_macros(metrics: dict[str, Any]) -> list[dict[str, str]]:
    macros: list[dict[str, str]] = []
    for backend in metrics["backend_order"]:
        backend_name = _macro_backend_name(str(backend))
        backend_metrics = metrics["by_backend"][backend]
        synthea = backend_metrics["synthea"]
        guideline = backend_metrics["guideline_derived"]
        e3c = backend_metrics["e3c"]
        macros.extend(
            [
                {
                    "name": f"Architecture{backend_name}SyntheaRunCount",
                    "value": str(synthea["run_count"]),
                },
                {
                    "name": f"Architecture{backend_name}SyntheaRunsPerCase",
                    "value": _runs_per_case(synthea["run_count"], synthea["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}SyntheaCaseCount",
                    "value": str(synthea["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}SyntheaEventFOneRate",
                    "value": _tex_percent(float(synthea["event_f1"])),
                },
                {
                    "name": f"Architecture{backend_name}SyntheaTemporalFOneRate",
                    "value": _tex_percent(float(synthea["temporal_f1"])),
                },
                {
                    "name": f"Architecture{backend_name}SyntheaExpectedPoolAssignmentRate",
                    "value": _tex_percent(float(synthea["expected_assignment_rate"])),
                },
                {
                    "name": f"Architecture{backend_name}GuidelineRunCount",
                    "value": str(guideline["run_count"]),
                },
                {
                    "name": f"Architecture{backend_name}GuidelineRunsPerCase",
                    "value": _runs_per_case(guideline["run_count"], guideline["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}GuidelineCaseCount",
                    "value": str(guideline["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}GuidelineExactRecoveryRate",
                    "value": _tex_percent(float(guideline["exact_recovery_rate"])),
                },
                {
                    "name": f"Architecture{backend_name}GuidelineStableRecoveryRate",
                    "value": _tex_percent(float(guideline["stable_recovery_rate"])),
                },
                {
                    "name": f"Architecture{backend_name}EThreeCRunCount",
                    "value": str(e3c["run_count"]),
                },
                {
                    "name": f"Architecture{backend_name}EThreeCRunsPerCase",
                    "value": _runs_per_case(e3c["run_count"], e3c["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}EThreeCCaseCount",
                    "value": str(e3c["case_count"]),
                },
                {
                    "name": f"Architecture{backend_name}EThreeCEventFOneRate",
                    "value": _tex_percent(float(e3c["event_f1"])),
                },
                {
                    "name": f"Architecture{backend_name}EThreeCTemporalFOneRate",
                    "value": _tex_percent(float(e3c["temporal_f1"])),
                },
            ]
        )
    return macros


def _macro_backend_name(backend: str) -> str:
    return "".join(part.capitalize() for part in backend.split("_"))


def _template_row(
    backend: str,
    metrics: dict[str, Any],
    winning_fields: set[str],
) -> dict[str, str]:
    synthea = metrics["synthea"]
    guideline = metrics["guideline_derived"]
    e3c = metrics["e3c"]
    return {
        "backend": _tex(backend),
        "backend_md": backend,
        "synthea_runs": str(synthea["run_count"]),
        "synthea_runs_per_case": _runs_per_case(synthea["run_count"], synthea["case_count"]),
        "synthea_cases": str(synthea["case_count"]),
        "synthea_event_f1": _tex_metric_cell(
            synthea["event_f1"], "synthea_event_f1", winning_fields
        ),
        "synthea_event_f1_md": _md_metric_cell(
            synthea["event_f1"], "synthea_event_f1", winning_fields
        ),
        "synthea_temporal_f1": _tex_metric_cell(
            synthea["temporal_f1"], "synthea_temporal_f1", winning_fields
        ),
        "synthea_temporal_f1_md": _md_metric_cell(
            synthea["temporal_f1"], "synthea_temporal_f1", winning_fields
        ),
        "synthea_expected_assignment": _tex_metric_cell(
            synthea["expected_assignment_rate"], "synthea_expected_assignment", winning_fields
        ),
        "synthea_expected_assignment_md": _md_metric_cell(
            synthea["expected_assignment_rate"], "synthea_expected_assignment", winning_fields
        ),
        "guideline_runs": str(guideline["run_count"]),
        "guideline_runs_per_case": _runs_per_case(
            guideline["run_count"],
            guideline["case_count"],
        ),
        "guideline_cases": str(guideline["case_count"]),
        "guideline_recovery": _tex_metric_cell(
            guideline["exact_recovery_rate"], "guideline_recovery", winning_fields
        ),
        "guideline_recovery_md": _md_metric_cell(
            guideline["exact_recovery_rate"], "guideline_recovery", winning_fields
        ),
        "guideline_stable_recovery": _tex_metric_cell(
            guideline["stable_recovery_rate"], "guideline_stable_recovery", winning_fields
        ),
        "guideline_stable_recovery_md": _md_metric_cell(
            guideline["stable_recovery_rate"], "guideline_stable_recovery", winning_fields
        ),
        "e3c_runs": str(e3c["run_count"]),
        "e3c_runs_per_case": _runs_per_case(e3c["run_count"], e3c["case_count"]),
        "e3c_cases": str(e3c["case_count"]),
        "e3c_event_f1": _tex_metric_cell(e3c["event_f1"], "e3c_event_f1", winning_fields),
        "e3c_event_f1_md": _md_metric_cell(e3c["event_f1"], "e3c_event_f1", winning_fields),
        "e3c_temporal_f1": _tex_metric_cell(e3c["temporal_f1"], "e3c_temporal_f1", winning_fields),
        "e3c_temporal_f1_md": _md_metric_cell(
            e3c["temporal_f1"], "e3c_temporal_f1", winning_fields
        ),
    }


def _winner_fields(metrics: dict[str, Any]) -> dict[str, set[str]]:
    backend_order = [str(backend) for backend in metrics["backend_order"]]
    winners: dict[str, set[str]] = {backend: set() for backend in backend_order}
    for track, metric_key, field_name in _WINNER_METRICS:
        if not all(
            metrics["by_backend"][backend][track]["run_count"] > 0 for backend in backend_order
        ):
            continue
        values = {
            backend: float(metrics["by_backend"][backend][track][metric_key])
            for backend in backend_order
        }
        best = max(values.values())
        for backend, value in values.items():
            if value == best:
                winners[backend].add(field_name)
    return winners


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


def _guideline_library_metrics_tex(metrics: dict[str, Any]) -> str:
    return "\n".join(
        [
            "% Auto-generated by scripts/evaluation/render_architecture_comparison_tables.py.",
            rf"\newcommand*{{\ParsedGuidelineLibrarySize}}{{{metrics['parsed_guideline_count']}}}",
            rf"\newcommand*{{\PooledGuidelineLibrarySize}}{{{metrics['pooled_guideline_count']}}}",
            rf"\newcommand*{{\GuidelinePoolCount}}{{{metrics['pool_count']}}}",
            rf"\newcommand*{{\PooledGuidelineMembershipCount}}{{{metrics['pooled_membership_count']}}}",
        ]
    )


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _tex_percent(value: float) -> str:
    return f"{100 * value:.1f}\\%"


def _tex_metric_cell(value: float, field_name: str, winning_fields: set[str]) -> str:
    cell = _tex_percent(value)
    if field_name in winning_fields:
        return rf"\textbf{{{cell}}}"
    return cell


def _md_metric_cell(value: float, field_name: str, winning_fields: set[str]) -> str:
    cell = _percent(value)
    if field_name in winning_fields:
        return f"**{cell}**"
    return cell


def _tex(value: str) -> str:
    return value.replace("_", r"\_")


if __name__ == "__main__":
    main()
