"""Render thesis tables for the guideline-derived benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from probe_phase_quote_alignment import build_report

from causaract.evaluation.table_formatting import WinnerColumn, add_winner_bold

_TEMPLATE_DIR = Path(__file__).parent / "templates"


@dataclass(frozen=True)
class SourceRecoveryRow:
    method: str
    runs: int | None
    cases: int
    exact_or_top1_count: int | None
    exact_or_top1_rate: float | None
    top3_rate: float | None
    top5_rate: float | None
    mrr: float | None
    median_rank: float | None


@dataclass(frozen=True)
class SourceDiagnosticRow:
    method: str
    runs: int
    cases: int
    recovery_rate: float
    source_dominance_rate: float
    source_assignment_share_mean: float
    assigned_guideline_count_mean: float
    assigned_event_coverage_mean: float
    source_read_rate: float


@dataclass(frozen=True)
class PhaseEvidenceRow:
    method: str
    runs: int | None
    cases: int | None
    assignments: int
    evaluable_count: int
    evaluable_rate: float
    exact_rate: float | None
    source_overlap_rate: float
    source_containment_rate: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render guideline-derived benchmark metrics as JSON, Markdown, and LaTeX.",
    )
    parser.add_argument(
        "--agent-root",
        type=Path,
        default=Path(
            "data/eval_cache/guideline_contract_prompt_probe_5/sequential/guideline_derived"
        ),
        help="Directory containing one guideline-derived agent run directory per case.",
    )
    parser.add_argument(
        "--bm25",
        type=Path,
        default=Path(
            "data/eval_cache/guideline_contract_prompt_probe_5/bm25_baseline_metrics.json"
        ),
        help="BM25 baseline metrics JSON.",
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/eval_cache/guideline_contract_prompt_probe_5"),
        help="Directory for audit JSON/Markdown metric artifacts.",
    )
    parser.add_argument(
        "--tex-output-dir",
        type=Path,
        default=Path("thesis/generated"),
        help="Directory for generated LaTeX table fragments.",
    )
    parser.add_argument(
        "--agent-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
        help="Optional guideline-derived agent ablation root to add to existing tables.",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = _build_metrics(
        agent_root=args.agent_root,
        bm25_path=args.bm25,
        agent_ablation_specs=args.agent_ablation,
        markdown_dir=args.markdown_dir,
        markdown_suffix=str(args.markdown_suffix),
        parsed_dir=args.parsed_dir,
    )

    args.data_output_dir.mkdir(parents=True, exist_ok=True)
    args.tex_output_dir.mkdir(parents=True, exist_ok=True)

    context = _template_context(metrics)
    (args.data_output_dir / "thesis_guideline_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    (args.data_output_dir / "thesis_guideline_metrics.md").write_text(
        _render_template("guideline_derived_metrics.md.j2", context) + "\n"
    )
    (args.tex_output_dir / "guideline_source_recovery.tex").write_text(
        _render_template("guideline_source_recovery.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "guideline_source_diagnostics.tex").write_text(
        _render_template("guideline_source_diagnostics.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "guideline_phase_evidence.tex").write_text(
        _render_template("guideline_phase_evidence.tex.j2", context) + "\n"
    )
    (args.tex_output_dir / "guideline_result_macros.tex").write_text(
        _render_template("guideline_result_macros.tex.j2", context) + "\n"
    )

    print(args.data_output_dir / "thesis_guideline_metrics.json")
    print(args.data_output_dir / "thesis_guideline_metrics.md")
    print(args.tex_output_dir / "guideline_source_recovery.tex")
    print(args.tex_output_dir / "guideline_source_diagnostics.tex")
    print(args.tex_output_dir / "guideline_phase_evidence.tex")
    print(args.tex_output_dir / "guideline_result_macros.tex")


def _build_metrics(
    *,
    agent_root: Path,
    bm25_path: Path,
    agent_ablation_specs: list[str],
    markdown_dir: Path,
    markdown_suffix: str,
    parsed_dir: Path,
) -> dict[str, Any]:
    agent_runs = _load_agent_runs(agent_root)
    ablations = [
        (label, root, _load_agent_runs(root))
        for label, root in _parse_label_paths(agent_ablation_specs)
    ]
    bm25 = _read_json(bm25_path)
    source_rows = _source_recovery_rows(
        agent_runs=agent_runs,
        ablations=ablations,
        bm25=bm25,
    )
    source_diagnostic_rows = _source_diagnostic_rows(
        agent_runs=agent_runs,
        ablations=ablations,
    )
    phase_rows = _phase_evidence_rows(
        agent_root=agent_root,
        ablations=ablations,
        bm25=bm25,
        markdown_dir=markdown_dir,
        markdown_suffix=markdown_suffix,
        parsed_dir=parsed_dir,
    )
    return {
        "case_count": len({str(run["case_id"]) for run in agent_runs}),
        "source_recovery": [row.__dict__ for row in source_rows],
        "source_diagnostics": [row.__dict__ for row in source_diagnostic_rows],
        "phase_evidence": [row.__dict__ for row in phase_rows],
    }


def _load_agent_runs(agent_root: Path) -> list[dict[str, Any]]:
    runs = []
    for path in sorted(agent_root.glob("*/repeat_*.json")):
        run = _read_json(path)
        run.setdefault("case_id", path.parent.name)
        runs.append(run)
    if not runs:
        raise FileNotFoundError(f"No repeat_*.json files found under {agent_root}")
    return runs


def _parse_label_paths(specs: list[str]) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
        label, raw_path = spec.split("=", maxsplit=1)
        if not label or not raw_path:
            raise ValueError(f"Expected LABEL=ROOT ablation spec, got {spec!r}")
        rows.append((label, Path(raw_path)))
    return rows


def _source_recovery_rows(
    *,
    agent_runs: list[dict[str, Any]],
    ablations: list[tuple[str, Path, list[dict[str, Any]]]],
    bm25: dict[str, Any],
) -> list[SourceRecoveryRow]:
    retrieval = bm25["summary"]["guideline_retrieval"]
    return [
        _agent_source_row("Standard final assignments", agent_runs),
        *[_agent_source_row(label, runs) for label, _root, runs in ablations],
        _bm25_source_row(
            method="BM25 parsed guideline",
            case_count=int(bm25["case_count"]),
            summary=retrieval["parsed_guideline"],
        ),
        _bm25_source_row(
            method="BM25 original markdown",
            case_count=int(bm25["case_count"]),
            summary=retrieval["original_markdown"],
        ),
    ]


def _agent_source_row(method: str, agent_runs: list[dict[str, Any]]) -> SourceRecoveryRow:
    recovered_count = sum(bool(run.get("recovered_originating_guideline")) for run in agent_runs)
    return SourceRecoveryRow(
        method=method,
        runs=len(agent_runs),
        cases=len({str(run["case_id"]) for run in agent_runs}),
        exact_or_top1_count=recovered_count,
        exact_or_top1_rate=_rate(recovered_count, len(agent_runs)),
        top3_rate=None,
        top5_rate=None,
        mrr=None,
        median_rank=None,
    )


def _bm25_source_row(
    *,
    method: str,
    case_count: int,
    summary: dict[str, Any],
) -> SourceRecoveryRow:
    top1 = float(summary["top1_recovery"])
    return SourceRecoveryRow(
        method=method,
        runs=None,
        cases=case_count,
        exact_or_top1_count=round(top1 * case_count),
        exact_or_top1_rate=top1,
        top3_rate=float(summary["top3_recovery"]),
        top5_rate=float(summary["top5_recovery"]),
        mrr=float(summary["mean_mrr"]),
        median_rank=float(summary["median_origin_rank"]),
    )


def _source_diagnostic_rows(
    *,
    agent_runs: list[dict[str, Any]],
    ablations: list[tuple[str, Path, list[dict[str, Any]]]],
) -> list[SourceDiagnosticRow]:
    return [
        _agent_source_diagnostic_row("Standard final assignments", agent_runs),
        *[_agent_source_diagnostic_row(label, runs) for label, _root, runs in ablations],
    ]


def _agent_source_diagnostic_row(
    method: str,
    agent_runs: list[dict[str, Any]],
) -> SourceDiagnosticRow:
    return SourceDiagnosticRow(
        method=method,
        runs=len(agent_runs),
        cases=len({str(run["case_id"]) for run in agent_runs}),
        recovery_rate=_mean(
            [1.0 if bool(run.get("recovered_originating_guideline")) else 0.0 for run in agent_runs]
        ),
        source_dominance_rate=_mean(
            [1.0 if _source_dominates_assignment_set(run) else 0.0 for run in agent_runs]
        ),
        source_assignment_share_mean=_mean([_source_assignment_share(run) for run in agent_runs]),
        assigned_guideline_count_mean=_mean(
            [float(len(run.get("unique_assigned_guideline_ids", []))) for run in agent_runs]
        ),
        assigned_event_coverage_mean=_mean([_assigned_event_coverage(run) for run in agent_runs]),
        source_read_rate=_mean(
            [
                1.0 if bool(run.get("matching_diagnostics", {}).get("source_was_read")) else 0.0
                for run in agent_runs
            ]
        ),
    )


def _source_dominates_assignment_set(run: dict[str, Any]) -> bool:
    source_count = int(run.get("originating_assignment_count", 0))
    if source_count <= 0:
        return False
    counts: dict[str, int] = {}
    for assignment in run.get("assignments", []):
        guideline_id = str(assignment["guideline_id"])
        counts[guideline_id] = counts.get(guideline_id, 0) + 1
    return source_count == max(counts.values(), default=0)


def _source_assignment_share(run: dict[str, Any]) -> float:
    assignment_count = int(run.get("assignment_count", 0))
    if assignment_count == 0:
        return 0.0
    return int(run.get("originating_assignment_count", 0)) / assignment_count


def _assigned_event_coverage(run: dict[str, Any]) -> float:
    events = run.get("extraction", {}).get("events", [])
    if not events:
        return 0.0
    return int(run.get("assigned_event_count", 0)) / len(events)


def _phase_evidence_rows(
    *,
    agent_root: Path,
    ablations: list[tuple[str, Path, list[dict[str, Any]]]],
    bm25: dict[str, Any],
    markdown_dir: Path,
    markdown_suffix: str,
    parsed_dir: Path,
) -> list[PhaseEvidenceRow]:
    return [
        _phase_row_from_agent_root(
            method="Standard phase assignment",
            agent_root=agent_root,
            markdown_dir=markdown_dir,
            markdown_suffix=markdown_suffix,
            parsed_dir=parsed_dir,
        ),
        *[
            _phase_row_from_agent_root(
                method=label,
                agent_root=root,
                markdown_dir=markdown_dir,
                markdown_suffix=markdown_suffix,
                parsed_dir=parsed_dir,
            )
            for label, root, _runs in ablations
        ],
        _phase_row_from_bm25(
            method="BM25 parsed phase",
            bm25=bm25,
            summary_key="summary",
            rows_key="rows",
            exact_meaningful=True,
        ),
        _phase_row_from_bm25(
            method="BM25 guideline-text phase",
            bm25=bm25,
            summary_key="raw_evidence_summary",
            rows_key="raw_evidence_rows",
            exact_meaningful=True,
        ),
        _phase_row_from_bm25(
            method="BM25 guideline-text chunks",
            bm25=bm25,
            summary_key="raw_chunk_summary",
            rows_key="raw_chunk_rows",
            exact_meaningful=False,
        ),
    ]


def _phase_row_from_agent_root(
    *,
    method: str,
    agent_root: Path,
    markdown_dir: Path,
    markdown_suffix: str,
    parsed_dir: Path,
) -> PhaseEvidenceRow:
    repeat_paths = sorted(agent_root.glob("*/repeat_*.json"))
    if not repeat_paths:
        raise FileNotFoundError(f"No repeat_*.json files found under {agent_root}")
    reports = [
        build_report(
            case_artifact_path=Path(str(_read_json(path)["case_artifact"])),
            pipeline_result_path=path,
            markdown_dir=markdown_dir,
            markdown_suffix=markdown_suffix,
            parsed_dir=parsed_dir,
        )
        for path in repeat_paths
    ]
    return _phase_row_from_summaries(
        method=method,
        summaries=[report["summary"] for report in reports],
        rows=[row for report in reports for row in report["rows"]],
        exact_meaningful=True,
        runs=len(repeat_paths),
        cases=len({path.parent.name for path in repeat_paths}),
    )


def _phase_row_from_bm25(
    *,
    method: str,
    bm25: dict[str, Any],
    summary_key: str,
    rows_key: str,
    exact_meaningful: bool,
) -> PhaseEvidenceRow:
    summaries = [case["phase_on_agent_events"][summary_key] for case in bm25["cases"]]
    rows = [row for case in bm25["cases"] for row in case["phase_on_agent_events"][rows_key]]
    return _phase_row_from_summaries(
        method=method,
        summaries=summaries,
        rows=rows,
        exact_meaningful=exact_meaningful,
        runs=None,
        cases=None,
    )


def _phase_row_from_summaries(
    *,
    method: str,
    summaries: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    exact_meaningful: bool,
    runs: int | None,
    cases: int | None,
) -> PhaseEvidenceRow:
    assignment_count = _sum_int(summaries, "origin_phase_assignment_count")
    mapped_count = _sum_int(summaries, "mapped_generated_event_count")
    comparable_count = _sum_int(summaries, "comparable_phase_or_event_quote_count")
    evaluable_count = min(mapped_count, comparable_count)
    exact_count = _sum_int(summaries, "exact_phase_or_event_quote_match_count")
    overlap_count = _sum_int(summaries, "overlapping_phase_or_event_quote_match_count")
    containment_count = sum(
        row["best_phase_or_event_quote_containment_coverage"] == 1.0
        for row in rows
        if row["generated_valid_quote_count"] > 0
        and row["phase_with_expected_event_valid_quote_count"] > 0
        and row["best_phase_or_event_quote_containment_coverage"] is not None
    )
    return PhaseEvidenceRow(
        method=method,
        runs=runs,
        cases=cases,
        assignments=assignment_count,
        evaluable_count=evaluable_count,
        evaluable_rate=_rate(evaluable_count, assignment_count),
        exact_rate=_rate(exact_count, comparable_count) if exact_meaningful else None,
        source_overlap_rate=_rate(overlap_count, comparable_count),
        source_containment_rate=_rate(containment_count, comparable_count),
    )


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(int(row[key]) for row in rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _render_template(template_name: str, context: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(_TEMPLATE_DIR),
        autoescape=select_autoescape(default=False),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(template_name).render(**context).rstrip()


def _template_context(metrics: dict[str, Any]) -> dict[str, Any]:
    source_rows = add_winner_bold(
        [_source_template_row(row) for row in metrics["source_recovery"]],
        [
            WinnerColumn("exact_or_top1_rate", "exact_or_top1", "exact_or_top1_markdown"),
            WinnerColumn("top3_rate", "top3", "top3_markdown"),
            WinnerColumn("top5_rate", "top5", "top5_markdown"),
            WinnerColumn("mrr_value", "mrr", "mrr_markdown"),
            WinnerColumn("median_rank_value", "median_rank", "median_rank_markdown", "lower"),
        ],
    )
    phase_rows = add_winner_bold(
        [_phase_template_row(row) for row in metrics["phase_evidence"]],
        [
            WinnerColumn("evaluable_rate", "evaluable", "evaluable_markdown"),
            WinnerColumn("exact_rate", "exact", "exact_markdown"),
            WinnerColumn("source_overlap_rate", "overlap", "overlap_markdown"),
            WinnerColumn("source_containment_rate", "containment", "containment_markdown"),
        ],
    )
    diagnostic_rows = add_winner_bold(
        [_source_diagnostic_template_row(row) for row in metrics["source_diagnostics"]],
        [
            WinnerColumn("recovery_rate", "recovery", "recovery_markdown"),
            WinnerColumn(
                "source_dominance_rate",
                "source_dominance",
                "source_dominance_markdown",
            ),
            WinnerColumn("source_assignment_share_mean", "source_share", "source_share_markdown"),
            WinnerColumn(
                "assigned_guideline_count_mean",
                "assigned_guidelines",
                "assigned_guidelines_markdown",
                "lower",
            ),
            WinnerColumn(
                "assigned_event_coverage_mean",
                "assigned_event_coverage",
                "assigned_event_coverage_markdown",
            ),
            WinnerColumn("source_read_rate", "source_read", "source_read_markdown"),
        ],
    )
    agent_source = _find_row(metrics["source_recovery"], "Standard final assignments")
    agent_diagnostics = _find_row(
        metrics["source_diagnostics"],
        "Standard final assignments",
    )
    bm25_parsed_source = _find_row(metrics["source_recovery"], "BM25 parsed guideline")
    bm25_raw_source = _find_row(metrics["source_recovery"], "BM25 original markdown")
    agent_phase = _find_row(metrics["phase_evidence"], "Standard phase assignment")
    bm25_parsed_phase = _find_row(metrics["phase_evidence"], "BM25 parsed phase")
    return {
        "source_rows": source_rows,
        "diagnostic_rows": diagnostic_rows,
        "phase_rows": phase_rows,
        "macros": {
            "case_count": str(metrics["case_count"]),
            "agent_runs_per_case": _optional_runs_per_case(
                agent_source["runs"],
                agent_source["cases"],
            ),
            "agent_source_recovery_rate": _tex_percent(agent_source["exact_or_top1_rate"]),
            "agent_source_recovery_count": str(agent_source["exact_or_top1_count"]),
            "agent_source_dominance_rate": _tex_percent(agent_diagnostics["source_dominance_rate"]),
            "agent_source_assignment_share_mean": _tex_percent(
                agent_diagnostics["source_assignment_share_mean"]
            ),
            "agent_assigned_guideline_count_mean": _one_decimal(
                agent_diagnostics["assigned_guideline_count_mean"]
            ),
            "agent_assigned_event_coverage_mean": _tex_percent(
                agent_diagnostics["assigned_event_coverage_mean"]
            ),
            "agent_source_read_rate": _tex_percent(agent_diagnostics["source_read_rate"]),
            "bm25_parsed_source_top1": _tex_percent(bm25_parsed_source["exact_or_top1_rate"]),
            "bm25_raw_source_top1": _tex_percent(bm25_raw_source["exact_or_top1_rate"]),
            "bm25_parsed_source_mrr": _decimal(bm25_parsed_source["mrr"]),
            "bm25_raw_source_mrr": _decimal(bm25_raw_source["mrr"]),
            "agent_phase_exact": _tex_percent(agent_phase["exact_rate"]),
            "agent_phase_overlap": _tex_percent(agent_phase["source_overlap_rate"]),
            "agent_phase_containment": _tex_percent(agent_phase["source_containment_rate"]),
            "bm25_parsed_phase_exact": _tex_percent(bm25_parsed_phase["exact_rate"]),
            "bm25_parsed_phase_overlap": _tex_percent(bm25_parsed_phase["source_overlap_rate"]),
            "bm25_parsed_phase_containment": _tex_percent(
                bm25_parsed_phase["source_containment_rate"]
            ),
        },
    }


def _find_row(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    for row in rows:
        if row["method"] == method:
            return row
    raise KeyError(method)


def _source_template_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": _tex(row["method"]),
        "runs": _optional_int(row["runs"]),
        "runs_per_case": _optional_runs_per_case(row["runs"], row["cases"]),
        "cases": str(row["cases"]),
        "exact_or_top1_rate": row["exact_or_top1_rate"],
        "exact_or_top1": _tex_count_rate(
            row["exact_or_top1_count"],
            row["exact_or_top1_rate"],
        ),
        "top3_rate": row["top3_rate"],
        "top3": _tex_optional_percent(row["top3_rate"]),
        "top5_rate": row["top5_rate"],
        "top5": _tex_optional_percent(row["top5_rate"]),
        "mrr_value": row["mrr"],
        "mrr": _optional_decimal(row["mrr"]),
        "mrr_markdown": _optional_decimal(row["mrr"]),
        "median_rank_value": row["median_rank"],
        "median_rank": _optional_rank(row["median_rank"]),
        "median_rank_markdown": _optional_rank(row["median_rank"]),
        "exact_or_top1_markdown": _count_rate(
            row["exact_or_top1_count"],
            row["exact_or_top1_rate"],
        ),
        "top3_markdown": _optional_percent(row["top3_rate"]),
        "top5_markdown": _optional_percent(row["top5_rate"]),
    }


def _phase_template_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": _tex(row["method"]),
        "runs": _optional_int(row["runs"]),
        "runs_per_case": _optional_runs_per_case(row["runs"], row["cases"]),
        "cases": _optional_int(row["cases"]),
        "assignments": str(row["assignments"]),
        "evaluable_rate": row["evaluable_rate"],
        "evaluable": _tex_count_rate(row["evaluable_count"], row["evaluable_rate"]),
        "exact_rate": row["exact_rate"],
        "exact": _tex_optional_percent(row["exact_rate"]),
        "source_overlap_rate": row["source_overlap_rate"],
        "overlap": _tex_percent(row["source_overlap_rate"]),
        "source_containment_rate": row["source_containment_rate"],
        "containment": _tex_percent(row["source_containment_rate"]),
        "evaluable_markdown": _count_rate(row["evaluable_count"], row["evaluable_rate"]),
        "exact_markdown": _optional_percent(row["exact_rate"]),
        "overlap_markdown": _percent(row["source_overlap_rate"]),
        "containment_markdown": _percent(row["source_containment_rate"]),
    }


def _source_diagnostic_template_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": _tex(row["method"]),
        "runs": str(row["runs"]),
        "runs_per_case": _optional_runs_per_case(row["runs"], row["cases"]),
        "cases": str(row["cases"]),
        "recovery_rate": row["recovery_rate"],
        "recovery": _tex_percent(row["recovery_rate"]),
        "recovery_markdown": _percent(row["recovery_rate"]),
        "source_dominance_rate": row["source_dominance_rate"],
        "source_dominance": _tex_percent(row["source_dominance_rate"]),
        "source_dominance_markdown": _percent(row["source_dominance_rate"]),
        "source_assignment_share_mean": row["source_assignment_share_mean"],
        "source_share": _tex_percent(row["source_assignment_share_mean"]),
        "source_share_markdown": _percent(row["source_assignment_share_mean"]),
        "assigned_guideline_count_mean": row["assigned_guideline_count_mean"],
        "assigned_guidelines": _one_decimal(row["assigned_guideline_count_mean"]),
        "assigned_guidelines_markdown": _one_decimal(row["assigned_guideline_count_mean"]),
        "assigned_event_coverage_mean": row["assigned_event_coverage_mean"],
        "assigned_event_coverage": _tex_percent(row["assigned_event_coverage_mean"]),
        "assigned_event_coverage_markdown": _percent(row["assigned_event_coverage_mean"]),
        "source_read_rate": row["source_read_rate"],
        "source_read": _tex_percent(row["source_read_rate"]),
        "source_read_markdown": _percent(row["source_read_rate"]),
    }


def _count_rate(count: int | None, rate: float | None) -> str:
    if count is None or rate is None:
        return "n/a"
    return f"{count} ({_percent(rate)})"


def _tex_count_rate(count: int | None, rate: float | None) -> str:
    if count is None or rate is None:
        return r"\multicolumn{1}{c}{n/a}"
    return f"{count} ({_tex_percent(rate)})"


def _optional_runs_per_case(run_count: int | None, case_count: int | None) -> str:
    if run_count is None or case_count is None or case_count == 0:
        return "n/a"
    value = run_count / case_count
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _optional_percent(value: float | None) -> str:
    return "n/a" if value is None else _percent(value)


def _tex_optional_percent(value: float | None) -> str:
    return r"\multicolumn{1}{c}{n/a}" if value is None else _tex_percent(value)


def _optional_decimal(value: float | None) -> str:
    return "n/a" if value is None else _decimal(value)


def _optional_rank(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value.is_integer():
        return str(int(value))
    return f"{value:.1f}"


def _optional_int(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _tex_percent(value: float | None) -> str:
    if value is None:
        return r"\multicolumn{1}{c}{n/a}"
    return f"{100 * value:.1f}\\%"


def _decimal(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _one_decimal(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}"


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _tex(value: str) -> str:
    return value.replace("_", r"\_")


if __name__ == "__main__":
    main()
