"""Render thesis macros for stage-level sensitivity analysis results."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ARCHITECTURE_RENDERER = (
    _PROJECT_ROOT / "scripts/evaluation/render_architecture_comparison_tables.py"
)
_BUILD_METRICS_NAME = "_build_metrics"


@dataclass(frozen=True)
class SensitivityRoots:
    synthea_extraction_mini: Path
    e3c_extraction_mini: Path
    synthea_temporal_mini: Path
    e3c_temporal_mini: Path
    synthea_temporal_no_lint: Path
    e3c_temporal_no_lint: Path
    guideline_matching_mini: Path
    guideline_matching_no_terminology: Path
    guideline_matching_no_terminology_mini: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render sensitivity-analysis result macros from evaluation caches.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("thesis/generated/repeatability/sensitivity_result_macros.tex"),
        help="LaTeX macro file to write.",
    )
    parser.add_argument(
        "--eval-cache-root",
        type=Path,
        default=Path("data/eval_cache"),
        help="Evaluation cache root containing final_ablation_* directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = _sensitivity_roots(args.eval_cache_root)
    macros = _build_macro_values(roots)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_render_tex(macros), encoding="utf-8")
    print(args.output)


def _sensitivity_roots(eval_cache_root: Path) -> SensitivityRoots:
    return SensitivityRoots(
        synthea_extraction_mini=eval_cache_root / "final_ablation_synthea_extraction_gpt5mini_3x",
        e3c_extraction_mini=eval_cache_root / "final_ablation_e3c_extraction_gpt5mini_3x",
        synthea_temporal_mini=eval_cache_root / "final_ablation_synthea_temporal_gpt5mini_3x",
        e3c_temporal_mini=eval_cache_root / "final_ablation_e3c_temporal_gpt5mini_3x",
        synthea_temporal_no_lint=eval_cache_root / "final_ablation_synthea_temporal_no_lint_3x",
        e3c_temporal_no_lint=eval_cache_root / "final_ablation_e3c_temporal_no_lint_3x",
        guideline_matching_mini=eval_cache_root / "final_ablation_guideline_matching_gpt5mini_3x",
        guideline_matching_no_terminology=eval_cache_root
        / "final_ablation_guideline_matching_no_terminology_3x",
        guideline_matching_no_terminology_mini=eval_cache_root
        / "final_ablation_guideline_matching_no_terminology_gpt5mini_3x",
    )


def _build_macro_values(roots: SensitivityRoots) -> dict[str, str]:
    synthea_extraction_mini = _sequential_track_metrics(roots.synthea_extraction_mini, "synthea")
    e3c_extraction_mini = _sequential_track_metrics(roots.e3c_extraction_mini, "e3c")
    synthea_temporal_mini = _sequential_track_metrics(roots.synthea_temporal_mini, "synthea")
    e3c_temporal_mini = _sequential_track_metrics(roots.e3c_temporal_mini, "e3c")
    synthea_temporal_no_lint = _sequential_track_metrics(roots.synthea_temporal_no_lint, "synthea")
    e3c_temporal_no_lint = _sequential_track_metrics(roots.e3c_temporal_no_lint, "e3c")
    guideline_matching_mini = _sequential_track_metrics(
        roots.guideline_matching_mini,
        "guideline_derived",
    )
    guideline_matching_no_terminology = _sequential_track_metrics(
        roots.guideline_matching_no_terminology,
        "guideline_derived",
    )
    guideline_matching_no_terminology_mini = _sequential_track_metrics(
        roots.guideline_matching_no_terminology_mini,
        "guideline_derived",
    )

    no_terminology_phase_overlap = _phase_overlap_rate(roots.guideline_matching_no_terminology)
    no_terminology_mini_phase_overlap = _phase_overlap_rate(
        roots.guideline_matching_no_terminology_mini,
    )

    return {
        "SensitivityExtractionMiniSyntheaEventFOneRate": _tex_percent(
            _rate_value(synthea_extraction_mini, "event_f1"),
        ),
        "SensitivityExtractionMiniEThreeCEventFOneMean": _tex_percent(
            _rate_value(e3c_extraction_mini, "event_f1"),
        ),
        "SensitivityTemporalMiniSyntheaFOneRate": _tex_percent(
            _rate_value(synthea_temporal_mini, "temporal_f1"),
        ),
        "SensitivityTemporalMiniEThreeCFOneMean": _tex_percent(
            _rate_value(e3c_temporal_mini, "temporal_f1"),
        ),
        "SensitivityTemporalNoLintSyntheaFOneRate": _tex_percent(
            _rate_value(synthea_temporal_no_lint, "temporal_f1"),
        ),
        "SensitivityTemporalNoLintEThreeCFOneMean": _tex_percent(
            _rate_value(e3c_temporal_no_lint, "temporal_f1"),
        ),
        "SensitivityGuidelineMatchingMiniExactSourceRecoveryRate": _tex_percent(
            _rate_value(guideline_matching_mini, "exact_recovery_rate"),
        ),
        "SensitivityGuidelineNoTerminologyExactSourceRecoveryRate": _tex_percent(
            _rate_value(guideline_matching_no_terminology, "exact_recovery_rate"),
        ),
        "SensitivityGuidelineNoTerminologyPhaseOverlapRate": _tex_percent(
            no_terminology_phase_overlap,
        ),
        "SensitivityGuidelineNoTerminologyMiniExactSourceRecoveryRate": _tex_percent(
            _rate_value(guideline_matching_no_terminology_mini, "exact_recovery_rate"),
        ),
        "SensitivityGuidelineNoTerminologyMiniPhaseOverlapRate": _tex_percent(
            no_terminology_mini_phase_overlap,
        ),
    }


def _sequential_track_metrics(root: Path, track: str) -> dict[str, Any]:
    metrics = _architecture_metrics_builder()(root)
    by_backend = metrics["by_backend"]
    sequential_metrics = by_backend["sequential"]
    track_metrics = sequential_metrics[track]
    if not isinstance(track_metrics, dict):
        raise TypeError(f"Expected mapping for track metrics at {root}:{track}")
    return track_metrics


def _rate_value(metrics: dict[str, Any], key: str) -> float:
    value = metrics[key]
    if not isinstance(value, int | float):
        raise TypeError(f"Expected numeric metric for {key}, got {type(value).__name__}")
    return float(value)


def _phase_overlap_rate(root: Path) -> float:
    comparable_count = 0
    overlap_count = 0
    report_pattern = "sequential/guideline_derived/*/phase_quote_alignment_report_repeat_*.json"
    for report_path in sorted(root.glob(report_pattern)):
        report = _read_json(report_path)
        summary = report["summary"]
        comparable_count += _int_value(summary, "comparable_phase_quote_count")
        overlap_count += int(
            summary.get(
                "overlapping_phase_or_event_quote_match_count",
                summary.get("overlapping_phase_quote_match_count", 0),
            ),
        )
    if comparable_count == 0:
        return 0.0
    return overlap_count / comparable_count


def _architecture_metrics_builder() -> Callable[[Path], dict[str, Any]]:
    module = _load_module(_ARCHITECTURE_RENDERER)
    build_metrics = getattr(module, _BUILD_METRICS_NAME)
    if not callable(build_metrics):
        raise TypeError("_build_metrics is not callable")
    return build_metrics


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected object in {path}")
    return data


def _int_value(data: dict[str, Any], key: str) -> int:
    value = data[key]
    if not isinstance(value, int):
        raise TypeError(f"Expected integer for {key}, got {type(value).__name__}")
    return value


def _tex_percent(rate: float) -> str:
    return f"{rate * 100:.1f}\\%"


def _tex_decimal(rate: float) -> str:
    return f"{rate:.2f}"


def _render_tex(macros: dict[str, str]) -> str:
    lines = [
        "% Generated by scripts/evaluation/render_sensitivity_result_macros.py.",
        "% Do not edit manually.",
    ]
    for name, value in macros.items():
        lines.append(rf"\providecommand{{\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
