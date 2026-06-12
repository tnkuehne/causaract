"""Render all thesis evaluation table fragments from explicit evaluation roots."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Synthea, E3C, and guideline-derived thesis tables.",
    )
    parser.add_argument("--synthea-root", type=Path, required=True)
    parser.add_argument("--e3c-root", type=Path, required=True)
    parser.add_argument("--guideline-root", type=Path, required=True)
    parser.add_argument("--architecture-root", type=Path)
    parser.add_argument("--extraction-baselines", type=Path, required=True)
    parser.add_argument("--synthea-temporal-baselines", type=Path, required=True)
    parser.add_argument("--e3c-temporal-baselines", type=Path)
    parser.add_argument("--guideline-bm25", type=Path, required=True)
    parser.add_argument(
        "--synthea-extraction-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
    )
    parser.add_argument(
        "--synthea-temporal-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
    )
    parser.add_argument(
        "--e3c-extraction-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
    )
    parser.add_argument(
        "--e3c-temporal-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
    )
    parser.add_argument(
        "--guideline-ablation",
        action="append",
        default=[],
        metavar="LABEL=ROOT",
    )
    parser.add_argument(
        "--repeatability-output-dir",
        type=Path,
        default=Path("thesis/generated/repeatability"),
    )
    parser.add_argument("--guideline-output-dir", type=Path, default=Path("thesis/generated"))
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/eval_cache/rendered_tables"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_output_dir = Path(args.data_output_dir)
    _run(
        [
            sys.executable,
            "scripts/synthea/render_synthea_eval_tables.py",
            "--repeatability-root",
            str(args.synthea_root),
            "--data-output-dir",
            str(data_output_dir / "synthea"),
            "--tex-output-dir",
            str(args.repeatability_output_dir),
            "--temporal-baselines",
            str(args.synthea_temporal_baselines),
            "--extraction-baselines",
            str(args.extraction_baselines),
            *_repeat_args("--extraction-ablation", args.synthea_extraction_ablation),
            *_repeat_args("--temporal-ablation", args.synthea_temporal_ablation),
        ]
    )
    e3c_command = [
        sys.executable,
        "scripts/evaluation/render_e3c_eval_tables.py",
        "--repeatability-root",
        str(args.e3c_root),
        "--data-output-dir",
        str(data_output_dir / "e3c"),
        "--tex-output-dir",
        str(args.repeatability_output_dir),
        "--extraction-baselines",
        str(args.extraction_baselines),
        *_repeat_args("--extraction-ablation", args.e3c_extraction_ablation),
        *_repeat_args("--temporal-ablation", args.e3c_temporal_ablation),
    ]
    if args.e3c_temporal_baselines is not None:
        e3c_command.extend(["--temporal-baselines", str(args.e3c_temporal_baselines)])
    _run(e3c_command)
    _run(
        [
            sys.executable,
            "scripts/guidelines/render_guideline_eval_tables.py",
            "--agent-root",
            str(args.guideline_root),
            "--bm25",
            str(args.guideline_bm25),
            "--data-output-dir",
            str(data_output_dir / "guideline_derived"),
            "--tex-output-dir",
            str(args.guideline_output_dir),
            *_repeat_args("--agent-ablation", args.guideline_ablation),
        ]
    )
    if args.architecture_root is not None:
        _run(
            [
                sys.executable,
                "scripts/evaluation/render_architecture_comparison_tables.py",
                "--repeatability-root",
                str(args.architecture_root),
                "--data-output-dir",
                str(data_output_dir / "architecture_comparison"),
                "--tex-output-dir",
                str(args.repeatability_output_dir),
            ]
        )


def _repeat_args(flag: str, values: list[str]) -> list[str]:
    args: list[str] = []
    for value in values:
        args.extend([flag, value])
    return args


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
