"""Aggregate phase-level quote alignment reports for a case directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.guidelines.probe_phase_quote_alignment import _summary as summarize_rows
from scripts.guidelines.probe_phase_quote_alignment import build_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run phase quote alignment over all case subdirectories.",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Directory containing one subdirectory per generated guideline case.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
        help="Directory containing guideline markdown files.",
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
        required=True,
        help="Path for the aggregate JSON probe report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for case_path in sorted(args.case_dir.iterdir()):
        case_artifact = case_path / "case_artifact.json"
        pipeline_result = case_path / "pipeline_result.json"
        if not case_artifact.exists() or not pipeline_result.exists():
            continue
        report = build_report(
            case_artifact_path=case_artifact,
            pipeline_result_path=pipeline_result,
            markdown_dir=args.markdown_dir,
            markdown_suffix=str(args.markdown_suffix),
            parsed_dir=args.parsed_dir,
        )
        reports.append(
            {
                "originating_guideline_id": report["originating_guideline_id"],
                "case_artifact": report["case_artifact"],
                "pipeline_result": report["pipeline_result"],
                "summary": report["summary"],
            }
        )
        rows.extend(report["rows"])
        case_report_path = case_path / "phase_quote_alignment_report.json"
        case_report_path.write_text(json.dumps(report, indent=2) + "\n")

    aggregate = {
        "case_count": len(reports),
        "summary": summarize_rows(rows),
        "case_reports": reports,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate["summary"], indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
