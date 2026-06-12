"""Standalone command-line entry point for guideline preprocessing."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from causaract.guideline_parsing.preprocessing import GuidelinePreprocessor, NanoSectionClassifier


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess guideline markdown for downstream parsing.",
    )
    parser.add_argument("path", type=Path, help="Path to a guideline markdown file.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the filtered markdown.",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        help="Optional path to write a JSON report with section decisions and stats.",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Disable the nano section classifier and keep ambiguous sections.",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Optional JSON file updated during preprocessing with section-by-section progress.",
    )
    return parser


async def _run(
    path: Path,
    *,
    output: Path | None,
    json_report: Path | None,
    no_model: bool,
    progress_file: Path | None,
) -> int:
    classifier = None if no_model else NanoSectionClassifier()
    preprocessor = GuidelinePreprocessor(classifier=classifier, progress_path=progress_file)
    result = await preprocessor.preprocess_file(path)

    if output is not None:
        output.write_text(result.filtered_markdown)
    else:
        print(result.filtered_markdown)

    if json_report is not None:
        json_report.write_text(result.model_dump_json(indent=2))

    print(
        f"Kept {result.stats.kept_section_count}/{result.stats.original_section_count} "
        f"sections; {result.stats.filtered_character_count}/"
        f"{result.stats.original_character_count} characters."
    )
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(
        asyncio.run(
            _run(
                args.path,
                output=args.output,
                json_report=args.json_report,
                no_model=args.no_model,
                progress_file=args.progress_file,
            )
        )
    )


if __name__ == "__main__":
    main()
