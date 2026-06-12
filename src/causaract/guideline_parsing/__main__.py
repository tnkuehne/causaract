"""Command-line entry point for guideline preprocessing and parsing."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from causaract.guideline_parsing.parser import GuidelineParser
from causaract.guideline_parsing.preprocessing import GuidelinePreprocessor, NanoSectionClassifier
from causaract.umls.repository import UmlsLookup


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess or parse clinical guideline markdown.",
    )
    parser.add_argument("path", type=Path, help="Path to a guideline markdown file.")
    parser.add_argument(
        "--mode",
        choices=("parse", "preprocess"),
        default="parse",
        help="Run full parsing or preprocessing only.",
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Parse the input file directly without running guideline preprocessing first.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the main output.",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        help="Optional path to write a preprocessing JSON report.",
    )
    parser.add_argument(
        "--filtered-output",
        type=Path,
        help="Optional path to write the filtered markdown used by the parser.",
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


async def _run_preprocess(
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


async def _run_parse(
    path: Path,
    *,
    skip_preprocessing: bool,
    output: Path | None,
    filtered_output: Path | None,
    json_report: Path | None,
    no_model: bool,
    progress_file: Path | None,
) -> int:
    classifier = None if no_model else NanoSectionClassifier()
    lookup = UmlsLookup()
    try:
        parser = GuidelineParser(
            lookup,
            classifier=classifier,
            progress_path=progress_file,
        )
        if skip_preprocessing:
            summary = await parser.parse_filtered_file(path)
        else:
            preprocessing = await parser.preprocess_file(path)
            if filtered_output is not None:
                filtered_output.write_text(preprocessing.filtered_markdown)
            if json_report is not None:
                json_report.write_text(preprocessing.model_dump_json(indent=2))

            summary = await parser.parse_text(preprocessing.filtered_markdown, source_path=path)
    finally:
        lookup.close()

    rendered_output = summary.model_dump_json(indent=2)
    canonical_output = _default_parsed_output_path(path)
    canonical_output.parent.mkdir(parents=True, exist_ok=True)
    canonical_output.write_text(rendered_output)

    if output is not None and output != canonical_output:
        output.write_text(rendered_output)

    print(f"Saved parsed guideline to {canonical_output}")
    if output is not None and output != canonical_output:
        print(f"Wrote additional copy to {output}")
    if output is None:
        print(rendered_output)
    return 0


def _default_parsed_output_path(path: Path) -> Path:
    file_name = path.name
    if file_name.endswith(".filtered.md"):
        base_name = file_name.removesuffix(".filtered.md")
    else:
        base_name = path.stem
    return Path("data/guidelines/ECRI-parsed") / f"{base_name}.parsed.json"


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.mode == "preprocess":
        raise SystemExit(
            asyncio.run(
                _run_preprocess(
                    args.path,
                    output=args.output,
                    json_report=args.json_report,
                    no_model=args.no_model,
                    progress_file=args.progress_file,
                )
            )
        )

    raise SystemExit(
        asyncio.run(
            _run_parse(
                args.path,
                skip_preprocessing=args.skip_preprocessing,
                output=args.output,
                filtered_output=args.filtered_output,
                json_report=args.json_report,
                no_model=args.no_model,
                progress_file=args.progress_file,
            )
        )
    )


if __name__ == "__main__":
    main()
