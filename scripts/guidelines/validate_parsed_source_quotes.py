"""Validate parsed guideline source quotes against their markdown inputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from causaract.guideline_parsing.models import GuidelineSummary
from causaract.guideline_parsing.parser import validate_source_quotes


@dataclass(frozen=True)
class GuidelineQuoteValidation:
    guideline_id: str
    parsed_path: Path
    markdown_path: Path
    errors: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate parsed guideline source_quotes against source markdown.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        required=True,
        help="Directory containing <guideline_id>.parsed.json files.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        required=True,
        help="Directory containing guideline markdown files.",
    )
    parser.add_argument(
        "--markdown-suffix",
        default=".md",
        help="Suffix for markdown files. Defaults to '.md'.",
    )
    return parser.parse_args()


def guideline_id_from_parsed_path(path: Path) -> str:
    suffix = ".parsed.json"
    if not path.name.endswith(suffix):
        msg = f"Parsed guideline filename must end with {suffix!r}: {path}"
        raise ValueError(msg)
    return path.name[: -len(suffix)]


def validate_guideline(
    parsed_path: Path,
    *,
    markdown_dir: Path,
    markdown_suffix: str,
) -> GuidelineQuoteValidation:
    guideline_id = guideline_id_from_parsed_path(parsed_path)
    markdown_path = markdown_dir / f"{guideline_id}{markdown_suffix}"
    if not markdown_path.exists():
        return GuidelineQuoteValidation(
            guideline_id=guideline_id,
            parsed_path=parsed_path,
            markdown_path=markdown_path,
            errors=[f"missing markdown file: {markdown_path}"],
        )

    summary = GuidelineSummary.model_validate_json(parsed_path.read_text())
    source_text = markdown_path.read_text()
    errors = validate_source_quotes(source_text, summary)
    return GuidelineQuoteValidation(
        guideline_id=guideline_id,
        parsed_path=parsed_path,
        markdown_path=markdown_path,
        errors=errors,
    )


def main() -> None:
    args = parse_args()
    parsed_paths = sorted(args.parsed_dir.glob("*.parsed.json"))
    results = [
        validate_guideline(
            parsed_path,
            markdown_dir=args.markdown_dir,
            markdown_suffix=str(args.markdown_suffix),
        )
        for parsed_path in parsed_paths
    ]
    failed = [result for result in results if not result.is_valid]

    print(f"validated {len(results)} parsed guideline(s)")
    print(f"valid: {len(results) - len(failed)}")
    print(f"invalid: {len(failed)}")
    for result in failed:
        print(f"\n{result.guideline_id}")
        print(f"markdown: {result.markdown_path}")
        for error in result.errors:
            print(f"- {error}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
