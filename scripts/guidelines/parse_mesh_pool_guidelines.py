"""Parse all guidelines belonging to one or more MeSH-derived pools."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from tqdm import tqdm

from causaract.evaluation.langfuse_tracing import evaluation_span
from causaract.guideline_parsing.parser import GuidelineParser
from causaract.guideline_parsing.preprocessing import NanoSectionClassifier
from causaract.umls.repository import UmlsLookup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse missing guideline summaries for MeSH-derived guideline pools.",
    )
    parser.add_argument(
        "--pool",
        action="append",
        help="Pool id to parse. May be repeated. Defaults to all pools.",
    )
    parser.add_argument(
        "--pool-file",
        type=Path,
        default=Path("data/guidelines/mesh_guideline_pools.json"),
        help="Path to mesh_guideline_pools.json.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
        help="Directory containing parsed markdown files named <guideline_id>.md.",
    )
    parser.add_argument(
        "--markdown-suffix",
        default=".md",
        help=(
            "Filename suffix for selected guideline input files. Use '.filtered.md' with "
            "--markdown-dir data/guidelines/ECRI-filtered to parse already-filtered inputs."
        ),
    )
    parser.add_argument(
        "--source-markdown-dir",
        type=Path,
        help=(
            "Directory containing original markdown files for metadata.source_file. "
            "Defaults to --markdown-dir, or the sibling directory without '-filtered' when "
            "--markdown-suffix is '.filtered.md'."
        ),
    )
    parser.add_argument(
        "--source-markdown-suffix",
        default=".md",
        help="Filename suffix for original markdown source files used in metadata.source_file.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Directory where <guideline_id>.parsed.json files are written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Parse at most N selected guidelines.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Reparse guidelines even when parsed JSON already exists.",
    )
    parser.add_argument(
        "--existing-parsed-only",
        action="store_true",
        help="Only select pool members that already have a parsed JSON file in --parsed-dir.",
    )
    parser.add_argument(
        "--existing-parsed-reference-dir",
        type=Path,
        help=(
            "Reference directory for --existing-parsed-only selection. Defaults to --parsed-dir. "
            "Use this when --parsed-dir is an empty resumable output directory."
        ),
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Parse raw markdown directly without section preprocessing.",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Disable the nano preprocessing classifier and keep ambiguous sections.",
    )
    parser.add_argument(
        "--run-id",
        default="guideline-parsing",
        help="Stable Langfuse evaluation run id for guideline parsing usage/cost export.",
    )
    parser.add_argument(
        "--quote-repair-debug-dir",
        type=Path,
        help=(
            "Directory for JSON debug records from source quote repair attempts. "
            "When set, quote-only repair patches are also printed."
        ),
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    jobs = _select_jobs(
        pool_file=args.pool_file,
        requested_pools=set(args.pool) if args.pool else None,
        markdown_dir=args.markdown_dir,
        markdown_suffix=str(args.markdown_suffix),
        source_markdown_dir=args.source_markdown_dir
        or _default_source_markdown_dir(
            markdown_dir=args.markdown_dir,
            markdown_suffix=str(args.markdown_suffix),
        ),
        source_markdown_suffix=str(args.source_markdown_suffix),
        parsed_dir=args.parsed_dir,
        existing_parsed_reference_dir=args.existing_parsed_reference_dir or args.parsed_dir,
        refresh=args.refresh,
        existing_parsed_only=args.existing_parsed_only,
        limit=args.limit,
    )

    print(f"Selected {len(jobs)} guideline(s) for parsing.")
    if not jobs:
        return

    args.parsed_dir.mkdir(parents=True, exist_ok=True)
    classifier = None if args.no_model else NanoSectionClassifier()
    lookup = UmlsLookup()
    try:
        parser = GuidelineParser(
            lookup,
            classifier=classifier,
            quote_repair_debug_dir=args.quote_repair_debug_dir,
        )
        for job in tqdm(jobs, unit="guideline"):
            guideline_id = str(job["guideline_id"])
            pool_id = str(job["pool_id"])
            markdown_path = Path(job["markdown_path"])
            source_markdown_path = Path(job["source_markdown_path"])
            output_path = args.parsed_dir / f"{guideline_id}.parsed.json"
            if args.skip_preprocessing:
                with evaluation_span(
                    track="guideline_parsing",
                    stage="structured_parsing",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id=pool_id,
                ):
                    summary = await parser.parse_filtered_file(
                        markdown_path,
                        metadata_source_path=source_markdown_path,
                    )
            else:
                with evaluation_span(
                    track="guideline_parsing",
                    stage="section_filtering",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id=pool_id,
                ):
                    preprocessing = await parser.preprocess_file(markdown_path)
                with evaluation_span(
                    track="guideline_parsing",
                    stage="structured_parsing",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id=pool_id,
                ):
                    summary = await parser.parse_text(
                        preprocessing.filtered_markdown,
                        source_path=markdown_path,
                        metadata_source_path=source_markdown_path,
                    )
            output_path.write_text(summary.model_dump_json(indent=2) + "\n")
            tqdm.write(f"parsed {guideline_id}")
    finally:
        lookup.close()


def _select_jobs(
    *,
    pool_file: Path,
    requested_pools: set[str] | None,
    markdown_dir: Path,
    markdown_suffix: str,
    source_markdown_dir: Path,
    source_markdown_suffix: str,
    parsed_dir: Path,
    existing_parsed_reference_dir: Path,
    refresh: bool,
    existing_parsed_only: bool,
    limit: int | None,
) -> list[dict[str, Path | str]]:
    pool_data = json.loads(pool_file.read_text())
    jobs: list[dict[str, Path | str]] = []
    missing_markdown: list[str] = []
    missing_source_markdown: list[str] = []
    selected_guideline_ids: set[str] = set()

    for pool in pool_data["pools"]:
        pool_id = pool["definition"]["pool_id"]
        if requested_pools is not None and pool_id not in requested_pools:
            continue
        for member in pool["members"]:
            guideline_id = member["guideline_id"]
            if guideline_id in selected_guideline_ids:
                continue
            markdown_path = markdown_dir / f"{guideline_id}{markdown_suffix}"
            source_markdown_path = source_markdown_dir / f"{guideline_id}{source_markdown_suffix}"
            parsed_path = parsed_dir / f"{guideline_id}.parsed.json"
            reference_parsed_path = existing_parsed_reference_dir / f"{guideline_id}.parsed.json"
            if existing_parsed_only and not reference_parsed_path.exists():
                continue
            if not markdown_path.exists():
                missing_markdown.append(guideline_id)
                continue
            if not source_markdown_path.exists():
                missing_source_markdown.append(guideline_id)
                continue
            if parsed_path.exists() and not refresh:
                continue
            jobs.append(
                {
                    "pool_id": pool_id,
                    "guideline_id": guideline_id,
                    "markdown_path": markdown_path,
                    "source_markdown_path": source_markdown_path,
                }
            )
            selected_guideline_ids.add(guideline_id)
            if limit is not None and len(jobs) >= limit:
                return jobs

    if missing_markdown:
        missing = "\n".join(f"- {guideline_id}" for guideline_id in missing_markdown)
        raise FileNotFoundError(f"Missing markdown for pool member(s):\n{missing}")
    if missing_source_markdown:
        missing = "\n".join(f"- {guideline_id}" for guideline_id in missing_source_markdown)
        raise FileNotFoundError(f"Missing source markdown for pool member(s):\n{missing}")
    return jobs


def _default_source_markdown_dir(*, markdown_dir: Path, markdown_suffix: str) -> Path:
    if markdown_suffix == ".filtered.md" and markdown_dir.name.endswith("-filtered"):
        return markdown_dir.with_name(markdown_dir.name.removesuffix("-filtered"))
    return markdown_dir


if __name__ == "__main__":
    asyncio.run(main())
