"""Materialize filtered markdown for selected MeSH-derived guideline pool members."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from tqdm import tqdm

from causaract.guideline_parsing.preprocessing import (
    GuidelinePreprocessor,
    NanoSectionClassifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess missing filtered guideline markdown for MeSH pool members.",
    )
    parser.add_argument(
        "--pool",
        action="append",
        help="Pool id to preprocess. May be repeated. Defaults to all pools.",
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
        help="Directory containing raw guideline markdown files named <guideline_id>.md.",
    )
    parser.add_argument(
        "--filtered-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-filtered"),
        help="Directory where <guideline_id>.filtered.md files are written.",
    )
    parser.add_argument(
        "--existing-parsed-reference-dir",
        type=Path,
        required=True,
        help="Reference parsed directory defining the guideline ids to materialize.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Preprocess at most N selected missing guidelines.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Recreate filtered markdown even when it already exists.",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Disable the nano section classifier and keep ambiguous sections.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    jobs = _select_jobs(
        pool_file=args.pool_file,
        requested_pools=set(args.pool) if args.pool else None,
        markdown_dir=args.markdown_dir,
        filtered_dir=args.filtered_dir,
        existing_parsed_reference_dir=args.existing_parsed_reference_dir,
        refresh=bool(args.refresh),
        limit=args.limit,
    )

    print(f"Selected {len(jobs)} guideline(s) for preprocessing.")
    if not jobs:
        return

    args.filtered_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.filtered_dir / "reports"
    progress_dir = args.filtered_dir / "progress"
    reports_dir.mkdir(parents=True, exist_ok=True)
    progress_dir.mkdir(parents=True, exist_ok=True)

    classifier = None if args.no_model else NanoSectionClassifier()
    for job in tqdm(jobs, unit="guideline"):
        guideline_id = str(job["guideline_id"])
        markdown_path = Path(job["markdown_path"])
        filtered_path = Path(job["filtered_path"])
        report_path = reports_dir / f"{guideline_id}.preprocessing.json"
        progress_path = progress_dir / f"{guideline_id}.progress.json"

        preprocessor = GuidelinePreprocessor(
            classifier=classifier,
            progress_path=progress_path,
        )
        result = await preprocessor.preprocess_file(markdown_path)
        filtered_path.write_text(result.filtered_markdown)
        report_path.write_text(result.model_dump_json(indent=2) + "\n")
        tqdm.write(
            f"filtered {guideline_id}: "
            f"{result.stats.kept_section_count}/{result.stats.original_section_count} "
            "sections kept"
        )


def _select_jobs(
    *,
    pool_file: Path,
    requested_pools: set[str] | None,
    markdown_dir: Path,
    filtered_dir: Path,
    existing_parsed_reference_dir: Path,
    refresh: bool,
    limit: int | None,
) -> list[dict[str, Path | str]]:
    pool_data = json.loads(pool_file.read_text())
    jobs: list[dict[str, Path | str]] = []
    missing_markdown: list[str] = []
    selected_guideline_ids: set[str] = set()

    for pool in pool_data["pools"]:
        pool_id = str(pool["definition"]["pool_id"])
        if requested_pools is not None and pool_id not in requested_pools:
            continue
        for member in pool["members"]:
            guideline_id = str(member["guideline_id"])
            if guideline_id in selected_guideline_ids:
                continue
            selected_guideline_ids.add(guideline_id)

            reference_parsed_path = existing_parsed_reference_dir / f"{guideline_id}.parsed.json"
            if not reference_parsed_path.exists():
                continue

            markdown_path = markdown_dir / f"{guideline_id}.md"
            if not markdown_path.exists():
                missing_markdown.append(guideline_id)
                continue

            filtered_path = filtered_dir / f"{guideline_id}.filtered.md"
            if filtered_path.exists() and not refresh:
                continue

            jobs.append(
                {
                    "pool_id": pool_id,
                    "guideline_id": guideline_id,
                    "markdown_path": markdown_path,
                    "filtered_path": filtered_path,
                }
            )
            if limit is not None and len(jobs) >= limit:
                return jobs

    if missing_markdown:
        missing = "\n".join(f"- {guideline_id}" for guideline_id in missing_markdown)
        raise FileNotFoundError(f"Missing raw markdown for target guideline(s):\n{missing}")
    return jobs


if __name__ == "__main__":
    asyncio.run(main())
