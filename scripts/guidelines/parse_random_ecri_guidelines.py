"""Parse a deterministic random sample of ECRI markdown guidelines."""

from __future__ import annotations

import argparse
import asyncio
import random
import re
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from causaract.evaluation.langfuse_tracing import evaluation_span
from causaract.guideline_parsing.parser import GuidelineParser
from causaract.guideline_parsing.preprocessing import NanoSectionClassifier
from causaract.umls.repository import UmlsLookup

_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class GuidelineCandidateStats:
    path: Path
    character_count: int
    heading_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse missing ECRI guidelines until the parsed library reaches a target size.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
        help="Directory containing <guideline_id>.md files.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Directory where <guideline_id>.parsed.json files are written.",
    )
    parser.add_argument(
        "--target-total",
        type=int,
        default=100,
        help="Desired total number of parsed guidelines after this run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260517,
        help="Random seed used when sample strategy is random.",
    )
    parser.add_argument(
        "--sample-strategy",
        choices=("random", "shortest"),
        default="random",
        help=(
            "How to select missing markdown files. 'shortest' prefers fewer characters and "
            "fewer markdown sections."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Parse at most N sampled guidelines, even if target-total needs more.",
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
        "--dry-run",
        action="store_true",
        help="Print the selected guidelines without parsing them.",
    )
    parser.add_argument(
        "--run-id",
        default="guideline-random-parsing",
        help="Stable Langfuse evaluation run id for guideline parsing usage/cost export.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    jobs = _select_jobs(
        markdown_dir=args.markdown_dir,
        parsed_dir=args.parsed_dir,
        target_total=args.target_total,
        seed=args.seed,
        sample_strategy=args.sample_strategy,
    )
    if args.limit is not None:
        jobs = jobs[: args.limit]

    print(f"Selected {len(jobs)} guideline(s) for parsing.")
    for job in jobs:
        print(job.path.stem)
    if args.dry_run or not jobs:
        return

    args.parsed_dir.mkdir(parents=True, exist_ok=True)
    classifier = None if args.no_model else NanoSectionClassifier()
    lookup = UmlsLookup()
    try:
        parser = GuidelineParser(lookup, classifier=classifier)
        for job in tqdm(jobs, unit="guideline"):
            markdown_path = job.path
            guideline_id = markdown_path.stem
            output_path = args.parsed_dir / f"{guideline_id}.parsed.json"
            if args.skip_preprocessing:
                with evaluation_span(
                    track="guideline_parsing",
                    stage="structured_parsing",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id="random_ecri",
                ):
                    summary = await parser.parse_filtered_file(markdown_path)
            else:
                with evaluation_span(
                    track="guideline_parsing",
                    stage="section_filtering",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id="random_ecri",
                ):
                    preprocessing = await parser.preprocess_file(markdown_path)
                with evaluation_span(
                    track="guideline_parsing",
                    stage="structured_parsing",
                    case_id=guideline_id,
                    repeat_index=0,
                    run_id=args.run_id,
                    pool_id="random_ecri",
                ):
                    summary = await parser.parse_text(
                        preprocessing.filtered_markdown,
                        source_path=markdown_path,
                    )
            output_path.write_text(summary.model_dump_json(indent=2) + "\n")
            tqdm.write(f"parsed {guideline_id}")
    finally:
        lookup.close()


def _select_jobs(
    *,
    markdown_dir: Path,
    parsed_dir: Path,
    target_total: int,
    seed: int,
    sample_strategy: str,
) -> list[GuidelineCandidateStats]:
    existing_ids = {
        path.name.removesuffix(".parsed.json") for path in parsed_dir.glob("*.parsed.json")
    }
    needed_count = target_total - len(existing_ids)
    if needed_count <= 0:
        return []

    candidates = [
        _candidate_stats(path)
        for path in sorted(markdown_dir.glob("*.md"))
        if path.stem not in existing_ids
    ]
    if len(candidates) < needed_count:
        raise ValueError(
            f"Need {needed_count} additional guideline(s), but only {len(candidates)} "
            f"unparsed markdown file(s) are available in {markdown_dir}."
        )

    if sample_strategy == "shortest":
        return sorted(
            candidates,
            key=lambda candidate: (
                candidate.character_count,
                candidate.heading_count,
                candidate.path.name,
            ),
        )[:needed_count]

    rng = random.Random(seed)
    return rng.sample(candidates, needed_count)


def _candidate_stats(path: Path) -> GuidelineCandidateStats:
    text = path.read_text()
    return GuidelineCandidateStats(
        path=path,
        character_count=len(text),
        heading_count=len(_HEADING_RE.findall(text)),
    )


if __name__ == "__main__":
    asyncio.run(main())
