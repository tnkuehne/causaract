from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from causaract.evaluation.synthea import run_matching_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Synthea guideline matching.")
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Generated note JSON files. Defaults to all generated Synthea notes.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rerun guideline matching and overwrite cached matching output.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Use only cached extraction and matching outputs; fail if cache entries are missing.",
    )
    parser.add_argument(
        "--expected-guideline-id",
        action="append",
        default=[],
        help="Expected guideline ID for scoring. Provide once per expected guideline.",
    )
    return parser.parse_args()


def default_note_paths(repo_root: Path) -> list[Path]:
    notes_root = repo_root / "data" / "synthea" / "generated_notes"
    return sorted(notes_root.glob("*/*_note.json"))


def output_path_for(note_path: Path) -> Path:
    return note_path.with_name(note_path.name.replace("_note.json", "_matching_eval.json"))


async def main_async() -> None:
    args = parse_args()
    if args.refresh and args.rescore:
        raise ValueError("--refresh and --rescore cannot be used together")

    repo_root = Path(__file__).resolve().parents[2]
    note_paths = args.inputs or default_note_paths(repo_root)
    expected_guideline_ids = set(args.expected_guideline_id)
    if not expected_guideline_ids:
        raise ValueError("At least one --expected-guideline-id is required for scoring")
    for note_path in tqdm(note_paths, desc="Evaluating Synthea guideline matching", unit="note"):
        evaluation = await run_matching_evaluation(
            note_path,
            expected_guideline_ids=expected_guideline_ids,
            refresh=args.refresh,
            rescore=args.rescore,
        )
        output_path = output_path_for(note_path)
        output_payload = asdict(evaluation)
        output_payload["assignments"] = [
            assignment.model_dump(mode="json") for assignment in evaluation.assignments
        ]
        output_payload["expected_assignment_rate"] = evaluation.expected_assignment_rate
        output_payload["unexpected_assignment_rate"] = evaluation.unexpected_assignment_rate
        output_path.write_text(json.dumps(output_payload, indent=2) + "\n")
        tqdm.write(
            f"{output_path} "
            f"assignments={evaluation.assignment_count} "
            f"expected_rate={evaluation.expected_assignment_rate:.3f} "
            f"unexpected_rate={evaluation.unexpected_assignment_rate:.3f} "
            f"expected_guidelines={len(evaluation.expected_guideline_ids_found)} "
            f"unexpected_guidelines={len(evaluation.unexpected_guideline_ids_found)}"
        )


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
