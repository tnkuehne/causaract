from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from causaract.evaluation.synthea import run_extraction_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate extraction coverage on generated notes.")
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Generated note JSON files. Defaults to all generated Synthea notes.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rerun extraction and overwrite cached extraction output.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Use only cached extraction output and fail if a cache entry is missing.",
    )
    return parser.parse_args()


def default_note_paths(repo_root: Path) -> list[Path]:
    notes_root = repo_root / "data" / "synthea" / "generated_notes"
    return sorted(notes_root.glob("*/*_note.json"))


def output_path_for(note_path: Path) -> Path:
    return note_path.with_name(note_path.name.replace("_note.json", "_extraction_eval.json"))


async def main_async() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    note_paths = args.inputs or default_note_paths(repo_root)
    if args.refresh and args.rescore:
        raise ValueError("--refresh and --rescore cannot be used together")
    for note_path in tqdm(note_paths, desc="Evaluating Synthea extraction", unit="note"):
        evaluation = await run_extraction_evaluation(
            note_path,
            refresh=args.refresh,
            rescore=args.rescore,
        )
        output_path = output_path_for(note_path)
        output_path.write_text(json.dumps(asdict(evaluation), indent=2) + "\n")
        tqdm.write(
            f"{output_path} target_coverage={evaluation.target_coverage:.3f} "
            f"unmapped_events={evaluation.unmapped_event_count} "
            f"terminology_exact={evaluation.terminology_accuracy_exact:.3f} "
            f"terminology_exact_or_related={evaluation.terminology_accuracy_exact_or_related:.3f} "
            f"terminology_exact_or_any_related="
            f"{evaluation.terminology_accuracy_exact_or_any_related:.3f}"
        )


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
