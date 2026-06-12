from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from causaract.evaluation.synthea import run_temporal_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Synthea temporal reconstruction.")
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Generated note JSON files. Defaults to all generated Synthea notes.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rerun temporal reasoning and overwrite cached temporal output.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Use only cached extraction and temporal outputs; fail if cache entries are missing.",
    )
    return parser.parse_args()


def default_note_paths(repo_root: Path) -> list[Path]:
    notes_root = repo_root / "data" / "synthea" / "generated_notes"
    return sorted(notes_root.glob("*/*_note.json"))


def output_path_for(note_path: Path) -> Path:
    return note_path.with_name(note_path.name.replace("_note.json", "_temporal_eval.json"))


async def main_async() -> None:
    args = parse_args()
    if args.refresh and args.rescore:
        raise ValueError("--refresh and --rescore cannot be used together")

    repo_root = Path(__file__).resolve().parents[2]
    note_paths = args.inputs or default_note_paths(repo_root)
    for note_path in tqdm(note_paths, desc="Evaluating Synthea temporal graphs", unit="note"):
        evaluation = await run_temporal_evaluation(
            note_path,
            refresh=args.refresh,
            rescore=args.rescore,
        )
        output_path = output_path_for(note_path)
        output_payload = asdict(evaluation)
        output_payload["ordering_accuracy"] = evaluation.ordering_accuracy
        output_payload["ordering_coverage"] = evaluation.ordering_coverage
        output_payload["same_day_accuracy"] = evaluation.same_day_accuracy
        output_payload["same_day_coverage"] = evaluation.same_day_coverage
        output_payload["graph_backbone_ordering_accuracy"] = (
            evaluation.graph_backbone_ordering_accuracy
        )
        output_payload["graph_backbone_ordering_coverage"] = (
            evaluation.graph_backbone_ordering_coverage
        )
        output_payload["graph_pairwise_ordering_accuracy"] = (
            evaluation.graph_pairwise_ordering_accuracy
        )
        output_payload["graph_pairwise_ordering_coverage"] = (
            evaluation.graph_pairwise_ordering_coverage
        )
        output_path.write_text(json.dumps(output_payload, indent=2) + "\n")
        tqdm.write(
            f"{output_path} "
            f"ordering_accuracy={evaluation.ordering_accuracy:.3f} "
            f"ordering_coverage={evaluation.ordering_coverage:.3f} "
            f"same_day_accuracy={evaluation.same_day_accuracy:.3f} "
            f"same_day_coverage={evaluation.same_day_coverage:.3f} "
            f"graph_backbone_ordering_coverage="
            f"{evaluation.graph_backbone_ordering_coverage:.3f}"
        )


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
