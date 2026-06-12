from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export generated Synthea notes to markdown.")
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Generated note JSON files. Defaults to all notes under data/synthea/generated_notes.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def default_note_paths(repo_root: Path) -> list[Path]:
    notes_root = repo_root / "data" / "synthea" / "generated_notes"
    return sorted(notes_root.glob("*/*_note.json"))


def markdown_for_note(payload: dict[str, Any]) -> str:
    note = payload["note"]
    if not isinstance(note, dict):
        raise TypeError("Expected `note` to be a JSON object")
    note_text = note["note_text"]
    if not isinstance(note_text, str):
        raise TypeError("Expected `note_text` to be a string")

    lines = [
        f"# Generated Patient Note: {payload['cohort']}",
        "",
        f"- Patient ID: `{payload['patient_id']}`",
        f"- Anchor time: `{payload['anchor_time']}`",
        "",
        "## Note",
        "",
        note_text,
    ]
    return "\n".join(lines).rstrip() + "\n"


def output_path_for(note_path: Path) -> Path:
    return note_path.with_name(note_path.name.replace("_note.json", "_note.md"))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    note_paths = args.inputs or default_note_paths(repo_root)
    for note_path in note_paths:
        output_path = output_path_for(note_path)
        output_path.write_text(markdown_for_note(read_json(note_path)))
        print(output_path)


if __name__ == "__main__":
    main()
