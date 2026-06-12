"""Generate a guideline-derived artificial patient case."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from causaract.guideline_cases.agent import generate_note, generate_trajectory
from causaract.guideline_cases.models import (
    GuidelineDerivedCaseArtifact,
    GuidelineDerivedNote,
    GuidelineDerivedTrajectory,
)
from causaract.guideline_cases.validation import (
    untraced_trajectory_event_ids,
    validate_note_trace,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a structured artificial patient and note from one guideline markdown."
        ),
    )
    parser.add_argument(
        "guideline_markdown",
        type=Path,
        help="Original guideline markdown file used as the case source.",
    )
    parser.add_argument(
        "--guideline-id",
        help="Originating guideline id. Defaults to the markdown filename stem.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/guideline_derived_cases"),
        help="Directory where generated artifacts are written.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=80_000,
        help="Maximum guideline markdown characters to send to the generator.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate even if the case artifact already exists.",
    )
    parser.add_argument(
        "--note-only",
        action="store_true",
        help="Reuse the existing trajectory and regenerate only the clinical note.",
    )
    parser.add_argument(
        "--note-retries",
        type=int,
        default=3,
        help="Maximum note-generation attempts if exact trace-span validation fails.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    guideline_path = args.guideline_markdown
    guideline_id = args.guideline_id or guideline_path.stem
    output_dir = args.output_dir / guideline_id
    artifact_path = output_dir / "case_artifact.json"
    note_path = output_dir / "note.md"

    if artifact_path.exists() and not args.overwrite and not args.note_only:
        raise FileExistsError(f"Case artifact already exists: {artifact_path}")

    metadata: dict[str, str]
    if args.note_only:
        existing = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
        trajectory = existing.trajectory
        metadata = existing.metadata
    else:
        markdown = guideline_path.read_text()
        truncated = markdown[: args.max_chars]
        trajectory = await generate_trajectory(
            guideline_id=guideline_id,
            markdown_path=guideline_path,
            guideline_markdown=truncated,
        )
        metadata = {
            "source_markdown_chars": str(len(markdown)),
            "sent_markdown_chars": str(len(truncated)),
        }
    validation_feedback: str | None = None
    for attempt in range(1, args.note_retries + 1):
        note = await generate_note(trajectory, validation_feedback=validation_feedback)
        try:
            validate_note(trajectory, note)
            break
        except ValueError as exc:
            if attempt == args.note_retries:
                raise
            validation_feedback = (
                "The previous note failed validation. Regenerate the whole note and ensure every "
                "`event_spans.text_span` is an exact substring copied from `note_text`. "
                f"Validation error: {exc}"
            )
    else:
        raise RuntimeError("Unreachable note generation state.")

    artifact = GuidelineDerivedCaseArtifact(
        trajectory=trajectory,
        note=note,
        metadata={
            **metadata,
            "untraced_trajectory_event_ids": ",".join(
                untraced_trajectory_event_ids(trajectory, note)
            ),
        },
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(artifact.model_dump_json(indent=2) + "\n")
    note_path.write_text(note.note_text.rstrip() + "\n")
    print(artifact_path)
    print(note_path)


def validate_note(trajectory: GuidelineDerivedTrajectory, note: GuidelineDerivedNote) -> None:
    validate_note_trace(trajectory, note)


if __name__ == "__main__":
    asyncio.run(main())
