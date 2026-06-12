from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from causaract.synthea_narration.agent import narrate_episode
from causaract.synthea_narration.models import NarratedEpisode
from causaract.synthea_narration.span_repair import (
    apply_narrated_episode_span_patch,
    note_span_snippets,
    repair_narrated_episode_spans,
)

COHORTS: tuple[str, ...] = ("lung_cancer", "congestive_heart_failure")


@dataclass(frozen=True)
class GenerationTarget:
    cohort: str
    artifact_path: Path


class TraceValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate traced notes from Synthea episodes.")
    parser.add_argument(
        "--cohort",
        choices=COHORTS,
        help="Generate notes for only one cohort. Defaults to all cohorts.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of episodes per cohort to generate. Defaults to 1 for a pilot run.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not regenerate notes that already exist.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum narration attempts per episode when trace validation fails.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=(
            "Directory for generated notes. Defaults to data/synthea/generated_notes below the "
            "repository root."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def get_targets(repo_root: Path, cohort: str | None, limit: int) -> list[GenerationTarget]:
    artifacts_root = repo_root / "data" / "synthea" / "episode_artifacts"
    cohorts = (cohort,) if cohort else COHORTS
    targets: list[GenerationTarget] = []
    for cohort_name in cohorts:
        cohort_dir = artifacts_root / cohort_name
        artifact_paths = [
            path
            for path in sorted(cohort_dir.glob("*_episode.json"))
            if not path.name.endswith("_summary.json")
        ]
        targets.extend(
            GenerationTarget(cohort=cohort_name, artifact_path=path)
            for path in artifact_paths[:limit]
        )
    return targets


def validate_trace(episode_artifact: dict[str, Any], narrated: NarratedEpisode) -> None:
    errors = trace_validation_errors(episode_artifact, narrated)
    if errors:
        raise TraceValidationError(errors)


def trace_validation_errors(
    episode_artifact: dict[str, Any], narrated: NarratedEpisode
) -> list[str]:
    errors: list[str] = []
    item_ids = {
        item["narration_item_id"]
        for item in episode_artifact["narration_items"]
        if isinstance(item, dict)
    }
    unknown_ids = {
        event_span.source_item_id
        for event_span in narrated.event_spans
        if event_span.source_item_id not in item_ids
    }
    if unknown_ids:
        errors.append(f"Generated event spans reference unknown item ids: {unknown_ids}")

    for event_span in narrated.event_spans:
        if event_span.text_span not in narrated.note_text:
            errors.append(
                "Generated event span text is not present in note_text: "
                f"{event_span.source_item_id} expected {event_span.text_span!r}"
            )
    return errors


async def repair_trace_spans(
    episode_artifact: dict[str, Any],
    narrated: NarratedEpisode,
    errors: list[str],
) -> NarratedEpisode:
    patch = await repair_narrated_episode_spans(
        narrated=narrated,
        validation_errors=errors,
        note_snippets=note_span_snippets(narrated.note_text, errors),
    )
    repaired = apply_narrated_episode_span_patch(narrated, patch)
    validate_trace(episode_artifact, repaired)
    return repaired


async def generate_note(target: GenerationTarget, output_root: Path, *, max_attempts: int) -> Path:
    episode_artifact = read_json(target.artifact_path)
    output_dir = output_root / target.cohort
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / target.artifact_path.name.replace("_episode.json", "_note.json")

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        narrated = await narrate_episode(episode_artifact)
        try:
            validate_trace(episode_artifact, narrated)
        except TraceValidationError as exc:
            try:
                narrated = await repair_trace_spans(episode_artifact, narrated, exc.errors)
            except Exception as repair_exc:
                last_error = repair_exc
                print(
                    f"{target.artifact_path}: invalid trace on attempt "
                    f"{attempt}/{max_attempts}: {repair_exc}",
                    file=sys.stderr,
                )
                continue
            tqdm.write(f"{target.artifact_path}: repaired trace on attempt {attempt}")
        except ValueError as exc:
            last_error = exc
            print(
                f"{target.artifact_path}: invalid trace on attempt {attempt}/{max_attempts}: {exc}",
                file=sys.stderr,
            )
            continue

        output_payload = {
            "cohort": target.cohort,
            "episode_artifact": str(target.artifact_path),
            "patient_id": episode_artifact["patient_id"],
            "anchor_time": episode_artifact["anchor_time"],
            "note": narrated.model_dump(mode="json"),
        }
        output_path.write_text(json.dumps(output_payload, indent=2) + "\n")
        return output_path

    raise ValueError(f"Failed to generate valid note for {target.artifact_path}") from last_error


async def main_async() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    output_root = args.output_root or repo_root / "data" / "synthea" / "generated_notes"
    targets = get_targets(repo_root=repo_root, cohort=args.cohort, limit=args.limit)
    for target in tqdm(targets, desc="Generating Synthea notes", unit="note"):
        output_path = (
            output_root
            / target.cohort
            / target.artifact_path.name.replace("_episode.json", "_note.json")
        )
        if args.skip_existing and output_path.exists():
            tqdm.write(str(output_path))
            continue
        output_path = await generate_note(target, output_root, max_attempts=args.max_attempts)
        tqdm.write(str(output_path))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
