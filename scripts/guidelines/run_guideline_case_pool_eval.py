"""Run guideline-derived exact-recovery evaluation for MeSH pool members."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from causaract.config import terminology_tools_enabled
from causaract.extraction.agent import extraction_agent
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
from causaract.matching.agent import MatchingDiagnostics, run_guideline_matching
from causaract.matching.library import GuidelineLibrary
from causaract.models import ProcessResult
from causaract.temporal.agent import temporal_agent
from causaract.umls.repository import UmlsLookup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and evaluate guideline-derived cases for MeSH pool members.",
    )
    parser.add_argument(
        "--pool",
        action="append",
        help="Pool id to process. May be repeated. Defaults to all pools.",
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
        help="Directory containing <guideline_id>.md files.",
    )
    parser.add_argument(
        "--markdown-suffix",
        default=".md",
        help=(
            "Filename suffix for selected guideline input files. Use '.filtered.md' with "
            "--markdown-dir data/guidelines/ECRI-filtered to generate from already-filtered inputs."
        ),
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("data/guideline_derived_cases"),
        help="Directory for generated case artifacts and pipeline results.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Parsed guideline library directory used by matching.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("data/guideline_derived_cases/pool_eval_summary.json"),
        help="Where to write the aggregate summary JSON.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most N selected guidelines.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=80_000,
        help="Maximum guideline markdown characters to send to trajectory generation.",
    )
    parser.add_argument(
        "--note-retries",
        type=int,
        default=3,
        help="Maximum note-generation attempts if exact trace-span validation fails.",
    )
    parser.add_argument(
        "--refresh-cases",
        action="store_true",
        help="Regenerate case artifacts even when case_artifact.json exists.",
    )
    parser.add_argument(
        "--refresh-eval",
        action="store_true",
        help="Regenerate pipeline_result.json even when it exists.",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Only generate missing/refresh case artifacts; do not run pipeline evaluation.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Only run evaluation for existing case artifacts; do not generate cases.",
    )
    parser.add_argument(
        "--matching-only",
        action="store_true",
        help=(
            "Reuse extraction and temporal outputs from existing pipeline_result.json files and "
            "rerun only guideline matching."
        ),
    )
    parser.add_argument(
        "--quote-repair-debug-dir",
        type=Path,
        help=(
            "Directory for JSON debug records from trajectory source quote repair attempts. "
            "When set, quote-only repair patches are also printed."
        ),
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.generate_only and args.evaluate_only:
        raise ValueError("--generate-only and --evaluate-only cannot be combined.")

    jobs = _select_jobs(
        pool_file=args.pool_file,
        requested_pools=set(args.pool) if args.pool else None,
        markdown_dir=args.markdown_dir,
        markdown_suffix=str(args.markdown_suffix),
        case_dir=args.case_dir,
        limit=args.limit,
    )

    print(f"Selected {len(jobs)} guideline(s).")
    if not jobs:
        return

    args.case_dir.mkdir(parents=True, exist_ok=True)
    lookup = UmlsLookup()
    try:
        guideline_library = GuidelineLibrary(
            args.parsed_dir,
            expose_terminology=terminology_tools_enabled(),
        )
        print(f"Matching library loaded from {args.parsed_dir}.")
        summaries: list[dict[str, Any]] = []
        for job in tqdm(jobs, unit="guideline"):
            summary = await _process_job(
                job,
                lookup=lookup,
                guideline_library=guideline_library,
                case_dir=args.case_dir,
                max_chars=args.max_chars,
                note_retries=args.note_retries,
                refresh_case=args.refresh_cases,
                refresh_eval=args.refresh_eval,
                generate=not args.evaluate_only,
                evaluate=not args.generate_only,
                matching_only=args.matching_only,
                quote_repair_debug_dir=args.quote_repair_debug_dir,
            )
            summaries.append(summary)
            tqdm.write(_format_summary(summary))
    finally:
        lookup.close()

    aggregate = _aggregate(summaries)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate["totals"], indent=2))
    print(args.summary_output)


async def _process_job(
    job: dict[str, Path | str],
    *,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    case_dir: Path,
    max_chars: int,
    note_retries: int,
    refresh_case: bool,
    refresh_eval: bool,
    generate: bool,
    evaluate: bool,
    matching_only: bool,
    quote_repair_debug_dir: Path | None,
) -> dict[str, Any]:
    guideline_id = str(job["guideline_id"])
    pool_id = str(job["pool_id"])
    markdown_path = Path(job["markdown_path"])
    output_dir = case_dir / guideline_id
    artifact_path = output_dir / "case_artifact.json"
    result_path = output_dir / "pipeline_result.json"

    if generate and (refresh_case or not artifact_path.exists()):
        await _generate_case(
            guideline_id=guideline_id,
            pool_id=pool_id,
            markdown_path=markdown_path,
            artifact_path=artifact_path,
            max_chars=max_chars,
            note_retries=note_retries,
            quote_repair_debug_dir=quote_repair_debug_dir,
        )

    if not artifact_path.exists():
        return {
            "pool_id": pool_id,
            "guideline_id": guideline_id,
            "status": "missing_case_artifact",
        }

    if evaluate and (refresh_eval or not result_path.exists()):
        if matching_only:
            await _rerun_matching_only(
                artifact_path=artifact_path,
                result_path=result_path,
                lookup=lookup,
                guideline_library=guideline_library,
            )
        else:
            await _evaluate_case(
                artifact_path=artifact_path,
                result_path=result_path,
                lookup=lookup,
                guideline_library=guideline_library,
            )

    if not result_path.exists():
        return {
            "pool_id": pool_id,
            "guideline_id": guideline_id,
            "status": "missing_pipeline_result",
        }

    result = json.loads(result_path.read_text())
    return {
        "pool_id": pool_id,
        "guideline_id": guideline_id,
        "status": "evaluated",
        "recovered_originating_guideline": result["recovered_originating_guideline"],
        "originating_assignment_count": result["originating_assignment_count"],
        "assignment_count": result["assignment_count"],
        "assigned_event_count": result["assigned_event_count"],
        "unique_assigned_guideline_ids": result["unique_assigned_guideline_ids"],
        "case_artifact": str(artifact_path),
        "pipeline_result": str(result_path),
    }


async def _generate_case(
    *,
    guideline_id: str,
    pool_id: str,
    markdown_path: Path,
    artifact_path: Path,
    max_chars: int,
    note_retries: int,
    quote_repair_debug_dir: Path | None,
) -> None:
    markdown = markdown_path.read_text()
    truncated = markdown[:max_chars]
    trajectory = await generate_trajectory(
        guideline_id=guideline_id,
        markdown_path=markdown_path,
        guideline_markdown=truncated,
        quote_repair_debug_dir=quote_repair_debug_dir,
    )

    validation_feedback: str | None = None
    for attempt in range(1, note_retries + 1):
        note = await generate_note(trajectory, validation_feedback=validation_feedback)
        try:
            _validate_note(trajectory, note)
            break
        except ValueError as exc:
            if attempt == note_retries:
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
            "pool_id": pool_id,
            "source_markdown_chars": str(len(markdown)),
            "sent_markdown_chars": str(len(truncated)),
            "untraced_trajectory_event_ids": ",".join(
                untraced_trajectory_event_ids(trajectory, note)
            ),
        },
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(artifact.model_dump_json(indent=2) + "\n")
    artifact_path.with_name("note.md").write_text(note.note_text.rstrip() + "\n")


async def _evaluate_case(
    *,
    artifact_path: Path,
    result_path: Path,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
) -> None:
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    note_text = artifact.note.note_text
    originating_guideline_id = artifact.trajectory.originating_guideline_id

    extraction = (await extraction_agent.run(note_text, deps=lookup)).output
    temporal_prompt = "\n\n".join(
        [
            f"Clinical text:\n{note_text}",
            f"Extracted events:\n{extraction.model_dump_json(indent=2)}",
            "Document date: unknown",
        ]
    )
    temporal = (await temporal_agent.run(temporal_prompt)).output
    process_result = ProcessResult(
        extraction=extraction,
        temporal=temporal,
        source_text=note_text,
    )
    diagnostics = MatchingDiagnostics()
    assignments = await run_guideline_matching(
        process_result,
        terminology=lookup,
        guideline_library=guideline_library,
        diagnostics=diagnostics,
    )

    output = {
        "case_artifact": str(artifact_path),
        "originating_guideline_id": originating_guideline_id,
        "extraction": extraction.model_dump(mode="json"),
        "temporal": temporal.model_dump(mode="json"),
    }
    output.update(
        _matching_output_fields(
            assignments=[assignment.model_dump(mode="json") for assignment in assignments],
            originating_guideline_id=originating_guideline_id,
            diagnostics=diagnostics,
        )
    )
    result_path.write_text(json.dumps(output, indent=2) + "\n")


async def _rerun_matching_only(
    *,
    artifact_path: Path,
    result_path: Path,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
) -> None:
    if not result_path.exists():
        raise FileNotFoundError(
            f"Cannot run --matching-only without existing pipeline result: {result_path}"
        )

    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    existing = json.loads(result_path.read_text())
    process_result = ProcessResult(
        extraction=existing["extraction"],
        temporal=existing["temporal"],
        source_text=artifact.note.note_text,
    )
    diagnostics = MatchingDiagnostics()
    assignments = await run_guideline_matching(
        process_result,
        terminology=lookup,
        guideline_library=guideline_library,
        diagnostics=diagnostics,
    )

    existing.update(
        _matching_output_fields(
            assignments=[assignment.model_dump(mode="json") for assignment in assignments],
            originating_guideline_id=artifact.trajectory.originating_guideline_id,
            diagnostics=diagnostics,
        )
    )
    result_path.write_text(json.dumps(existing, indent=2) + "\n")


def _matching_output_fields(
    *,
    assignments: list[dict[str, Any]],
    originating_guideline_id: str,
    diagnostics: MatchingDiagnostics,
) -> dict[str, Any]:
    assigned_guideline_ids = [str(assignment["guideline_id"]) for assignment in assignments]
    unique_assigned_guideline_ids = sorted(set(assigned_guideline_ids))
    return {
        "recovered_originating_guideline": originating_guideline_id
        in unique_assigned_guideline_ids,
        "originating_assignment_count": sum(
            guideline_id == originating_guideline_id for guideline_id in assigned_guideline_ids
        ),
        "assignment_count": len(assignments),
        "assigned_event_count": len({str(assignment["event_id"]) for assignment in assignments}),
        "unique_assigned_guideline_ids": unique_assigned_guideline_ids,
        "assignments": assignments,
        "matching_diagnostics": diagnostics.model_dump(
            originating_guideline_id=originating_guideline_id
        ),
    }


def _validate_note(trajectory: GuidelineDerivedTrajectory, note: GuidelineDerivedNote) -> None:
    validate_note_trace(trajectory, note)


def _select_jobs(
    *,
    pool_file: Path,
    requested_pools: set[str] | None,
    markdown_dir: Path,
    markdown_suffix: str,
    case_dir: Path,
    limit: int | None,
) -> list[dict[str, Path | str]]:
    pool_data = json.loads(pool_file.read_text())
    jobs: list[dict[str, Path | str]] = []
    missing_markdown: list[str] = []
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
            if not markdown_path.exists():
                missing_markdown.append(guideline_id)
                continue
            jobs.append(
                {
                    "pool_id": pool_id,
                    "guideline_id": guideline_id,
                    "markdown_path": markdown_path,
                    "case_dir": case_dir / guideline_id,
                }
            )
            selected_guideline_ids.add(guideline_id)
            if limit is not None and len(jobs) >= limit:
                return jobs

    if missing_markdown:
        missing = "\n".join(f"- {guideline_id}" for guideline_id in missing_markdown)
        raise FileNotFoundError(f"Missing markdown for pool member(s):\n{missing}")
    return jobs


def _format_summary(summary: dict[str, Any]) -> str:
    guideline_id = summary["guideline_id"]
    status = summary["status"]
    if status != "evaluated":
        return f"{guideline_id}: {status}"
    recovered = "recovered" if summary["recovered_originating_guideline"] else "missed"
    return (
        f"{guideline_id}: {recovered} "
        f"({summary['originating_assignment_count']}/{summary['assignment_count']} assignments)"
    )


def _aggregate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [summary for summary in summaries if summary["status"] == "evaluated"]
    totals = {
        "selected_count": len(summaries),
        "evaluated_count": len(evaluated),
        "recovered_count": sum(
            bool(summary["recovered_originating_guideline"]) for summary in evaluated
        ),
        "missed_count": sum(
            not bool(summary["recovered_originating_guideline"]) for summary in evaluated
        ),
    }
    totals["recovery_rate"] = (
        totals["recovered_count"] / totals["evaluated_count"] if totals["evaluated_count"] else 0.0
    )

    by_pool: dict[str, dict[str, Any]] = {}
    for summary in evaluated:
        pool = by_pool.setdefault(
            str(summary["pool_id"]),
            {"evaluated_count": 0, "recovered_count": 0, "missed_count": 0},
        )
        pool["evaluated_count"] += 1
        if summary["recovered_originating_guideline"]:
            pool["recovered_count"] += 1
        else:
            pool["missed_count"] += 1
    for pool in by_pool.values():
        pool["recovery_rate"] = pool["recovered_count"] / pool["evaluated_count"]

    return {
        "totals": totals,
        "by_pool": by_pool,
        "cases": summaries,
    }


if __name__ == "__main__":
    asyncio.run(main())
