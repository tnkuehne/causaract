"""Run the pipeline on one guideline-derived artificial patient case."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from causaract.extraction.agent import extraction_agent
from causaract.guideline_cases.models import GuidelineDerivedCaseArtifact
from causaract.matching.agent import MatchingDiagnostics, run_guideline_matching
from causaract.models import ProcessResult
from causaract.temporal.agent import temporal_agent
from causaract.umls.repository import UmlsLookup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate exact guideline recovery for one generated guideline-derived case.",
    )
    parser.add_argument(
        "case_artifact",
        type=Path,
        help="Path to case_artifact.json produced by generate_guideline_case.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path. Defaults to pipeline_result.json next to the artifact.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Regenerate pipeline output even if the output file exists.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    output_path = args.output or args.case_artifact.with_name("pipeline_result.json")
    if output_path.exists() and not args.refresh:
        print(output_path)
        return

    artifact = GuidelineDerivedCaseArtifact.model_validate_json(args.case_artifact.read_text())
    note_text = artifact.note.note_text
    originating_guideline_id = artifact.trajectory.originating_guideline_id

    umls_lookup = UmlsLookup()
    try:
        extraction = (await extraction_agent.run(note_text, deps=umls_lookup)).output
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
            terminology=umls_lookup,
            diagnostics=diagnostics,
        )
    finally:
        umls_lookup.close()

    assigned_guideline_ids = [assignment.guideline_id for assignment in assignments]
    unique_assigned_guideline_ids = sorted(set(assigned_guideline_ids))
    output = {
        "case_artifact": str(args.case_artifact),
        "originating_guideline_id": originating_guideline_id,
        "recovered_originating_guideline": originating_guideline_id
        in unique_assigned_guideline_ids,
        "originating_assignment_count": sum(
            guideline_id == originating_guideline_id for guideline_id in assigned_guideline_ids
        ),
        "assignment_count": len(assignments),
        "assigned_event_count": len({assignment.event_id for assignment in assignments}),
        "unique_assigned_guideline_ids": unique_assigned_guideline_ids,
        "extraction": extraction.model_dump(mode="json"),
        "temporal": temporal.model_dump(mode="json"),
        "assignments": [assignment.model_dump(mode="json") for assignment in assignments],
        "matching_diagnostics": diagnostics.model_dump(
            originating_guideline_id=originating_guideline_id
        ),
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print_summary(output)
    print(output_path)


def print_summary(output: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "originating_guideline_id": output["originating_guideline_id"],
                "recovered_originating_guideline": output["recovered_originating_guideline"],
                "originating_assignment_count": output["originating_assignment_count"],
                "assignment_count": output["assignment_count"],
                "assigned_event_count": output["assigned_event_count"],
                "unique_assigned_guideline_ids": output["unique_assigned_guideline_ids"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
