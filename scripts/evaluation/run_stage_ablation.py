"""Run one-factor stage ablations while freezing upstream pipeline artifacts."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Any

from tqdm import tqdm

from causaract.config import (
    DISABLE_TEMPORAL_LINT_TOOL_ENV_VAR,
    DISABLE_TERMINOLOGY_TOOLS_ENV_VAR,
    agent_model,
    agent_reasoning_effort,
    agent_usage_limits,
    terminology_tools_enabled,
)
from causaract.evaluation.ground_truth import parse_xmi
from causaract.evaluation.scorer import score as score_e3c
from causaract.evaluation.synthea import (
    get_note_text,
    read_json_object,
    score_extraction_against_trace,
    score_guideline_matching,
    score_temporal_against_synthea,
)
from causaract.guideline_cases.models import GuidelineDerivedCaseArtifact
from causaract.models import ExtractionResult, ProcessResult, TemporalResult
from causaract.umls.repository import UmlsLookup


class Stage(StrEnum):
    extraction = "extraction"
    temporal = "temporal"
    matching = "matching"


class Track(StrEnum):
    synthea = "synthea"
    e3c = "e3c"
    guideline_derived = "guideline_derived"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a clean one-stage ablation. The runner loads fixed upstream artifacts from "
            "a standard repeatability root and reruns only the selected stage."
        )
    )
    parser.add_argument("--stage", choices=[stage.value for stage in Stage], required=True)
    parser.add_argument("--track", choices=[track.value for track in Track], required=True)
    parser.add_argument(
        "--reference-root",
        type=Path,
        required=True,
        help=(
            "Reference repeatability root. May be the track root itself, a root containing "
            "sequential/<track>, or a root containing <track>."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output track root for ablation repeat_XX.json files.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum number of case/repeat jobs to run concurrently.",
    )
    parser.add_argument(
        "--reference-repeat-index",
        type=int,
        default=0,
        help="Reference repeat index used for frozen upstream artifacts.",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--run-id", default="stage_ablation")
    parser.add_argument(
        "--parsed-guideline-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
    )
    parser.add_argument(
        "--markdown-guideline-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
    )
    parser.add_argument("--markdown-suffix", default=".md")
    parser.add_argument(
        "--disable-terminology-tools",
        action="store_true",
        help="Disable model-facing terminology tools for this process before agents are imported.",
    )
    parser.add_argument(
        "--disable-temporal-lint-tool",
        action="store_true",
        help="Disable the temporal graph linting tool for this process before agents are imported.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.reference_repeat_index < 0:
        raise ValueError("--reference-repeat-index must be non-negative")
    if args.disable_terminology_tools:
        os.environ[DISABLE_TERMINOLOGY_TOOLS_ENV_VAR] = "1"
    if args.disable_temporal_lint_tool:
        os.environ[DISABLE_TEMPORAL_LINT_TOOL_ENV_VAR] = "1"

    stage = Stage(args.stage)
    track = Track(args.track)
    _validate_stage_track(stage, track)
    reference_root = _resolve_track_root(args.reference_root, track)
    reference_paths = _reference_repeat_paths(
        reference_root,
        track=track,
        repeat_index=int(args.reference_repeat_index),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lookup = UmlsLookup()
    from causaract.matching.library import GuidelineLibrary

    guideline_library = GuidelineLibrary(
        args.parsed_guideline_dir,
        expose_terminology=terminology_tools_enabled(),
    )
    try:
        semaphore = asyncio.Semaphore(int(args.concurrency))
        progress = tqdm(
            total=len(reference_paths) * int(args.repeats),
            desc=f"{track.value} {stage.value}",
            unit="repeat",
        )

        async def run_repeat(reference_path: Path, repeat_index: int) -> None:
            async with semaphore:
                try:
                    await _run_cached_stage_repeat(
                        stage=stage,
                        track=track,
                        reference_path=reference_path,
                        reference_root=reference_root,
                        output_dir=args.output_dir,
                        repeat_index=repeat_index,
                        reference_repeat_index=int(args.reference_repeat_index),
                        lookup=lookup,
                        guideline_library=guideline_library,
                        run_id=str(args.run_id),
                        parsed_guideline_dir=args.parsed_guideline_dir,
                        markdown_guideline_dir=args.markdown_guideline_dir,
                        markdown_suffix=str(args.markdown_suffix),
                        refresh=bool(args.refresh),
                        temporal_lint_tool_enabled=not bool(args.disable_temporal_lint_tool),
                    )
                finally:
                    progress.update(1)

        tasks = [
            asyncio.create_task(run_repeat(reference_path, repeat_index))
            for reference_path in reference_paths
            for repeat_index in range(int(args.repeats))
        ]
        try:
            for task in asyncio.as_completed(tasks):
                await task
        finally:
            progress.close()
    finally:
        lookup.close()


async def _run_cached_stage_repeat(
    *,
    stage: Stage,
    track: Track,
    reference_path: Path,
    reference_root: Path,
    output_dir: Path,
    repeat_index: int,
    reference_repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: Any,
    run_id: str,
    parsed_guideline_dir: Path,
    markdown_guideline_dir: Path,
    markdown_suffix: str,
    refresh: bool,
    temporal_lint_tool_enabled: bool,
) -> None:
    output_path = _output_repeat_path(
        output_dir,
        reference_path=reference_path,
        reference_root=reference_root,
        track=track,
        repeat_index=repeat_index,
    )
    if output_path.exists() and not refresh:
        tqdm.write(f"cached {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = await _run_stage_repeat(
        stage=stage,
        track=track,
        reference_path=reference_path,
        repeat_index=repeat_index,
        lookup=lookup,
        guideline_library=guideline_library,
        run_id=run_id,
        parsed_guideline_dir=parsed_guideline_dir,
        markdown_guideline_dir=markdown_guideline_dir,
        markdown_suffix=markdown_suffix,
        output_path=output_path,
    )
    usage_limits = agent_usage_limits()
    result["stage_ablation"] = {
        "stage": stage.value,
        "reference_repeat_path": str(reference_path),
        "reference_repeat_index": reference_repeat_index,
        "model": agent_model(),
        "reasoning_effort": agent_reasoning_effort(),
        "tool_calls_limit": usage_limits.tool_calls_limit if usage_limits is not None else None,
        "terminology_tools_enabled": terminology_tools_enabled(),
        "temporal_lint_tool_enabled": temporal_lint_tool_enabled,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    if stage is Stage.matching and track is Track.guideline_derived:
        _write_phase_report(
            output_path=output_path,
            repeat_index=repeat_index,
            parsed_guideline_dir=parsed_guideline_dir,
            markdown_guideline_dir=markdown_guideline_dir,
            markdown_suffix=markdown_suffix,
        )
    tqdm.write(f"wrote {output_path}")


def _validate_stage_track(stage: Stage, track: Track) -> None:
    supported = {
        (Stage.extraction, Track.synthea),
        (Stage.extraction, Track.e3c),
        (Stage.temporal, Track.synthea),
        (Stage.temporal, Track.e3c),
        (Stage.matching, Track.synthea),
        (Stage.matching, Track.guideline_derived),
    }
    if (stage, track) not in supported:
        raise ValueError(f"Unsupported stage/track combination: {stage.value}/{track.value}")


def _resolve_track_root(root: Path, track: Track) -> Path:
    candidates = [root, root / "sequential" / track.value, root / track.value]
    for candidate in candidates:
        if _reference_repeat_paths(candidate, track=track, repeat_index=0, allow_empty=True):
            return candidate
    raise FileNotFoundError(f"No {track.value} repeat files found below {root}")


def _reference_repeat_paths(
    root: Path,
    *,
    track: Track,
    repeat_index: int,
    allow_empty: bool = False,
) -> list[Path]:
    if track is Track.synthea:
        pattern = f"*/*/repeat_{repeat_index:02d}.json"
    else:
        pattern = f"*/repeat_{repeat_index:02d}.json"
    paths = sorted(root.glob(pattern))
    if not paths and not allow_empty:
        raise FileNotFoundError(f"No repeat_{repeat_index:02d}.json files found under {root}")
    return paths


def _output_repeat_path(
    output_root: Path,
    *,
    reference_path: Path,
    reference_root: Path,
    track: Track,
    repeat_index: int,
) -> Path:
    if track is Track.synthea:
        cohort = reference_path.parent.parent.name
        case_id = reference_path.parent.name
        return output_root / cohort / case_id / f"repeat_{repeat_index:02d}.json"
    relative_case_dir = reference_path.parent.relative_to(reference_root)
    return output_root / relative_case_dir / f"repeat_{repeat_index:02d}.json"


async def _run_stage_repeat(
    *,
    stage: Stage,
    track: Track,
    reference_path: Path,
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: Any,
    run_id: str,
    parsed_guideline_dir: Path,
    markdown_guideline_dir: Path,
    markdown_suffix: str,
    output_path: Path,
) -> dict[str, Any]:
    reference = _read_json(reference_path)
    if track is Track.synthea:
        return await _run_synthea_stage(
            stage=stage,
            reference=reference,
            repeat_index=repeat_index,
            lookup=lookup,
            guideline_library=guideline_library,
            run_id=run_id,
        )
    if track is Track.e3c:
        return await _run_e3c_stage(
            stage=stage,
            reference=reference,
            repeat_index=repeat_index,
            lookup=lookup,
            run_id=run_id,
        )
    return await _run_guideline_stage(
        stage=stage,
        reference=reference,
        repeat_index=repeat_index,
        lookup=lookup,
        guideline_library=guideline_library,
        run_id=run_id,
        parsed_guideline_dir=parsed_guideline_dir,
        markdown_guideline_dir=markdown_guideline_dir,
        markdown_suffix=markdown_suffix,
        output_path=output_path,
    )


async def _run_synthea_stage(
    *,
    stage: Stage,
    reference: dict[str, Any],
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: Any,
    run_id: str,
) -> dict[str, Any]:
    from causaract.evaluation.langfuse_tracing import evaluation_span
    from causaract.extraction.agent import extraction_agent
    from causaract.matching.agent import run_guideline_matching

    note_path = Path(str(reference["note_path"]))
    note_payload = read_json_object(note_path)
    episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
    note_text = get_note_text(note_payload)
    case_id = str(reference["case_id"])
    cohort = str(reference["cohort"])

    if stage is Stage.extraction:
        with evaluation_span(
            track="synthea",
            stage="extraction",
            case_id=case_id,
            repeat_index=repeat_index,
            run_id=run_id,
            backend="sequential",
            cohort=cohort,
        ):
            extraction = (
                await extraction_agent.run(
                    note_text,
                    deps=lookup,
                    usage_limits=agent_usage_limits(),
                )
            ).output
        extraction_eval = score_extraction_against_trace(
            note_path=note_path,
            note_payload=note_payload,
            episode_artifact=episode_artifact,
            events=extraction.events,
            terminology_lookup=lookup,
        )
        return {
            **_reference_common(reference, repeat_index=repeat_index),
            "extraction": extraction.model_dump(mode="json"),
            "temporal": reference["temporal"],
            "extraction_eval": _synthea_extraction_eval_json(extraction_eval),
            "temporal_eval": reference["temporal_eval"],
            "matching_eval": reference.get("matching_eval"),
        }

    extraction = ExtractionResult.model_validate(reference["extraction"])
    extraction_eval = score_extraction_against_trace(
        note_path=note_path,
        note_payload=note_payload,
        episode_artifact=episode_artifact,
        events=extraction.events,
        terminology_lookup=lookup,
    )
    if stage is Stage.temporal:
        temporal = await _run_temporal(
            note_text=note_text,
            extraction=extraction,
            track="synthea",
            case_id=case_id,
            repeat_index=repeat_index,
            run_id=run_id,
            cohort=cohort,
        )
        temporal_eval = score_temporal_against_synthea(
            note_path=note_path,
            note_payload=note_payload,
            extraction_evaluation=extraction_eval,
            temporal=temporal,
        )
        return {
            **_reference_common(reference, repeat_index=repeat_index),
            "extraction": reference["extraction"],
            "temporal": temporal.model_dump(mode="json"),
            "extraction_eval": _synthea_extraction_eval_json(extraction_eval),
            "temporal_eval": _synthea_temporal_eval_json(temporal_eval),
            "matching_eval": reference.get("matching_eval"),
        }

    temporal = TemporalResult.model_validate(reference["temporal"])
    process_result = ProcessResult(extraction=extraction, temporal=temporal, source_text=note_text)
    with evaluation_span(
        track="synthea",
        stage="matching",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend="sequential",
        cohort=cohort,
    ):
        assignments = await run_guideline_matching(
            process_result,
            terminology=lookup,
            guideline_library=guideline_library,
        )
    process_result.matching_assignments = assignments
    reference_matching_eval = reference.get("matching_eval")
    if not isinstance(reference_matching_eval, dict):
        raise ValueError("Synthea matching ablation requires reference matching_eval")
    matching_eval = score_guideline_matching(
        note_path=note_path,
        note_payload=note_payload,
        assignments=assignments,
        expected_guideline_ids=set(reference_matching_eval["expected_guideline_ids"]),
    )
    return {
        **_reference_common(reference, repeat_index=repeat_index),
        "extraction": reference["extraction"],
        "temporal": reference["temporal"],
        "extraction_eval": _synthea_extraction_eval_json(extraction_eval),
        "temporal_eval": reference["temporal_eval"],
        "matching_eval": _synthea_matching_eval_json(matching_eval),
    }


async def _run_e3c_stage(
    *,
    stage: Stage,
    reference: dict[str, Any],
    repeat_index: int,
    lookup: UmlsLookup,
    run_id: str,
) -> dict[str, Any]:
    from causaract.evaluation.langfuse_tracing import evaluation_span
    from causaract.extraction.agent import extraction_agent

    doc = parse_xmi(Path(str(reference["xmi_path"])))
    case_id = str(reference["case_id"])
    if stage is Stage.extraction:
        with evaluation_span(
            track="e3c",
            stage="extraction",
            case_id=case_id,
            repeat_index=repeat_index,
            run_id=run_id,
            backend="sequential",
        ):
            extraction = (
                await extraction_agent.run(
                    doc.sofa_string,
                    deps=lookup,
                    usage_limits=agent_usage_limits(),
                )
            ).output
        process_result = ProcessResult(
            extraction=extraction,
            temporal=TemporalResult(events=[], timeline_relations=[]),
            source_text=doc.sofa_string,
        )
    else:
        extraction = ExtractionResult.model_validate(reference["extraction"])
        temporal = await _run_temporal(
            note_text=doc.sofa_string,
            extraction=extraction,
            track="e3c",
            case_id=case_id,
            repeat_index=repeat_index,
            run_id=run_id,
        )
        process_result = ProcessResult(
            extraction=extraction,
            temporal=temporal,
            source_text=doc.sofa_string,
        )
    evaluation = score_e3c(process_result, doc, hierarchy=lookup)
    return {
        "track": "e3c",
        "backend": "sequential",
        "repeat_index": repeat_index,
        "cache_source": None,
        "case_id": case_id,
        "xmi_path": str(reference["xmi_path"]),
        "doc_name": doc.doc_name,
        "gold_event_count": len(doc.events),
        "gold_clinical_entity_count": len(doc.clinical_entities),
        "gold_timex3_count": len(doc.timex3s),
        "gold_temporal_link_count": len(doc.temporal_links),
        "extraction": process_result.extraction.model_dump(mode="json"),
        "temporal": process_result.temporal.model_dump(mode="json"),
        "evaluation": _e3c_eval_json(evaluation),
    }


async def _run_guideline_stage(
    *,
    stage: Stage,
    reference: dict[str, Any],
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: Any,
    run_id: str,
    parsed_guideline_dir: Path,
    markdown_guideline_dir: Path,
    markdown_suffix: str,
    output_path: Path,
) -> dict[str, Any]:
    from causaract.evaluation.langfuse_tracing import evaluation_span
    from causaract.matching.agent import run_guideline_matching
    from causaract.matching.diagnostics import MatchingDiagnostics

    _ = parsed_guideline_dir, markdown_guideline_dir, markdown_suffix, output_path
    artifact_path = Path(str(reference["case_artifact"]))
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    note_text = artifact.note.note_text
    case_id = str(reference["case_id"])
    pool_id = reference.get("pool_id")
    process_result = ProcessResult(
        extraction=ExtractionResult.model_validate(reference["extraction"]),
        temporal=TemporalResult.model_validate(reference["temporal"]),
        source_text=note_text,
    )
    diagnostics = MatchingDiagnostics()
    with evaluation_span(
        track="guideline_derived",
        stage="matching",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend="sequential",
        pool_id=str(pool_id) if pool_id is not None else None,
    ):
        assignments = await run_guideline_matching(
            process_result,
            terminology=lookup,
            guideline_library=guideline_library,
            diagnostics=diagnostics,
        )
    assignment_dicts = [assignment.model_dump(mode="json") for assignment in assignments]
    assigned_guideline_ids = [str(assignment["guideline_id"]) for assignment in assignment_dicts]
    originating_guideline_id = artifact.trajectory.originating_guideline_id
    return {
        "track": "guideline_derived",
        "backend": "sequential",
        "repeat_index": repeat_index,
        "case_id": case_id,
        "case_artifact": str(artifact_path),
        "pool_id": pool_id,
        "originating_guideline_id": originating_guideline_id,
        "recovered_originating_guideline": originating_guideline_id in set(assigned_guideline_ids),
        "originating_assignment_count": sum(
            guideline_id == originating_guideline_id for guideline_id in assigned_guideline_ids
        ),
        "assignment_count": len(assignments),
        "assigned_event_count": len(
            {str(assignment["event_id"]) for assignment in assignment_dicts}
        ),
        "unique_assigned_guideline_ids": sorted(set(assigned_guideline_ids)),
        "extraction": reference["extraction"],
        "temporal": reference["temporal"],
        "assignments": assignment_dicts,
        "matching_diagnostics": diagnostics.model_dump(
            originating_guideline_id=originating_guideline_id
        ),
    }


async def _run_temporal(
    *,
    note_text: str,
    extraction: ExtractionResult,
    track: str,
    case_id: str,
    repeat_index: int,
    run_id: str,
    cohort: str | None = None,
) -> TemporalResult:
    from causaract.evaluation.langfuse_tracing import evaluation_span
    from causaract.temporal.agent import temporal_agent

    temporal_prompt = "\n\n".join(
        [
            f"Clinical text:\n{note_text}",
            f"Extracted events:\n{extraction.model_dump_json(indent=2)}",
            "Document date: unknown",
        ]
    )
    with evaluation_span(
        track=track,
        stage="temporal",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend="sequential",
        cohort=cohort,
    ):
        return (
            await temporal_agent.run(
                temporal_prompt,
                usage_limits=agent_usage_limits(),
            )
        ).output


def _write_phase_report(
    *,
    output_path: Path,
    repeat_index: int,
    parsed_guideline_dir: Path,
    markdown_guideline_dir: Path,
    markdown_suffix: str,
) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.guidelines.probe_phase_quote_alignment import build_report

    repeat = _read_json(output_path)
    report = build_report(
        case_artifact_path=Path(str(repeat["case_artifact"])),
        pipeline_result_path=output_path,
        markdown_dir=markdown_guideline_dir,
        markdown_suffix=markdown_suffix,
        parsed_dir=parsed_guideline_dir,
    )
    report_path = output_path.with_name(
        f"phase_quote_alignment_report_repeat_{repeat_index:02d}.json"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if repeat_index == 0:
        output_path.with_name("phase_quote_alignment_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


def _reference_common(reference: dict[str, Any], *, repeat_index: int) -> dict[str, Any]:
    return {
        "track": reference["track"],
        "backend": "sequential",
        "repeat_index": repeat_index,
        "case_id": reference["case_id"],
        "note_path": reference["note_path"],
        "cohort": reference["cohort"],
    }


def _synthea_extraction_eval_json(evaluation: Any) -> dict[str, Any]:
    from dataclasses import asdict

    payload = asdict(evaluation)
    payload["alignments"] = [_alignment_json(alignment) for alignment in evaluation.alignments]
    return payload


def _alignment_json(alignment: Any) -> dict[str, Any]:
    from dataclasses import asdict

    payload = asdict(alignment)
    payload["source_codes"] = [asdict(source_code) for source_code in alignment.source_codes]
    payload["associative_relations"] = [
        asdict(relation) for relation in alignment.associative_relations
    ]
    return payload


def _synthea_temporal_eval_json(evaluation: Any) -> dict[str, Any]:
    from dataclasses import asdict

    payload = asdict(evaluation)
    temporal_precision, temporal_recall, temporal_f1 = _precision_recall_f1(
        evaluation.graph_pairwise_ordering_consistent,
        evaluation.graph_pairwise_ordering_contradicted,
        evaluation.gold_graph_pairwise_ordering_pairs,
    )
    date_precision, date_recall, _ = _precision_recall_f1(
        evaluation.ordering_consistent,
        evaluation.ordering_contradicted,
        evaluation.gold_ordering_pairs,
    )
    same_date_precision, same_date_recall, _ = _precision_recall_f1(
        evaluation.same_day_consistent,
        evaluation.same_day_contradicted,
        evaluation.gold_same_day_pairs,
    )
    payload["temporal_precision"] = temporal_precision
    payload["temporal_recall"] = temporal_recall
    payload["temporal_f1"] = temporal_f1
    payload["date_accuracy"] = date_precision
    payload["date_coverage"] = date_recall
    payload["same_date_accuracy"] = same_date_precision
    payload["same_date_coverage"] = same_date_recall
    return payload


def _synthea_matching_eval_json(evaluation: Any) -> dict[str, Any]:
    from dataclasses import asdict

    payload = asdict(evaluation)
    payload["assignments"] = [
        assignment.model_dump(mode="json") for assignment in evaluation.assignments
    ]
    payload["expected_assignment_rate"] = evaluation.expected_assignment_rate
    payload["unexpected_assignment_rate"] = evaluation.unexpected_assignment_rate
    return payload


def _e3c_eval_json(evaluation: Any) -> dict[str, Any]:
    from dataclasses import asdict

    event_scores = evaluation.event_scores
    temporal_scores = evaluation.temporal_scores
    return {
        "doc_name": evaluation.doc_name,
        "event_scores": {
            **asdict(event_scores),
            "precision": event_scores.precision,
            "recall": event_scores.recall,
            "f1": event_scores.f1,
            "assertion_accuracy": event_scores.assertion_accuracy,
            "cui_accuracy": event_scores.cui_accuracy,
            "cui_relaxed_accuracy": event_scores.cui_relaxed_accuracy,
        },
        "temporal_scores": {
            **asdict(temporal_scores),
            **_e3c_temporal_graph_metric_json(temporal_scores),
        },
    }


def _e3c_temporal_graph_metric_json(temporal_scores: Any) -> dict[str, float]:
    correct = temporal_scores.ordering_consistent + temporal_scores.cotemporal_consistent
    wrong = temporal_scores.ordering_contradicted + temporal_scores.cotemporal_contradicted
    gold = temporal_scores.gold_ordering_pairs + temporal_scores.gold_cotemporal_pairs
    precision, recall, f1 = _precision_recall_f1(correct, wrong, gold)
    return {
        "temporal_precision": precision,
        "temporal_recall": recall,
        "temporal_f1": f1,
    }


def _precision_recall_f1(correct: int, wrong: int, gold: int) -> tuple[float, float, float]:
    precision = correct / (correct + wrong) if correct + wrong else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


if __name__ == "__main__":
    asyncio.run(main())
