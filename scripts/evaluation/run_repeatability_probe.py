"""Run fixed-input repeatability probes for Synthea, guideline-derived, and E3C evaluations."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tqdm import tqdm

from causaract.config import (
    agent_model,
    agent_reasoning_effort,
    agent_usage_limits,
    terminology_tools_enabled,
)
from causaract.evaluation.ground_truth import E3CDocument, parse_xmi
from causaract.evaluation.langfuse_tracing import evaluation_span
from causaract.evaluation.scorer import EvalResult
from causaract.evaluation.scorer import score as score_e3c
from causaract.evaluation.synthea import (
    SyntheaMatchingEvaluation,
    SyntheaTemporalEvaluation,
    extraction_cache_path,
    get_note_text,
    load_extraction_cache,
    load_matching_cache,
    load_temporal_cache,
    matching_cache_path,
    read_json_object,
    score_extraction_against_trace,
    score_guideline_matching,
    score_temporal_against_synthea,
    temporal_cache_path,
)
from causaract.extraction.agent import extraction_agent
from causaract.guideline_cases.models import GuidelineDerivedCaseArtifact
from causaract.matching.agent import run_guideline_matching
from causaract.matching.diagnostics import MatchingDiagnostics
from causaract.matching.library import GuidelineLibrary
from causaract.models import ExtractionResult, ProcessResult, TemporalResult
from causaract.monolithic.agent import run_monolithic_pipeline
from causaract.temporal.agent import temporal_agent
from causaract.umls.repository import UmlsLookup

_COHORTS = ("lung_cancer", "congestive_heart_failure")
_E3C_DIR = Path("data/E3C-Corpus/data_annotation/English/layer1")


class PipelineBackend(StrEnum):
    sequential = "sequential"
    monolithic = "monolithic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rerun stochastic pipeline stages on fixed Synthea notes and guideline-derived "
            "case artifacts plus E3C documents, reusing cached run artifacts whenever possible."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["sequential", "monolithic", "both"],
        default="sequential",
        help=(
            "Pipeline backend to execute. 'both' writes backend-separated caches for architecture "
            "comparison."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help=(
            "Total cached run count per selected case. By default, repeat_00 is imported from "
            "the canonical pipeline result when available; only missing repeats are executed."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum number of case/repeat jobs to run concurrently.",
    )
    parser.add_argument(
        "--synthea-limit-per-cohort",
        type=int,
        default=1,
        help="Number of Synthea notes per cohort to probe.",
    )
    parser.add_argument(
        "--synthea-total-cases",
        type=int,
        help=(
            "Total number of Synthea notes to probe, selected round-robin across cohorts. "
            "Overrides --synthea-limit-per-cohort."
        ),
    )
    parser.add_argument(
        "--guideline-limit-per-pool",
        type=int,
        default=1,
        help="Number of guideline-derived cases per pool to probe.",
    )
    parser.add_argument(
        "--guideline-total-cases",
        type=int,
        help=(
            "Total number of guideline-derived cases to probe, selected round-robin across pools. "
            "Overrides --guideline-limit-per-pool."
        ),
    )
    parser.add_argument(
        "--e3c-total-cases",
        type=int,
        default=3,
        help="Number of E3C English layer1 documents to probe.",
    )
    parser.add_argument(
        "--synthea-notes-root",
        type=Path,
        default=Path("data/synthea/generated_notes"),
        help="Root containing generated Synthea note JSON files.",
    )
    parser.add_argument(
        "--guideline-case-dir",
        type=Path,
        default=Path("data/guideline_derived_cases"),
        help="Root containing guideline-derived case directories with case_artifact.json files.",
    )
    parser.add_argument(
        "--parsed-guideline-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Parsed guideline summaries used by matching.",
    )
    parser.add_argument(
        "--guideline-pool-file",
        type=Path,
        default=Path("data/guidelines/mesh_guideline_pools.json"),
        help="Guideline pool definition used to derive condition-family expected guideline sets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/eval_cache/repeatability"),
        help="Reusable cache directory for repeatability pipeline-run artifacts.",
    )
    parser.add_argument(
        "--run-id",
        default="repeatability",
        help="Stable evaluation run id attached to Langfuse traces for usage/cost export.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Overwrite existing repeatability cache files. By default, existing runs are reused.",
    )
    parser.add_argument(
        "--refresh-repeat-index",
        action="append",
        type=int,
        default=[],
        help=(
            "Overwrite one repeat index while reusing other cached repeats. May be provided "
            "multiple times, for example '--refresh-repeat-index 0'."
        ),
    )
    parser.add_argument(
        "--no-canonical-import",
        action="store_true",
        help=(
            "Do not import canonical pipeline results for repeat_00. Missing or refreshed "
            "repeat_00 files are executed through the current pipeline instead."
        ),
    )
    parser.add_argument(
        "--skip-synthea",
        action="store_true",
        help="Do not run the Synthea repeatability probe.",
    )
    parser.add_argument(
        "--skip-synthea-matching",
        action="store_true",
        help="Run Synthea extraction and temporal probes without guideline matching.",
    )
    parser.add_argument(
        "--skip-guideline-derived",
        action="store_true",
        help="Do not run the guideline-derived repeatability probe.",
    )
    parser.add_argument(
        "--skip-e3c",
        action="store_true",
        help="Do not run the E3C repeatability probe.",
    )
    return parser.parse_args()


def _selected_backends(value: str) -> tuple[PipelineBackend, ...]:
    if value == "both":
        return (PipelineBackend.sequential, PipelineBackend.monolithic)
    return (PipelineBackend(value),)


def _with_backend(result: dict[str, Any], backend: PipelineBackend) -> dict[str, Any]:
    result["backend"] = backend.value
    return result


async def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.guideline_total_cases is not None and args.guideline_total_cases < 1:
        raise ValueError("--guideline-total-cases must be at least 1")
    refresh_repeat_indexes = frozenset(args.refresh_repeat_index)
    invalid_refresh_indexes = sorted(index for index in refresh_repeat_indexes if index < 0)
    if invalid_refresh_indexes:
        raise ValueError("--refresh-repeat-index values must be non-negative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_backends = _selected_backends(str(args.backend))
    if args.skip_synthea_matching and PipelineBackend.monolithic in selected_backends:
        raise ValueError("--skip-synthea-matching is only supported for the sequential backend")
    lookup = UmlsLookup()
    expected_guideline_ids_by_cohort = _load_expected_guideline_ids_by_cohort(
        args.guideline_pool_file
    )
    guideline_pool_ids_by_guideline = _load_guideline_pool_ids(args.guideline_pool_file)
    guideline_library = GuidelineLibrary(
        args.parsed_guideline_dir,
        allowed_guideline_ids=set(guideline_pool_ids_by_guideline),
        expose_terminology=terminology_tools_enabled(),
    )
    try:
        backend_results: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for backend in selected_backends:
            backend_root = args.output_dir / backend.value
            synthea_results: list[dict[str, Any]] = []
            guideline_results: list[dict[str, Any]] = []
            e3c_results: list[dict[str, Any]] = []
            if not args.skip_synthea:
                synthea_results = await _run_synthea_probe(
                    notes_root=args.synthea_notes_root,
                    output_dir=backend_root / "synthea",
                    legacy_output_dir=(
                        args.output_dir / "synthea"
                        if backend is PipelineBackend.sequential
                        else None
                    ),
                    repeats=args.repeats,
                    limit_per_cohort=args.synthea_limit_per_cohort,
                    total_cases=args.synthea_total_cases,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    expected_guideline_ids_by_cohort=expected_guideline_ids_by_cohort,
                    refresh=args.refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=(
                        backend is PipelineBackend.sequential and not args.no_canonical_import
                    ),
                    run_matching=not args.skip_synthea_matching,
                    run_id=args.run_id,
                    backend=backend,
                    concurrency=args.concurrency,
                )
            if not args.skip_guideline_derived:
                guideline_results = await _run_guideline_probe(
                    case_dir=args.guideline_case_dir,
                    output_dir=backend_root / "guideline_derived",
                    legacy_output_dir=(
                        args.output_dir / "guideline_derived"
                        if backend is PipelineBackend.sequential
                        else None
                    ),
                    repeats=args.repeats,
                    limit_per_pool=args.guideline_limit_per_pool,
                    total_cases=args.guideline_total_cases,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
                    refresh=args.refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=(
                        backend is PipelineBackend.sequential and not args.no_canonical_import
                    ),
                    run_id=args.run_id,
                    backend=backend,
                    concurrency=args.concurrency,
                )
            if not args.skip_e3c:
                e3c_results = await _run_e3c_probe(
                    e3c_dir=_E3C_DIR,
                    canonical_cache_dir=Path("data/eval_cache"),
                    output_dir=backend_root / "e3c",
                    legacy_output_dir=(
                        args.output_dir / "e3c" if backend is PipelineBackend.sequential else None
                    ),
                    repeats=args.repeats,
                    total_cases=args.e3c_total_cases,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    refresh=args.refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=(
                        backend is PipelineBackend.sequential and not args.no_canonical_import
                    ),
                    run_id=args.run_id,
                    backend=backend,
                    concurrency=args.concurrency,
                )
            backend_results[backend.value] = {
                "synthea": synthea_results,
                "guideline_derived": guideline_results,
                "e3c": e3c_results,
            }
    finally:
        lookup.close()

    summary_path = args.output_dir / "repeatability_probe_summary.json"
    previous_summary = read_json_object(summary_path) if summary_path.exists() else {}
    summary_backends = dict(previous_summary.get("backends", {}))
    for backend, results in backend_results.items():
        previous_backend = previous_summary.get("backends", {}).get(backend, {})
        summary_backends[backend] = {
            "synthea": (
                previous_backend.get("synthea")
                if args.skip_synthea
                else _summarize_synthea(results["synthea"])
            ),
            "guideline_derived": (
                previous_backend.get("guideline_derived")
                if args.skip_guideline_derived
                else _summarize_guideline(results["guideline_derived"])
            ),
            "e3c": (
                previous_backend.get("e3c") if args.skip_e3c else _summarize_e3c(results["e3c"])
            ),
        }
    usage_limits = agent_usage_limits()
    summary = {
        "repeats": args.repeats,
        "model": agent_model(),
        "reasoning_effort": agent_reasoning_effort(),
        "tool_calls_limit": usage_limits.tool_calls_limit if usage_limits is not None else None,
        "concurrency": args.concurrency,
        "backends": summary_backends,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(summary_path)


async def _run_synthea_probe(
    *,
    notes_root: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeats: int,
    limit_per_cohort: int,
    total_cases: int | None,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    expected_guideline_ids_by_cohort: dict[str, set[str]],
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_matching: bool,
    run_id: str,
    backend: PipelineBackend,
    concurrency: int,
) -> list[dict[str, Any]]:
    note_paths = _select_synthea_notes(
        notes_root,
        limit_per_cohort=limit_per_cohort,
        total_cases=total_cases,
    )
    semaphore = asyncio.Semaphore(concurrency)
    progress = tqdm(
        total=len(note_paths) * repeats,
        desc="Synthea repeatability repeats",
        unit="repeat",
    )

    async def run_repeat(note_path: Path, repeat_index: int) -> dict[str, Any]:
        async with semaphore:
            try:
                return await _run_synthea_cached_repeat(
                    note_path=note_path,
                    output_dir=output_dir,
                    legacy_output_dir=legacy_output_dir,
                    repeat_index=repeat_index,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    expected_guideline_ids_by_cohort=expected_guideline_ids_by_cohort,
                    refresh=refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=use_canonical_repeat_zero,
                    run_matching=run_matching,
                    run_id=run_id,
                    backend=backend,
                )
            finally:
                progress.update(1)

    tasks = [
        asyncio.create_task(run_repeat(note_path, repeat_index))
        for note_path in note_paths
        for repeat_index in range(repeats)
    ]
    try:
        return [await task for task in asyncio.as_completed(tasks)]
    finally:
        progress.close()


async def _run_synthea_cached_repeat(
    *,
    note_path: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    expected_guideline_ids_by_cohort: dict[str, set[str]],
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_matching: bool,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    case_dir = output_dir / note_path.parent.name / note_path.name.removesuffix("_note.json")
    case_dir.mkdir(parents=True, exist_ok=True)
    output_path = case_dir / f"repeat_{repeat_index:02d}.json"
    legacy_output_path = (
        legacy_output_dir
        / note_path.parent.name
        / note_path.name.removesuffix("_note.json")
        / f"repeat_{repeat_index:02d}.json"
        if legacy_output_dir is not None
        else None
    )
    should_refresh = refresh or repeat_index in refresh_repeat_indexes
    if output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(output_path), backend)
        tqdm.write(f"cached {_format_synthea_repeat(result)}")
        return result
    if legacy_output_path is not None and legacy_output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(legacy_output_path), backend)
        result["cache_source"] = result.get("cache_source", "legacy_repeatability")
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(f"legacy {_format_synthea_repeat(result)}")
        return result
    if repeat_index == 0 and use_canonical_repeat_zero and not should_refresh and run_matching:
        result = _load_canonical_synthea_repeat(note_path)
        if result is None:
            result = await _run_one_synthea_repeat(
                note_path=note_path,
                lookup=lookup,
                guideline_library=guideline_library,
                expected_guideline_ids_by_cohort=expected_guideline_ids_by_cohort,
                repeat_index=repeat_index,
                run_matching=run_matching,
                run_id=run_id,
                backend=backend,
            )
        result = _with_backend(result, backend)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(_format_synthea_repeat(result))
        return result
    result = await _run_one_synthea_repeat(
        note_path=note_path,
        lookup=lookup,
        guideline_library=guideline_library,
        expected_guideline_ids_by_cohort=expected_guideline_ids_by_cohort,
        repeat_index=repeat_index,
        run_matching=run_matching,
        run_id=run_id,
        backend=backend,
    )
    result = _with_backend(result, backend)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    tqdm.write(_format_synthea_repeat(result))
    return result


async def _run_one_synthea_repeat(
    *,
    note_path: Path,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    expected_guideline_ids_by_cohort: dict[str, set[str]],
    repeat_index: int,
    run_matching: bool,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    note_payload = read_json_object(note_path)
    episode_artifact = read_json_object(Path(str(note_payload["episode_artifact"])))
    note_text = get_note_text(note_payload)
    case_id = note_path.name.removesuffix("_note.json")
    cohort = str(note_payload["cohort"])
    process_result, _ = await _run_backend_pipeline(
        note_text=note_text,
        lookup=lookup,
        guideline_library=guideline_library,
        backend=backend,
        track="synthea",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        cohort=cohort,
        pool_id=None,
        run_matching=run_matching,
    )
    extraction = process_result.extraction
    extraction_eval = score_extraction_against_trace(
        note_path=note_path,
        note_payload=note_payload,
        episode_artifact=episode_artifact,
        events=extraction.events,
        terminology_lookup=lookup,
    )
    temporal = process_result.temporal
    temporal_eval = score_temporal_against_synthea(
        note_path=note_path,
        note_payload=note_payload,
        extraction_evaluation=extraction_eval,
        temporal=temporal,
    )
    matching_eval = None
    if run_matching:
        assignments = process_result.matching_assignments
        matching_eval = score_guideline_matching(
            note_path=note_path,
            note_payload=note_payload,
            assignments=assignments,
            expected_guideline_ids=expected_guideline_ids_by_cohort.get(cohort),
        )
    return {
        "track": "synthea",
        "backend": backend.value,
        "repeat_index": repeat_index,
        "case_id": case_id,
        "note_path": str(note_path),
        "cohort": cohort,
        "extraction": extraction.model_dump(mode="json"),
        "temporal": temporal.model_dump(mode="json"),
        "extraction_eval": _synthea_extraction_eval_json(extraction_eval),
        "temporal_eval": _synthea_temporal_eval_json(temporal_eval),
        "matching_eval": (
            _synthea_matching_eval_json(matching_eval) if matching_eval is not None else None
        ),
    }


async def _run_guideline_probe(
    *,
    case_dir: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeats: int,
    limit_per_pool: int | None,
    total_cases: int | None,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_id: str,
    backend: PipelineBackend,
    concurrency: int,
) -> list[dict[str, Any]]:
    artifact_paths = _select_guideline_artifacts(
        case_dir,
        guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
        limit_per_pool=None if total_cases is not None else limit_per_pool,
        total_cases=total_cases,
    )
    semaphore = asyncio.Semaphore(concurrency)
    progress = tqdm(
        total=len(artifact_paths) * repeats,
        desc="Guideline-derived repeatability repeats",
        unit="repeat",
    )

    async def run_repeat(artifact_path: Path, repeat_index: int) -> dict[str, Any]:
        async with semaphore:
            try:
                return await _run_guideline_cached_repeat(
                    artifact_path=artifact_path,
                    output_dir=output_dir,
                    legacy_output_dir=legacy_output_dir,
                    repeat_index=repeat_index,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
                    refresh=refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=use_canonical_repeat_zero,
                    run_id=run_id,
                    backend=backend,
                )
            finally:
                progress.update(1)

    tasks = [
        asyncio.create_task(run_repeat(artifact_path, repeat_index))
        for artifact_path in artifact_paths
        for repeat_index in range(repeats)
    ]
    try:
        return [await task for task in asyncio.as_completed(tasks)]
    finally:
        progress.close()


async def _run_guideline_cached_repeat(
    *,
    artifact_path: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    case_dir = output_dir / artifact_path.parent.name
    case_dir.mkdir(parents=True, exist_ok=True)
    output_path = case_dir / f"repeat_{repeat_index:02d}.json"
    legacy_output_path = (
        legacy_output_dir / artifact_path.parent.name / f"repeat_{repeat_index:02d}.json"
        if legacy_output_dir is not None
        else None
    )
    should_refresh = refresh or repeat_index in refresh_repeat_indexes
    if output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(output_path), backend)
        tqdm.write(f"cached {_format_guideline_repeat(result)}")
        return result
    if legacy_output_path is not None and legacy_output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(legacy_output_path), backend)
        result["cache_source"] = result.get("cache_source", "legacy_repeatability")
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(f"legacy {_format_guideline_repeat(result)}")
        return result
    if repeat_index == 0 and use_canonical_repeat_zero and not should_refresh:
        result = _load_canonical_guideline_repeat(
            artifact_path,
            guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
        )
        if result is None:
            result = await _run_one_guideline_repeat(
                artifact_path=artifact_path,
                lookup=lookup,
                guideline_library=guideline_library,
                guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
                repeat_index=repeat_index,
                run_id=run_id,
                backend=backend,
            )
        result = _with_backend(result, backend)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(_format_guideline_repeat(result))
        return result
    result = await _run_one_guideline_repeat(
        artifact_path=artifact_path,
        lookup=lookup,
        guideline_library=guideline_library,
        guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
        repeat_index=repeat_index,
        run_id=run_id,
        backend=backend,
    )
    result = _with_backend(result, backend)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    tqdm.write(_format_guideline_repeat(result))
    return result


async def _run_e3c_probe(
    *,
    e3c_dir: Path,
    canonical_cache_dir: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeats: int,
    total_cases: int,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_id: str,
    backend: PipelineBackend,
    concurrency: int,
) -> list[dict[str, Any]]:
    docs = _select_e3c_docs(e3c_dir, total_cases)
    semaphore = asyncio.Semaphore(concurrency)
    progress = tqdm(
        total=len(docs) * repeats,
        desc="E3C repeatability repeats",
        unit="repeat",
    )

    async def run_repeat(xmi_path: Path, repeat_index: int) -> dict[str, Any]:
        async with semaphore:
            try:
                return await _run_e3c_cached_repeat(
                    xmi_path=xmi_path,
                    canonical_cache_dir=canonical_cache_dir,
                    output_dir=output_dir,
                    legacy_output_dir=legacy_output_dir,
                    repeat_index=repeat_index,
                    lookup=lookup,
                    guideline_library=guideline_library,
                    refresh=refresh,
                    refresh_repeat_indexes=refresh_repeat_indexes,
                    use_canonical_repeat_zero=use_canonical_repeat_zero,
                    run_id=run_id,
                    backend=backend,
                )
            finally:
                progress.update(1)

    tasks = [
        asyncio.create_task(run_repeat(xmi_path, repeat_index))
        for xmi_path in docs
        for repeat_index in range(repeats)
    ]
    try:
        return [await task for task in asyncio.as_completed(tasks)]
    finally:
        progress.close()


async def _run_e3c_cached_repeat(
    *,
    xmi_path: Path,
    canonical_cache_dir: Path,
    output_dir: Path,
    legacy_output_dir: Path | None,
    repeat_index: int,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    refresh: bool,
    refresh_repeat_indexes: frozenset[int],
    use_canonical_repeat_zero: bool,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    doc_id = xmi_path.stem
    case_dir = output_dir / doc_id
    case_dir.mkdir(parents=True, exist_ok=True)
    output_path = case_dir / f"repeat_{repeat_index:02d}.json"
    legacy_output_path = (
        legacy_output_dir / doc_id / f"repeat_{repeat_index:02d}.json"
        if legacy_output_dir is not None
        else None
    )
    should_refresh = refresh or repeat_index in refresh_repeat_indexes
    if output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(output_path), backend)
        tqdm.write(f"cached {_format_e3c_repeat(result)}")
        return result
    if legacy_output_path is not None and legacy_output_path.exists() and not should_refresh:
        result = _with_backend(read_json_object(legacy_output_path), backend)
        result["cache_source"] = result.get("cache_source", "legacy_repeatability")
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(f"legacy {_format_e3c_repeat(result)}")
        return result
    if repeat_index == 0 and use_canonical_repeat_zero and not should_refresh:
        result = _load_canonical_e3c_repeat(
            xmi_path=xmi_path,
            canonical_cache_dir=canonical_cache_dir,
            lookup=lookup,
        )
        if result is None:
            result = await _run_one_e3c_repeat(
                xmi_path=xmi_path,
                lookup=lookup,
                guideline_library=guideline_library,
                repeat_index=repeat_index,
                run_id=run_id,
                backend=backend,
            )
        result = _with_backend(result, backend)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        tqdm.write(_format_e3c_repeat(result))
        return result
    result = await _run_one_e3c_repeat(
        xmi_path=xmi_path,
        lookup=lookup,
        guideline_library=guideline_library,
        repeat_index=repeat_index,
        run_id=run_id,
        backend=backend,
    )
    result = _with_backend(result, backend)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    tqdm.write(_format_e3c_repeat(result))
    return result


async def _run_one_guideline_repeat(
    *,
    artifact_path: Path,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
    repeat_index: int,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    note_text = artifact.note.note_text
    case_id = artifact_path.parent.name
    pool_id = _pool_id_for_artifact(
        artifact_path,
        guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
    )
    process_result, diagnostics = await _run_backend_pipeline(
        note_text=note_text,
        lookup=lookup,
        guideline_library=guideline_library,
        backend=backend,
        track="guideline_derived",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        cohort=None,
        pool_id=pool_id,
        run_matching=True,
    )
    originating_guideline_id = artifact.trajectory.originating_guideline_id
    assignments = process_result.matching_assignments
    assignment_dicts = [assignment.model_dump(mode="json") for assignment in assignments]
    assigned_guideline_ids = [str(assignment["guideline_id"]) for assignment in assignment_dicts]
    unique_assigned_guideline_ids = sorted(set(assigned_guideline_ids))
    return {
        "track": "guideline_derived",
        "backend": backend.value,
        "repeat_index": repeat_index,
        "case_id": case_id,
        "case_artifact": str(artifact_path),
        "pool_id": pool_id,
        "originating_guideline_id": originating_guideline_id,
        "recovered_originating_guideline": originating_guideline_id
        in unique_assigned_guideline_ids,
        "originating_assignment_count": sum(
            guideline_id == originating_guideline_id for guideline_id in assigned_guideline_ids
        ),
        "assignment_count": len(assignments),
        "assigned_event_count": len(
            {str(assignment["event_id"]) for assignment in assignment_dicts}
        ),
        "unique_assigned_guideline_ids": unique_assigned_guideline_ids,
        "extraction": process_result.extraction.model_dump(mode="json"),
        "temporal": process_result.temporal.model_dump(mode="json"),
        "assignments": assignment_dicts,
        "matching_diagnostics": (
            diagnostics.model_dump(originating_guideline_id=originating_guideline_id)
            if diagnostics is not None
            else {}
        ),
    }


async def _run_one_e3c_repeat(
    *,
    xmi_path: Path,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    repeat_index: int,
    run_id: str,
    backend: PipelineBackend,
) -> dict[str, Any]:
    doc = parse_xmi(xmi_path)
    case_id = xmi_path.stem
    process_result, _ = await _run_backend_pipeline(
        note_text=doc.sofa_string,
        lookup=lookup,
        guideline_library=guideline_library,
        backend=backend,
        track="e3c",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        cohort=None,
        pool_id=None,
        run_matching=False,
    )
    evaluation = score_e3c(process_result, doc, hierarchy=lookup)
    return _e3c_repeat_json(
        doc=doc,
        xmi_path=xmi_path,
        repeat_index=repeat_index,
        process_result=process_result,
        evaluation=evaluation,
        cache_source=None,
    )


async def _run_temporal(
    note_text: str,
    extraction: ExtractionResult,
    *,
    track: str,
    case_id: str,
    repeat_index: int,
    run_id: str,
    backend: PipelineBackend,
    pool_id: str | None = None,
    cohort: str | None = None,
) -> TemporalResult:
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
        backend=backend.value,
        pool_id=pool_id,
        cohort=cohort,
    ):
        return (
            await temporal_agent.run(
                temporal_prompt,
                usage_limits=agent_usage_limits(),
            )
        ).output


async def _run_backend_pipeline(
    *,
    note_text: str,
    lookup: UmlsLookup,
    guideline_library: GuidelineLibrary,
    backend: PipelineBackend,
    track: str,
    case_id: str,
    repeat_index: int,
    run_id: str,
    cohort: str | None,
    pool_id: str | None,
    run_matching: bool,
) -> tuple[ProcessResult, MatchingDiagnostics | None]:
    if backend is PipelineBackend.monolithic:
        diagnostics = MatchingDiagnostics() if run_matching else None
        with evaluation_span(
            track=track,
            stage="pipeline",
            case_id=case_id,
            repeat_index=repeat_index,
            run_id=run_id,
            backend=backend.value,
            pool_id=pool_id,
            cohort=cohort,
        ):
            process_result = await run_monolithic_pipeline(
                note_text,
                terminology=lookup,
                guideline_library=guideline_library,
                diagnostics=diagnostics,
            )
        return process_result, diagnostics

    with evaluation_span(
        track=track,
        stage="extraction",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend=backend.value,
        pool_id=pool_id,
        cohort=cohort,
    ):
        extraction = (
            await extraction_agent.run(
                note_text,
                deps=lookup,
                usage_limits=agent_usage_limits(),
            )
        ).output
    temporal = await _run_temporal(
        note_text,
        extraction,
        track=track,
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend=backend,
        pool_id=pool_id,
        cohort=cohort,
    )
    process_result = ProcessResult(
        extraction=extraction,
        temporal=temporal,
        source_text=note_text,
    )
    if not run_matching:
        return process_result, None

    diagnostics = MatchingDiagnostics()
    with evaluation_span(
        track=track,
        stage="matching",
        case_id=case_id,
        repeat_index=repeat_index,
        run_id=run_id,
        backend=backend.value,
        pool_id=pool_id,
        cohort=cohort,
    ):
        assignments = await run_guideline_matching(
            process_result,
            terminology=lookup,
            guideline_library=guideline_library,
            diagnostics=diagnostics,
        )
    process_result.matching_assignments = assignments
    return process_result, diagnostics


def _select_e3c_docs(e3c_dir: Path, total_cases: int) -> list[Path]:
    return sorted(e3c_dir.glob("*.xml"))[:total_cases]


def _select_synthea_notes(
    notes_root: Path,
    *,
    limit_per_cohort: int,
    total_cases: int | None,
) -> list[Path]:
    by_cohort = {cohort: sorted((notes_root / cohort).glob("*_note.json")) for cohort in _COHORTS}
    if total_cases is None:
        selected: list[Path] = []
        for cohort in _COHORTS:
            selected.extend(by_cohort[cohort][:limit_per_cohort])
        return selected

    selected = []
    index = 0
    while len(selected) < total_cases:
        added_any = False
        for cohort in _COHORTS:
            if index < len(by_cohort[cohort]):
                selected.append(by_cohort[cohort][index])
                added_any = True
                if len(selected) == total_cases:
                    return selected
        if not added_any:
            return selected
        index += 1
    return selected


def _select_guideline_artifacts(
    case_dir: Path,
    *,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
    limit_per_pool: int | None,
    total_cases: int | None,
) -> list[Path]:
    if not case_dir.exists():
        raise FileNotFoundError(f"Guideline-derived case directory does not exist: {case_dir}")
    by_pool: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for artifact_path in sorted(case_dir.glob("*/case_artifact.json")):
        artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
        guideline_id = artifact.trajectory.originating_guideline_id
        pool_id = _pool_id_for_artifact(
            artifact_path,
            guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
        )
        by_pool[pool_id].append((guideline_id, artifact_path))
    if not by_pool:
        raise ValueError(f"No guideline-derived case artifacts found below {case_dir}")

    by_pool = {
        pool_id: sorted(artifacts, key=lambda item: (item[0], str(item[1])))
        for pool_id, artifacts in by_pool.items()
    }
    if total_cases is not None:
        selected: list[Path] = []
        pool_ids = sorted(by_pool)
        index = 0
        while len(selected) < total_cases:
            added_any = False
            for pool_id in pool_ids:
                if index < len(by_pool[pool_id]):
                    selected.append(by_pool[pool_id][index][1])
                    added_any = True
                    if len(selected) == total_cases:
                        return selected
            if not added_any:
                return selected
            index += 1
        return selected

    if limit_per_pool is None:
        raise ValueError("limit_per_pool is required when total_cases is not set.")
    selected: list[Path] = []
    for pool_id in sorted(by_pool):
        selected.extend(artifact_path for _, artifact_path in by_pool[pool_id][:limit_per_pool])
    return selected


def _load_canonical_synthea_repeat(note_path: Path) -> dict[str, Any] | None:
    extraction = load_extraction_cache(extraction_cache_path(note_path))
    temporal = load_temporal_cache(temporal_cache_path(note_path))
    assignments = load_matching_cache(matching_cache_path(note_path))
    extraction_eval_path = note_path.with_name(
        note_path.name.replace("_note.json", "_extraction_eval.json")
    )
    temporal_eval_path = note_path.with_name(
        note_path.name.replace("_note.json", "_temporal_eval.json")
    )
    matching_eval_path = note_path.with_name(
        note_path.name.replace("_note.json", "_matching_eval.json")
    )
    if (
        extraction is None
        or temporal is None
        or assignments is None
        or not extraction_eval_path.exists()
        or not temporal_eval_path.exists()
        or not matching_eval_path.exists()
    ):
        return None

    note_payload = read_json_object(note_path)
    return {
        "track": "synthea",
        "repeat_index": 0,
        "cache_source": "canonical",
        "case_id": note_path.name.removesuffix("_note.json"),
        "note_path": str(note_path),
        "cohort": str(note_payload["cohort"]),
        "extraction": extraction.model_dump(mode="json"),
        "temporal": temporal.model_dump(mode="json"),
        "extraction_eval": read_json_object(extraction_eval_path),
        "temporal_eval": read_json_object(temporal_eval_path),
        "matching_eval": read_json_object(matching_eval_path),
    }


def _load_canonical_guideline_repeat(
    artifact_path: Path,
    *,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
) -> dict[str, Any] | None:
    result_path = artifact_path.with_name("pipeline_result.json")
    if not result_path.exists():
        return None
    result = read_json_object(result_path)
    return {
        "track": "guideline_derived",
        "repeat_index": 0,
        "cache_source": "canonical",
        "case_id": artifact_path.parent.name,
        "case_artifact": str(artifact_path),
        "pool_id": _pool_id_for_artifact(
            artifact_path,
            guideline_pool_ids_by_guideline=guideline_pool_ids_by_guideline,
        ),
        "originating_guideline_id": result["originating_guideline_id"],
        "recovered_originating_guideline": result["recovered_originating_guideline"],
        "originating_assignment_count": result["originating_assignment_count"],
        "assignment_count": result["assignment_count"],
        "assigned_event_count": result["assigned_event_count"],
        "unique_assigned_guideline_ids": result["unique_assigned_guideline_ids"],
        "extraction": result["extraction"],
        "temporal": result["temporal"],
        "assignments": result["assignments"],
        "matching_diagnostics": result.get("matching_diagnostics", {}),
    }


def _load_canonical_e3c_repeat(
    *,
    xmi_path: Path,
    canonical_cache_dir: Path,
    lookup: UmlsLookup,
) -> dict[str, Any] | None:
    cache_path = canonical_cache_dir / f"{xmi_path.stem}.json"
    if not cache_path.exists():
        return None
    doc = parse_xmi(xmi_path)
    process_result = ProcessResult.model_validate_json(cache_path.read_text())
    evaluation = score_e3c(process_result, doc, hierarchy=lookup)
    return _e3c_repeat_json(
        doc=doc,
        xmi_path=xmi_path,
        repeat_index=0,
        process_result=process_result,
        evaluation=evaluation,
        cache_source="canonical",
    )


def _pool_id_for_artifact(
    artifact_path: Path,
    *,
    guideline_pool_ids_by_guideline: dict[str, tuple[str, ...]],
) -> str:
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    guideline_id = artifact.trajectory.originating_guideline_id
    pool_ids = guideline_pool_ids_by_guideline.get(guideline_id)
    metadata_pool_id = artifact.metadata.get("pool_id")
    if metadata_pool_id:
        if pool_ids is not None and metadata_pool_id not in pool_ids:
            raise ValueError(
                f"Case artifact {artifact_path} declares pool {metadata_pool_id!r}, "
                f"but guideline {guideline_id!r} is only present in pool(s) {pool_ids!r}."
            )
        return metadata_pool_id
    if pool_ids is None:
        raise ValueError(
            f"Case artifact {artifact_path} references guideline {guideline_id!r}, "
            "which is not present in the guideline pool file."
        )
    return pool_ids[0]


def _synthea_extraction_eval_json(evaluation: Any) -> dict[str, Any]:
    payload = asdict(evaluation)
    payload["alignments"] = [_alignment_json(alignment) for alignment in evaluation.alignments]
    return payload


def _alignment_json(alignment: Any) -> dict[str, Any]:
    payload = asdict(alignment)
    payload["source_codes"] = [asdict(source_code) for source_code in alignment.source_codes]
    payload["associative_relations"] = [
        asdict(relation) for relation in alignment.associative_relations
    ]
    return payload


def _synthea_temporal_eval_json(evaluation: SyntheaTemporalEvaluation) -> dict[str, Any]:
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


def _synthea_matching_eval_json(evaluation: SyntheaMatchingEvaluation) -> dict[str, Any]:
    payload = asdict(evaluation)
    payload["assignments"] = [
        assignment.model_dump(mode="json") for assignment in evaluation.assignments
    ]
    payload["expected_assignment_rate"] = evaluation.expected_assignment_rate
    payload["unexpected_assignment_rate"] = evaluation.unexpected_assignment_rate
    return payload


def _e3c_repeat_json(
    *,
    doc: E3CDocument,
    xmi_path: Path,
    repeat_index: int,
    process_result: ProcessResult,
    evaluation: EvalResult,
    cache_source: str | None,
) -> dict[str, Any]:
    return {
        "track": "e3c",
        "repeat_index": repeat_index,
        "cache_source": cache_source,
        "case_id": xmi_path.stem,
        "xmi_path": str(xmi_path),
        "doc_name": doc.doc_name,
        "gold_event_count": len(doc.events),
        "gold_clinical_entity_count": len(doc.clinical_entities),
        "gold_timex3_count": len(doc.timex3s),
        "gold_temporal_link_count": len(doc.temporal_links),
        "extraction": process_result.extraction.model_dump(mode="json"),
        "temporal": process_result.temporal.model_dump(mode="json"),
        "evaluation": _e3c_eval_json(evaluation),
    }


def _e3c_eval_json(evaluation: EvalResult) -> dict[str, Any]:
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


def _summarize_synthea(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_case[str(result["case_id"])].append(result)
    return {
        "repeat_count": len(results),
        "case_count": len(by_case),
        "cases": [
            _summarize_synthea_case(case_id, rows) for case_id, rows in sorted(by_case.items())
        ],
    }


def _summarize_synthea_case(case_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    matching_rows = [result for result in rows if result.get("matching_eval") is not None]
    expected_pool_hits = [
        result["matching_eval"]["expected_assignment_count"] > 0 for result in matching_rows
    ]
    unexpected_pool_hits = [
        result["matching_eval"]["unexpected_assignment_count"] > 0 for result in matching_rows
    ]
    summary: dict[str, Any] = {
        "case_id": case_id,
        "backend": str(rows[0].get("backend", "sequential")),
        "cohort": rows[0]["cohort"],
        "repeats": len(rows),
        "target_coverage": _numeric_summary(
            [result["extraction_eval"]["target_coverage"] for result in rows]
        ),
        "terminology_exact": _numeric_summary(
            [result["extraction_eval"]["terminology_accuracy_exact"] for result in rows]
        ),
        "terminology_any_related": _numeric_summary(
            [
                result["extraction_eval"]["terminology_accuracy_exact_or_any_related"]
                for result in rows
            ]
        ),
        "temporal_precision": _numeric_summary(
            [result["temporal_eval"]["temporal_precision"] for result in rows]
        ),
        "temporal_recall": _numeric_summary(
            [result["temporal_eval"]["temporal_recall"] for result in rows]
        ),
        "temporal_f1": _numeric_summary(
            [result["temporal_eval"]["temporal_f1"] for result in rows]
        ),
        "date_coverage": _numeric_summary(
            [result["temporal_eval"]["date_coverage"] for result in rows]
        ),
        "date_accuracy": _numeric_summary(
            [result["temporal_eval"]["date_accuracy"] for result in rows]
        ),
        "same_date_coverage": _numeric_summary(
            [result["temporal_eval"]["same_date_coverage"] for result in rows]
        ),
        "same_date_accuracy": _numeric_summary(
            [result["temporal_eval"]["same_date_accuracy"] for result in rows]
        ),
        "expected_pool_hit_values": expected_pool_hits,
        "expected_pool_hit_flipped": len(set(expected_pool_hits)) > 1,
        "unexpected_pool_hit_values": unexpected_pool_hits,
        "unexpected_pool_hit_flipped": len(set(unexpected_pool_hits)) > 1,
    }
    if matching_rows:
        summary["expected_assignment_rate"] = _numeric_summary(
            [result["matching_eval"]["expected_assignment_rate"] for result in matching_rows]
        )
    else:
        summary["expected_assignment_rate"] = None
    return summary


def _summarize_e3c(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_case[str(result["case_id"])].append(result)
    return {
        "repeat_count": len(results),
        "case_count": len(by_case),
        "cases": [_summarize_e3c_case(case_id, rows) for case_id, rows in sorted(by_case.items())],
    }


def _summarize_e3c_case(case_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    event_scores = [row["evaluation"]["event_scores"] for row in rows]
    temporal_scores = [row["evaluation"]["temporal_scores"] for row in rows]
    return {
        "case_id": case_id,
        "backend": str(rows[0].get("backend", "sequential")),
        "repeats": len(rows),
        "gold_event_count": rows[0]["gold_event_count"],
        "gold_temporal_link_count": rows[0]["gold_temporal_link_count"],
        "event_precision": _numeric_summary([score["precision"] for score in event_scores]),
        "event_recall": _numeric_summary([score["recall"] for score in event_scores]),
        "event_f1": _numeric_summary([score["f1"] for score in event_scores]),
        "assertion_accuracy": _numeric_summary(
            [score["assertion_accuracy"] for score in event_scores]
        ),
        "cui_accuracy": _numeric_summary([score["cui_accuracy"] for score in event_scores]),
        "cui_relaxed_accuracy": _numeric_summary(
            [score["cui_relaxed_accuracy"] for score in event_scores]
        ),
        "temporal_precision": _numeric_summary(
            [score["temporal_precision"] for score in temporal_scores]
        ),
        "temporal_recall": _numeric_summary(
            [score["temporal_recall"] for score in temporal_scores]
        ),
        "temporal_f1": _numeric_summary([score["temporal_f1"] for score in temporal_scores]),
    }


def _summarize_guideline(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_case[str(result["case_id"])].append(result)
    return {
        "repeat_count": len(results),
        "case_count": len(by_case),
        "cases": [
            _summarize_guideline_case(case_id, rows) for case_id, rows in sorted(by_case.items())
        ],
    }


def _summarize_guideline_case(case_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    recovered_values = [bool(result["recovered_originating_guideline"]) for result in rows]
    return {
        "case_id": case_id,
        "backend": str(rows[0].get("backend", "sequential")),
        "pool_id": rows[0]["pool_id"],
        "originating_guideline_id": rows[0]["originating_guideline_id"],
        "repeats": len(rows),
        "recovered_values": recovered_values,
        "recovered_flipped": len(set(recovered_values)) > 1,
        "originating_assignment_count": _numeric_summary(
            [result["originating_assignment_count"] for result in rows]
        ),
        "assignment_count": _numeric_summary([result["assignment_count"] for result in rows]),
        "assigned_guideline_sets": [result["unique_assigned_guideline_ids"] for result in rows],
        "assigned_guideline_set_count": len(
            {tuple(result["unique_assigned_guideline_ids"]) for result in rows}
        ),
    }


def _numeric_summary(values: list[int | float]) -> dict[str, float | int]:
    numeric = [float(value) for value in values]
    return {
        "min": min(numeric),
        "max": max(numeric),
        "mean": mean(numeric),
        "sd": stdev(numeric) if len(numeric) > 1 else 0.0,
    }


def _load_expected_guideline_ids_by_cohort(pool_file: Path) -> dict[str, set[str]]:
    pool_data = json.loads(pool_file.read_text())
    return {
        str(pool["definition"]["pool_id"]): {
            str(member["guideline_id"]) for member in pool["members"]
        }
        for pool in pool_data["pools"]
    }


def _load_guideline_pool_ids(pool_file: Path) -> dict[str, tuple[str, ...]]:
    pool_data = json.loads(pool_file.read_text())
    guideline_pool_ids: dict[str, list[str]] = {}
    for pool in pool_data["pools"]:
        pool_id = str(pool["definition"]["pool_id"])
        for member in pool["members"]:
            guideline_id = str(member["guideline_id"])
            guideline_pool_ids.setdefault(guideline_id, [])
            if pool_id not in guideline_pool_ids[guideline_id]:
                guideline_pool_ids[guideline_id].append(pool_id)
    if not guideline_pool_ids:
        raise ValueError(f"No pooled guideline IDs found in {pool_file}")
    return {guideline_id: tuple(pool_ids) for guideline_id, pool_ids in guideline_pool_ids.items()}


def _load_pooled_guideline_ids(pool_file: Path) -> set[str]:
    guideline_ids = set(_load_guideline_pool_ids(pool_file))
    if not guideline_ids:
        raise ValueError(f"No pooled guideline IDs found in {pool_file}")
    return guideline_ids


def _format_synthea_repeat(result: dict[str, Any]) -> str:
    extraction = result["extraction_eval"]
    matching = result["matching_eval"]
    matching_text = (
        "matching=skipped"
        if matching is None
        else (
            f"expected_pool={matching['expected_assignment_rate']:.3f} "
            f"unexpected_pool={matching['unexpected_assignment_rate']:.3f}"
        )
    )
    return (
        f"{result.get('backend', 'sequential')} synthea {result['case_id']} "
        f"repeat={result['repeat_index']} "
        f"coverage={extraction['target_coverage']:.3f} "
        f"term_any={extraction['terminology_accuracy_exact_or_any_related']:.3f} "
        f"{matching_text}"
    )


def _format_guideline_repeat(result: dict[str, Any]) -> str:
    return (
        f"{result.get('backend', 'sequential')} guideline {result['case_id']} "
        f"repeat={result['repeat_index']} "
        f"recovered={result['recovered_originating_guideline']} "
        f"origin_assignments={result['originating_assignment_count']} "
        f"assignments={result['assignment_count']}"
    )


def _format_e3c_repeat(result: dict[str, Any]) -> str:
    event_scores = result["evaluation"]["event_scores"]
    temporal_scores = result["evaluation"]["temporal_scores"]
    return (
        f"{result.get('backend', 'sequential')} e3c {result['case_id']} "
        f"repeat={result['repeat_index']} "
        f"event_f1={event_scores['f1']:.3f} "
        f"cui_relaxed={event_scores['cui_relaxed_accuracy']:.3f} "
        f"temporal_f1={temporal_scores['temporal_f1']:.3f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
