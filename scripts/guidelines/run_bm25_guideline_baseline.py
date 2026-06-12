"""Run deterministic BM25 baselines for guideline-derived cases."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[2]))

from causaract.guideline_cases.models import GuidelineCaseEvent, GuidelineDerivedCaseArtifact
from causaract.guideline_parsing.models import GuidelinePhase, GuidelineSummary
from causaract.models import ClinicalEvent
from causaract.note_trace_alignment import NoteTraceSpan, align_events_to_trace_spans
from causaract.source_quotes import resolve_source_quotes
from scripts.guidelines.probe_phase_quote_alignment import _alignment_row, _summary

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RAW_PHASE_CONTEXT_CHARS = 1200
_RAW_CHUNK_CHARS = 1800
_RAW_CHUNK_STRIDE = 900


@dataclass(frozen=True)
class Bm25Document:
    doc_id: str
    text: str
    tokens: list[str]


@dataclass(frozen=True)
class Bm25Index:
    documents: list[Bm25Document]
    idf: dict[str, float]
    avg_len: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BM25 guideline and phase baselines for guideline-derived cases.",
    )
    parser.add_argument(
        "--case-root",
        type=Path,
        default=Path("data/guideline_derived_cases"),
        help="Directory containing guideline-derived case subdirectories.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=Path("data/guidelines/ECRI-parsed"),
        help="Directory containing parsed guideline JSON files.",
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=Path("data/guidelines/ECRI"),
        help="Directory containing original guideline markdown files.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="*",
        help="Optional explicit case IDs. Defaults to all case directories.",
    )
    parser.add_argument(
        "--case-ids-from-repeatability",
        type=Path,
        help="Optional repeatability root whose case directory names define the evaluated cases.",
    )
    parser.add_argument(
        "--agent-repeatability-root",
        type=Path,
        help=(
            "Optional agent repeatability root. If provided, BM25 phase matching is also "
            "evaluated on the same extracted events as the agent output."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_cache/bm25_guideline_baseline/baseline_metrics.json"),
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_ids = _case_ids(args)
    guidelines = _load_guidelines(args.parsed_dir)
    parsed_guideline_index = _build_index(
        [
            Bm25Document(
                doc_id=guideline_id,
                text=_guideline_document_text(summary),
                tokens=_tokens(_guideline_document_text(summary)),
            )
            for guideline_id, summary in sorted(guidelines.items())
        ]
    )
    original_guideline_index = _build_index(
        _original_guideline_documents(args.markdown_dir, set(guidelines))
    )

    cases = [
        _score_case(
            case_id=case_id,
            case_root=args.case_root,
            markdown_dir=args.markdown_dir,
            guidelines=guidelines,
            parsed_guideline_index=parsed_guideline_index,
            original_guideline_index=original_guideline_index,
            agent_repeatability_root=args.agent_repeatability_root,
        )
        for case_id in case_ids
    ]
    output = {
        "baseline": "bm25",
        "case_count": len(cases),
        "summary": _summarize_cases(cases),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)
    print(json.dumps(output["summary"], indent=2))


def _case_ids(args: argparse.Namespace) -> list[str]:
    if args.case_ids:
        return sorted(args.case_ids)
    if args.case_ids_from_repeatability is not None:
        return sorted(
            path.name for path in args.case_ids_from_repeatability.iterdir() if path.is_dir()
        )
    return sorted(
        path.name for path in args.case_root.iterdir() if (path / "case_artifact.json").exists()
    )


def _load_guidelines(parsed_dir: Path) -> dict[str, GuidelineSummary]:
    guidelines: dict[str, GuidelineSummary] = {}
    for path in sorted(parsed_dir.glob("*.parsed.json")):
        guideline_id = path.name.removesuffix(".parsed.json")
        guidelines[guideline_id] = GuidelineSummary.model_validate_json(path.read_text())
    return guidelines


def _original_guideline_documents(
    markdown_dir: Path,
    allowed_guideline_ids: set[str],
) -> list[Bm25Document]:
    documents: list[Bm25Document] = []
    for guideline_id in sorted(allowed_guideline_ids):
        path = markdown_dir / f"{guideline_id}.md"
        if not path.exists():
            continue
        text = path.read_text()
        documents.append(Bm25Document(doc_id=guideline_id, text=text, tokens=_tokens(text)))
    return documents


def _score_case(
    *,
    case_id: str,
    case_root: Path,
    markdown_dir: Path,
    guidelines: dict[str, GuidelineSummary],
    parsed_guideline_index: Bm25Index,
    original_guideline_index: Bm25Index,
    agent_repeatability_root: Path | None,
) -> dict[str, Any]:
    artifact_path = case_root / case_id / "case_artifact.json"
    artifact = GuidelineDerivedCaseArtifact.model_validate_json(artifact_path.read_text())
    origin = artifact.trajectory.originating_guideline_id
    note_query = _case_query_text(artifact)
    parsed_retrieval = _retrieval_report(
        ranking=_rank(parsed_guideline_index, note_query),
        origin=origin,
    )
    original_retrieval = _retrieval_report(
        ranking=_rank(original_guideline_index, note_query),
        origin=origin,
    )

    extracted_event_phase_report = (
        _extracted_event_phase_report(
            artifact=artifact,
            agent_repeat_path=agent_repeatability_root / case_id / "repeat_00.json",
            origin=origin,
            markdown_dir=markdown_dir,
            source_guideline=guidelines[origin],
        )
        if agent_repeatability_root is not None
        else None
    )

    return {
        "case_id": case_id,
        "originating_guideline_id": origin,
        "top_guideline_id": parsed_retrieval["top_guideline_id"],
        "origin_rank": parsed_retrieval["origin_rank"],
        "top1_recovered": parsed_retrieval["top1_recovered"],
        "top3_recovered": parsed_retrieval["top3_recovered"],
        "top5_recovered": parsed_retrieval["top5_recovered"],
        "mrr": parsed_retrieval["mrr"],
        "top5": parsed_retrieval["top5"],
        "guideline_retrieval": {
            "parsed_guideline": parsed_retrieval,
            "original_markdown": original_retrieval,
        },
        "phase_on_agent_events": extracted_event_phase_report,
    }


def _retrieval_report(*, ranking: list[tuple[str, float]], origin: str) -> dict[str, Any]:
    ranks = [doc_id for doc_id, _score in ranking]
    origin_rank = ranks.index(origin) + 1 if origin in ranks else None
    top_guideline = ranks[0] if ranks else None
    top_score = ranking[0][1] if ranking else None
    second_score = ranking[1][1] if len(ranking) > 1 else None
    origin_score = next((score for doc_id, score in ranking if doc_id == origin), None)
    return {
        "top_guideline_id": top_guideline,
        "origin_rank": origin_rank,
        "origin_score": origin_score,
        "top_score": top_score,
        "second_score": second_score,
        "top_score_margin": (
            top_score - second_score if top_score is not None and second_score is not None else None
        ),
        "top1_recovered": origin_rank == 1,
        "top3_recovered": origin_rank is not None and origin_rank <= 3,
        "top5_recovered": origin_rank is not None and origin_rank <= 5,
        "mrr": 1 / origin_rank if origin_rank else 0.0,
        "top5": [{"guideline_id": doc_id, "score": score} for doc_id, score in ranking[:5]],
    }


def _case_query_text(artifact: GuidelineDerivedCaseArtifact) -> str:
    return artifact.note.note_text


def _guideline_document_text(summary: GuidelineSummary) -> str:
    pieces: list[str] = [
        summary.metadata.title,
        summary.metadata.source or "",
        summary.primary_condition.text,
        summary.primary_condition.terminology_display or "",
        "\n".join(summary.eligibility_criteria),
        summary.notes or "",
    ]
    for phase in summary.phases:
        pieces.extend(_phase_text_parts(phase))
    return "\n".join(piece for piece in pieces if piece)


def _phase_text_parts(phase: GuidelinePhase) -> list[str]:
    pieces = [
        phase.name,
        phase.condition.text if phase.condition is not None else "",
        phase.condition.terminology_display if phase.condition is not None else "",
        phase.temporal_ordering or "",
        "\n".join(phase.source_quotes),
    ]
    for event in phase.expected_events:
        pieces.extend(
            [
                event.text,
                event.category.value,
                event.terminology_display or "",
                "\n".join(event.source_quotes),
            ]
        )
    return [piece for piece in pieces if piece]


def _extracted_event_phase_report(
    *,
    artifact: GuidelineDerivedCaseArtifact,
    agent_repeat_path: Path,
    origin: str,
    markdown_dir: Path,
    source_guideline: GuidelineSummary,
) -> dict[str, Any]:
    repeat = json.loads(agent_repeat_path.read_text())
    markdown = (markdown_dir / f"{origin}.md").read_text()
    parsed_phase_index = _phase_index(source_guideline)
    raw_evidence_phase_index = _raw_evidence_phase_index(source_guideline, markdown)
    raw_chunk_index = _raw_chunk_index(markdown)
    generated_event_by_id = {event.event_id: event for event in artifact.trajectory.events}
    extracted_events = [
        ClinicalEvent.model_validate(event) for event in repeat["extraction"]["events"]
    ]
    extracted_events_by_id = {event.event_id: event for event in extracted_events}
    source_phase_assignments = [
        assignment
        for assignment in repeat["assignments"]
        if str(assignment["guideline_id"]) == origin and assignment.get("phase_index") is not None
    ]
    generated_links = {
        alignment.event_id: alignment
        for alignment in align_events_to_trace_spans(
            extracted_events,
            note_text=artifact.note.note_text,
            trace_spans=[
                NoteTraceSpan(
                    source_id=span.source_event_id,
                    text_span=span.text_span,
                )
                for span in artifact.note.event_spans
            ],
        )
    }
    rows = [
        _extracted_event_phase_row(
            markdown=markdown,
            extracted_event=extracted_events_by_id[str(assignment["event_id"])],
            generated_event=(
                generated_event_by_id[generated_links[str(assignment["event_id"])].source_id]
                if str(assignment["event_id"]) in generated_links
                and generated_links[str(assignment["event_id"])].source_id is not None
                else None
            ),
            generated_overlap_chars=(
                generated_links[str(assignment["event_id"])].overlap_chars
                if str(assignment["event_id"]) in generated_links
                else 0
            ),
            source_guideline=source_guideline,
            phase_ranking=_rank(
                parsed_phase_index,
                _extracted_event_query_text(extracted_events_by_id[str(assignment["event_id"])]),
            ),
        )
        for assignment in source_phase_assignments
        if str(assignment["event_id"]) in extracted_events_by_id
    ]
    raw_evidence_rows = [
        _extracted_event_phase_row(
            markdown=markdown,
            extracted_event=extracted_events_by_id[str(assignment["event_id"])],
            generated_event=(
                generated_event_by_id[generated_links[str(assignment["event_id"])].source_id]
                if str(assignment["event_id"]) in generated_links
                and generated_links[str(assignment["event_id"])].source_id is not None
                else None
            ),
            generated_overlap_chars=(
                generated_links[str(assignment["event_id"])].overlap_chars
                if str(assignment["event_id"]) in generated_links
                else 0
            ),
            source_guideline=source_guideline,
            phase_ranking=_rank(
                raw_evidence_phase_index,
                _extracted_event_query_text(extracted_events_by_id[str(assignment["event_id"])]),
            ),
        )
        for assignment in source_phase_assignments
        if str(assignment["event_id"]) in extracted_events_by_id
    ]
    raw_chunk_rows = [
        _chunk_row(
            markdown=markdown,
            extracted_event_id=str(assignment["event_id"]),
            generated_event_id=(
                generated_event_by_id[
                    generated_links[str(assignment["event_id"])].source_id
                ].event_id
                if str(assignment["event_id"]) in generated_links
                and generated_links[str(assignment["event_id"])].source_id is not None
                else None
            ),
            generated_overlap_chars=(
                generated_links[str(assignment["event_id"])].overlap_chars
                if str(assignment["event_id"]) in generated_links
                else 0
            ),
            generated_quotes=(
                generated_event_by_id[
                    generated_links[str(assignment["event_id"])].source_id
                ].evidence.source_quotes
                if str(assignment["event_id"]) in generated_links
                and generated_links[str(assignment["event_id"])].source_id is not None
                else []
            ),
            chunk_index=raw_chunk_index,
            chunk_ranking=_rank(
                raw_chunk_index,
                _extracted_event_query_text(extracted_events_by_id[str(assignment["event_id"])]),
            ),
        )
        for assignment in source_phase_assignments
        if str(assignment["event_id"]) in extracted_events_by_id
    ]
    return {
        "agent_repeat_path": str(agent_repeat_path),
        "summary": _summary(rows),
        "rows": rows,
        "raw_evidence_summary": _summary(raw_evidence_rows),
        "raw_evidence_rows": raw_evidence_rows,
        "raw_chunk_summary": _summary(raw_chunk_rows),
        "raw_chunk_rows": raw_chunk_rows,
    }


def _phase_index(source_guideline: GuidelineSummary) -> Bm25Index:
    return _build_index(
        [
            Bm25Document(
                doc_id=str(index),
                text="\n".join(_phase_text_parts(phase)),
                tokens=_tokens("\n".join(_phase_text_parts(phase))),
            )
            for index, phase in enumerate(source_guideline.phases)
        ]
    )


def _raw_evidence_phase_index(source_guideline: GuidelineSummary, markdown: str) -> Bm25Index:
    documents: list[Bm25Document] = []
    for index, phase in enumerate(source_guideline.phases):
        text = _raw_phase_evidence_text(markdown, phase)
        documents.append(Bm25Document(doc_id=str(index), text=text, tokens=_tokens(text)))
    return _build_index(documents)


def _raw_phase_evidence_text(markdown: str, phase: GuidelinePhase) -> str:
    quotes = [
        *phase.source_quotes,
        *(quote for event in phase.expected_events for quote in event.source_quotes),
    ]
    snippets: list[str] = []
    seen: set[str] = set()
    for resolved_quote in resolve_source_quotes(markdown, quotes):
        for span in resolved_quote.spans:
            start = max(0, span.start_char - _RAW_PHASE_CONTEXT_CHARS)
            end = min(len(markdown), span.end_char + _RAW_PHASE_CONTEXT_CHARS)
            snippet = markdown[start:end].strip()
            if snippet and snippet not in seen:
                snippets.append(snippet)
                seen.add(snippet)
    return "\n\n".join(snippets)


def _raw_chunk_index(markdown: str) -> Bm25Index:
    documents: list[Bm25Document] = []
    start = 0
    chunk_index = 0
    while start < len(markdown):
        end = min(len(markdown), start + _RAW_CHUNK_CHARS)
        text = markdown[start:end]
        documents.append(
            Bm25Document(
                doc_id=f"{chunk_index}:{start}:{end}",
                text=text,
                tokens=_tokens(text),
            )
        )
        if end == len(markdown):
            break
        start += _RAW_CHUNK_STRIDE
        chunk_index += 1
    return _build_index(documents)


def _chunk_row(
    *,
    markdown: str,
    extracted_event_id: str,
    generated_event_id: str | None,
    generated_overlap_chars: int,
    generated_quotes: list[str],
    chunk_index: Bm25Index,
    chunk_ranking: list[tuple[str, float]],
) -> dict[str, Any]:
    chunk_doc_id = chunk_ranking[0][0] if chunk_ranking else "0:0:0"
    chunk = _document_by_id(chunk_index, chunk_doc_id)
    chunk_number = int(chunk_doc_id.split(":", maxsplit=1)[0])
    row = _alignment_row(
        markdown=markdown,
        extracted_event_id=extracted_event_id,
        generated_event_id=generated_event_id,
        generated_overlap_chars=generated_overlap_chars,
        phase_index=chunk_number,
        phase_name=f"raw_chunk_{chunk_doc_id}",
        generated_quotes=generated_quotes,
        phase_quotes=[chunk.text],
        phase_with_event_quotes=[chunk.text],
    )
    row["chunk_rank_top3"] = [
        {
            "chunk_id": doc_id,
            "score": score,
        }
        for doc_id, score in chunk_ranking[:3]
    ]
    return row


def _document_by_id(index: Bm25Index, doc_id: str) -> Bm25Document:
    for document in index.documents:
        if document.doc_id == doc_id:
            return document
    raise KeyError(f"Unknown BM25 document id: {doc_id}")


def _extracted_event_query_text(event: ClinicalEvent) -> str:
    return "\n".join(
        [
            event.description,
            event.category.value,
            event.text_span,
            event.temporal_expression or "",
            event.terminology_display or "",
        ]
    )


def _extracted_event_phase_row(
    *,
    markdown: str,
    extracted_event: ClinicalEvent,
    generated_event: GuidelineCaseEvent | None,
    generated_overlap_chars: int,
    source_guideline: GuidelineSummary,
    phase_ranking: list[tuple[str, float]],
) -> dict[str, Any]:
    phase_index = int(phase_ranking[0][0]) if phase_ranking else 0
    phase = source_guideline.phases[phase_index]
    phase_with_event_quotes = [
        *phase.source_quotes,
        *(
            quote
            for expected_event in phase.expected_events
            for quote in expected_event.source_quotes
        ),
    ]
    row = _alignment_row(
        markdown=markdown,
        extracted_event_id=extracted_event.event_id,
        generated_event_id=generated_event.event_id if generated_event is not None else None,
        generated_overlap_chars=generated_overlap_chars,
        phase_index=phase_index,
        phase_name=phase.name,
        generated_quotes=(
            generated_event.evidence.source_quotes if generated_event is not None else []
        ),
        phase_quotes=phase.source_quotes,
        phase_with_event_quotes=phase_with_event_quotes,
    )
    row["phase_rank_top3"] = [
        {
            "phase_index": int(index),
            "phase_name": source_guideline.phases[int(index)].name,
            "score": score,
        }
        for index, score in phase_ranking[:3]
    ]
    return row


def _build_index(documents: list[Bm25Document]) -> Bm25Index:
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document.tokens))
    document_count = len(documents)
    if document_count == 0:
        raise ValueError("Cannot build BM25 index without documents.")
    idf = {
        token: math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
        for token, frequency in document_frequency.items()
    }
    avg_len = sum(len(document.tokens) for document in documents) / document_count
    return Bm25Index(documents=documents, idf=idf, avg_len=avg_len)


def _rank(index: Bm25Index, query: str) -> list[tuple[str, float]]:
    query_terms = _tokens(query)
    scored = [
        (document.doc_id, _score_document(index, document, query_terms))
        for document in index.documents
    ]
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def _score_document(
    index: Bm25Index,
    document: Bm25Document,
    query_terms: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    frequencies = Counter(document.tokens)
    doc_len = len(document.tokens)
    score = 0.0
    for token in query_terms:
        frequency = frequencies.get(token, 0)
        if frequency == 0:
            continue
        denominator = frequency + k1 * (1 - b + b * doc_len / index.avg_len)
        score += index.idf.get(token, 0.0) * (frequency * (k1 + 1)) / denominator
    return score


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    extracted_phase_summaries = [
        case["phase_on_agent_events"]["summary"]
        for case in cases
        if case.get("phase_on_agent_events") is not None
    ]
    raw_evidence_extracted_phase_summaries = [
        case["phase_on_agent_events"]["raw_evidence_summary"]
        for case in cases
        if case.get("phase_on_agent_events") is not None
    ]
    raw_chunk_extracted_summaries = [
        case["phase_on_agent_events"]["raw_chunk_summary"]
        for case in cases
        if case.get("phase_on_agent_events") is not None
    ]
    parsed_retrievals = [case["guideline_retrieval"]["parsed_guideline"] for case in cases]
    original_retrievals = [case["guideline_retrieval"]["original_markdown"] for case in cases]
    return {
        "case_count": len(cases),
        "top1_recovery": _retrieval_summary(parsed_retrievals)["top1_recovery"],
        "top3_recovery": _retrieval_summary(parsed_retrievals)["top3_recovery"],
        "top5_recovery": _retrieval_summary(parsed_retrievals)["top5_recovery"],
        "mean_mrr": _retrieval_summary(parsed_retrievals)["mean_mrr"],
        "median_origin_rank": _retrieval_summary(parsed_retrievals)["median_origin_rank"],
        "guideline_retrieval": {
            "parsed_guideline": _retrieval_summary(parsed_retrievals),
            "original_markdown": _retrieval_summary(original_retrievals),
        },
        "phase_on_agent_events_source_overlap_rate": _mean_summary(
            extracted_phase_summaries, "source_overlap_rate"
        ),
        "phase_on_agent_events_source_containment_rate": _mean_summary(
            extracted_phase_summaries, "source_containment_rate"
        ),
        "phase_on_agent_events_mapped_generated_event_rate": _mean_summary(
            extracted_phase_summaries, "mapped_generated_event_rate"
        ),
        "phase_on_agent_events_comparable_phase_or_event_quote_rate": _mean_summary(
            extracted_phase_summaries, "comparable_phase_or_event_quote_rate"
        ),
        "phase_on_agent_events_raw_evidence_source_overlap_rate": _mean_summary(
            raw_evidence_extracted_phase_summaries, "source_overlap_rate"
        ),
        "phase_on_agent_events_raw_evidence_source_containment_rate": _mean_summary(
            raw_evidence_extracted_phase_summaries, "source_containment_rate"
        ),
        "phase_on_agent_events_raw_evidence_mapped_generated_event_rate": _mean_summary(
            raw_evidence_extracted_phase_summaries, "mapped_generated_event_rate"
        ),
        "phase_on_agent_events_raw_evidence_comparable_phase_or_event_quote_rate": _mean_summary(
            raw_evidence_extracted_phase_summaries, "comparable_phase_or_event_quote_rate"
        ),
        "phase_on_agent_events_raw_chunk_source_overlap_rate": _mean_summary(
            raw_chunk_extracted_summaries, "source_overlap_rate"
        ),
        "phase_on_agent_events_raw_chunk_source_containment_rate": _mean_summary(
            raw_chunk_extracted_summaries, "source_containment_rate"
        ),
        "phase_on_agent_events_raw_chunk_mapped_generated_event_rate": _mean_summary(
            raw_chunk_extracted_summaries, "mapped_generated_event_rate"
        ),
        "phase_on_agent_events_raw_chunk_comparable_phase_or_event_quote_rate": _mean_summary(
            raw_chunk_extracted_summaries, "comparable_phase_or_event_quote_rate"
        ),
    }


def _retrieval_summary(retrievals: list[dict[str, Any]]) -> dict[str, Any]:
    origin_ranks = [
        int(retrieval["origin_rank"])
        for retrieval in retrievals
        if retrieval.get("origin_rank") is not None
    ]
    return {
        "top1_recovery": _rate(
            sum(bool(retrieval["top1_recovered"]) for retrieval in retrievals),
            len(retrievals),
        ),
        "top3_recovery": _rate(
            sum(bool(retrieval["top3_recovered"]) for retrieval in retrievals),
            len(retrievals),
        ),
        "top5_recovery": _rate(
            sum(bool(retrieval["top5_recovered"]) for retrieval in retrievals),
            len(retrievals),
        ),
        "mean_mrr": (
            sum(float(retrieval["mrr"]) for retrieval in retrievals) / len(retrievals)
            if retrievals
            else 0.0
        ),
        "median_origin_rank": median(origin_ranks) if origin_ranks else None,
    }


def _mean_summary(summaries: list[dict[str, Any]], key: str) -> float:
    values = [float(summary[key]) for summary in summaries if summary.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


if __name__ == "__main__":
    main()
