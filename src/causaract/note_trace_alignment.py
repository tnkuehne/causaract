"""Generic alignment of extracted event spans to generated note trace spans."""

from __future__ import annotations

import re
from dataclasses import dataclass

from causaract.models import ClinicalEvent

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True, slots=True)
class NoteTraceSpan:
    source_id: str
    text_span: str


@dataclass(frozen=True, slots=True)
class EventTraceAlignment:
    event_id: str
    source_id: str | None
    span_overlap: float
    overlap_chars: int
    trace_text_span: str | None


@dataclass(frozen=True, slots=True)
class _ResolvedTraceSpan:
    source_id: str
    text_span: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class _TraceCandidate:
    trace: _ResolvedTraceSpan
    span_overlap: float
    overlap_chars: int
    ranking_score: float


def align_events_to_trace_spans(
    events: list[ClinicalEvent],
    *,
    note_text: str,
    trace_spans: list[NoteTraceSpan],
) -> list[EventTraceAlignment]:
    """Map extracted events to generated trace spans using note-span overlap."""
    alignments: list[EventTraceAlignment] = []
    used_source_ids: set[str] = set()
    event_offsets_by_id = dict(
        zip(
            [event.event_id for event in events],
            _resolve_offsets_in_order([event.text_span for event in events], note_text),
            strict=True,
        )
    )
    resolved_trace_spans = _resolve_trace_spans(trace_spans, note_text)

    for event in events:
        candidates = _trace_candidates(
            event=event,
            event_offsets=event_offsets_by_id[event.event_id],
            traces=resolved_trace_spans,
        )
        unused_candidates = [
            candidate
            for candidate in candidates
            if candidate.trace.source_id not in used_source_ids
        ]
        best = unused_candidates[0] if unused_candidates else candidates[0] if candidates else None
        if best is None:
            alignments.append(
                EventTraceAlignment(
                    event_id=event.event_id,
                    source_id=None,
                    span_overlap=0.0,
                    overlap_chars=0,
                    trace_text_span=None,
                )
            )
            continue

        used_source_ids.add(best.trace.source_id)
        alignments.append(
            EventTraceAlignment(
                event_id=event.event_id,
                source_id=best.trace.source_id,
                span_overlap=best.span_overlap,
                overlap_chars=best.overlap_chars,
                trace_text_span=best.trace.text_span,
            )
        )

    return alignments


def _resolve_trace_spans(
    trace_spans: list[NoteTraceSpan],
    note_text: str,
) -> list[_ResolvedTraceSpan]:
    text_spans = [trace.text_span for trace in trace_spans]
    resolved_offsets = _resolve_offsets_in_order(text_spans, note_text)
    resolved: list[_ResolvedTraceSpan] = []
    for trace, offsets in zip(trace_spans, resolved_offsets, strict=True):
        if offsets is None:
            continue
        start_char, end_char = offsets
        resolved.append(
            _ResolvedTraceSpan(
                source_id=trace.source_id,
                text_span=trace.text_span,
                start_char=start_char,
                end_char=end_char,
            )
        )
    return resolved


def _trace_candidates(
    *,
    event: ClinicalEvent,
    event_offsets: tuple[int, int] | None,
    traces: list[_ResolvedTraceSpan],
) -> list[_TraceCandidate]:
    if event_offsets is None:
        return []

    event_begin, event_end = event_offsets
    candidates: list[_TraceCandidate] = []
    for trace in traces:
        overlap_chars = _overlap_chars(event_begin, event_end, trace.start_char, trace.end_char)
        if overlap_chars == 0:
            continue
        span_overlap = _span_overlap_score(event_begin, event_end, trace.start_char, trace.end_char)
        candidates.append(
            _TraceCandidate(
                trace=trace,
                span_overlap=span_overlap,
                overlap_chars=overlap_chars,
                ranking_score=(_text_similarity(event.text_span, trace.text_span) * 10.0)
                + span_overlap,
            )
        )
    return sorted(candidates, key=lambda candidate: candidate.ranking_score, reverse=True)


def _find_span_offsets(text_span: str, note_text: str) -> tuple[int, int] | None:
    index = note_text.find(text_span)
    if index != -1:
        return index, index + len(text_span)
    index = note_text.casefold().find(text_span.casefold())
    if index != -1:
        return index, index + len(text_span)
    return None


def _find_span_offsets_after(
    text_span: str,
    note_text: str,
    start: int,
) -> tuple[int, int] | None:
    index = note_text.find(text_span, start)
    if index != -1:
        return index, index + len(text_span)
    index = note_text.casefold().find(text_span.casefold(), start)
    if index != -1:
        return index, index + len(text_span)
    return None


def _resolve_offsets_in_order(
    text_spans: list[str],
    note_text: str,
) -> list[tuple[int, int] | None]:
    offsets: list[tuple[int, int] | None] = []
    cursor = 0
    for text_span in text_spans:
        span_offsets = _find_span_offsets_after(text_span, note_text, cursor)
        if span_offsets is None:
            span_offsets = _find_span_offsets(text_span, note_text)
        offsets.append(span_offsets)
        if span_offsets is not None:
            cursor = span_offsets[0]
    return offsets


def _span_overlap_score(a_begin: int, a_end: int, b_begin: int, b_end: int) -> float:
    overlap = _overlap_chars(a_begin, a_end, b_begin, b_end)
    if overlap == 0:
        return 0.0
    union = max(a_end, b_end) - min(a_begin, b_begin)
    return overlap / union if union else 0.0


def _overlap_chars(a_begin: int, a_end: int, b_begin: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_begin, b_begin))


def _tokens(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)}


def _text_similarity(a: str, b: str) -> float:
    a_tokens = _tokens(a)
    b_tokens = _tokens(b)
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    return intersection / union if union else 0.0
