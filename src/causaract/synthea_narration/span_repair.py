"""Repair trace span fields on generated Synthea notes."""

from __future__ import annotations

import json
from ast import literal_eval
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from causaract.config import agent_model
from causaract.synthea_narration.models import EventSpanTrace, NarratedEpisode

_SYSTEM_PROMPT = """You repair event_spans.text_span fields in an existing generated clinical note.

Input:
- the already generated note_text
- the already generated event_spans
- validation errors for spans that are not exact substrings of note_text
- nearby note snippets for failed spans when available

Task:
- Return only a span patch.
- Do not regenerate or reinterpret the clinical note.
- Do not change note_text, source_item_id values, clinical facts, chronology, or event order.
- For each validation error, provide a replacement text_span copied verbatim from note_text.
- Every returned text_span must be an exact substring of note_text.
- Keep replacement spans as short as possible while still expressing the event for that source item.
- If a failed span cannot be repaired from note_text, omit it from the patch.
- Do not invent source_item_id values, offsets, metadata, or text not present in note_text.

Return only JSON matching the requested patch schema.
"""


class EventSpanTracePatch(BaseModel):
    source_item_id: str
    text_span: str


class NarratedEpisodeSpanPatch(BaseModel):
    event_spans: list[EventSpanTracePatch] = Field(default_factory=list)


span_repair_agent: Agent[None, NarratedEpisodeSpanPatch] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=NarratedEpisodeSpanPatch,
    system_prompt=_SYSTEM_PROMPT,
)


def build_span_repair_prompt(
    *,
    narrated: NarratedEpisode,
    validation_errors: list[str],
    note_snippets: list[dict[str, object]],
) -> str:
    payload: dict[str, Any] = {
        "note_text": narrated.note_text,
        "event_spans": [span.model_dump(mode="json") for span in narrated.event_spans],
        "validation_errors": validation_errors,
        "note_snippets": note_snippets,
    }
    return json.dumps(payload, indent=2)


async def repair_narrated_episode_spans(
    *,
    narrated: NarratedEpisode,
    validation_errors: list[str],
    note_snippets: list[dict[str, object]],
) -> NarratedEpisodeSpanPatch:
    result = await span_repair_agent.run(
        build_span_repair_prompt(
            narrated=narrated,
            validation_errors=validation_errors,
            note_snippets=note_snippets,
        )
    )
    return result.output


def apply_narrated_episode_span_patch(
    narrated: NarratedEpisode,
    patch: NarratedEpisodeSpanPatch,
) -> NarratedEpisode:
    patched_by_id = {span.source_item_id: span.text_span for span in patch.event_spans}
    known_ids = {span.source_item_id for span in narrated.event_spans}
    unknown_ids = set(patched_by_id) - known_ids
    if unknown_ids:
        raise ValueError(
            f"Span repair patch references unknown source_item_id values: {unknown_ids}"
        )

    return narrated.model_copy(
        update={
            "event_spans": [
                EventSpanTrace(
                    source_item_id=span.source_item_id,
                    text_span=patched_by_id.get(span.source_item_id, span.text_span),
                )
                for span in narrated.event_spans
            ]
        }
    )


def note_span_snippets(note_text: str, validation_errors: list[str]) -> list[dict[str, object]]:
    return [
        {
            "error": error,
            "source_item_id": _source_item_id_from_error(error),
            "failed_span": failed_span,
            "nearest_note_snippet": _nearest_note_snippet(note_text, failed_span),
            "exact_fragment_snippets": _exact_fragment_snippets(note_text, failed_span),
        }
        for error in validation_errors
        if (failed_span := _failed_span_from_error(error)) is not None
    ]


def _source_item_id_from_error(error: str) -> str | None:
    marker = "Generated event span text is not present in note_text: "
    if marker not in error:
        return None
    remainder = error.split(marker, maxsplit=1)[-1]
    source_item_id, _, _ = remainder.partition(" expected ")
    return source_item_id or None


def _failed_span_from_error(error: str) -> str | None:
    marker = " expected "
    if marker not in error:
        return None
    span_repr = error.split(marker, maxsplit=1)[-1]
    try:
        value = literal_eval(span_repr)
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, str) else None


def _nearest_note_snippet(note_text: str, failed_span: str | None) -> str | None:
    if failed_span is None:
        return None
    blocks = [block.strip() for block in note_text.split("\n\n") if block.strip()]
    if not blocks:
        return None
    ranked = sorted(
        blocks,
        key=lambda block: SequenceMatcher(None, failed_span.casefold(), block.casefold()).ratio(),
        reverse=True,
    )
    return ranked[0][:2000]


def _exact_fragment_snippets(note_text: str, failed_span: str | None) -> list[str]:
    if failed_span is None:
        return []

    snippets: list[str] = []
    seen: set[str] = set()
    for fragment in _span_fragments(failed_span):
        index = note_text.find(fragment)
        if index < 0:
            index = note_text.casefold().find(fragment.casefold())
        if index < 0:
            continue
        snippet = _line_context_around(note_text, index, len(fragment))
        if snippet in seen:
            continue
        snippets.append(snippet)
        seen.add(snippet)
    return snippets[:8]


def _span_fragments(span: str) -> list[str]:
    fragments: list[str] = []
    for fragment in span.split(","):
        fragment = fragment.strip()
        if len(fragment) >= 8:
            fragments.append(fragment)
    for fragment in span.split(" and "):
        fragment = fragment.strip()
        if len(fragment) >= 8:
            fragments.append(fragment)
    words = span.split()
    for size in (8, 6, 4):
        for index in range(0, max(0, len(words) - size + 1)):
            fragment = " ".join(words[index : index + size]).strip()
            if len(fragment) >= 8:
                fragments.append(fragment)

    deduplicated: list[str] = []
    seen: set[str] = set()
    for fragment in fragments:
        if fragment in seen:
            continue
        deduplicated.append(fragment)
        seen.add(fragment)
    return deduplicated


def _line_context_around(note_text: str, start: int, length: int) -> str:
    sentence_start = max(note_text.rfind(". ", 0, start), note_text.rfind("\n", 0, start))
    if sentence_start < 0:
        sentence_start = 0
    else:
        sentence_start += 1

    sentence_end = note_text.find(". ", start + length)
    if sentence_end < 0:
        sentence_end = len(note_text)
    else:
        sentence_end += 1

    return note_text[sentence_start:sentence_end].strip()
