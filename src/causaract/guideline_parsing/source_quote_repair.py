"""Repair quote-only source citations on an existing parsed guideline summary."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from causaract.config import agent_model
from causaract.guideline_parsing.models import GuidelineSummary

_SYSTEM_PROMPT = """You repair source quote fields in an existing parsed clinical guideline summary.

Input:
- the already parsed GuidelineSummary
- source quote validation errors
- nearby source snippets for failed quotes when available

Task:
- Return only a quote patch.
- Do not re-parse the guideline.
- Do not change phase names, expected event text, categories, conditions, terminology fields, or
  metadata.
- Use phase_index and event_index exactly as shown in the existing summary.
- If a validation error location is `phases[N] ...`, set `source_quotes` on that phase patch.
- If a validation error location is `phases[N].expected_events[M] ...`, set `source_quotes`
  only on that expected event patch.
- For each validation error, provide replacement source_quotes copied verbatim from the guideline
  source snippets or source text shown in the prompt.
- If a failed quote combines source lines that are not contiguous in the guideline markdown,
  split it into multiple short source_quotes. Each returned quote only needs to be an exact
  supporting substring; do not try to preserve the failed quote as one combined string.
- Do not leave `source_quotes` null for a phase that has a phase-level validation error.
- Every returned quote must be an exact substring of the source text shown in the prompt.
- Preserve markdown syntax, HTML entities, LaTeX delimiters, backslashes, percent escapes, spacing,
  punctuation, and table bars exactly as shown in the source text.
- Preserve visible Unicode hyphen and dash characters exactly as shown in the source text.
- Never return ASCII control characters such as U+0000 or U+0010 inside quotes.
- Do not normalize entities or symbols. For example, copy "$&gt;33\\%$" as "$&gt;33\\%$",
  not as "$>33\\%$".
- If multiple short quotes are clearer than one long quote, return multiple quotes.
- Do not invent line numbers, character offsets, source files, citation metadata, or URLs.

Return only JSON matching the requested patch schema.
"""


class ExpectedEventSourceQuotePatch(BaseModel):
    event_index: int
    source_quotes: list[str]


class PhaseSourceQuotePatch(BaseModel):
    phase_index: int
    source_quotes: list[str] | None = None
    expected_events: list[ExpectedEventSourceQuotePatch] = Field(default_factory=list)


class GuidelineSourceQuotePatch(BaseModel):
    phases: list[PhaseSourceQuotePatch]


source_quote_repair_agent: Agent[None, GuidelineSourceQuotePatch] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=GuidelineSourceQuotePatch,
    system_prompt=_SYSTEM_PROMPT,
)


def build_source_quote_repair_prompt(
    *,
    source_text: str,
    summary: GuidelineSummary,
    validation_errors: list[str],
    source_snippets: list[dict[str, object]],
) -> str:
    payload: dict[str, Any] = {
        "source_text": source_text,
        "parsed_summary": summary.model_dump(mode="json"),
        "validation_errors": validation_errors,
        "source_snippets": source_snippets,
    }
    return json.dumps(payload, indent=2)


async def repair_source_quotes(
    *,
    source_text: str,
    summary: GuidelineSummary,
    validation_errors: list[str],
    source_snippets: list[dict[str, object]],
) -> GuidelineSourceQuotePatch:
    result = await source_quote_repair_agent.run(
        build_source_quote_repair_prompt(
            source_text=source_text,
            summary=summary,
            validation_errors=validation_errors,
            source_snippets=source_snippets,
        )
    )
    return result.output


def apply_source_quote_patch(
    summary: GuidelineSummary,
    patch: GuidelineSourceQuotePatch,
) -> GuidelineSummary:
    patched = summary.model_copy(deep=True)
    for phase_patch in patch.phases:
        if phase_patch.phase_index < 0 or phase_patch.phase_index >= len(patched.phases):
            raise ValueError(
                f"Invalid phase_index in source quote patch: {phase_patch.phase_index}"
            )
        phase = patched.phases[phase_patch.phase_index]
        if phase_patch.source_quotes is not None:
            phase.source_quotes = phase_patch.source_quotes
        for event_patch in phase_patch.expected_events:
            if event_patch.event_index < 0 or event_patch.event_index >= len(phase.expected_events):
                raise ValueError(
                    "Invalid event_index in source quote patch: "
                    f"{phase_patch.phase_index}.{event_patch.event_index}"
                )
            phase.expected_events[event_patch.event_index].source_quotes = event_patch.source_quotes
    return patched
