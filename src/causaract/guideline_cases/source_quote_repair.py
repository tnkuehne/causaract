"""Repair quote-only citations on an existing guideline-derived trajectory."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from causaract.config import agent_model
from causaract.guideline_cases.models import GuidelineDerivedTrajectory

_SYSTEM_PROMPT = """You repair source quote fields in an existing synthetic trajectory.

Input:
- the already generated guideline-derived trajectory
- source quote validation errors
- nearby source snippets for failed quotes when available

Task:
- Return only a quote patch.
- Do not regenerate or reinterpret the synthetic patient trajectory.
- Do not change facts, events, phases, patient summary, categories, chronology, or metadata.
- Use fact_index and event_index exactly as shown in the existing trajectory.
- For each validation error, provide replacement source_quotes copied verbatim from the guideline
  source snippets or source text shown in the prompt.
- If a failed quote combines source lines that are not contiguous in the guideline markdown,
  split it into multiple short source_quotes. Each returned quote only needs to be an exact
  supporting substring; do not try to preserve the failed quote as one combined string.
- Every returned quote must be an exact substring of the source text shown in the prompt.
- Preserve markdown syntax, HTML entities, LaTeX delimiters, backslashes, percent escapes, spacing,
  punctuation, and table bars exactly as shown in the source text.
- Do not normalize entities or symbols. For example, copy "$&gt;33\\%$" as "$&gt;33\\%$",
  not as "$>33\\%$".
- If multiple short quotes are clearer than one long quote, return multiple quotes.
- Do not invent line numbers, character offsets, source files, citation metadata, or URLs.

Return only JSON matching the requested patch schema.
"""


class FactSourceQuotePatch(BaseModel):
    fact_index: int
    source_quotes: list[str]


class EventSourceQuotePatch(BaseModel):
    event_index: int
    source_quotes: list[str]


class TrajectorySourceQuotePatch(BaseModel):
    facts: list[FactSourceQuotePatch] = Field(default_factory=list)
    events: list[EventSourceQuotePatch] = Field(default_factory=list)


trajectory_source_quote_repair_agent: Agent[None, TrajectorySourceQuotePatch] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=TrajectorySourceQuotePatch,
    system_prompt=_SYSTEM_PROMPT,
)


def build_trajectory_source_quote_repair_prompt(
    *,
    source_text: str,
    trajectory: GuidelineDerivedTrajectory,
    validation_errors: list[str],
    source_snippets: list[dict[str, object]],
) -> str:
    payload: dict[str, Any] = {
        "source_text": source_text,
        "trajectory": trajectory.model_dump(mode="json"),
        "validation_errors": validation_errors,
        "source_snippets": source_snippets,
    }
    return json.dumps(payload, indent=2)


async def repair_trajectory_source_quotes(
    *,
    source_text: str,
    trajectory: GuidelineDerivedTrajectory,
    validation_errors: list[str],
    source_snippets: list[dict[str, object]],
) -> TrajectorySourceQuotePatch:
    result = await trajectory_source_quote_repair_agent.run(
        build_trajectory_source_quote_repair_prompt(
            source_text=source_text,
            trajectory=trajectory,
            validation_errors=validation_errors,
            source_snippets=source_snippets,
        )
    )
    return result.output


def apply_trajectory_source_quote_patch(
    trajectory: GuidelineDerivedTrajectory,
    patch: TrajectorySourceQuotePatch,
) -> GuidelineDerivedTrajectory:
    patched = trajectory.model_copy(deep=True)
    for fact_patch in patch.facts:
        if fact_patch.fact_index < 0 or fact_patch.fact_index >= len(patched.facts):
            raise ValueError(f"Invalid fact_index in source quote patch: {fact_patch.fact_index}")
        patched.facts[fact_patch.fact_index].evidence.source_quotes = fact_patch.source_quotes
    for event_patch in patch.events:
        if event_patch.event_index < 0 or event_patch.event_index >= len(patched.events):
            raise ValueError(
                f"Invalid event_index in source quote patch: {event_patch.event_index}"
            )
        patched.events[event_patch.event_index].evidence.source_quotes = event_patch.source_quotes
    return patched
