"""Guideline matching agent and standalone execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent, RunContext, RunUsage

from causaract.config import (
    agent_model,
    agent_model_settings,
    agent_usage_limits,
    terminology_tools_enabled,
    tool_call_budget_instruction,
)
from causaract.evaluation.langfuse_tracing import evaluation_tool_span
from causaract.matching.diagnostics import MatchingDiagnostics
from causaract.matching.library import GuidelineLibrary
from causaract.matching.models import (
    GuidelineReadError,
    GuidelineReadResult,
    GuidelineSearchResult,
    GuidelineSectionName,
)
from causaract.models import ExtractionResult, GuidelineMatchAssignment, ProcessResult
from causaract.terminology import HierarchicalTerminologyLookup, TerminologyMatch


def _system_prompt() -> str:
    prompt_file = "system_prompt.md" if terminology_tools_enabled() else "system_prompt_no_tool.md"
    return (Path(__file__).parent / prompt_file).read_text() + tool_call_budget_instruction()


_SYSTEM_PROMPT = _system_prompt()


@dataclass(frozen=True, slots=True)
class MatchingAgentDependencies:
    terminology: HierarchicalTerminologyLookup
    guideline_library: GuidelineLibrary
    diagnostics: MatchingDiagnostics | None = None


matching_agent: Agent[MatchingAgentDependencies, list[GuidelineMatchAssignment]] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    deps_type=MatchingAgentDependencies,
    output_type=list[GuidelineMatchAssignment],
    system_prompt=_SYSTEM_PROMPT,
    model_settings=agent_model_settings(),
)


@matching_agent.tool
async def search_guidelines(
    ctx: RunContext[MatchingAgentDependencies],
    primary_condition_cuis: list[str] | None = None,
    expected_event_cuis: list[str] | None = None,
    keywords: list[str] | None = None,
    max_results: int = 15,
) -> GuidelineSearchResult:
    """Search parsed guidelines and return grouped evidence, not a global relevance ranking."""
    with evaluation_tool_span(
        "search_guidelines",
        metadata={
            "max_results": str(max_results),
            "has_primary_condition_cuis": str(bool(primary_condition_cuis)),
            "has_expected_event_cuis": str(bool(expected_event_cuis)),
            "has_keywords": str(bool(keywords)),
        },
    ):
        result = ctx.deps.guideline_library.search(
            primary_condition_cuis=primary_condition_cuis,
            expected_event_cuis=expected_event_cuis,
            keywords=keywords,
            max_results=max_results,
            hierarchy_distance=ctx.deps.terminology.hierarchy_distance,
        )
    if ctx.deps.diagnostics is not None:
        ctx.deps.diagnostics.record_search(
            primary_condition_cuis=primary_condition_cuis,
            expected_event_cuis=expected_event_cuis,
            keywords=keywords,
            max_results=max_results,
            result=result,
        )
    return result


@matching_agent.tool
async def read_guideline(
    ctx: RunContext[MatchingAgentDependencies],
    guideline_id: str,
    section: GuidelineSectionName = "metadata",
    phase_names: list[str] | None = None,
    phase_indexes: list[int] | None = None,
) -> GuidelineReadResult | GuidelineReadError:
    """Read a guideline fully or partially to conserve context."""
    if ctx.deps.diagnostics is not None:
        ctx.deps.diagnostics.record_read(
            guideline_id=guideline_id,
            section=section,
            phase_names=phase_names,
            phase_indexes=phase_indexes,
        )
    with evaluation_tool_span(
        "read_guideline",
        metadata={
            "guideline_id": guideline_id,
            "section": section,
            "has_phase_names": str(bool(phase_names)),
            "has_phase_indexes": str(bool(phase_indexes)),
        },
    ):
        try:
            return ctx.deps.guideline_library.read(
                guideline_id,
                section=section,
                phase_names=phase_names,
                phase_indexes=phase_indexes,
            )
        except ValueError:
            return GuidelineReadError(
                error="unknown_guideline_id",
                requested_guideline_id=guideline_id,
                instruction=(
                    "The requested guideline_id is not in the library. Use exact guideline_id "
                    "values returned by search_guidelines; do not abbreviate or rewrite ids."
                ),
            )


if terminology_tools_enabled():

    @matching_agent.tool
    async def terminology_lookup(
        ctx: RunContext[MatchingAgentDependencies], term: str
    ) -> list[TerminologyMatch]:
        """Look up UMLS terminology codes for a clinical term. Returns up to 5 matches."""
        with evaluation_tool_span(
            "terminology_lookup",
            metadata={"term_length": str(len(term)), "max_results": "5"},
        ):
            return ctx.deps.terminology.search(term, max_results=5)

    @matching_agent.tool
    async def are_cuis_related(
        ctx: RunContext[MatchingAgentDependencies],
        cui_a: str,
        cui_b: str,
        max_hops: int = 2,
    ) -> bool:
        """Check whether two CUIs are equal, hierarchical relatives, or close siblings."""
        with evaluation_tool_span("are_cuis_related", metadata={"max_hops": str(max_hops)}):
            return ctx.deps.terminology.are_hierarchically_related(cui_a, cui_b, max_hops=max_hops)


async def run_guideline_matching(
    process_result: ProcessResult,
    *,
    terminology: HierarchicalTerminologyLookup,
    guideline_library: GuidelineLibrary | None = None,
    diagnostics: MatchingDiagnostics | None = None,
    usage: RunUsage | None = None,
) -> list[GuidelineMatchAssignment]:
    """Run matching on an existing process result without re-running earlier stages."""
    library = guideline_library or GuidelineLibrary(expose_terminology=terminology_tools_enabled())
    deps = MatchingAgentDependencies(
        terminology=terminology,
        guideline_library=library,
        diagnostics=diagnostics,
    )
    prompt = _build_matching_prompt(_matching_input(process_result))
    result = await matching_agent.run(
        prompt,
        deps=deps,
        usage=usage,
        usage_limits=agent_usage_limits(),
    )
    return result.output


def _matching_input(process_result: ProcessResult) -> ProcessResult:
    if terminology_tools_enabled():
        return process_result
    return process_result.model_copy(
        update={
            "extraction": ExtractionResult(
                events=[
                    event.model_copy(update={"terminology_code": None, "terminology_display": None})
                    for event in process_result.extraction.events
                ],
                notes=process_result.extraction.notes,
            )
        }
    )


def _build_matching_prompt(process_result: ProcessResult) -> str:
    parts = [
        "Patient process result JSON:",
        process_result.model_dump_json(indent=2, exclude={"matching_assignments"}),
    ]
    if process_result.source_text:
        parts.append("Original source text:")
        parts.append(process_result.source_text)
    return "\n\n".join(parts)
