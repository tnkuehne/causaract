"""Experimental single-agent for the full clinical pipeline."""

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
from causaract.models import ProcessResult, TemporalResult
from causaract.temporal_lint import TemporalGraphLintResult, lint_temporal_result
from causaract.terminology import HierarchicalTerminologyLookup, TerminologyMatch


def _system_prompt() -> str:
    prompt_file = "system_prompt.md" if terminology_tools_enabled() else "system_prompt_no_tool.md"
    return (Path(__file__).parent / prompt_file).read_text() + tool_call_budget_instruction()


_SYSTEM_PROMPT = _system_prompt()


@dataclass(frozen=True, slots=True)
class MonolithicAgentDependencies:
    """Dependencies exposed to the monolithic agent."""

    terminology: HierarchicalTerminologyLookup
    guideline_library: GuidelineLibrary
    diagnostics: MatchingDiagnostics | None = None


monolithic_agent: Agent[MonolithicAgentDependencies, ProcessResult] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    deps_type=MonolithicAgentDependencies,
    output_type=ProcessResult,
    system_prompt=_SYSTEM_PROMPT,
    model_settings=agent_model_settings(),
    output_retries=3,
)


@monolithic_agent.tool(retries=3)
async def lint_temporal_graph(
    ctx: RunContext[MonolithicAgentDependencies],
    draft: TemporalResult,
) -> TemporalGraphLintResult:
    """Review a draft temporal graph for interpretability and consistency issues."""
    _ = ctx
    return lint_temporal_result(draft)


if terminology_tools_enabled():

    @monolithic_agent.tool
    async def terminology_lookup(
        ctx: RunContext[MonolithicAgentDependencies],
        term: str,
    ) -> list[TerminologyMatch]:
        """Look up UMLS terminology codes for a clinical term. Returns up to 5 matches."""
        with evaluation_tool_span(
            "monolithic_terminology_lookup",
            metadata={"term_length": str(len(term)), "max_results": "5"},
        ):
            return ctx.deps.terminology.search(term, max_results=5)


@monolithic_agent.tool
async def search_guidelines(
    ctx: RunContext[MonolithicAgentDependencies],
    primary_condition_cuis: list[str] | None = None,
    expected_event_cuis: list[str] | None = None,
    keywords: list[str] | None = None,
    max_results: int = 15,
) -> GuidelineSearchResult:
    """Search parsed guidelines and return grouped evidence, not a global relevance ranking."""
    with evaluation_tool_span(
        "monolithic_search_guidelines",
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


@monolithic_agent.tool
async def read_guideline(
    ctx: RunContext[MonolithicAgentDependencies],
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
        "monolithic_read_guideline",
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

    @monolithic_agent.tool
    async def are_cuis_related(
        ctx: RunContext[MonolithicAgentDependencies],
        cui_a: str,
        cui_b: str,
        max_hops: int = 2,
    ) -> bool:
        """Check whether two CUIs are equal, hierarchical relatives, or close siblings."""
        with evaluation_tool_span(
            "monolithic_are_cuis_related", metadata={"max_hops": str(max_hops)}
        ):
            return ctx.deps.terminology.are_hierarchically_related(
                cui_a,
                cui_b,
                max_hops=max_hops,
            )


async def run_monolithic_pipeline(
    clinical_text: str,
    *,
    terminology: HierarchicalTerminologyLookup,
    document_date: str | None = None,
    guideline_library: GuidelineLibrary | None = None,
    diagnostics: MatchingDiagnostics | None = None,
    usage: RunUsage | None = None,
) -> ProcessResult:
    """Run the experimental one-agent from note text to final ProcessResult."""
    deps = MonolithicAgentDependencies(
        terminology=terminology,
        guideline_library=guideline_library
        or GuidelineLibrary(expose_terminology=terminology_tools_enabled()),
        diagnostics=diagnostics,
    )
    prompt_parts = [
        "Clinical text:",
        clinical_text,
        f"Document date: {document_date or 'unknown'}",
    ]
    result = await monolithic_agent.run(
        "\n\n".join(prompt_parts),
        deps=deps,
        usage=usage,
        usage_limits=agent_usage_limits(),
    )
    return result.output
