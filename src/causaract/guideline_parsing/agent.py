"""Guideline parser agent."""

from pathlib import Path

from pydantic_ai import Agent, RunContext

from causaract.config import agent_model
from causaract.evaluation.langfuse_tracing import evaluation_tool_span
from causaract.guideline_parsing.models import GuidelineSummary
from causaract.terminology import TerminologyLookup, TerminologyMatch

_SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.md").read_text()

guideline_parser_agent: Agent[TerminologyLookup, GuidelineSummary] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    deps_type=TerminologyLookup,
    output_type=GuidelineSummary,
    system_prompt=_SYSTEM_PROMPT,
)


@guideline_parser_agent.tool
async def terminology_lookup(
    ctx: RunContext[TerminologyLookup], term: str
) -> list[TerminologyMatch]:
    """Look up terminology codes for a guideline concept or expected event."""
    with evaluation_tool_span(
        "terminology_lookup",
        metadata={"term_length": str(len(term)), "max_results": "5"},
    ):
        return ctx.deps.search(term, max_results=5)
