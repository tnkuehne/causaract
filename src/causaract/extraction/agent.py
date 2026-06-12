"""Clinical event extraction agent."""

from pathlib import Path

from pydantic_ai import Agent, RunContext

from causaract.config import agent_model, agent_model_settings, terminology_tools_enabled
from causaract.evaluation.langfuse_tracing import evaluation_tool_span
from causaract.models import ExtractionResult
from causaract.terminology import TerminologyLookup, TerminologyMatch


def _system_prompt() -> str:
    prompt_file = "system_prompt.md" if terminology_tools_enabled() else "system_prompt_no_tool.md"
    return (Path(__file__).parent / prompt_file).read_text()


_SYSTEM_PROMPT = _system_prompt()

extraction_agent: Agent[TerminologyLookup, ExtractionResult] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    deps_type=TerminologyLookup,
    output_type=ExtractionResult,
    system_prompt=_SYSTEM_PROMPT,
    model_settings=agent_model_settings(),
)


if terminology_tools_enabled():

    @extraction_agent.tool
    async def terminology_lookup(
        ctx: RunContext[TerminologyLookup], term: str
    ) -> list[TerminologyMatch]:
        """Look up terminology codes for a clinical term. Returns up to 5 matches."""
        with evaluation_tool_span(
            "terminology_lookup",
            metadata={"term_length": str(len(term)), "max_results": "5"},
        ):
            return ctx.deps.search(term, max_results=5)
