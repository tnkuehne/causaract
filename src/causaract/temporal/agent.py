"""Temporal reasoning agent for clinical events."""

from pathlib import Path

from pydantic_ai import Agent, RunContext

from causaract.config import agent_model, agent_model_settings, temporal_lint_tool_enabled
from causaract.models import TemporalResult
from causaract.temporal_lint import TemporalGraphLintResult, lint_temporal_result

_SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.md").read_text()

temporal_agent: Agent[None, TemporalResult] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=TemporalResult,
    system_prompt=_SYSTEM_PROMPT,
    model_settings=agent_model_settings(),
    output_retries=3,
)


if temporal_lint_tool_enabled():

    @temporal_agent.tool(retries=3)
    async def lint_temporal_graph(
        ctx: RunContext[None],
        draft: TemporalResult,
    ) -> TemporalGraphLintResult:
        """Review a draft temporal graph for interpretability and consistency issues."""
        _ = ctx
        return lint_temporal_result(draft)
