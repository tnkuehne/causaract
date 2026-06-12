"""Runtime configuration helpers."""

from __future__ import annotations

import os
from typing import Literal, cast

from pydantic_ai import ModelSettings
from pydantic_ai.usage import UsageLimits

DEFAULT_AGENT_MODEL = "openai:gpt-5.2"
AGENT_MODEL_ENV_VAR = "CAUSARACT_AGENT_MODEL"
AGENT_REASONING_EFFORT_ENV_VAR = "CAUSARACT_AGENT_REASONING_EFFORT"
AGENT_TOOL_CALL_LIMIT_ENV_VAR = "CAUSARACT_AGENT_TOOL_CALL_LIMIT"
DISABLE_TERMINOLOGY_TOOLS_ENV_VAR = "CAUSARACT_DISABLE_TERMINOLOGY_TOOLS"
DISABLE_TEMPORAL_LINT_TOOL_ENV_VAR = "CAUSARACT_DISABLE_TEMPORAL_LINT_TOOL"
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
_REASONING_EFFORT_VALUES: set[str] = {"none", "minimal", "low", "medium", "high", "xhigh"}


def agent_model() -> str:
    """Return the configured Pydantic AI model name for LLM agents."""
    raw_value = os.environ.get(AGENT_MODEL_ENV_VAR, DEFAULT_AGENT_MODEL).strip()
    if not raw_value:
        return DEFAULT_AGENT_MODEL
    if raw_value.startswith("openai:"):
        return raw_value
    return f"openai:{raw_value}"


def agent_reasoning_effort() -> ReasoningEffort | None:
    """Return the configured OpenAI reasoning effort, if explicitly set."""
    raw_value = os.environ.get(AGENT_REASONING_EFFORT_ENV_VAR, "").strip().lower()
    if not raw_value:
        return None
    if raw_value not in _REASONING_EFFORT_VALUES:
        allowed = ", ".join(sorted(_REASONING_EFFORT_VALUES))
        raise ValueError(
            f"Invalid {AGENT_REASONING_EFFORT_ENV_VAR}={raw_value!r}. Expected one of: {allowed}."
        )
    return cast(ReasoningEffort, raw_value)


def agent_model_settings() -> ModelSettings | None:
    """Return provider model settings shared by LLM agents."""
    reasoning_effort = agent_reasoning_effort()
    if reasoning_effort is None:
        return None
    return cast(ModelSettings, {"openai_reasoning_effort": reasoning_effort})


def agent_usage_limits() -> UsageLimits | None:
    """Return optional runtime usage limits for agent runs."""
    tool_call_limit = agent_tool_call_limit()
    if tool_call_limit is None:
        return None
    return UsageLimits(tool_calls_limit=tool_call_limit)


def agent_tool_call_limit() -> int | None:
    """Return the configured tool-call limit, if explicitly set."""
    raw_value = os.environ.get(AGENT_TOOL_CALL_LIMIT_ENV_VAR, "").strip()
    if not raw_value:
        return None
    try:
        tool_call_limit = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {AGENT_TOOL_CALL_LIMIT_ENV_VAR}={raw_value!r}. Expected an integer."
        ) from exc
    if tool_call_limit < 0:
        raise ValueError(
            f"Invalid {AGENT_TOOL_CALL_LIMIT_ENV_VAR}={raw_value!r}. "
            "Expected a non-negative integer."
        )
    return tool_call_limit


def tool_call_budget_instruction() -> str:
    """Return a short system-prompt instruction for bounded tool-call runs."""
    tool_call_limit = agent_tool_call_limit()
    if tool_call_limit is None:
        return ""
    return f"\n\nTool-call limit: at most {tool_call_limit} tool calls are available for this run."


def terminology_tools_enabled() -> bool:
    """Return whether model-facing terminology tools should be registered."""
    raw_value = os.environ.get(DISABLE_TERMINOLOGY_TOOLS_ENV_VAR, "").strip().lower()
    return raw_value not in {"1", "true", "yes", "on"}


def temporal_lint_tool_enabled() -> bool:
    """Return whether the temporal graph linting tool should be registered."""
    raw_value = os.environ.get(DISABLE_TEMPORAL_LINT_TOOL_ENV_VAR, "").strip().lower()
    return raw_value not in {"1", "true", "yes", "on"}
