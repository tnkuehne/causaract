"""Agent for narrating structured episode artifacts into clinical notes."""

import json
from pathlib import Path
from typing import Any

from pydantic_ai import Agent

from causaract.config import agent_model
from causaract.synthea_narration.models import NarratedEpisode

_SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.md").read_text()

narration_agent: Agent[None, NarratedEpisode] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=NarratedEpisode,
    system_prompt=_SYSTEM_PROMPT,
)


def build_narration_prompt(episode_artifact: dict[str, Any]) -> str:
    """Build the model input from only the fields needed for note narration."""
    prompt_payload = {
        "cohort": episode_artifact["cohort"],
        "patient_id": episode_artifact["patient_id"],
        "anchor_time": episode_artifact["anchor_time"],
        "window_start": episode_artifact["window_start"],
        "window_end": episode_artifact["window_end"],
        "patient": episode_artifact.get("patient", {}),
        "summary": episode_artifact["summary"],
        "narration_items": episode_artifact["narration_items"],
    }
    return json.dumps(prompt_payload, indent=2)


async def narrate_episode(episode_artifact: dict[str, Any]) -> NarratedEpisode:
    result = await narration_agent.run(build_narration_prompt(episode_artifact))
    return result.output
