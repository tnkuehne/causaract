"""Section-level relevance filter for clinical guideline preprocessing."""

from functools import lru_cache
from pathlib import Path
from typing import cast

from pydantic_ai import Agent

from causaract.guideline_parsing.models import SectionClassification


@lru_cache(maxsize=1)
def get_section_filter_agent() -> Agent[None, SectionClassification]:
    system_prompt = (Path(__file__).parent / "filter_system_prompt.md").read_text()
    return cast(
        Agent[None, SectionClassification],
        Agent(
            "openai:gpt-5-nano",
            output_type=SectionClassification,
            system_prompt=system_prompt,
        ),
    )
