import asyncio
import os
from pathlib import Path

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from causaract.guideline_cases.agent import (
    TrajectorySourceQuoteValidationError,
    build_trajectory_prompt,
    generate_trajectory,
    validate_trajectory_source_quotes,
)
from causaract.guideline_cases.models import (
    GuidelineCaseEvent,
    GuidelineCaseFact,
    GuidelineCasePhase,
    GuidelineDerivedTrajectory,
    SourceEvidence,
)
from causaract.models import EventCategory


def test_build_trajectory_prompt_includes_validation_feedback() -> None:
    prompt = build_trajectory_prompt(
        guideline_id="example",
        markdown_path=Path("/tmp/example.md"),
        guideline_markdown="source text",
        validation_feedback="fix quotes",
    )

    assert "fix quotes" in prompt


def test_validate_trajectory_source_quotes_requires_exact_quotes() -> None:
    trajectory = _trajectory(
        fact_quotes=["exact fact quote"],
        event_quotes=["missing event quote"],
    )

    errors = validate_trajectory_source_quotes("exact fact quote only", trajectory)

    assert errors == [
        (
            "events[0] 'E1': evidence.source_quotes[0] does not match the provided "
            "guideline markdown, ignoring capitalization only: 'missing event quote'"
        )
    ]


def test_validate_trajectory_source_quotes_requires_non_empty_quotes() -> None:
    trajectory = _trajectory(fact_quotes=[], event_quotes=[])

    errors = validate_trajectory_source_quotes("source text", trajectory)

    assert errors == [
        "facts[0] 'F1': evidence.source_quotes must contain at least one exact quote.",
        "events[0] 'E1': evidence.source_quotes must contain at least one exact quote.",
    ]


def test_generate_trajectory_repairs_source_quotes_without_regenerating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    repair_calls: list[list[str]] = []

    class Result:
        def __init__(self, output: GuidelineDerivedTrajectory) -> None:
            self.output = output

    async def fake_run(prompt: str) -> Result:
        calls.append(prompt)
        return Result(_trajectory(fact_quotes=["exact fact quote"], event_quotes=["wrong"]))

    async def fake_repair(
        *,
        guideline_markdown: str,
        trajectory: GuidelineDerivedTrajectory,
        errors: list[str],
        markdown_path: Path,
        attempt: int,
        quote_repair_debug_dir: Path | None,
    ) -> GuidelineDerivedTrajectory:
        del guideline_markdown, trajectory, markdown_path, quote_repair_debug_dir
        assert attempt == 1
        repair_calls.append(errors)
        assert any("wrong" in error for error in errors)
        return Result(
            _trajectory(
                fact_quotes=["exact fact quote"],
                event_quotes=["exact event quote"],
            )
        ).output

    monkeypatch.setattr("causaract.guideline_cases.agent.trajectory_agent.run", fake_run)
    monkeypatch.setattr(
        "causaract.guideline_cases.agent._repair_trajectory_source_quotes",
        fake_repair,
    )

    result = asyncio.run(async_generate_trajectory())

    assert len(calls) == 1
    assert len(repair_calls) == 1
    assert result.events[0].evidence.source_quotes == ["exact event quote"]


def test_generate_trajectory_raises_after_repeated_invalid_source_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Result:
        def __init__(self, output: GuidelineDerivedTrajectory) -> None:
            self.output = output

    async def fake_run(prompt: str) -> Result:
        del prompt
        return Result(_trajectory(fact_quotes=["missing"], event_quotes=["also missing"]))

    async def fake_repair(
        *,
        guideline_markdown: str,
        trajectory: GuidelineDerivedTrajectory,
        errors: list[str],
        markdown_path: Path,
        attempt: int,
        quote_repair_debug_dir: Path | None,
    ) -> GuidelineDerivedTrajectory:
        del guideline_markdown, trajectory, errors, markdown_path, attempt
        del quote_repair_debug_dir
        return _trajectory(fact_quotes=["missing"], event_quotes=["also missing"])

    monkeypatch.setattr("causaract.guideline_cases.agent.trajectory_agent.run", fake_run)
    monkeypatch.setattr(
        "causaract.guideline_cases.agent._repair_trajectory_source_quotes",
        fake_repair,
    )

    with pytest.raises(TrajectorySourceQuoteValidationError):
        asyncio.run(async_generate_trajectory())


async def async_generate_trajectory() -> GuidelineDerivedTrajectory:
    return await generate_trajectory(
        guideline_id="example",
        markdown_path=Path("/tmp/example.md"),
        guideline_markdown="exact fact quote and exact event quote",
    )


def _trajectory(
    *,
    fact_quotes: list[str],
    event_quotes: list[str],
) -> GuidelineDerivedTrajectory:
    return GuidelineDerivedTrajectory(
        originating_guideline_id="example",
        source_markdown_path="/tmp/example.md",
        patient_summary="Patient summary",
        discriminating_features=[],
        leakage_controls=[],
        facts=[
            GuidelineCaseFact(
                fact_id="F1",
                text="Fact",
                evidence=SourceEvidence(
                    source_section=None,
                    source_excerpt=None,
                    source_quotes=fact_quotes,
                    rationale="Rationale",
                ),
            )
        ],
        events=[
            GuidelineCaseEvent(
                event_id="E1",
                category=EventCategory.procedure,
                description="Event",
                temporal_phase="Phase",
                evidence=SourceEvidence(
                    source_section=None,
                    source_excerpt=None,
                    source_quotes=event_quotes,
                    rationale="Rationale",
                ),
            )
        ],
        phases=[
            GuidelineCasePhase(
                phase_id="P1",
                name="Phase",
                ordering=1,
                description="Phase description",
                event_ids=["E1"],
            )
        ],
    )
