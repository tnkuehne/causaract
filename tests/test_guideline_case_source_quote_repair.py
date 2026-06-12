from __future__ import annotations

import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from causaract.guideline_cases.models import (
    GuidelineCaseEvent,
    GuidelineCaseFact,
    GuidelineCasePhase,
    GuidelineDerivedTrajectory,
    SourceEvidence,
)
from causaract.guideline_cases.source_quote_repair import (
    EventSourceQuotePatch,
    FactSourceQuotePatch,
    TrajectorySourceQuotePatch,
    apply_trajectory_source_quote_patch,
)
from causaract.models import EventCategory


def test_apply_trajectory_source_quote_patch_updates_only_quotes() -> None:
    trajectory = GuidelineDerivedTrajectory(
        originating_guideline_id="guideline",
        source_markdown_path="/tmp/guideline.md",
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
                    source_quotes=["wrong fact quote"],
                    rationale="Fact rationale",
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
                    source_quotes=["wrong event quote"],
                    rationale="Event rationale",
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

    patched = apply_trajectory_source_quote_patch(
        trajectory,
        TrajectorySourceQuotePatch(
            facts=[FactSourceQuotePatch(fact_index=0, source_quotes=["exact fact"])],
            events=[EventSourceQuotePatch(event_index=0, source_quotes=["exact event"])],
        ),
    )

    assert patched.facts[0].text == "Fact"
    assert patched.facts[0].evidence.source_quotes == ["exact fact"]
    assert patched.events[0].description == "Event"
    assert patched.events[0].evidence.source_quotes == ["exact event"]
    assert trajectory.facts[0].evidence.source_quotes == ["wrong fact quote"]
