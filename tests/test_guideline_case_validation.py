import pytest

from causaract.guideline_cases.models import (
    GuidelineCaseEvent,
    GuidelineCaseEventSpan,
    GuidelineCaseFact,
    GuidelineCasePhase,
    GuidelineDerivedNote,
    GuidelineDerivedTrajectory,
    SourceEvidence,
)
from causaract.guideline_cases.validation import (
    untraced_trajectory_event_ids,
    validate_note_trace,
)
from causaract.models import EventCategory


def test_validate_note_trace_accepts_multiple_spans_for_same_event() -> None:
    trajectory = _trajectory()
    note = GuidelineDerivedNote(
        note_text="First annual CT. Later annual CT.",
        event_spans=[
            GuidelineCaseEventSpan(source_event_id="E1", text_span="First annual CT"),
            GuidelineCaseEventSpan(source_event_id="E1", text_span="Later annual CT"),
        ],
    )

    validate_note_trace(trajectory, note)


def test_validate_note_trace_rejects_unknown_event_id() -> None:
    trajectory = _trajectory()
    note = GuidelineDerivedNote(
        note_text="Annual CT.",
        event_spans=[
            GuidelineCaseEventSpan(source_event_id="unknown", text_span="Annual CT"),
        ],
    )

    with pytest.raises(ValueError, match="unknown trajectory event ids"):
        validate_note_trace(trajectory, note)


def test_untraced_trajectory_event_ids_reports_missing_trace() -> None:
    trajectory = _trajectory()
    note = GuidelineDerivedNote(
        note_text="No event mention.",
        event_spans=[],
    )

    assert untraced_trajectory_event_ids(trajectory, note) == ["E1"]


def _trajectory() -> GuidelineDerivedTrajectory:
    return GuidelineDerivedTrajectory(
        originating_guideline_id="example",
        source_markdown_path="/tmp/example.md",
        patient_summary="Summary",
        discriminating_features=[],
        leakage_controls=[],
        facts=[
            GuidelineCaseFact(
                fact_id="F1",
                text="Fact",
                evidence=SourceEvidence(
                    source_section=None,
                    source_excerpt=None,
                    source_quotes=["quote"],
                    rationale="Rationale",
                ),
            )
        ],
        events=[
            GuidelineCaseEvent(
                event_id="E1",
                category=EventCategory.procedure,
                description="Annual CT",
                temporal_phase="Follow-up",
                evidence=SourceEvidence(
                    source_section=None,
                    source_excerpt=None,
                    source_quotes=["quote"],
                    rationale="Rationale",
                ),
            )
        ],
        phases=[
            GuidelineCasePhase(
                phase_id="P1",
                name="Follow-up",
                ordering=1,
                description="Follow-up",
                event_ids=["E1"],
            )
        ],
    )
