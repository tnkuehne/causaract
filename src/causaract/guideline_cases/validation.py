"""Validation helpers for guideline-derived case artifacts."""

from __future__ import annotations

from causaract.guideline_cases.models import GuidelineDerivedNote, GuidelineDerivedTrajectory


def validate_note_trace(trajectory: GuidelineDerivedTrajectory, note: GuidelineDerivedNote) -> None:
    """Validate that note trace spans point to known events and exact note text."""
    event_ids = {event.event_id for event in trajectory.events}
    unknown_ids = [
        span.source_event_id for span in note.event_spans if span.source_event_id not in event_ids
    ]
    if unknown_ids:
        unknown = ", ".join(sorted(set(unknown_ids)))
        raise ValueError(f"Event spans reference unknown trajectory event ids: {unknown}")

    missing_spans = [span for span in note.event_spans if span.text_span not in note.note_text]
    if missing_spans:
        missing = ", ".join(span.source_event_id for span in missing_spans)
        raise ValueError(f"Event span text not found exactly in note_text: {missing}")


def untraced_trajectory_event_ids(
    trajectory: GuidelineDerivedTrajectory,
    note: GuidelineDerivedNote,
) -> list[str]:
    """Return trajectory event IDs that have no explicit note trace span."""
    traced_ids = {span.source_event_id for span in note.event_spans}
    return [event.event_id for event in trajectory.events if event.event_id not in traced_ids]
