from causaract.models import ClinicalEvent, EventAssertion, EventCategory
from causaract.note_trace_alignment import NoteTraceSpan, align_events_to_trace_spans


def test_align_events_to_trace_spans_maps_by_overlap() -> None:
    note_text = "The patient transitioned to annual low-dose chest CT after 2 years."
    events = [
        _event(
            event_id="evt_001",
            text_span="annual low-dose chest CT",
            description="Annual low-dose chest CT",
        )
    ]
    traces = [
        NoteTraceSpan(
            source_id="E6",
            text_span="transitioned to annual low-dose chest CT",
        )
    ]

    alignments = align_events_to_trace_spans(events, note_text=note_text, trace_spans=traces)

    assert alignments[0].event_id == "evt_001"
    assert alignments[0].source_id == "E6"
    assert alignments[0].overlap_chars == len("annual low-dose chest CT")


def test_align_events_to_trace_spans_leaves_non_overlapping_event_unmapped() -> None:
    note_text = "The patient had annual low-dose chest CT."
    events = [
        _event(
            event_id="evt_001",
            text_span="annual low-dose chest CT",
            description="Annual low-dose chest CT",
        )
    ]
    traces = [NoteTraceSpan(source_id="E1", text_span="unrelated phrase")]

    alignments = align_events_to_trace_spans(events, note_text=note_text, trace_spans=traces)

    assert alignments[0].source_id is None
    assert alignments[0].overlap_chars == 0


def _event(*, event_id: str, text_span: str, description: str) -> ClinicalEvent:
    return ClinicalEvent(
        event_id=event_id,
        category=EventCategory.procedure,
        assertion=EventAssertion.present,
        description=description,
        text_span=text_span,
        terminology_code=None,
        terminology_display=None,
        temporal_expression=None,
    )
