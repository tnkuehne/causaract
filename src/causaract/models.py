"""Domain models for causaract clinical pipeline."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field


class EventCategory(StrEnum):
    symptom = "symptom"
    diagnosis = "diagnosis"
    procedure = "procedure"
    medication = "medication"
    lab_result = "lab_result"
    finding = "finding"


class EventAssertion(StrEnum):
    present = "present"
    absent = "absent"
    suspected = "suspected"
    ruled_out = "ruled_out"


class ClinicalEvent(BaseModel):
    event_id: str
    category: EventCategory
    assertion: EventAssertion
    description: str
    text_span: str
    terminology_code: str | None = None
    terminology_display: str | None = None
    temporal_expression: str | None = None


class ExtractionResult(BaseModel):
    events: list[ClinicalEvent]
    notes: str | None = None


class TimelineRelationType(StrEnum):
    before = "BEFORE"
    after = "AFTER"


class TemporalEvent(BaseModel):
    event_id: str
    timestamp: date | None = None


class TimelineRelation(BaseModel):
    event_a: str
    event_b: str
    relation: TimelineRelationType


class TemporalGroup(BaseModel):
    group_id: str
    label: str
    member_event_ids: list[str]
    start_date: date | None = None
    end_date: date | None = None


class GroupTimelineRelation(BaseModel):
    group_a: str
    group_b: str
    relation: TimelineRelationType


class TemporalResult(BaseModel):
    events: list[TemporalEvent]
    timeline_relations: list[TimelineRelation]
    groups: list[TemporalGroup] = Field(default_factory=list)
    group_timeline_relations: list[GroupTimelineRelation] = Field(default_factory=list)
    document_date: date | None = None


class GuidelineMatchAssignment(BaseModel):
    event_id: str
    guideline_id: str
    phase_index: int | None = None
    phase_name: str | None = None
    reasoning: str


class ProcessResult(BaseModel):
    extraction: ExtractionResult
    temporal: TemporalResult
    source_text: str | None = None
    matching_assignments: list[GuidelineMatchAssignment] = Field(default_factory=list)
