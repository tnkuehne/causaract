"""Models for guideline-derived artificial patient cases."""

from pydantic import BaseModel, Field

from causaract.models import EventCategory


class SourceEvidence(BaseModel):
    source_section: str | None = None
    source_excerpt: str | None = None
    source_quotes: list[str] = Field(default_factory=list)
    rationale: str


class GuidelineCaseFact(BaseModel):
    fact_id: str
    text: str
    evidence: SourceEvidence


class GuidelineCaseEvent(BaseModel):
    event_id: str
    category: EventCategory
    description: str
    temporal_phase: str
    evidence: SourceEvidence


class GuidelineCasePhase(BaseModel):
    phase_id: str
    name: str
    ordering: int
    description: str
    event_ids: list[str]


class GuidelineDerivedTrajectory(BaseModel):
    originating_guideline_id: str
    source_markdown_path: str
    patient_summary: str
    discriminating_features: list[str]
    leakage_controls: list[str]
    facts: list[GuidelineCaseFact]
    events: list[GuidelineCaseEvent]
    phases: list[GuidelineCasePhase]
    notes: str | None = None


class GuidelineCaseEventSpan(BaseModel):
    source_event_id: str
    text_span: str


class GuidelineDerivedNote(BaseModel):
    note_text: str
    event_spans: list[GuidelineCaseEventSpan]


class GuidelineDerivedCaseArtifact(BaseModel):
    trajectory: GuidelineDerivedTrajectory
    note: GuidelineDerivedNote
    metadata: dict[str, str] = Field(default_factory=dict)
