"""Models for guideline preprocessing and parsing."""

from enum import StrEnum

from pydantic import BaseModel, Field

from causaract.models import EventCategory


class SectionAction(StrEnum):
    keep = "keep"
    drop = "drop"


class GuidelineSection(BaseModel):
    index: int
    heading: str | None = None
    heading_level: int | None = None
    text: str


class SectionClassification(BaseModel):
    action: SectionAction
    reason: str


class FilteredSection(BaseModel):
    section: GuidelineSection
    action: SectionAction
    reason: str
    classifier_used: bool = False


class PreprocessingStats(BaseModel):
    original_section_count: int
    kept_section_count: int
    dropped_section_count: int
    original_character_count: int
    filtered_character_count: int


class PreprocessingResult(BaseModel):
    filtered_markdown: str
    sections: list[FilteredSection]
    stats: PreprocessingStats


class GuidelineConcept(BaseModel):
    text: str
    terminology_code: str | None = None
    terminology_display: str | None = None


class GuidelineMetadata(BaseModel):
    title: str
    source: str | None = None
    publication_year: int | None = None
    source_file: str | None = None


class GuidelineExpectedEvent(BaseModel):
    text: str
    category: EventCategory
    terminology_code: str | None = None
    terminology_display: str | None = None
    source_quotes: list[str] = Field(default_factory=list)


class GuidelinePhase(BaseModel):
    name: str
    condition: GuidelineConcept | None = None
    expected_events: list[GuidelineExpectedEvent]
    temporal_ordering: str | None = None
    source_quotes: list[str] = Field(default_factory=list)


class GuidelineSummary(BaseModel):
    metadata: GuidelineMetadata
    primary_condition: GuidelineConcept
    eligibility_criteria: list[str]
    phases: list[GuidelinePhase]
    notes: str | None = None
