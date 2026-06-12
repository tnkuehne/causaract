"""Models used by the guideline matching agent and library tools."""

from typing import Literal

from pydantic import BaseModel

from causaract.guideline_parsing.models import (
    GuidelineConcept,
    GuidelineMetadata,
    GuidelinePhase,
)

GuidelineSectionName = Literal["metadata", "eligibility", "phases", "full"]
GuidelineMatchEvidenceChannel = Literal[
    "primary_condition",
    "phase_condition",
    "expected_event",
    "text",
]


class GuidelineMatchEvidence(BaseModel):
    guideline_id: str
    title: str
    primary_condition: str
    channel: GuidelineMatchEvidenceChannel
    relation: Literal["exact", "hierarchy", "text"]
    hierarchy_distance: int | None = None
    patient_cui: str | None = None
    guideline_cui: str | None = None
    matched_field: str
    matched_text: str
    search_term: str | None = None


class GuidelineEvidenceGroup(BaseModel):
    channel: GuidelineMatchEvidenceChannel
    search_term: str | None = None
    total_matches: int
    truncated: bool
    matches: list[GuidelineMatchEvidence]


class GuidelineSearchResult(BaseModel):
    groups: list[GuidelineEvidenceGroup]
    guideline_ids: list[str]


class GuidelinePhaseRead(BaseModel):
    phase_index: int
    phase: GuidelinePhase


class GuidelineReadResult(BaseModel):
    guideline_id: str
    section: GuidelineSectionName
    metadata: GuidelineMetadata
    primary_condition: GuidelineConcept
    eligibility_criteria: list[str] | None = None
    phases: list[GuidelinePhaseRead] | None = None
    notes: str | None = None


class GuidelineReadError(BaseModel):
    error: Literal["unknown_guideline_id"]
    requested_guideline_id: str
    instruction: str
