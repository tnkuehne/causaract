"""Causaract — multi-agent clinical NLP pipeline."""

from langfuse import get_client
from pydantic_ai import Agent

from causaract.models import (
    ClinicalEvent,
    EventAssertion,
    EventCategory,
    ExtractionResult,
    GroupTimelineRelation,
    GuidelineMatchAssignment,
    ProcessResult,
    TemporalEvent,
    TemporalGroup,
    TemporalResult,
    TimelineRelation,
    TimelineRelationType,
)

get_client()
Agent.instrument_all()

__all__ = [
    "ClinicalEvent",
    "EventAssertion",
    "EventCategory",
    "ExtractionResult",
    "GroupTimelineRelation",
    "GuidelineMatchAssignment",
    "ProcessResult",
    "TemporalGroup",
    "TemporalEvent",
    "TimelineRelation",
    "TimelineRelationType",
    "TemporalResult",
]
