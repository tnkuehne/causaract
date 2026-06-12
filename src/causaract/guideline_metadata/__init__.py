"""External bibliographic metadata acquisition for guideline candidates."""

from causaract.guideline_metadata.models import (
    GuidelineCandidate,
    MetadataAcquisitionStatus,
    PubMedArticle,
    PubMedResolution,
)
from causaract.guideline_metadata.pubmed import PubMedClient, resolve_candidate

__all__ = [
    "GuidelineCandidate",
    "MetadataAcquisitionStatus",
    "PubMedArticle",
    "PubMedResolution",
    "PubMedClient",
    "resolve_candidate",
]
