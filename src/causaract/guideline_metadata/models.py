"""Models for externally acquired guideline metadata."""

from enum import StrEnum

from pydantic import BaseModel


class MetadataAcquisitionStatus(StrEnum):
    resolved = "resolved"
    no_mesh = "no_mesh"
    ambiguous = "ambiguous"
    not_found = "not_found"
    query_error = "query_error"


class GuidelineCandidate(BaseModel):
    candidate_id: str
    source_path: str
    original_filename: str
    title_query: str
    doi_query: str | None = None


class PubMedQualifier(BaseModel):
    name: str
    ui: str | None = None
    major_topic: bool = False


class PubMedMeshHeading(BaseModel):
    descriptor_name: str
    descriptor_ui: str | None = None
    major_topic: bool = False
    qualifiers: list[PubMedQualifier]


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    doi: str | None = None
    journal: str | None = None
    publication_year: int | None = None
    publication_types: list[str]
    mesh_headings: list[PubMedMeshHeading]
    title_similarity: float | None = None


class PubMedSearchAttempt(BaseModel):
    query: str
    pmids: list[str]


class PubMedResolution(BaseModel):
    candidate: GuidelineCandidate
    status: MetadataAcquisitionStatus
    search_attempts: list[PubMedSearchAttempt]
    selected_article: PubMedArticle | None = None
    alternatives: list[PubMedArticle]
    error: str | None = None


class MeshPoolDefinition(BaseModel):
    pool_id: str
    description: str
    mesh_descriptors: list[str]


class GuidelinePoolMember(BaseModel):
    guideline_id: str
    candidate_id: str
    source_path: str
    original_filename: str
    pmid: str
    title: str
    doi: str | None
    publication_year: int | None
    matched_mesh_descriptors: list[str]
    all_mesh_descriptors: list[str]


class GuidelineMeshPool(BaseModel):
    definition: MeshPoolDefinition
    members: list[GuidelinePoolMember]


class GuidelinePoolBuildSummary(BaseModel):
    metadata_dir: str
    pool_count: int
    candidate_count: int
    resolved_with_mesh_count: int
    status_counts: dict[str, int]
    pools: list[GuidelineMeshPool]
