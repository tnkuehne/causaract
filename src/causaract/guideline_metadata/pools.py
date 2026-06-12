"""Build deterministic guideline pools from acquired PubMed/MeSH metadata."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from causaract.guideline_metadata.models import (
    GuidelineMeshPool,
    GuidelinePoolBuildSummary,
    GuidelinePoolMember,
    MeshPoolDefinition,
    PubMedResolution,
)


def build_mesh_guideline_pools(
    *,
    metadata_dir: Path,
    definitions: list[MeshPoolDefinition],
) -> GuidelinePoolBuildSummary:
    resolutions = _read_resolutions(metadata_dir)
    status_counts = Counter(resolution.status.value for resolution in resolutions)
    resolved_with_mesh = [
        resolution
        for resolution in resolutions
        if resolution.selected_article is not None and resolution.selected_article.mesh_headings
    ]

    pools = [
        GuidelineMeshPool(
            definition=definition,
            members=_members_for_definition(resolved_with_mesh, definition),
        )
        for definition in definitions
    ]

    return GuidelinePoolBuildSummary(
        metadata_dir=str(metadata_dir),
        pool_count=len(definitions),
        candidate_count=len(resolutions),
        resolved_with_mesh_count=len(resolved_with_mesh),
        status_counts=dict(sorted(status_counts.items())),
        pools=pools,
    )


def _read_resolutions(metadata_dir: Path) -> list[PubMedResolution]:
    return [
        PubMedResolution.model_validate_json(path.read_text())
        for path in sorted(metadata_dir.glob("*.pubmed.json"))
    ]


def _members_for_definition(
    resolutions: list[PubMedResolution],
    definition: MeshPoolDefinition,
) -> list[GuidelinePoolMember]:
    target_descriptors = {_normalize_mesh_descriptor(term) for term in definition.mesh_descriptors}
    members: list[GuidelinePoolMember] = []
    for resolution in resolutions:
        article = resolution.selected_article
        if article is None:
            continue
        descriptors = [heading.descriptor_name for heading in article.mesh_headings]
        matched = [
            descriptor
            for descriptor in descriptors
            if _normalize_mesh_descriptor(descriptor) in target_descriptors
        ]
        if not matched:
            continue
        members.append(
            GuidelinePoolMember(
                guideline_id=guideline_id_from_filename(resolution.candidate.original_filename),
                candidate_id=resolution.candidate.candidate_id,
                source_path=resolution.candidate.source_path,
                original_filename=resolution.candidate.original_filename,
                pmid=article.pmid,
                title=article.title,
                doi=article.doi,
                publication_year=article.publication_year,
                matched_mesh_descriptors=sorted(matched),
                all_mesh_descriptors=sorted(descriptors),
            )
        )
    return sorted(members, key=lambda member: member.guideline_id)


def guideline_id_from_filename(filename: str) -> str:
    stem = Path(filename).stem.casefold()
    stem = re.sub(r"[^a-z0-9]+", "-", stem)
    return re.sub(r"-+", "-", stem).strip("-")


def _normalize_mesh_descriptor(descriptor: str) -> str:
    descriptor = descriptor.split("/", maxsplit=1)[0].replace("*", "")
    return re.sub(r"\s+", " ", descriptor.casefold()).strip()
