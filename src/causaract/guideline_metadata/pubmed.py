"""PubMed/MEDLINE metadata acquisition for guideline candidates."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from difflib import SequenceMatcher
from hashlib import sha1
from pathlib import Path
from typing import Final
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

from causaract.guideline_metadata.models import (
    GuidelineCandidate,
    MetadataAcquisitionStatus,
    PubMedArticle,
    PubMedMeshHeading,
    PubMedQualifier,
    PubMedResolution,
    PubMedSearchAttempt,
)

_EUTILS_BASE: Final = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_MIN_ACCEPTED_TITLE_SIMILARITY: Final = 0.78
_MIN_BEST_SCORE_GAP: Final = 0.03


class PubMedClient:
    """Small NCBI E-utilities client using only the standard library."""

    def __init__(
        self,
        *,
        email: str | None = None,
        api_key: str | None = None,
        tool: str = "causaract-guideline-metadata",
        request_delay_seconds: float = 0.34,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._email = email
        self._api_key = api_key
        self._tool = tool
        self._request_delay_seconds = request_delay_seconds
        self._timeout_seconds = timeout_seconds
        self._last_request_monotonic = 0.0

    def search(self, query: str, *, retmax: int = 10) -> list[str]:
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "xml",
            "retmax": str(retmax),
            "tool": self._tool,
        }
        xml_root = self._request_xml("esearch.fcgi", params)
        return [element.text for element in xml_root.findall(".//Id") if element.text]

    def fetch(self, pmids: Iterable[str]) -> list[PubMedArticle]:
        ids = list(dict.fromkeys(pmids))
        if not ids:
            return []
        params = {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
            "tool": self._tool,
        }
        xml_root = self._request_xml("efetch.fcgi", params)
        return [_parse_article(article) for article in xml_root.findall(".//PubmedArticle")]

    def _request_xml(self, endpoint: str, params: dict[str, str]) -> ElementTree.Element:
        if self._email is not None:
            params["email"] = self._email
        if self._api_key is not None:
            params["api_key"] = self._api_key

        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self._request_delay_seconds:
            time.sleep(self._request_delay_seconds - elapsed)

        url = f"{_EUTILS_BASE}/{endpoint}?{urlencode(params)}"
        with urlopen(url, timeout=self._timeout_seconds) as response:
            data = response.read()
        self._last_request_monotonic = time.monotonic()
        return ElementTree.fromstring(data)


def candidate_from_pdf(path: Path, *, doi_query: str | None = None) -> GuidelineCandidate:
    return GuidelineCandidate(
        candidate_id=_candidate_id(path),
        source_path=str(path),
        original_filename=path.name,
        title_query=title_query_from_filename(path.name),
        doi_query=doi_query,
    )


def title_query_from_filename(filename: str) -> str:
    title = Path(filename).stem
    title = re.sub(r"^\d{4}\s+", "", title)
    title = re.sub(r"\bpdf\b", "", title, flags=re.IGNORECASE)
    title = title.replace("_", " ")
    title = title.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    title = re.sub(r"\s+", " ", title)
    title = re.sub(r"\s*\.+$", "", title)
    return title.strip()


def resolve_candidate(
    candidate: GuidelineCandidate,
    client: PubMedClient,
    *,
    retmax: int = 10,
) -> PubMedResolution:
    search_attempts: list[PubMedSearchAttempt] = []
    try:
        if candidate.doi_query:
            query = f"{candidate.doi_query}[AID]"
            pmids = client.search(query, retmax=2)
            search_attempts.append(PubMedSearchAttempt(query=query, pmids=pmids))
            if len(pmids) == 1:
                articles = client.fetch(pmids)
                if articles:
                    selected = _with_title_similarity(articles[0], candidate.title_query)
                    return _resolution_for_selected_article(
                        candidate=candidate,
                        search_attempts=search_attempts,
                        selected=selected,
                        alternatives=[],
                    )

        title_pmids: list[str] = []
        for query in _title_queries(candidate.title_query):
            pmids = client.search(query, retmax=retmax)
            search_attempts.append(PubMedSearchAttempt(query=query, pmids=pmids))
            title_pmids.extend(pmids)
            if pmids:
                break

        unique_pmids = list(dict.fromkeys(title_pmids))
        if not unique_pmids:
            return PubMedResolution(
                candidate=candidate,
                status=MetadataAcquisitionStatus.not_found,
                search_attempts=search_attempts,
                alternatives=[],
            )

        articles = client.fetch(unique_pmids)
        ranked = sorted(
            (_with_title_similarity(article, candidate.title_query) for article in articles),
            key=lambda article: article.title_similarity or 0.0,
            reverse=True,
        )
        selected = _select_best_article(ranked)
        if selected is None:
            return PubMedResolution(
                candidate=candidate,
                status=MetadataAcquisitionStatus.ambiguous,
                search_attempts=search_attempts,
                alternatives=ranked,
            )

        return _resolution_for_selected_article(
            candidate=candidate,
            search_attempts=search_attempts,
            selected=selected,
            alternatives=[article for article in ranked if article.pmid != selected.pmid],
        )
    except Exception as exc:
        return PubMedResolution(
            candidate=candidate,
            status=MetadataAcquisitionStatus.query_error,
            search_attempts=search_attempts,
            alternatives=[],
            error=f"{type(exc).__name__}: {exc}",
        )


def _title_queries(title: str) -> list[str]:
    normalized_title = title.strip()
    return [
        f"{normalized_title}[Title]",
        normalized_title,
    ]


def _resolution_for_selected_article(
    *,
    candidate: GuidelineCandidate,
    search_attempts: list[PubMedSearchAttempt],
    selected: PubMedArticle,
    alternatives: list[PubMedArticle],
) -> PubMedResolution:
    status = (
        MetadataAcquisitionStatus.resolved
        if selected.mesh_headings
        else MetadataAcquisitionStatus.no_mesh
    )
    return PubMedResolution(
        candidate=candidate,
        status=status,
        search_attempts=search_attempts,
        selected_article=selected,
        alternatives=alternatives,
    )


def _candidate_id(path: Path) -> str:
    stem = path.stem.casefold()
    stem = re.sub(r"[^a-z0-9]+", "-", stem)
    stem = re.sub(r"-+", "-", stem).strip("-")
    filename_digest = sha1(path.name.encode("utf-8")).hexdigest()[:10]
    return f"{stem[:169]}-{filename_digest}"


def _with_title_similarity(article: PubMedArticle, query_title: str) -> PubMedArticle:
    return article.model_copy(
        update={
            "title_similarity": _title_similarity(query_title, article.title),
        }
    )


def _select_best_article(articles: list[PubMedArticle]) -> PubMedArticle | None:
    if not articles:
        return None

    best = articles[0]
    best_score = best.title_similarity or 0.0
    if best_score < _MIN_ACCEPTED_TITLE_SIMILARITY:
        return None

    if len(articles) == 1:
        return best

    second_score = articles[1].title_similarity or 0.0
    if best_score - second_score < _MIN_BEST_SCORE_GAP:
        return None
    return best


def _title_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, _normalize_title(left), _normalize_title(right)).ratio()


def _normalize_title(title: str) -> str:
    title = title.casefold()
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def _parse_article(article: ElementTree.Element) -> PubMedArticle:
    citation = article.find("./MedlineCitation")
    if citation is None:
        raise ValueError("PubmedArticle without MedlineCitation")

    title_element = citation.find("./Article/ArticleTitle")
    title = "".join(title_element.itertext()).strip() if title_element is not None else ""

    return PubMedArticle(
        pmid=citation.findtext("./PMID") or "",
        title=title,
        doi=_article_doi(article),
        journal=citation.findtext("./Article/Journal/Title"),
        publication_year=_publication_year(citation),
        publication_types=_publication_types(citation),
        mesh_headings=_mesh_headings(citation),
    )


def _article_doi(article: ElementTree.Element) -> str | None:
    for article_id in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if article_id.attrib.get("IdType") == "doi":
            return article_id.text
    return None


def _publication_year(citation: ElementTree.Element) -> int | None:
    year_text = citation.findtext("./Article/Journal/JournalIssue/PubDate/Year")
    if year_text is None:
        year_text = citation.findtext("./Article/ArticleDate/Year")
    if year_text is None:
        return None
    try:
        return int(year_text)
    except ValueError:
        return None


def _publication_types(citation: ElementTree.Element) -> list[str]:
    return [
        publication_type.text
        for publication_type in citation.findall("./Article/PublicationTypeList/PublicationType")
        if publication_type.text
    ]


def _mesh_headings(citation: ElementTree.Element) -> list[PubMedMeshHeading]:
    headings: list[PubMedMeshHeading] = []
    for heading in citation.findall("./MeshHeadingList/MeshHeading"):
        descriptor = heading.find("./DescriptorName")
        if descriptor is None or descriptor.text is None:
            continue
        headings.append(
            PubMedMeshHeading(
                descriptor_name=descriptor.text,
                descriptor_ui=descriptor.attrib.get("UI"),
                major_topic=descriptor.attrib.get("MajorTopicYN") == "Y",
                qualifiers=[
                    PubMedQualifier(
                        name=qualifier.text or "",
                        ui=qualifier.attrib.get("UI"),
                        major_topic=qualifier.attrib.get("MajorTopicYN") == "Y",
                    )
                    for qualifier in heading.findall("./QualifierName")
                    if qualifier.text
                ],
            )
        )
    return headings
