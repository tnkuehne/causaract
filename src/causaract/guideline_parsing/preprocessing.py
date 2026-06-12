"""Guideline markdown preprocessing with deterministic pruning and section classification."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from causaract.guideline_parsing.filter_agent import get_section_filter_agent
from causaract.guideline_parsing.models import (
    FilteredSection,
    GuidelineSection,
    PreprocessingResult,
    PreprocessingStats,
    SectionAction,
    SectionClassification,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_IMAGE_RE = re.compile(r"^!\[.*\]\(.*\)\s*$")
_PAGE_MARKER_RE = re.compile(r"^<!-- page: \d+ -->\s*$")
_BLANK_LINE_RE = re.compile(r"\n{3,}")

_DROP_LINE_PATTERNS = (
    re.compile(r"^check for updates\s*$", re.IGNORECASE),
    re.compile(r"^view online article\s*$", re.IGNORECASE),
    re.compile(r"^journal of clinical oncology\s*$", re.IGNORECASE),
    re.compile(r"^diabetes care.*$", re.IGNORECASE),
    re.compile(r"^volume \d+.*$", re.IGNORECASE),
    re.compile(r"^© .*$", re.IGNORECASE),
)

_KEEP_HEADING_KEYWORDS = (
    "recommendation",
    "recommendations",
    "target population",
    "purpose",
    "clinical question",
    "clinical questions",
    "management",
    "treatment",
    "therapy",
    "evaluation",
    "staging",
    "diagnosis",
    "follow-up",
    "follow up",
    "surveillance",
    "good practice",
    "bottom line",
    "workup",
    "first-line",
    "second-line",
    "subsequent treatment",
)

_DROP_HEADING_KEYWORDS = (
    "affiliation",
    "affiliations",
    "authors",
    "author contributions",
    "abstract",
    "methods",
    "methodology",
    "literature review",
    "evidence summary",
    "evidence review",
    "discussion",
    "references",
    "acknowledgment",
    "acknowledgments",
    "conflict of interest",
    "conflicts of interest",
    "appendix",
    "appendices",
    "supplement",
    "supplements",
    "disclaimer",
    "background",
    "results",
    "study quality",
    "guideline development process",
    "characteristics of studies",
    "regarding confidence",
    "editor's note",
    "accompanying content",
    "associated content",
    "author disclosures",
    "additional resources",
    "appendix 1",
    "appendix 2",
    "cooresponding author",
)


class SectionClassifier(Protocol):
    async def classify(self, section: GuidelineSection) -> SectionClassification: ...


class NanoSectionClassifier:
    """Small-model section classifier used for ambiguous sections."""

    async def classify(self, section: GuidelineSection) -> SectionClassification:
        heading = section.heading or "(no heading)"
        prompt = (
            f"Section heading: {heading}\n"
            f"Heading level: {section.heading_level}\n\n"
            "Section text:\n"
            f"{section.text}"
        )
        result = await get_section_filter_agent().run(prompt)
        return result.output


class GuidelinePreprocessor:
    """Preprocess guideline markdown before full guideline parsing."""

    def __init__(
        self,
        classifier: SectionClassifier | None = None,
        *,
        progress_path: Path | None = None,
    ) -> None:
        self._classifier = classifier
        self._progress_path = progress_path

    async def preprocess_text(self, text: str) -> PreprocessingResult:
        cleaned_text = _remove_noise_lines(text)
        sections = _split_sections(cleaned_text)
        self._write_progress(
            stage="split_sections",
            total_sections=len(sections),
            completed_sections=0,
            kept_sections=0,
            dropped_sections=0,
            classifier_calls=0,
            current_heading=None,
        )

        filtered_sections: list[FilteredSection] = []
        kept_blocks: list[str] = []
        classifier_calls = 0

        for index, section in enumerate(sections, start=1):
            filtered_section = await self._filter_section(section)
            filtered_sections.append(filtered_section)
            if filtered_section.action == SectionAction.keep:
                kept_blocks.append(section.text)
            if filtered_section.classifier_used:
                classifier_calls += 1
            self._write_progress(
                stage="filtering_sections",
                total_sections=len(sections),
                completed_sections=index,
                kept_sections=sum(
                    1 for item in filtered_sections if item.action == SectionAction.keep
                ),
                dropped_sections=sum(
                    1 for item in filtered_sections if item.action == SectionAction.drop
                ),
                classifier_calls=classifier_calls,
                current_heading=section.heading,
            )

        filtered_markdown = _normalize_markdown("\n\n".join(kept_blocks))
        stats = PreprocessingStats(
            original_section_count=len(sections),
            kept_section_count=sum(
                1 for section in filtered_sections if section.action == SectionAction.keep
            ),
            dropped_section_count=sum(
                1 for section in filtered_sections if section.action == SectionAction.drop
            ),
            original_character_count=len(text),
            filtered_character_count=len(filtered_markdown),
        )
        result = PreprocessingResult(
            filtered_markdown=filtered_markdown,
            sections=filtered_sections,
            stats=stats,
        )
        self._write_progress(
            stage="completed",
            total_sections=len(sections),
            completed_sections=len(sections),
            kept_sections=stats.kept_section_count,
            dropped_sections=stats.dropped_section_count,
            classifier_calls=classifier_calls,
            current_heading=None,
        )
        return result

    async def preprocess_file(self, path: Path) -> PreprocessingResult:
        return await self.preprocess_text(path.read_text())

    async def _filter_section(self, section: GuidelineSection) -> FilteredSection:
        hard_action = _classify_heading(section.heading)
        if hard_action is not None:
            return FilteredSection(
                section=section,
                action=hard_action,
                reason="heading rule",
            )

        if self._classifier is None:
            return FilteredSection(
                section=section,
                action=SectionAction.keep,
                reason="no classifier configured; default keep",
            )

        classification = await self._classifier.classify(section)
        return FilteredSection(
            section=section,
            action=classification.action,
            reason=classification.reason,
            classifier_used=True,
        )

    def _write_progress(
        self,
        *,
        stage: str,
        total_sections: int,
        completed_sections: int,
        kept_sections: int,
        dropped_sections: int,
        classifier_calls: int,
        current_heading: str | None,
    ) -> None:
        if self._progress_path is None:
            return
        self._progress_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": stage,
            "total_sections": total_sections,
            "completed_sections": completed_sections,
            "kept_sections": kept_sections,
            "dropped_sections": dropped_sections,
            "classifier_calls": classifier_calls,
            "current_heading": current_heading,
        }
        self._progress_path.write_text(json.dumps(payload, indent=2))


def _remove_noise_lines(text: str) -> str:
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped_line = line.strip()
        if not stripped_line:
            kept_lines.append("")
            continue
        if _PAGE_MARKER_RE.match(stripped_line):
            continue
        if _IMAGE_RE.match(stripped_line):
            continue
        if any(pattern.match(stripped_line) for pattern in _DROP_LINE_PATTERNS):
            continue
        kept_lines.append(line)
    return _normalize_markdown("\n".join(kept_lines))


def _normalize_markdown(text: str) -> str:
    normalized = _BLANK_LINE_RE.sub("\n\n", text.strip())
    if not normalized:
        return ""
    return f"{normalized}\n"


def _split_sections(text: str) -> list[GuidelineSection]:
    sections: list[GuidelineSection] = []
    current_heading: str | None = None
    current_heading_level: int | None = None
    current_lines: list[str] = []

    def flush_section() -> None:
        if not current_lines:
            return
        section_text = _normalize_markdown("\n".join(current_lines))
        if not section_text:
            return
        sections.append(
            GuidelineSection(
                index=len(sections),
                heading=current_heading,
                heading_level=current_heading_level,
                text=section_text,
            )
        )

    for line in text.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_section()
            current_heading_level = len(heading_match.group(1))
            current_heading = heading_match.group(2)
            current_lines = [line]
            continue
        current_lines.append(line)

    flush_section()
    return sections


def _classify_heading(heading: str | None) -> SectionAction | None:
    if heading is None:
        return None
    normalized_heading = heading.strip().lower()
    if _contains_keyword(normalized_heading, _DROP_HEADING_KEYWORDS):
        return SectionAction.drop
    if _contains_keyword(normalized_heading, _KEEP_HEADING_KEYWORDS):
        return SectionAction.keep
    return None


def _contains_keyword(text: str, keywords: Iterable[str]) -> bool:
    return any(keyword in text for keyword in keywords)
