"""High-level guideline parsing workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from langfuse import observe

from causaract.guideline_parsing.models import GuidelineSummary, PreprocessingResult
from causaract.guideline_parsing.preprocessing import GuidelinePreprocessor, SectionClassifier
from causaract.source_quotes import resolve_source_quote
from causaract.terminology import TerminologyLookup

_MAX_SOURCE_QUOTE_ERRORS_IN_FEEDBACK = 20
_SOURCE_QUOTE_REPAIR_ATTEMPTS = 3


class SourceQuoteValidationError(ValueError):
    """Raised when parsed guideline source quotes do not resolve in the parser input text."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


@dataclass(frozen=True, slots=True)
class SourceQuoteValidationIssue:
    message: str
    quote: str | None = None


class GuidelineParser:
    """Parse guideline markdown into a structured summary."""

    def __init__(
        self,
        terminology_lookup: TerminologyLookup,
        *,
        classifier: SectionClassifier | None = None,
        progress_path: Path | None = None,
        quote_repair_debug_dir: Path | None = None,
    ) -> None:
        self._terminology_lookup = terminology_lookup
        self._quote_repair_debug_dir = quote_repair_debug_dir
        self._preprocessor = GuidelinePreprocessor(
            classifier=classifier,
            progress_path=progress_path,
        )

    async def preprocess_file(self, path: Path) -> PreprocessingResult:
        return await self._preprocessor.preprocess_file(path)

    async def parse_file(self, path: Path) -> GuidelineSummary:
        preprocessing = await self.preprocess_file(path)
        return await self.parse_text(
            preprocessing.filtered_markdown,
            source_path=path,
        )

    async def parse_filtered_file(
        self,
        path: Path,
        *,
        metadata_source_path: Path | None = None,
    ) -> GuidelineSummary:
        return await self.parse_text(
            path.read_text(),
            source_path=path,
            metadata_source_path=metadata_source_path,
        )

    @observe(name="guideline-parse")
    async def parse_text(
        self,
        text: str,
        *,
        source_path: Path,
        metadata_source_path: Path | None = None,
    ) -> GuidelineSummary:
        summary = await self._run_agent(self._build_prompt(text=text, source_path=source_path))
        summary.metadata.source_file = str(metadata_source_path or source_path)
        return await self._repair_source_quotes_until_valid(
            text,
            summary,
            source_path=source_path,
        )

    @staticmethod
    def _build_prompt(*, text: str, source_path: Path) -> str:
        return f"Source file: {source_path}\n\nGuideline markdown:\n{text}"

    async def _run_agent(self, prompt: str) -> GuidelineSummary:
        from causaract.guideline_parsing.agent import guideline_parser_agent

        result = await guideline_parser_agent.run(prompt, deps=self._terminology_lookup)
        return result.output

    async def _repair_source_quotes_until_valid(
        self,
        source_text: str,
        summary: GuidelineSummary,
        *,
        source_path: Path,
    ) -> GuidelineSummary:
        issues = collect_source_quote_issues(source_text, summary)
        if not issues:
            return summary

        current = summary
        last_issues = issues
        for attempt in range(1, _SOURCE_QUOTE_REPAIR_ATTEMPTS + 1):
            current = await self._repair_source_quotes(
                source_text=source_text,
                summary=current,
                issues=last_issues,
                source_path=source_path,
                attempt=attempt,
            )
            last_issues = collect_source_quote_issues(source_text, current)
            if not last_issues:
                return current

        raise SourceQuoteValidationError([issue.message for issue in last_issues])

    async def _repair_source_quotes(
        self,
        *,
        source_text: str,
        summary: GuidelineSummary,
        issues: list[SourceQuoteValidationIssue],
        source_path: Path,
        attempt: int,
    ) -> GuidelineSummary:
        from causaract.guideline_parsing.source_quote_repair import (
            apply_source_quote_patch,
            repair_source_quotes,
        )

        errors = [issue.message for issue in issues]
        snippets = _source_quote_snippets(source_text, issues)
        patch = await repair_source_quotes(
            source_text=source_text,
            summary=summary,
            validation_errors=errors,
            source_snippets=snippets,
        )
        patched = apply_source_quote_patch(summary, patch)
        remaining_errors = validate_source_quotes(source_text, patched)
        self._write_quote_repair_debug(
            source_path=source_path,
            attempt=attempt,
            validation_errors=errors,
            source_snippets=snippets,
            patch=patch.model_dump(mode="json"),
            remaining_errors=remaining_errors,
        )
        return patched

    def _write_quote_repair_debug(
        self,
        *,
        source_path: Path,
        attempt: int,
        validation_errors: list[str],
        source_snippets: list[dict[str, object]],
        patch: dict[str, object],
        remaining_errors: list[str],
    ) -> None:
        if self._quote_repair_debug_dir is None:
            return

        payload: dict[str, object] = {
            "source_path": str(source_path),
            "attempt": attempt,
            "validation_errors": validation_errors,
            "source_snippets": source_snippets,
            "patch": patch,
            "remaining_errors_after_patch": remaining_errors,
        }
        safe_stem = source_path.name.removesuffix(".filtered.md").removesuffix(".md")
        debug_path = (
            self._quote_repair_debug_dir / f"{safe_stem}.quote_repair_attempt_{attempt}.json"
        )
        self._quote_repair_debug_dir.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(json.dumps(payload, indent=2) + "\n")

        print(f"source quote repair patch saved to {debug_path}")
        print(json.dumps(patch, indent=2))


def validate_source_quotes(source_text: str, summary: GuidelineSummary) -> list[str]:
    """Return parser validation errors for missing or non-resolving source quotes."""
    return [issue.message for issue in collect_source_quote_issues(source_text, summary)]


def collect_source_quote_issues(
    source_text: str,
    summary: GuidelineSummary,
) -> list[SourceQuoteValidationIssue]:
    """Return structured parser validation issues for source quotes."""
    issues: list[SourceQuoteValidationIssue] = []
    for phase_index, phase in enumerate(summary.phases):
        location = f"phases[{phase_index}] {phase.name!r}"
        issues.extend(_quote_issues(source_text, phase.source_quotes, location=location))
        for event_index, expected_event in enumerate(phase.expected_events):
            event_location = (
                f"phases[{phase_index}].expected_events[{event_index}] {expected_event.text!r}"
            )
            issues.extend(
                _quote_issues(
                    source_text,
                    expected_event.source_quotes,
                    location=event_location,
                )
            )
    return issues


def _quote_issues(
    source_text: str,
    quotes: list[str],
    *,
    location: str,
) -> list[SourceQuoteValidationIssue]:
    if not quotes:
        return [
            SourceQuoteValidationIssue(
                message=f"{location}: source_quotes must contain at least one exact quote."
            )
        ]

    issues: list[SourceQuoteValidationIssue] = []
    for quote_index, quote in enumerate(quotes):
        if not resolve_source_quote(source_text, quote).is_valid:
            issues.append(
                SourceQuoteValidationIssue(
                    message=(
                        f"{location}: source_quotes[{quote_index}] does not match the "
                        f"provided guideline markdown, ignoring capitalization only: {quote!r}"
                    ),
                    quote=quote,
                )
            )
    return issues


def _source_quote_snippets(
    source_text: str,
    issues: list[SourceQuoteValidationIssue],
) -> list[dict[str, object]]:
    return [
        {
            "error": issue.message,
            "failed_quote": issue.quote,
            "nearest_source_snippet": (
                _nearest_source_snippet(source_text, issue.quote)
                if issue.quote is not None
                else None
            ),
            "exact_fragment_snippets": (
                _exact_fragment_snippets(source_text, issue.quote)
                if issue.quote is not None
                else []
            ),
        }
        for issue in issues[:_MAX_SOURCE_QUOTE_ERRORS_IN_FEEDBACK]
    ]


def _nearest_source_snippet(source_text: str, quote: str) -> str | None:
    blocks = [block.strip() for block in source_text.split("\n\n") if block.strip()]
    if not blocks:
        return None
    ranked = sorted(
        blocks,
        key=lambda block: SequenceMatcher(None, quote.casefold(), block.casefold()).ratio(),
        reverse=True,
    )
    snippet = ranked[0]
    return snippet[:2000]


def _exact_fragment_snippets(source_text: str, quote: str) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for fragment in _quote_fragments(quote):
        index = source_text.find(fragment)
        if index < 0:
            index = source_text.casefold().find(fragment.casefold())
        if index < 0:
            continue
        snippet = _line_context_around(source_text, index, len(fragment))
        if snippet in seen:
            continue
        snippets.append(snippet)
        seen.add(snippet)
    return snippets[:8]


def _quote_fragments(quote: str) -> list[str]:
    fragments: list[str] = []
    for line in quote.splitlines():
        fragment = line.strip()
        fragments.extend(_quote_fragment_variants(fragment))
    return fragments


def _quote_fragment_variants(fragment: str) -> list[str]:
    if len(fragment) < 8:
        return []

    variants = [fragment]
    without_bullet = fragment.removeprefix("- ").strip()
    if without_bullet != fragment:
        variants.append(without_bullet)

    for variant in list(variants):
        without_terminal_punctuation = variant.rstrip(".;:").strip()
        if without_terminal_punctuation != variant:
            variants.append(without_terminal_punctuation)

    deduplicated: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        if len(variant) < 8 or variant in seen:
            continue
        deduplicated.append(variant)
        seen.add(variant)
    return deduplicated


def _line_context_around(source_text: str, start: int, length: int) -> str:
    line_start = source_text.rfind("\n", 0, start)
    if line_start < 0:
        line_start = 0
    else:
        line_start += 1

    line_end = source_text.find("\n", start + length)
    if line_end < 0:
        line_end = len(source_text)

    before = line_start
    for _ in range(2):
        previous = source_text.rfind("\n", 0, max(0, before - 1))
        if previous < 0:
            before = 0
            break
        before = previous + 1

    after = line_end
    for _ in range(2):
        next_newline = source_text.find("\n", after + 1)
        if next_newline < 0:
            after = len(source_text)
            break
        after = next_newline

    return source_text[before:after].strip()
