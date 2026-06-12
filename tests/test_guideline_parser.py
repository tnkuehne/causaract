from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest

from causaract.guideline_parsing.models import (
    GuidelineConcept,
    GuidelineExpectedEvent,
    GuidelineMetadata,
    GuidelinePhase,
    GuidelineSummary,
    PreprocessingResult,
    PreprocessingStats,
)
from causaract.guideline_parsing.parser import (
    GuidelineParser,
    SourceQuoteValidationError,
    SourceQuoteValidationIssue,
    validate_source_quotes,
)
from causaract.models import EventCategory
from causaract.terminology import TerminologyLookup


class DummyLookup:
    def search(self, term: str, *, max_results: int = 10) -> list[object]:
        del term, max_results
        return []

    def close(self) -> None:
        return None


class StubPreprocessor:
    async def preprocess_file(self, path: Path) -> PreprocessingResult:
        return PreprocessingResult(
            filtered_markdown=f"filtered:{path.name}",
            sections=[],
            stats=PreprocessingStats(
                original_section_count=1,
                kept_section_count=1,
                dropped_section_count=0,
                original_character_count=10,
                filtered_character_count=10,
            ),
        )


def test_build_prompt_includes_source_file_and_markdown() -> None:
    prompt = GuidelineParser._build_prompt(
        text="## Recommendations\nExample",
        source_path=Path("/tmp/example.md"),
    )

    assert "Source file: /tmp/example.md" in prompt
    assert "Guideline markdown:" in prompt
    assert "## Recommendations" in prompt


async def _fake_run(prompt: str, *, deps: TerminologyLookup) -> GuidelineSummary:
    assert "Source file: /tmp/example.md" in prompt
    assert "filtered guideline text" in prompt
    assert deps is not None

    return GuidelineSummary(
        metadata=GuidelineMetadata(
            title="Example Guideline",
            source="Example Society",
            publication_year=2025,
            source_file="/tmp/example.md",
        ),
        primary_condition=GuidelineConcept(
            text="Example condition",
            terminology_code="C0000000",
            terminology_display="Example condition",
        ),
        eligibility_criteria=[],
        phases=[],
    )


def test_parse_text_uses_agent_and_returns_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))
    monkeypatch.setattr(
        parser,
        "_run_agent",
        lambda prompt: _fake_run(prompt, deps=cast(TerminologyLookup, DummyLookup())),
    )
    result = asyncio.run(
        parser.parse_text("filtered guideline text", source_path=Path("/tmp/example.md"))
    )

    assert result.metadata.title == "Example Guideline"
    assert result.metadata.source_file == "/tmp/example.md"


def test_parse_text_can_record_original_source_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))

    async def fake_run(prompt: str) -> GuidelineSummary:
        assert "Source file: /tmp/example.filtered.md" in prompt
        assert "filtered guideline text" in prompt
        return GuidelineSummary(
            metadata=GuidelineMetadata(
                title="Example Guideline",
                source="Example Society",
                publication_year=2025,
                source_file="/tmp/example.filtered.md",
            ),
            primary_condition=GuidelineConcept(
                text="Example condition",
                terminology_code="C0000000",
                terminology_display="Example condition",
            ),
            eligibility_criteria=[],
            phases=[],
        )

    monkeypatch.setattr(parser, "_run_agent", fake_run)

    result = asyncio.run(
        parser.parse_text(
            "filtered guideline text",
            source_path=Path("/tmp/example.filtered.md"),
            metadata_source_path=Path("/tmp/example.md"),
        )
    )

    assert result.metadata.source_file == "/tmp/example.md"


def test_parse_file_runs_preprocessing_before_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))
    monkeypatch.setattr(parser, "_preprocessor", StubPreprocessor())

    captured: dict[str, object] = {}

    async def fake_parse_text(
        text: str,
        *,
        source_path: Path,
        metadata_source_path: Path | None = None,
    ) -> GuidelineSummary:
        captured["text"] = text
        captured["source_path"] = source_path
        captured["metadata_source_path"] = metadata_source_path
        return GuidelineSummary(
            metadata=GuidelineMetadata(
                title="Parsed",
                source=None,
                publication_year=None,
                source_file=str(source_path),
            ),
            primary_condition=GuidelineConcept(
                text="Example condition",
                terminology_code="C0000000",
                terminology_display="Example condition",
            ),
            eligibility_criteria=[],
            phases=[],
        )

    monkeypatch.setattr(parser, "parse_text", fake_parse_text)
    path = tmp_path / "guideline.md"
    path.write_text("raw markdown")

    result = asyncio.run(parser.parse_file(path))

    assert captured["text"] == "filtered:guideline.md"
    assert captured["source_path"] == path
    assert captured["metadata_source_path"] is None
    assert result.metadata.title == "Parsed"


def test_parse_filtered_file_skips_preprocessing(tmp_path: Path) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))
    path = tmp_path / "guideline.filtered.md"
    path.write_text("filtered guideline text")

    captured: dict[str, object] = {}

    async def fake_parse_text(
        text: str,
        *,
        source_path: Path,
        metadata_source_path: Path | None = None,
    ) -> GuidelineSummary:
        captured["text"] = text
        captured["source_path"] = source_path
        captured["metadata_source_path"] = metadata_source_path
        return GuidelineSummary(
            metadata=GuidelineMetadata(
                title="Parsed Filtered",
                source=None,
                publication_year=None,
                source_file=str(source_path),
            ),
            primary_condition=GuidelineConcept(
                text="Example condition",
                terminology_code="C0000000",
                terminology_display="Example condition",
            ),
            eligibility_criteria=[],
            phases=[],
        )

    parser.parse_text = fake_parse_text  # ty: ignore[invalid-assignment]
    result = asyncio.run(parser.parse_filtered_file(path))

    assert captured["text"] == "filtered guideline text"
    assert captured["source_path"] == path
    assert captured["metadata_source_path"] is None
    assert result.metadata.title == "Parsed Filtered"


def test_parse_filtered_file_can_record_original_source_path(tmp_path: Path) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))
    filtered_path = tmp_path / "guideline.filtered.md"
    filtered_path.write_text("filtered guideline text")
    original_path = tmp_path / "guideline.md"

    captured: dict[str, object] = {}

    async def fake_parse_text(
        text: str,
        *,
        source_path: Path,
        metadata_source_path: Path | None = None,
    ) -> GuidelineSummary:
        captured["text"] = text
        captured["source_path"] = source_path
        captured["metadata_source_path"] = metadata_source_path
        return GuidelineSummary(
            metadata=GuidelineMetadata(
                title="Parsed Filtered",
                source=None,
                publication_year=None,
                source_file=str(metadata_source_path or source_path),
            ),
            primary_condition=GuidelineConcept(
                text="Example condition",
                terminology_code="C0000000",
                terminology_display="Example condition",
            ),
            eligibility_criteria=[],
            phases=[],
        )

    parser.parse_text = fake_parse_text  # ty: ignore[invalid-assignment]
    result = asyncio.run(
        parser.parse_filtered_file(filtered_path, metadata_source_path=original_path)
    )

    assert captured["text"] == "filtered guideline text"
    assert captured["source_path"] == filtered_path
    assert captured["metadata_source_path"] == original_path
    assert result.metadata.source_file == str(original_path)


def test_validate_source_quotes_requires_exact_phase_and_event_quotes() -> None:
    summary = _summary_with_phase(
        phase_quotes=["exact phase quote"],
        event_quotes=["missing event quote"],
    )

    errors = validate_source_quotes("text with exact phase quote only", summary)

    assert errors == [
        (
            "phases[0].expected_events[0] 'Expected event': source_quotes[0] does not "
            "match the provided guideline markdown, ignoring capitalization only: "
            "'missing event quote'"
        )
    ]


def test_validate_source_quotes_requires_non_empty_quotes() -> None:
    summary = _summary_with_phase(phase_quotes=[], event_quotes=[])

    errors = validate_source_quotes("source text", summary)

    assert errors == [
        "phases[0] 'Phase': source_quotes must contain at least one exact quote.",
        (
            "phases[0].expected_events[0] 'Expected event': source_quotes must contain at "
            "least one exact quote."
        ),
    ]


def test_parse_text_accepts_case_only_quote_differences_without_rewriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))

    async def fake_run(prompt: str) -> GuidelineSummary:
        del prompt
        return _summary_with_phase(
            phase_quotes=["Exact phase quote"],
            event_quotes=["Exact event quote"],
        )

    monkeypatch.setattr(parser, "_run_agent", fake_run)

    result = asyncio.run(
        parser.parse_text(
            "exact phase quote and exact event quote",
            source_path=Path("/tmp/example.md"),
        )
    )

    assert result.phases[0].source_quotes == ["Exact phase quote"]
    assert result.phases[0].expected_events[0].source_quotes == ["Exact event quote"]


def test_parse_text_repairs_quotes_without_rerunning_full_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))
    calls: list[str] = []
    repair_calls: list[list[str]] = []

    async def fake_run(prompt: str) -> GuidelineSummary:
        calls.append(prompt)
        return _summary_with_phase(
            phase_quotes=["exact phase quote"],
            event_quotes=["wrong quote"],
        )

    async def fake_repair(
        source_text: str,
        summary: GuidelineSummary,
        issues: list[SourceQuoteValidationIssue],
        source_path: Path,
        attempt: int,
    ) -> GuidelineSummary:
        del source_text, summary
        assert source_path == Path("/tmp/example.md")
        assert attempt == 1
        issue_messages = [issue.message for issue in issues]
        repair_calls.append(issue_messages)
        assert any("wrong quote" in message for message in issue_messages)
        return _summary_with_phase(
            phase_quotes=["exact phase quote"],
            event_quotes=["exact event quote"],
        )

    monkeypatch.setattr(parser, "_run_agent", fake_run)
    monkeypatch.setattr(parser, "_repair_source_quotes", fake_repair)

    result = asyncio.run(
        parser.parse_text(
            "exact phase quote and exact event quote",
            source_path=Path("/tmp/example.md"),
        )
    )

    assert len(calls) == 1
    assert len(repair_calls) == 1
    assert result.phases[0].expected_events[0].source_quotes == ["exact event quote"]


def test_parse_text_raises_after_repeated_invalid_source_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = GuidelineParser(cast(TerminologyLookup, DummyLookup()))

    async def fake_run(prompt: str) -> GuidelineSummary:
        del prompt
        return _summary_with_phase(phase_quotes=["missing"], event_quotes=["also missing"])

    async def fake_repair(
        source_text: str,
        summary: GuidelineSummary,
        issues: list[SourceQuoteValidationIssue],
        source_path: Path,
        attempt: int,
    ) -> GuidelineSummary:
        del source_text, summary, issues, source_path, attempt
        return _summary_with_phase(phase_quotes=["missing"], event_quotes=["also missing"])

    monkeypatch.setattr(parser, "_run_agent", fake_run)
    monkeypatch.setattr(parser, "_repair_source_quotes", fake_repair)

    with pytest.raises(SourceQuoteValidationError):
        asyncio.run(parser.parse_text("source text", source_path=Path("/tmp/example.md")))


def _summary_with_phase(
    *,
    phase_quotes: list[str],
    event_quotes: list[str],
) -> GuidelineSummary:
    return GuidelineSummary(
        metadata=GuidelineMetadata(
            title="Example Guideline",
            source=None,
            publication_year=None,
            source_file=None,
        ),
        primary_condition=GuidelineConcept(
            text="Example condition",
            terminology_code=None,
            terminology_display=None,
        ),
        eligibility_criteria=[],
        phases=[
            GuidelinePhase(
                name="Phase",
                condition=None,
                expected_events=[
                    GuidelineExpectedEvent(
                        text="Expected event",
                        category=EventCategory.procedure,
                        terminology_code=None,
                        terminology_display=None,
                        source_quotes=event_quotes,
                    )
                ],
                temporal_ordering=None,
                source_quotes=phase_quotes,
            )
        ],
    )
