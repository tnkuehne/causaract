import os
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from causaract.guideline_parsing.models import (
    GuidelineConcept,
    GuidelineExpectedEvent,
    GuidelineMetadata,
    GuidelinePhase,
    GuidelineSummary,
)
from causaract.matching.library import GuidelineLibrary
from causaract.models import EventCategory, GuidelineMatchAssignment


def test_read_phases_includes_stable_phase_indexes(tmp_path: Path) -> None:
    _write_guideline(
        tmp_path / "example.parsed.json",
        phases=[
            _phase("Evaluation"),
            _phase("Treatment"),
            _phase("Follow-up"),
        ],
    )
    library = GuidelineLibrary(tmp_path)

    result = library.read("example", section="phases")

    assert result.phases is not None
    assert [item.phase_index for item in result.phases] == [0, 1, 2]
    assert [item.phase.name for item in result.phases] == [
        "Evaluation",
        "Treatment",
        "Follow-up",
    ]


def test_read_selected_phases_preserves_original_indexes(tmp_path: Path) -> None:
    _write_guideline(
        tmp_path / "example.parsed.json",
        phases=[
            _phase("Evaluation"),
            _phase("Treatment"),
            _phase("Follow-up"),
        ],
    )
    library = GuidelineLibrary(tmp_path)

    result = library.read("example", section="phases", phase_indexes=[2])

    assert result.phases is not None
    assert [item.phase_index for item in result.phases] == [2]
    assert result.phases[0].phase.name == "Follow-up"


def test_guideline_match_assignment_accepts_optional_phase_fields() -> None:
    assignment = GuidelineMatchAssignment(
        event_id="evt_001",
        guideline_id="example",
        phase_index=1,
        phase_name="Treatment",
        reasoning="The event matches the treatment phase.",
    )

    assert assignment.phase_index == 1
    assert assignment.phase_name == "Treatment"


def test_allowed_guideline_ids_restricts_library(tmp_path: Path) -> None:
    _write_guideline(tmp_path / "included.parsed.json", phases=[_phase("Included")])
    _write_guideline(tmp_path / "excluded.parsed.json", phases=[_phase("Excluded")])
    library = GuidelineLibrary(tmp_path, allowed_guideline_ids={"included"})

    result = library.read("included", section="phases")

    assert result.guideline_id == "included"

    try:
        library.read("excluded", section="phases")
    except ValueError as exc:
        assert "Unknown guideline_id 'excluded'" in str(exc)
    else:
        raise AssertionError("Expected excluded guideline to be unavailable")


def _write_guideline(path: Path, *, phases: list[GuidelinePhase]) -> None:
    summary = GuidelineSummary(
        metadata=GuidelineMetadata(
            title="Example Guideline",
            source="Example Society",
            publication_year=2026,
            source_file="example.md",
        ),
        primary_condition=GuidelineConcept(
            text="example condition",
            terminology_code="C0000000",
            terminology_display="Example condition",
        ),
        eligibility_criteria=[],
        phases=phases,
    )
    path.write_text(summary.model_dump_json(indent=2))


def _phase(name: str) -> GuidelinePhase:
    return GuidelinePhase(
        name=name,
        condition=None,
        expected_events=[
            GuidelineExpectedEvent(
                text=f"{name} event",
                category=EventCategory.procedure,
                terminology_code=None,
                terminology_display=None,
            )
        ],
        temporal_ordering=None,
    )
