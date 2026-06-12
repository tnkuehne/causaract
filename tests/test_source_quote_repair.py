import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from causaract.guideline_parsing.models import (
    GuidelineConcept,
    GuidelineExpectedEvent,
    GuidelineMetadata,
    GuidelinePhase,
    GuidelineSummary,
)
from causaract.guideline_parsing.source_quote_repair import (
    ExpectedEventSourceQuotePatch,
    GuidelineSourceQuotePatch,
    PhaseSourceQuotePatch,
    apply_source_quote_patch,
)
from causaract.models import EventCategory


def test_apply_source_quote_patch_updates_only_quote_fields() -> None:
    summary = _summary_with_phase(
        phase_quotes=["old phase quote"],
        event_quotes=["old event quote"],
    )
    patch = GuidelineSourceQuotePatch(
        phases=[
            PhaseSourceQuotePatch(
                phase_index=0,
                source_quotes=["new phase quote"],
                expected_events=[
                    ExpectedEventSourceQuotePatch(
                        event_index=0,
                        source_quotes=["new event quote"],
                    )
                ],
            )
        ]
    )

    patched = apply_source_quote_patch(summary, patch)

    assert patched.phases[0].name == summary.phases[0].name
    assert patched.phases[0].source_quotes == ["new phase quote"]
    assert patched.phases[0].expected_events[0].text == summary.phases[0].expected_events[0].text
    assert patched.phases[0].expected_events[0].source_quotes == ["new event quote"]
    assert summary.phases[0].source_quotes == ["old phase quote"]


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
