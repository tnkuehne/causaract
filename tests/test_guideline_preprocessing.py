from __future__ import annotations

import asyncio
import json
from pathlib import Path

from causaract.guideline_parsing.models import SectionAction, SectionClassification
from causaract.guideline_parsing.preprocessing import GuidelinePreprocessor


class StubClassifier:
    async def classify(self, section: object) -> SectionClassification:
        return SectionClassification(action=SectionAction.drop, reason="stub drop")


def test_preprocessor_drops_obvious_boilerplate_and_keeps_recommendations(tmp_path: Path) -> None:
    markdown = """
<!-- page: 1 -->
Check for updates

# Example Guideline

## Authors
Jane Doe

## Recommendations
Recommendation 1.1. Patients with stage III disease should receive CT chest and biopsy.

## References
1. Example citation.
"""

    progress_path = tmp_path / "progress.json"
    result = asyncio.run(
        GuidelinePreprocessor(
            classifier=StubClassifier(),
            progress_path=progress_path,
        ).preprocess_text(markdown)
    )

    assert "Check for updates" not in result.filtered_markdown
    assert "## Authors" not in result.filtered_markdown
    assert "## References" not in result.filtered_markdown
    assert "## Recommendations" in result.filtered_markdown
    assert "Recommendation 1.1." in result.filtered_markdown
    progress = json.loads(progress_path.read_text())
    assert progress["stage"] == "completed"
    assert progress["completed_sections"] == progress["total_sections"]


def test_preprocessor_keeps_ambiguous_sections_without_classifier() -> None:
    markdown = """
# Example Guideline

## Special Considerations
Patients with resectable stage III disease should undergo multidisciplinary review.
"""

    result = asyncio.run(GuidelinePreprocessor(classifier=None).preprocess_text(markdown))

    assert "## Special Considerations" in result.filtered_markdown
