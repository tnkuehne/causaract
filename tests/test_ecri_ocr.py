"""Tests for the ECRI batch OCR pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from causaract.ecri_ocr import (
    PageMarkdown,
    assemble_markdown,
    load_bucket_map,
    parse_batch_output_lines,
    plan_targets,
    select_bucket_paths,
)


def test_load_bucket_map_and_select_requested_buckets(tmp_path: Path) -> None:
    """Bucket loading resolves relative paths and selects only requested buckets."""
    bucket_file = tmp_path / "data" / "ecri-rough-pools.yaml"
    bucket_file.parent.mkdir(parents=True)
    pdf_root = tmp_path / "data" / "ECRI"
    pdf_root.mkdir(parents=True)
    (pdf_root / "alpha.pdf").write_bytes(b"%PDF-alpha")
    (pdf_root / "beta.pdf").write_bytes(b"%PDF-beta")
    bucket_file.write_text(
        'diabetes:\n  - "data/ECRI/alpha.pdf"\nlung_cancer:\n  - "data/ECRI/beta.pdf"\n'
    )

    bucket_map = load_bucket_map(bucket_file)
    selected = select_bucket_paths(bucket_map, ["diabetes"])

    assert selected == {"diabetes": [(pdf_root / "alpha.pdf").resolve()]}


def test_assemble_markdown_preserves_page_boundaries() -> None:
    """Page markers should make PDF boundaries explicit in the markdown output."""
    markdown = assemble_markdown(
        [
            PageMarkdown(index=0, markdown="# First page"),
            PageMarkdown(index=1, markdown="Second page text"),
        ]
    )

    assert markdown == "<!-- page: 1 -->\n# First page\n\n<!-- page: 2 -->\nSecond page text\n"


def test_plan_targets_flattens_output_and_handles_collisions(tmp_path: Path) -> None:
    """Planned outputs should be flat under the output root and collision-safe."""
    pdf_a = tmp_path / "a" / "Guideline.pdf"
    pdf_b = tmp_path / "b" / "Guideline.pdf"
    pdf_a.parent.mkdir(parents=True)
    pdf_b.parent.mkdir(parents=True)
    pdf_a.write_bytes(b"%PDF-a")
    pdf_b.write_bytes(b"%PDF-b")

    targets = plan_targets(
        {"diabetes": [pdf_a], "lung_cancer": [pdf_b]},
        output_root=tmp_path / "out",
        max_documents=None,
    )

    assert len(targets) == 2
    assert targets[0].markdown_path.parent == tmp_path / "out"
    assert targets[1].markdown_path.parent == tmp_path / "out"
    assert targets[0].markdown_path != targets[1].markdown_path


def test_parse_batch_output_lines_handles_success_and_error() -> None:
    """Batch JSONL should parse OCR bodies and surfaced request errors."""
    lines = [
        json.dumps(
            {
                "custom_id": "doc-a",
                "response": {
                    "status_code": 200,
                    "body": {
                        "model": "mistral-ocr-latest",
                        "usage_info": {"pages_processed": 2},
                        "pages": [
                            {"index": 0, "markdown": "# Title"},
                            {"index": 1, "markdown": "Next page"},
                        ],
                    },
                },
            }
        ),
        json.dumps(
            {
                "custom_id": "doc-b",
                "response": {
                    "status_code": 429,
                    "body": {"message": "rate limited"},
                },
            }
        ),
    ]

    parsed = parse_batch_output_lines(lines)

    assert parsed["doc-a"].document.pages[0].markdown == "# Title"
    assert parsed["doc-a"].document.usage_info == {"pages_processed": 2}
    assert parsed["doc-b"].error == "rate limited"
