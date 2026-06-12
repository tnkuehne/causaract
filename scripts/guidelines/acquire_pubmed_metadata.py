"""Acquire PubMed/MEDLINE metadata for raw guideline PDF candidates."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from causaract.guideline_metadata.models import MetadataAcquisitionStatus, PubMedResolution
from causaract.guideline_metadata.pubmed import (
    PubMedClient,
    candidate_from_pdf,
    resolve_candidate,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve raw guideline PDFs to PubMed metadata and MeSH headings.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/ECRI"),
        help="Directory containing raw guideline PDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/guidelines/pubmed_metadata"),
        help="Directory for one JSON metadata evidence file per guideline candidate.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/guidelines/pubmed_metadata_summary.json"),
        help="Path for aggregate acquisition summary JSON.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of candidates to process.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-query PubMed even if a candidate output file already exists.",
    )
    parser.add_argument(
        "--reuse-output-dir",
        type=Path,
        help=(
            "Reuse previously acquired metadata JSON files by rewriting them under "
            "the current candidate ID scheme before querying PubMed."
        ),
    )
    parser.add_argument(
        "--retmax",
        type=int,
        default=10,
        help="Maximum PubMed hits to inspect per search attempt.",
    )
    parser.add_argument(
        "--pdf-doi-pages",
        type=int,
        default=2,
        help=(
            "Extract DOI candidates from the first N PDF pages before title search. "
            "Use 0 to disable."
        ),
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(args.input_dir.glob("*.pdf"))
    if args.limit is not None:
        pdf_paths = pdf_paths[: args.limit]

    reused = 0
    if args.reuse_output_dir is not None:
        reused = reuse_existing_outputs(
            source_dir=args.reuse_output_dir,
            output_dir=args.output_dir,
            input_dir=args.input_dir,
            refresh=args.refresh,
        )

    client = PubMedClient(
        email=os.environ.get("NCBI_EMAIL"),
        api_key=os.environ.get("NCBI_API_KEY"),
    )
    status_counts: Counter[str] = Counter()
    processed = 0
    skipped = 0

    for pdf_path in tqdm(pdf_paths, desc="Acquiring PubMed metadata", unit="guideline"):
        doi_query = extract_pdf_doi(pdf_path, pages=args.pdf_doi_pages)
        candidate = candidate_from_pdf(pdf_path, doi_query=doi_query)
        output_path = args.output_dir / f"{candidate.candidate_id}.pubmed.json"
        if output_path.exists() and not args.refresh:
            skipped += 1
            existing = json.loads(output_path.read_text())
            status_counts[str(existing.get("status", "unknown"))] += 1
            continue

        resolution = resolve_candidate(candidate, client, retmax=args.retmax)
        output_path.write_text(resolution.model_dump_json(indent=2))
        status_counts[resolution.status.value] += 1
        processed += 1
        selected_pmid = resolution.selected_article.pmid if resolution.selected_article else None
        tqdm.write(
            f"{candidate.candidate_id}: {resolution.status.value}" + _selected_suffix(selected_pmid)
        )

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "candidate_count": len(pdf_paths),
        "processed_count": processed,
        "skipped_existing_count": skipped,
        "reused_existing_count": reused,
        "status_counts": {
            status.value: status_counts.get(status.value, 0) for status in MetadataAcquisitionStatus
        },
        "unknown_status_count": status_counts.get("unknown", 0),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    tqdm.write(json.dumps(summary, indent=2))


def _selected_suffix(pmid: str | None) -> str:
    if pmid is None:
        return ""
    return f" PMID={pmid}"


def extract_pdf_doi(path: Path, *, pages: int) -> str | None:
    if pages <= 0:
        return None
    try:
        result = subprocess.run(
            ["pdftotext", "-f", "1", "-l", str(pages), "-layout", str(path), "-"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return first_doi(result.stdout)


def first_doi(text: str) -> str | None:
    text = normalize_doi_text(text)
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, flags=re.IGNORECASE)
    if match is None:
        return None
    return match.group(0).rstrip(".,;:)").strip()


def normalize_doi_text(text: str) -> str:
    normalized = re.sub(r"doi\.\s+org/", "doi.org/", text, flags=re.IGNORECASE)
    return re.sub(
        r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+\.)\s+(\d[-._;()/:A-Z0-9]*)",
        r"\1\2",
        normalized,
        flags=re.IGNORECASE,
    )


def reuse_existing_outputs(
    *,
    source_dir: Path,
    output_dir: Path,
    input_dir: Path,
    refresh: bool,
) -> int:
    reused = 0
    for source_path in sorted(source_dir.glob("*.pubmed.json")):
        resolution = PubMedResolution.model_validate_json(source_path.read_text())
        original_filename = resolution.candidate.original_filename
        pdf_path = input_dir / original_filename
        if not pdf_path.exists():
            continue

        candidate = candidate_from_pdf(
            pdf_path,
            doi_query=resolution.candidate.doi_query,
        )
        output_path = output_dir / f"{candidate.candidate_id}.pubmed.json"
        if output_path.exists() and not refresh:
            continue

        migrated = resolution.model_copy(update={"candidate": candidate})
        output_path.write_text(migrated.model_dump_json(indent=2))
        reused += 1
    return reused


if __name__ == "__main__":
    main()
