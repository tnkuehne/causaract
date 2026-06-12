"""Batch OCR pipeline for converting ECRI guideline PDFs to markdown."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import yaml

DEFAULT_BUCKET_FILE = Path("data/ecri-rough-pools.yaml")
DEFAULT_OUTPUT_ROOT = Path("data/guidelines/ECRI")
DEFAULT_STATE_FILE = DEFAULT_OUTPUT_ROOT / "_state" / "ecri-ocr-batch-state.json"
DEFAULT_MODEL = "mistral-ocr-latest"
TERMINAL_JOB_STATUSES = {
    "SUCCESS",
    "FAILED",
    "TIMEOUT_EXCEEDED",
    "CANCELLATION_REQUESTED",
    "CANCELLED",
}


class FilesApi(Protocol):
    """Subset of the Mistral files API used by this module."""

    def upload(self, *, file: Mapping[str, object], purpose: str) -> Any:
        """Upload a file to Mistral."""

    def download(self, *, file_id: str) -> Any:
        """Download a file previously produced by Mistral."""


class BatchJobsApi(Protocol):
    """Subset of the Mistral batch jobs API used by this module."""

    def create(
        self,
        *,
        input_files: list[str],
        model: str,
        endpoint: str,
        metadata: Mapping[str, str] | None = None,
    ) -> Any:
        """Create a new batch job."""

    def get(self, *, job_id: str) -> Any:
        """Fetch one batch job."""


class BatchApi(Protocol):
    """Typed view over the Mistral batch API."""

    jobs: BatchJobsApi


class MistralClientProtocol(Protocol):
    """Typed view over the subset of the Mistral SDK used here."""

    files: FilesApi
    batch: BatchApi


@dataclass(slots=True, frozen=True)
class PageMarkdown:
    """Markdown extracted from a single OCR page."""

    index: int
    markdown: str


@dataclass(slots=True, frozen=True)
class OcrDocument:
    """Normalized OCR output used for markdown materialization."""

    pages: tuple[PageMarkdown, ...]
    model: str
    usage_info: dict[str, Any]


@dataclass(slots=True, frozen=True)
class ConversionTarget:
    """One PDF scheduled for OCR conversion."""

    source_pdf: Path
    markdown_path: Path
    custom_id: str


@dataclass(slots=True)
class DocumentRecord:
    """Persistent document-level state."""

    source_pdf: str
    markdown_output: str
    custom_id: str
    status: str
    updated_at: str
    batch_job_id: str | None = None
    upload_file_id: str | None = None
    error: str | None = None


@dataclass(slots=True)
class BatchJobRecord:
    """Persistent batch-job state."""

    job_id: str
    status: str
    model: str
    request_count: int
    submitted_at: str
    updated_at: str
    output_file_id: str | None = None
    error_file_id: str | None = None
    selected_buckets: tuple[str, ...] = ()


@dataclass(slots=True)
class PipelineState:
    """Persisted OCR batch state."""

    created_at: str
    updated_at: str
    active_job_id: str | None = None
    jobs: dict[str, BatchJobRecord] = field(default_factory=dict)
    documents: dict[str, DocumentRecord] = field(default_factory=dict)

    @classmethod
    def create(cls) -> PipelineState:
        """Build an empty pipeline state."""
        now = utc_now()
        return cls(created_at=now, updated_at=now)


@dataclass(slots=True, frozen=True)
class PipelineConfig:
    """Runtime configuration for the batch OCR pipeline."""

    bucket_file: Path
    output_root: Path
    state_file: Path
    selected_buckets: tuple[str, ...]
    poll_interval_seconds: float
    model: str = DEFAULT_MODEL
    overwrite: bool = False
    include_page_markers: bool = True
    max_documents: int | None = None
    wait: bool = False
    collect_only: bool = False
    active_job_id: str | None = None


@dataclass(slots=True, frozen=True)
class SubmissionSummary:
    """Result of submitting a batch job."""

    job_id: str
    planned: int
    skipped_existing: int


@dataclass(slots=True, frozen=True)
class CollectionSummary:
    """Result of materializing a completed batch job."""

    job_id: str
    status: str
    converted: int
    failed: int


class BucketSelectionError(ValueError):
    """Raised when the requested buckets are missing or malformed."""


class BatchOutputError(RuntimeError):
    """Raised when batch output cannot be parsed safely."""


class MistralBatchOcrService:
    """Adapter around the Mistral SDK for submitting and collecting OCR batches."""

    def __init__(self, client: MistralClientProtocol, *, model: str = DEFAULT_MODEL) -> None:
        self._client = client
        self._model = model

    @classmethod
    def from_env(cls, *, model: str = DEFAULT_MODEL) -> MistralBatchOcrService:
        """Create the service from `MISTRAL_API_KEY`."""
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set.")

        try:
            from mistralai import Mistral
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The `mistralai` package is not installed. Run `uv sync` first."
            ) from exc

        client = cast(MistralClientProtocol, Mistral(api_key=api_key))
        return cls(client, model=model)

    def upload_pdf_and_prepare_request(
        self, target: ConversionTarget
    ) -> tuple[str | None, dict[str, object]]:
        """Construct one inline batch request with an embedded PDF data URL."""
        pdf_base64 = base64.b64encode(target.source_pdf.read_bytes()).decode("ascii")
        request: dict[str, object] = {
            "custom_id": target.custom_id,
            "body": {
                "document": {
                    "type": "document_url",
                    "document_url": f"data:application/pdf;base64,{pdf_base64}",
                },
                "include_image_base64": False,
            },
        }
        return None, request

    def upload_batch_input(
        self,
        requests: Sequence[Mapping[str, object]],
        *,
        file_name: str,
    ) -> str:
        """Upload a JSONL batch input file and return its file id."""
        jsonl = "\n".join(json.dumps(request) for request in requests) + "\n"
        upload_response = self._client.files.upload(
            file={"file_name": file_name, "content": jsonl.encode("utf-8")},
            purpose="batch",
        )
        return str(upload_response.id)

    def create_job(
        self, *, input_file_id: str, metadata: Mapping[str, str] | None = None
    ) -> BatchJobRecord:
        """Submit one OCR batch job."""
        job = self._client.batch.jobs.create(
            input_files=[input_file_id],
            model=self._model,
            endpoint="/v1/ocr",
            metadata=metadata,
        )
        now = utc_now()
        return BatchJobRecord(
            job_id=str(job.id),
            status=str(job.status),
            model=self._model,
            request_count=int(getattr(job, "total_requests", 0) or 0),
            submitted_at=now,
            updated_at=now,
            output_file_id=optional_str(getattr(job, "output_file", None)),
            error_file_id=optional_str(getattr(job, "error_file", None)),
        )

    def get_job(self, job_id: str) -> BatchJobRecord:
        """Fetch a batch job and normalize its fields."""
        job = self._client.batch.jobs.get(job_id=job_id)
        return BatchJobRecord(
            job_id=str(job.id),
            status=str(job.status),
            model=str(getattr(job, "model", self._model)),
            request_count=int(getattr(job, "total_requests", 0) or 0),
            submitted_at=str(getattr(job, "created_at", utc_now())),
            updated_at=utc_now(),
            output_file_id=optional_str(getattr(job, "output_file", None)),
            error_file_id=optional_str(getattr(job, "error_file", None)),
        )

    def download_output_lines(self, file_id: str) -> list[str]:
        """Download a batch output file as JSONL lines."""
        stream = self._client.files.download(file_id=file_id)
        content = stream.read()
        if isinstance(content, bytes):
            text = content.decode("utf-8")
        else:
            text = str(content)
        return [line for line in text.splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the OCR pipeline."""
    parser = argparse.ArgumentParser(description="Causaract command-line tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ocr_parser = subparsers.add_parser(
        "ocr-ecri",
        help="Submit or collect Mistral Batch OCR jobs for ECRI PDFs.",
    )
    ocr_parser.add_argument(
        "--bucket-file",
        type=Path,
        default=DEFAULT_BUCKET_FILE,
        help="YAML file containing ECRI bucket definitions.",
    )
    ocr_parser.add_argument(
        "--bucket",
        dest="buckets",
        action="append",
        help="Bucket name to include. Repeat for multiple buckets.",
    )
    ocr_parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory where markdown outputs should be written.",
    )
    ocr_parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help="Path to the batch OCR state file.",
    )
    ocr_parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=30.0,
        help="Polling interval when waiting for a batch job.",
    )
    ocr_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Mistral OCR model identifier.",
    )
    ocr_parser.add_argument(
        "--max-documents",
        type=int,
        default=None,
        help="Optional cap on the number of PDFs to include in a batch.",
    )
    ocr_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Include PDFs even if the markdown output already exists.",
    )
    ocr_parser.add_argument(
        "--no-page-markers",
        action="store_true",
        help="Disable HTML comments that mark original PDF page boundaries.",
    )
    ocr_parser.add_argument(
        "--wait",
        action="store_true",
        help="Poll until the batch finishes and then materialize markdown outputs.",
    )
    ocr_parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Collect an existing batch job instead of submitting a new one.",
    )
    ocr_parser.add_argument(
        "--job-id",
        default=None,
        help="Explicit batch job id to collect. Defaults to the active job in state.",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Run the OCR CLI and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "ocr-ecri":
        parser.error(f"Unsupported command: {args.command}")

    if not args.collect_only and not args.buckets:
        parser.error("At least one `--bucket` is required unless `--collect-only` is used.")

    config = PipelineConfig(
        bucket_file=args.bucket_file,
        output_root=args.output_root,
        state_file=args.state_file,
        selected_buckets=tuple(args.buckets or ()),
        poll_interval_seconds=args.poll_interval_seconds,
        model=args.model,
        overwrite=args.overwrite,
        include_page_markers=not args.no_page_markers,
        max_documents=args.max_documents,
        wait=args.wait,
        collect_only=args.collect_only,
        active_job_id=args.job_id,
    )
    service = MistralBatchOcrService.from_env(model=config.model)

    if config.collect_only:
        collection = collect_existing_batch(config, service=service)
        print(
            json.dumps(
                {
                    "job_id": collection.job_id,
                    "status": collection.status,
                    "converted": collection.converted,
                    "failed": collection.failed,
                    "output_root": str(config.output_root),
                },
                indent=2,
            )
        )
        return 0 if collection.status == "SUCCESS" and collection.failed == 0 else 1

    submission = submit_batch(config, service=service)
    payload: dict[str, object] = {
        "job_id": submission.job_id,
        "planned": submission.planned,
        "skipped_existing": submission.skipped_existing,
        "output_root": str(config.output_root),
        "state_file": str(config.state_file),
    }

    if config.wait:
        collection = wait_for_and_collect_batch(
            config,
            service=service,
            job_id=submission.job_id,
        )
        payload["status"] = collection.status
        payload["converted"] = collection.converted
        payload["failed"] = collection.failed

    print(json.dumps(payload, indent=2))
    return 0


def submit_batch(config: PipelineConfig, *, service: MistralBatchOcrService) -> SubmissionSummary:
    """Upload PDFs, submit an inline OCR batch, and persist state."""
    state = load_state(config.state_file)
    bucket_map = load_bucket_map(config.bucket_file)
    selected = select_bucket_paths(bucket_map, config.selected_buckets)
    targets = plan_targets(
        selected, output_root=config.output_root, max_documents=config.max_documents
    )

    requests: list[dict[str, object]] = []
    skipped_existing = 0
    active_targets: list[ConversionTarget] = []

    for target in targets:
        if not config.overwrite and target.markdown_path.exists():
            skipped_existing += 1
            state.documents[str(target.source_pdf)] = DocumentRecord(
                source_pdf=str(target.source_pdf),
                markdown_output=str(target.markdown_path),
                custom_id=target.custom_id,
                status="skipped_existing",
                updated_at=utc_now(),
            )
            continue

        upload_file_id, request = service.upload_pdf_and_prepare_request(target)
        state.documents[str(target.source_pdf)] = DocumentRecord(
            source_pdf=str(target.source_pdf),
            markdown_output=str(target.markdown_path),
            custom_id=target.custom_id,
            status="uploaded",
            updated_at=utc_now(),
            upload_file_id=upload_file_id,
        )
        requests.append(request)
        active_targets.append(target)
        save_state(config.state_file, state)

    if not requests:
        raise RuntimeError("No PDFs were queued for batch submission.")

    input_file_id = service.upload_batch_input(
        requests,
        file_name=f"ecri-ocr-batch-{int(time.time())}.jsonl",
    )
    job_record = service.create_job(
        input_file_id=input_file_id,
        metadata={"source": "causaract", "kind": "ecri-ocr"},
    )
    job_record.selected_buckets = config.selected_buckets
    state.jobs[job_record.job_id] = job_record
    state.active_job_id = job_record.job_id

    for target in active_targets:
        source_key = str(target.source_pdf)
        record = state.documents[source_key]
        record.status = "submitted"
        record.batch_job_id = job_record.job_id
        record.updated_at = utc_now()

    save_state(config.state_file, state)
    return SubmissionSummary(
        job_id=job_record.job_id,
        planned=len(active_targets),
        skipped_existing=skipped_existing,
    )


def collect_existing_batch(
    config: PipelineConfig, *, service: MistralBatchOcrService
) -> CollectionSummary:
    """Collect the active or requested batch job from state."""
    state = load_state(config.state_file)
    job_id = config.active_job_id or state.active_job_id
    if job_id is None:
        raise RuntimeError("No active batch job found in state. Pass `--job-id` explicitly.")
    return collect_batch(config, service=service, job_id=job_id)


def wait_for_and_collect_batch(
    config: PipelineConfig,
    *,
    service: MistralBatchOcrService,
    job_id: str,
) -> CollectionSummary:
    """Poll a batch job until it reaches a terminal state, then collect it."""
    while True:
        job = service.get_job(job_id)
        state = load_state(config.state_file)
        previous = state.jobs.get(job_id)
        if previous is None:
            state.jobs[job_id] = job
        else:
            previous.status = job.status
            previous.updated_at = job.updated_at
            previous.output_file_id = job.output_file_id
            previous.error_file_id = job.error_file_id
        save_state(config.state_file, state)

        if job.status in TERMINAL_JOB_STATUSES:
            break
        time.sleep(config.poll_interval_seconds)

    return collect_batch(config, service=service, job_id=job_id)


def collect_batch(
    config: PipelineConfig,
    *,
    service: MistralBatchOcrService,
    job_id: str,
) -> CollectionSummary:
    """Download one finished batch output file and materialize markdown files."""
    state = load_state(config.state_file)
    job = service.get_job(job_id)
    state.jobs[job_id] = merge_job_record(state.jobs.get(job_id), job)
    save_state(config.state_file, state)

    if job.status != "SUCCESS":
        return CollectionSummary(job_id=job_id, status=job.status, converted=0, failed=0)

    target_by_custom_id = {
        record.custom_id: record
        for record in state.documents.values()
        if record.batch_job_id == job_id
    }

    results: dict[str, ParsedBatchResult] = {}
    if job.output_file_id is not None:
        output_lines = service.download_output_lines(job.output_file_id)
        results.update(parse_batch_output_lines(output_lines))
    if job.error_file_id is not None:
        error_lines = service.download_output_lines(job.error_file_id)
        results.update(parse_batch_output_lines(error_lines))
    if not results:
        raise BatchOutputError(
            f"Batch job `{job_id}` succeeded but returned neither output nor error records."
        )

    converted = 0
    failed = 0
    for custom_id, result in results.items():
        record = target_by_custom_id.get(custom_id)
        if record is None:
            continue

        if result.error is not None:
            record.status = "failed"
            record.updated_at = utc_now()
            record.error = result.error
            failed += 1
            continue

        markdown_path = Path(record.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_text = assemble_markdown(
            result.document.pages,
            include_page_markers=config.include_page_markers,
        )
        markdown_path.write_text(markdown_text)
        record.status = "converted"
        record.updated_at = utc_now()
        record.error = None
        converted += 1

    state.active_job_id = None
    save_state(config.state_file, state)
    return CollectionSummary(job_id=job_id, status=job.status, converted=converted, failed=failed)


@dataclass(slots=True, frozen=True)
class ParsedBatchResult:
    """Parsed result for one batch request."""

    custom_id: str
    document: OcrDocument
    error: str | None = None


def parse_batch_output_lines(lines: Sequence[str]) -> dict[str, ParsedBatchResult]:
    """Parse the Mistral batch output JSONL into OCR documents keyed by `custom_id`."""
    parsed: dict[str, ParsedBatchResult] = {}
    for line in lines:
        payload = json.loads(line)
        custom_id = str(payload.get("custom_id", ""))
        if not custom_id:
            raise BatchOutputError("Batch output line is missing `custom_id`.")

        error = extract_batch_error(payload)
        if error is not None:
            parsed[custom_id] = ParsedBatchResult(
                custom_id=custom_id,
                document=OcrDocument(pages=(), model=DEFAULT_MODEL, usage_info={}),
                error=error,
            )
            continue

        body = extract_batch_body(payload)
        pages_data = body.get("pages")
        if not isinstance(pages_data, list):
            raise BatchOutputError(f"Batch output for `{custom_id}` does not contain pages.")
        pages: list[PageMarkdown] = []
        for page in pages_data:
            page_dict = as_str_object_dict(page)
            if page_dict is None:
                continue
            index_obj = page_dict.get("index")
            markdown_obj = page_dict.get("markdown")
            if not isinstance(markdown_obj, str):
                continue
            if isinstance(index_obj, int):
                page_index = index_obj
            elif isinstance(index_obj, str):
                page_index = int(index_obj)
            else:
                continue
            pages.append(PageMarkdown(index=page_index, markdown=markdown_obj))
        parsed[custom_id] = ParsedBatchResult(
            custom_id=custom_id,
            document=OcrDocument(
                pages=tuple(pages),
                model=str(body.get("model", DEFAULT_MODEL)),
                usage_info=normalize_json_object(body.get("usage_info", {})),
            ),
        )
    return parsed


def extract_batch_body(payload: Mapping[str, object]) -> dict[str, object]:
    """Extract the OCR response body from a batch output line."""
    response = as_str_object_dict(payload.get("response"))
    if response is not None:
        body = as_str_object_dict(parse_json_maybe(response.get("body")))
        if body is not None:
            return body

    body = as_str_object_dict(parse_json_maybe(payload.get("body")))
    if body is not None:
        return body

    raise BatchOutputError("Unable to locate OCR response body in batch output.")


def extract_batch_error(payload: Mapping[str, object]) -> str | None:
    """Extract an error message from a batch output line when present."""
    error = as_str_object_dict(payload.get("error"))
    if error is not None:
        message = error.get("message")
        if message is not None:
            return str(message)
        return json.dumps(error, sort_keys=True)
    raw_error = payload.get("error")
    if isinstance(raw_error, str):
        return raw_error

    response = as_str_object_dict(payload.get("response"))
    if response is not None:
        status_code = response.get("status_code")
        if isinstance(status_code, int) and status_code >= 400:
            body = as_str_object_dict(parse_json_maybe(response.get("body")))
            if body is not None:
                message = body.get("message") or body.get("detail")
                return str(message) if message is not None else json.dumps(body, sort_keys=True)
            return f"HTTP {status_code}"
    return None


def load_bucket_map(bucket_file: Path) -> dict[str, list[Path]]:
    """Load and validate the ECRI bucket YAML file."""
    raw_data = yaml.safe_load(bucket_file.read_text())
    if not isinstance(raw_data, dict):
        raise BucketSelectionError(f"Expected a mapping in {bucket_file}.")

    bucket_map: dict[str, list[Path]] = {}
    for bucket_name, bucket_entries in raw_data.items():
        if not isinstance(bucket_name, str):
            raise BucketSelectionError("Bucket names must be strings.")
        if not isinstance(bucket_entries, list) or any(
            not isinstance(entry, str) for entry in bucket_entries
        ):
            raise BucketSelectionError(f"Bucket `{bucket_name}` must contain only string paths.")
        bucket_map[bucket_name] = [
            resolve_bucket_path(bucket_file, entry) for entry in bucket_entries
        ]
    return bucket_map


def select_bucket_paths(
    bucket_map: Mapping[str, Sequence[Path]], selected_buckets: Sequence[str]
) -> dict[str, list[Path]]:
    """Pick the requested buckets and reject unknown bucket names."""
    missing = [bucket for bucket in selected_buckets if bucket not in bucket_map]
    if missing:
        available = ", ".join(sorted(bucket_map))
        raise BucketSelectionError(
            f"Unknown bucket(s): {', '.join(sorted(missing))}. Available buckets: {available}"
        )
    return {bucket: list(bucket_map[bucket]) for bucket in selected_buckets}


def plan_targets(
    selected_pdfs: Mapping[str, Sequence[Path]],
    *,
    output_root: Path,
    max_documents: int | None,
) -> list[ConversionTarget]:
    """Build flat markdown output paths under `data/guidelines/ECRI`."""
    all_pdfs: list[Path] = []
    for paths in selected_pdfs.values():
        all_pdfs.extend(paths)
    all_pdfs.sort(key=lambda path: path.name.casefold())

    if max_documents is not None:
        all_pdfs = all_pdfs[:max_documents]

    slug_counts: dict[str, int] = {}
    targets: list[ConversionTarget] = []
    for pdf_path in all_pdfs:
        base_slug = slugify(pdf_path.stem)
        slug_counts[base_slug] = slug_counts.get(base_slug, 0) + 1
        slug = (
            base_slug if slug_counts[base_slug] == 1 else f"{base_slug}-{short_hash(str(pdf_path))}"
        )
        targets.append(
            ConversionTarget(
                source_pdf=pdf_path,
                markdown_path=output_root / f"{slug}.md",
                custom_id=slug,
            )
        )
    return targets


def assemble_markdown(pages: Sequence[PageMarkdown], *, include_page_markers: bool = True) -> str:
    """Merge OCR pages into one markdown document."""
    chunks: list[str] = []
    for page in pages:
        content = page.markdown.strip()
        if not content:
            continue
        if include_page_markers:
            chunks.append(f"<!-- page: {page.index + 1} -->\n{content}")
        else:
            chunks.append(content)
    return "\n\n".join(chunks).rstrip() + "\n"


def load_state(state_file: Path) -> PipelineState:
    """Load the batch state file if present."""
    if not state_file.exists():
        return PipelineState.create()

    raw_state = json.loads(state_file.read_text())
    jobs = {
        job_id: BatchJobRecord(**job_data)
        for job_id, job_data in cast(dict[str, dict[str, Any]], raw_state.get("jobs", {})).items()
    }
    documents = {
        source_pdf: DocumentRecord(**document_data)
        for source_pdf, document_data in cast(
            dict[str, dict[str, Any]], raw_state.get("documents", {})
        ).items()
    }
    return PipelineState(
        created_at=str(raw_state["created_at"]),
        updated_at=str(raw_state["updated_at"]),
        active_job_id=optional_str(raw_state.get("active_job_id")),
        jobs=jobs,
        documents=documents,
    )


def save_state(state_file: Path, state: PipelineState) -> None:
    """Persist batch OCR state to disk."""
    state.updated_at = utc_now()
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "active_job_id": state.active_job_id,
        "jobs": {job_id: asdict(job) for job_id, job in sorted(state.jobs.items())},
        "documents": {
            source_pdf: asdict(document) for source_pdf, document in sorted(state.documents.items())
        },
    }
    state_file.write_text(json.dumps(payload, indent=2, sort_keys=True))


def resolve_bucket_path(bucket_file: Path, entry: str) -> Path:
    """Resolve a bucket entry relative to the repository root."""
    entry_path = Path(entry)
    if entry_path.is_absolute():
        return entry_path
    return (bucket_file.parent.parent / entry_path).resolve()


def merge_job_record(previous: BatchJobRecord | None, current: BatchJobRecord) -> BatchJobRecord:
    """Keep the stored selected buckets while refreshing live job fields."""
    if previous is None:
        return current
    current.selected_buckets = previous.selected_buckets
    return current


def normalize_json_object(value: object) -> dict[str, Any]:
    """Convert SDK objects into JSON-serializable dictionaries."""
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    if hasattr(value, "model_dump"):
        model_dump = cast(Any, value).model_dump()
        if isinstance(model_dump, dict):
            return {str(key): item for key, item in model_dump.items()}
    return {}


def as_str_object_dict(value: object) -> dict[str, object] | None:
    """Normalize an arbitrary object to a `dict[str, object]` when possible."""
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in value.items()}


def parse_json_maybe(value: object) -> object:
    """Decode a JSON string when possible, otherwise return the original value."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def optional_str(value: object) -> str | None:
    """Normalize optional scalar values to strings."""
    if value is None:
        return None
    return str(value)


def slugify(value: str) -> str:
    """Convert a PDF stem into a stable output filename."""
    collapsed = re.sub(r"[^A-Za-z0-9]+", "-", value.strip().lower())
    slug = collapsed.strip("-")
    return slug or "document"


def short_hash(value: str) -> str:
    """Build a short deterministic suffix for filename collision handling."""
    return f"{abs(hash(value)) & 0xFFFFFFFF:08x}"[:8]


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()
