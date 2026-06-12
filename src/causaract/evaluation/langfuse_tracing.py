"""Small helpers for attaching evaluation metadata to Langfuse traces."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from langfuse import get_client, propagate_attributes


@contextmanager
def evaluation_span(
    *,
    track: str,
    stage: str,
    case_id: str,
    repeat_index: int | None,
    run_id: str,
    backend: str | None = None,
    pool_id: str | None = None,
    cohort: str | None = None,
) -> Iterator[None]:
    """Propagate stable evaluation metadata onto model-call traces."""
    metadata: dict[str, str] = {
        "eval.run_id": run_id,
        "eval.track": track,
        "eval.stage": stage,
        "eval.case_id": case_id,
    }
    if repeat_index is not None:
        metadata["eval.repeat_index"] = str(repeat_index)
    if backend is not None:
        metadata["eval.backend"] = backend
    if pool_id is not None:
        metadata["eval.pool_id"] = pool_id
    if cohort is not None:
        metadata["eval.cohort"] = cohort

    tags = [f"eval:{run_id}", f"track:{track}", f"stage:{stage}"]
    if backend is not None:
        tags.append(f"backend:{backend}")

    with propagate_attributes(
        trace_name=f"eval.{track}.{stage}",
        tags=tags,
        metadata=metadata,
    ):
        yield


@contextmanager
def evaluation_tool_span(
    tool_name: str,
    *,
    metadata: dict[str, str] | None = None,
) -> Iterator[None]:
    """Record an explicit Langfuse tool span for aggregate thesis metrics."""
    tool_metadata = {"eval.tool": tool_name}
    if metadata is not None:
        tool_metadata.update(metadata)

    client = get_client()
    with client.start_as_current_observation(
        name=f"eval.tool.{tool_name}",
        as_type="tool",
        metadata=tool_metadata,
    ):
        yield
