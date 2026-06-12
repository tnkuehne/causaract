"""Export Langfuse token and cost usage for evaluation runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, SupportsFloat, SupportsInt, cast

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from langfuse import Langfuse
from tqdm import tqdm

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Langfuse usage/cost summaries for evaluation traces.",
    )
    parser.add_argument(
        "--run-id",
        help="Evaluation run id to select from trace metadata eval.run_id.",
    )
    parser.add_argument(
        "--name-prefix",
        default="eval.",
        help="Trace name prefix used for evaluation spans.",
    )
    parser.add_argument(
        "--from",
        dest="from_timestamp",
        type=_parse_datetime,
        help="Only include traces from this ISO timestamp.",
    )
    parser.add_argument(
        "--to",
        dest="to_timestamp",
        type=_parse_datetime,
        help="Only include traces until this ISO timestamp.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Langfuse page size.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Safety cap for Langfuse pagination.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Langfuse API timeout in seconds.",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        help="Existing Langfuse usage JSON to rerender without fetching traces.",
    )
    parser.add_argument(
        "--data-output-dir",
        type=Path,
        default=Path("data/eval_cache/usage"),
        help="Directory for usage JSON/Markdown artifacts.",
    )
    parser.add_argument(
        "--tex-output-dir",
        type=Path,
        default=Path("thesis/generated/repeatability"),
        help="Directory for generated LaTeX usage table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_json is not None:
        traces = _load_traces_from_usage_json(args.input_json)
    else:
        traces = _fetch_eval_traces(
            run_id=args.run_id,
            name_prefix=args.name_prefix,
            from_timestamp=args.from_timestamp,
            to_timestamp=args.to_timestamp,
            limit=args.limit,
            max_pages=args.max_pages,
            timeout=args.timeout,
        )
    if not traces:
        raise SystemExit(
            "No Langfuse evaluation traces matched the requested filters. "
            "Check --run-id and make sure the evaluation was run with tracing metadata."
        )
    metrics = _build_metrics(traces)
    context = _template_context(metrics)

    args.data_output_dir.mkdir(parents=True, exist_ok=True)
    args.tex_output_dir.mkdir(parents=True, exist_ok=True)

    suffix = args.run_id or "all"
    json_path = args.data_output_dir / f"langfuse_usage_{suffix}.json"
    md_path = args.data_output_dir / f"langfuse_usage_{suffix}.md"
    backend_tex_path = args.tex_output_dir / "langfuse_backend_usage.tex"
    tex_path = args.tex_output_dir / "langfuse_usage.tex"
    macros_tex_path = args.tex_output_dir / "langfuse_usage_macros.tex"

    json_path.write_text(json.dumps(metrics, indent=2) + "\n")
    md_path.write_text(_render_template("langfuse_usage.md.j2", context) + "\n")
    backend_tex_path.write_text(_render_template("langfuse_backend_usage.tex.j2", context) + "\n")
    tex_path.write_text(_render_template("langfuse_usage.tex.j2", context) + "\n")
    macros_tex_path.write_text(_render_template("langfuse_usage_macros.tex.j2", context) + "\n")

    print(json_path)
    print(md_path)
    print(backend_tex_path)
    print(tex_path)
    print(macros_tex_path)


def _load_traces_from_usage_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    traces_raw = payload.get("traces")
    if not isinstance(traces_raw, list):
        raise TypeError(f"Expected traces list in {path}")
    return [cast(dict[str, Any], trace) for trace in traces_raw]


def _fetch_eval_traces(
    *,
    run_id: str | None,
    name_prefix: str,
    from_timestamp: datetime | None,
    to_timestamp: datetime | None,
    limit: int,
    max_pages: int | None,
    timeout: int,
) -> list[dict[str, Any]]:
    client = Langfuse(timeout=timeout)
    try:
        page = 1
        rows: list[dict[str, Any]] = []
        while True:
            tqdm.write(f"Fetching Langfuse trace page {page}")
            response = client.api.trace.list(
                page=page,
                limit=limit,
                tags=f"eval:{run_id}" if run_id is not None else None,
                from_timestamp=from_timestamp,
                to_timestamp=to_timestamp,
            )
            for trace in response.data:
                row = _trace_row(trace.model_dump(mode="json"))
                if not row["name"].startswith(name_prefix):
                    continue
                if run_id is not None and row["run_id"] != run_id:
                    continue
                rows.append(row)
            total_pages = int(response.meta.total_pages)
            if page >= total_pages:
                break
            if max_pages is not None and page >= max_pages:
                break
            page += 1

        for row in tqdm(rows, desc="Fetching Langfuse observations", unit="trace"):
            observation_summary = _fetch_observation_summary(client, str(row["trace_id"]))
            row["tools"] = observation_summary["tools"]
            if (
                int(row["input_tokens"]) == 0
                and int(row["output_tokens"]) == 0
                and int(row["cache_read_tokens"]) == 0
                and int(observation_summary["input_tokens"]) > 0
            ):
                row["input_tokens"] = observation_summary["input_tokens"]
                row["output_tokens"] = observation_summary["output_tokens"]
                row["cache_read_tokens"] = observation_summary["cache_read_tokens"]
        return rows
    finally:
        client.shutdown()


def _trace_row(trace: dict[str, Any]) -> dict[str, Any]:
    metadata_raw = trace.get("metadata")
    metadata = cast(dict[str, Any], metadata_raw) if isinstance(metadata_raw, dict) else {}
    eval_meta_raw = metadata.get("eval")
    eval_meta = cast(dict[str, Any], eval_meta_raw) if isinstance(eval_meta_raw, dict) else {}
    flat_eval = _flat_eval_metadata(metadata)
    attributes_raw = metadata.get("attributes")
    attributes = cast(dict[str, Any], attributes_raw) if isinstance(attributes_raw, dict) else {}

    return {
        "trace_id": str(trace["id"]),
        "name": str(trace.get("name") or ""),
        "run_id": _optional_str(eval_meta.get("run_id") or flat_eval.get("run_id")),
        "track": _optional_str(eval_meta.get("track") or flat_eval.get("track")) or "unknown",
        "stage": _optional_str(eval_meta.get("stage") or flat_eval.get("stage"))
        or _stage_from_name(str(trace.get("name"))),
        "backend": _optional_str(eval_meta.get("backend") or flat_eval.get("backend"))
        or "unspecified",
        "case_id": _optional_str(eval_meta.get("case_id") or flat_eval.get("case_id")),
        "repeat_index": eval_meta.get("repeat_index") or flat_eval.get("repeat_index"),
        "pool_id": _optional_str(eval_meta.get("pool_id") or flat_eval.get("pool_id")),
        "cohort": _optional_str(eval_meta.get("cohort") or flat_eval.get("cohort")),
        "timestamp": trace.get("timestamp"),
        "latency_seconds": _float_or_zero(trace.get("latency")),
        "total_cost": _float_or_zero(trace.get("totalCost")),
        "input_tokens": _int_or_zero(attributes.get("gen_ai.usage.input_tokens")),
        "output_tokens": _int_or_zero(attributes.get("gen_ai.usage.output_tokens")),
        "cache_read_tokens": _int_or_zero(attributes.get("gen_ai.usage.details.cache_read_tokens")),
        "model": _optional_str(attributes.get("model_name")),
        "tools": [],
    }


def _fetch_observation_summary(client: Langfuse, trace_id: str) -> dict[str, Any]:
    tool_rows: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cursor: str | None = None
    while True:
        response = client.api.observations.get_many(
            trace_id=trace_id,
            fields="id,name,type,metadata,latency",
            limit=100,
            cursor=cursor,
        )
        for observation in response.data:
            observation_data = observation.model_dump(mode="json")
            observation_row = _tool_row(observation_data)
            if observation_row is not None:
                tool_rows.append(observation_row)
            usage = _observation_generation_usage(observation_data)
            input_tokens += usage["input_tokens"]
            output_tokens += usage["output_tokens"]
            cache_read_tokens += usage["cache_read_tokens"]
        cursor = _next_cursor(response.model_dump(mode="json"))
        if cursor is None:
            break
    return {
        "tools": tool_rows,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
    }


def _observation_generation_usage(observation: dict[str, Any]) -> dict[str, int]:
    if str(observation.get("type") or "").upper() != "GENERATION":
        return {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}

    metadata_raw = observation.get("metadata")
    metadata = cast(dict[str, Any], metadata_raw) if isinstance(metadata_raw, dict) else {}
    return {
        "input_tokens": _int_or_zero(metadata.get("attributes.gen_ai.usage.input_tokens")),
        "output_tokens": _int_or_zero(metadata.get("attributes.gen_ai.usage.output_tokens")),
        "cache_read_tokens": _int_or_zero(
            metadata.get("attributes.gen_ai.usage.details.cache_read_tokens")
        ),
    }


def _tool_row(observation: dict[str, Any]) -> dict[str, Any] | None:
    name = str(observation.get("name") or "")
    metadata_raw = observation.get("metadata")
    metadata = cast(dict[str, Any], metadata_raw) if isinstance(metadata_raw, dict) else {}
    tool = _optional_str(metadata.get("eval.tool"))
    if tool is None and name.startswith("eval.tool."):
        tool = name.removeprefix("eval.tool.")
    if tool is None:
        return None

    exported_name = name or f"eval.tool.{tool}"
    return {
        "observation_id": str(observation.get("id") or ""),
        "name": exported_name,
        "tool": tool,
        "latency_seconds": _float_or_zero(observation.get("latency")),
        "metadata": metadata,
    }


def _next_cursor(response: dict[str, Any]) -> str | None:
    meta_raw = response.get("meta")
    meta = cast(dict[str, Any], meta_raw) if isinstance(meta_raw, dict) else {}
    return _optional_str(meta.get("nextCursor") or meta.get("next_cursor"))


def _flat_eval_metadata(metadata: dict[str, Any]) -> dict[str, str]:
    prefix = "eval."
    return {
        key.removeprefix(prefix): str(value)
        for key, value in metadata.items()
        if key.startswith(prefix) and value is not None
    }


def _build_metrics(traces: list[dict[str, Any]]) -> dict[str, Any]:
    by_backend: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_backend_track_stage: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tool_rows: list[dict[str, Any]] = []
    for trace in traces:
        by_backend[str(trace["backend"])].append(trace)
        by_backend_track_stage[
            (str(trace["backend"]), str(trace["track"]), str(trace["stage"]))
        ].append(trace)
        by_track[str(trace["track"])].append(trace)
        for tool in trace["tools"]:
            tool_rows.append(
                {
                    **tool,
                    "trace_id": trace["trace_id"],
                    "backend": trace["backend"],
                    "track": trace["track"],
                    "stage": trace["stage"],
                    "case_id": trace["case_id"],
                    "repeat_index": trace["repeat_index"],
                }
            )

    stage_run_counts = {
        key: _analysis_run_count(rows) for key, rows in by_backend_track_stage.items()
    }
    stage_case_counts = {
        key: _analysis_case_count(rows) for key, rows in by_backend_track_stage.items()
    }
    backend_run_counts = {
        backend: _analysis_run_count(rows) for backend, rows in by_backend.items()
    }
    backend_case_counts = {
        backend: _analysis_case_count(rows) for backend, rows in by_backend.items()
    }

    return {
        "trace_count": len(traces),
        "overall": _summarize(traces),
        "by_backend": [
            {"backend": backend, **_summarize(rows)} for backend, rows in sorted(by_backend.items())
        ],
        "by_track": {track: _summarize(rows) for track, rows in sorted(by_track.items())},
        "by_track_stage": [
            {
                "backend": backend,
                "track": track,
                "stage": stage,
                **_summarize(rows),
            }
            for (backend, track, stage), rows in sorted(by_backend_track_stage.items())
        ],
        "by_backend_tool": _summarize_tools_by_backend(
            tool_rows,
            backend_run_counts,
            backend_case_counts,
        ),
        "by_tool": _summarize_tools(tool_rows, stage_run_counts, stage_case_counts),
        "traces": traces,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    analysis_run_count = _analysis_run_count(rows)
    return {
        "trace_count": len(rows),
        "case_count": _analysis_case_count(rows),
        "run_count": analysis_run_count,
        "total_cost": sum(float(row["total_cost"]) for row in rows),
        "input_tokens": sum(int(row["input_tokens"]) for row in rows),
        "output_tokens": sum(int(row["output_tokens"]) for row in rows),
        "cache_read_tokens": sum(int(row["cache_read_tokens"]) for row in rows),
        "mean_latency_seconds": mean([float(row["latency_seconds"]) for row in rows])
        if rows
        else 0.0,
        "model_calls_per_run": _safe_divide(len(rows), analysis_run_count),
        "cost_per_run": _safe_divide(
            sum(float(row["total_cost"]) for row in rows), analysis_run_count
        ),
        "input_tokens_per_run": _safe_divide(
            sum(int(row["input_tokens"]) for row in rows), analysis_run_count
        ),
        "output_tokens_per_run": _safe_divide(
            sum(int(row["output_tokens"]) for row in rows), analysis_run_count
        ),
        "cache_read_tokens_per_run": _safe_divide(
            sum(int(row["cache_read_tokens"]) for row in rows), analysis_run_count
        ),
    }


def _analysis_run_count(rows: list[dict[str, Any]]) -> int:
    repeated_runs = {
        (row["backend"], row["case_id"], row["repeat_index"])
        for row in rows
        if row["case_id"] is not None and row["repeat_index"] is not None
    }
    if repeated_runs:
        return len(repeated_runs)
    case_ids = {row["case_id"] for row in rows if row["case_id"] is not None}
    if case_ids:
        return len(case_ids)
    return len({row["trace_id"] for row in rows})


def _analysis_case_count(rows: list[dict[str, Any]]) -> int:
    cases = {(row["track"], row["case_id"]) for row in rows if row["case_id"] is not None}
    if cases:
        return len(cases)
    return len({row["trace_id"] for row in rows})


def _summarize_tools(
    tool_rows: list[dict[str, Any]],
    stage_run_counts: dict[tuple[str, str, str], int],
    stage_case_counts: dict[tuple[str, str, str], int],
) -> list[dict[str, Any]]:
    by_tool: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in tool_rows:
        by_tool[
            (str(row["backend"]), str(row["track"]), str(row["stage"]), str(row["tool"]))
        ].append(row)

    summaries: list[dict[str, Any]] = []
    for (backend, track, stage, tool), rows in sorted(by_tool.items()):
        stage_run_count = stage_run_counts.get((backend, track, stage), 0)
        stage_case_count = stage_case_counts.get((backend, track, stage), 0)
        runs_with_tool = len(_tool_run_keys(rows))
        cases_with_tool = len(_tool_case_keys(rows))
        summaries.append(
            {
                "backend": backend,
                "track": track,
                "stage": stage,
                "tool": tool,
                "call_count": len(rows),
                "stage_run_count": stage_run_count,
                "stage_case_count": stage_case_count,
                "runs_with_tool": runs_with_tool,
                "cases_with_tool": cases_with_tool,
                "calls_per_run": _safe_divide(len(rows), stage_run_count),
                "mean_latency_seconds": mean([float(row["latency_seconds"]) for row in rows])
                if rows
                else 0.0,
            }
        )
    return summaries


def _summarize_tools_by_backend(
    tool_rows: list[dict[str, Any]],
    backend_run_counts: dict[str, int],
    backend_case_counts: dict[str, int],
) -> list[dict[str, Any]]:
    by_tool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in tool_rows:
        by_tool[(str(row["backend"]), _normalized_tool_name(str(row["tool"])))].append(row)

    summaries: list[dict[str, Any]] = []
    for (backend, tool), rows in sorted(by_tool.items()):
        backend_run_count = backend_run_counts.get(backend, 0)
        backend_case_count = backend_case_counts.get(backend, 0)
        runs_with_tool = len(_tool_run_keys(rows))
        cases_with_tool = len(_tool_case_keys(rows))
        summaries.append(
            {
                "backend": backend,
                "tool": tool,
                "call_count": len(rows),
                "backend_run_count": backend_run_count,
                "backend_case_count": backend_case_count,
                "runs_with_tool": runs_with_tool,
                "cases_with_tool": cases_with_tool,
                "calls_per_run": _safe_divide(len(rows), backend_run_count),
                "mean_latency_seconds": mean([float(row["latency_seconds"]) for row in rows])
                if rows
                else 0.0,
            }
        )
    return summaries


def _tool_run_keys(rows: list[dict[str, Any]]) -> set[tuple[object, ...]]:
    repeated_runs = {
        (row["track"], row["case_id"], row["repeat_index"])
        for row in rows
        if row["case_id"] is not None and row["repeat_index"] is not None
    }
    if repeated_runs:
        return repeated_runs
    case_ids = {(row["case_id"], None) for row in rows if row["case_id"] is not None}
    if case_ids:
        return case_ids
    return {(str(row["trace_id"]),) for row in rows}


def _tool_case_keys(rows: list[dict[str, Any]]) -> set[tuple[object, ...]]:
    case_ids = {(row["track"], row["case_id"]) for row in rows if row["case_id"] is not None}
    if case_ids:
        return case_ids
    return {(str(row["trace_id"]),) for row in rows}


def _template_context(metrics: dict[str, Any]) -> dict[str, Any]:
    backend_rows_raw = [
        _backend_template_row(row, metrics["by_backend_tool"]) for row in metrics["by_backend"]
    ]
    backend_rows = _add_backend_winner_formatting(backend_rows_raw)
    stage_rows = _stage_rows_with_backend_totals(
        [_stage_template_row(row) for row in metrics["by_track_stage"]],
        backend_rows_raw,
    )
    tool_rows = [
        _tool_template_row(row) for row in metrics["by_tool"] if _include_stage_tool_row(row)
    ]
    backend_tool_rows = _add_backend_tool_winner_formatting(
        [_backend_tool_template_row(row) for row in metrics["by_backend_tool"]]
    )
    return {
        "backend_rows": backend_rows,
        "stage_rows": stage_rows,
        "backend_tool_rows": backend_tool_rows,
        "tool_rows": tool_rows,
        "macros": _usage_macros(backend_rows_raw, stage_rows, tool_rows),
    }


def _include_stage_tool_row(row: dict[str, Any]) -> bool:
    if str(row["track"]) != "e3c":
        return True
    return _normalized_tool_name(str(row["tool"])) not in {
        "read_guideline",
        "search_guidelines",
    }


def _usage_macros(
    backend_rows: list[dict[str, str]],
    stage_rows: list[dict[str, Any]],
    tool_rows: list[dict[str, str]],
) -> dict[str, str]:
    monolithic = _find_row(backend_rows, backend="monolithic")
    sequential = _find_row(backend_rows, backend="sequential")
    sequential_guideline_matching = _find_row(
        stage_rows,
        backend="sequential",
        track_md="guideline_derived",
        stage_md="matching",
    )
    sequential_synthea_matching = _find_row(
        stage_rows,
        backend="sequential",
        track_md="synthea",
        stage_md="matching",
    )
    sequential_guideline_search = _find_row(
        tool_rows,
        backend="sequential",
        track_md="guideline_derived",
        stage_md="matching",
        tool_md="search_guidelines",
    )
    sequential_synthea_search = _find_row(
        tool_rows,
        backend="sequential",
        track_md="synthea",
        stage_md="matching",
        tool_md="search_guidelines",
    )
    sequential_guideline_read = _find_row(
        tool_rows,
        backend="sequential",
        track_md="guideline_derived",
        stage_md="matching",
        tool_md="read_guideline",
    )
    sequential_synthea_read = _find_row(
        tool_rows,
        backend="sequential",
        track_md="synthea",
        stage_md="matching",
        tool_md="read_guideline",
    )
    return {
        "case_count": monolithic["cases"],
        "run_count": monolithic["runs"],
        "runs_per_case": monolithic["runs_per_case"],
        "monolithic_cost_per_run": monolithic["cost_per_run"],
        "sequential_cost_per_run": sequential["cost_per_run"],
        "monolithic_input_tokens_per_run": _format_int_text(monolithic["input_tokens_per_run"]),
        "sequential_input_tokens_per_run": _format_int_text(sequential["input_tokens_per_run"]),
        "monolithic_output_tokens_per_run": _format_int_text(monolithic["output_tokens_per_run"]),
        "sequential_output_tokens_per_run": _format_int_text(sequential["output_tokens_per_run"]),
        "monolithic_cache_read_tokens_per_run": _format_int_text(
            monolithic["cache_read_tokens_per_run"]
        ),
        "sequential_cache_read_tokens_per_run": _format_int_text(
            sequential["cache_read_tokens_per_run"]
        ),
        "monolithic_tool_calls_per_run": monolithic["tool_calls_per_run"],
        "sequential_tool_calls_per_run": sequential["tool_calls_per_run"],
        "monolithic_terminology_calls_per_run": monolithic["terminology_calls_per_run"],
        "sequential_terminology_calls_per_run": sequential["terminology_calls_per_run"],
        "monolithic_search_calls_per_run": monolithic["search_calls_per_run"],
        "sequential_search_calls_per_run": sequential["search_calls_per_run"],
        "monolithic_read_calls_per_run": monolithic["read_calls_per_run"],
        "sequential_read_calls_per_run": sequential["read_calls_per_run"],
        "sequential_guideline_matching_cost_per_run": sequential_guideline_matching["cost_per_run"],
        "sequential_guideline_matching_input_tokens_per_run": _format_int_text(
            sequential_guideline_matching["input_tokens_per_run"]
        ),
        "sequential_synthea_matching_cache_read_tokens_per_run": _format_int_text(
            sequential_synthea_matching["cache_read_tokens_per_run"]
        ),
        "sequential_guideline_matching_search_calls_per_run": sequential_guideline_search[
            "calls_per_run"
        ],
        "sequential_synthea_matching_search_calls_per_run": sequential_synthea_search[
            "calls_per_run"
        ],
        "sequential_guideline_matching_read_calls_per_run": sequential_guideline_read[
            "calls_per_run"
        ],
        "sequential_synthea_matching_read_calls_per_run": sequential_synthea_read["calls_per_run"],
    }


def _find_row(rows: list[dict[str, Any]], **expected: str) -> dict[str, Any]:
    for row in rows:
        if all(str(row.get(key)) == value for key, value in expected.items()):
            return row
    expected_text = ", ".join(f"{key}={value}" for key, value in expected.items())
    raise ValueError(f"Missing Langfuse usage row for {expected_text}.")


def _format_int_text(value: str) -> str:
    return f"{int(float(value)):,}"


def _stage_rows_with_backend_totals(
    stage_rows: list[dict[str, str]],
    backend_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    rows = [dict(row, comparison_row=False, separator_before=False) for row in stage_rows]
    backend_stage_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        backend_stage_counts[row["backend"]] += 1

    total_rows: list[dict[str, Any]] = []
    for backend_row in backend_rows:
        backend = backend_row["backend"]
        if backend_stage_counts[backend] <= 1:
            continue
        total_rows.append(
            {
                **backend_row,
                "track": "all",
                "stage": "total",
                "track_md": "all",
                "stage_md": "total",
                "latency": "--",
                "comparison_row": True,
                "separator_before": False,
            }
        )

    single_stage_rows = [
        dict(row, comparison_row=True) for row in rows if backend_stage_counts[row["backend"]] == 1
    ]
    detail_rows = [row for row in rows if backend_stage_counts[row["backend"]] > 1]
    if detail_rows:
        detail_rows[0]["separator_before"] = True
    return _add_stage_usage_comparison_formatting([*single_stage_rows, *total_rows, *detail_rows])


def _add_stage_usage_comparison_formatting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lower_is_better = [
        "cost_per_run",
        "input_tokens_per_run",
        "output_tokens_per_run",
        "cache_read_tokens_per_run",
    ]
    for row in rows:
        for key in lower_is_better:
            row[f"{key}_tex"] = row[key]

    comparison_rows = [row for row in rows if row["comparison_row"]]
    if len(comparison_rows) < 2:
        return rows

    for key in lower_is_better:
        winning_value = min(float(row[key]) for row in comparison_rows)
        for row in comparison_rows:
            if float(row[key]) == winning_value:
                row[f"{key}_tex"] = rf"\textbf{{{row[key]}}}"
    return rows


def _add_backend_winner_formatting(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    lower_is_better = [
        "cost_per_run",
        "input_tokens_per_run",
        "output_tokens_per_run",
        "cache_read_tokens_per_run",
        "tool_calls_per_run",
        "terminology_calls_per_run",
        "search_calls_per_run",
        "read_calls_per_run",
    ]
    winners: dict[str, float] = {}
    for key in lower_is_better:
        values = [float(row[key]) for row in rows]
        winners[key] = min(values)

    formatted_rows: list[dict[str, str]] = []
    for row in rows:
        formatted_row = row.copy()
        for key, winning_value in winners.items():
            formatted_row[f"{key}_tex"] = row[key]
            value = float(row[key])
            if value == winning_value:
                formatted_row[f"{key}_tex"] = rf"\textbf{{{row[key]}}}"
        formatted_rows.append(formatted_row)
    return formatted_rows


def _add_backend_tool_winner_formatting(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped_rows[row["tool_md"]].append(row)

    formatted_rows: list[dict[str, str]] = []
    for row in rows:
        formatted_row = row.copy()
        formatted_row["calls_tex"] = row["calls"]
        formatted_row["calls_per_run_tex"] = row["calls_per_run"]
        tool_rows = grouped_rows[row["tool_md"]]
        if len(tool_rows) > 1:
            min_calls_per_run = min(float(tool_row["calls_per_run"]) for tool_row in tool_rows)
            if float(row["calls_per_run"]) == min_calls_per_run:
                formatted_row["calls_tex"] = rf"\textbf{{{row['calls']}}}"
                formatted_row["calls_per_run_tex"] = rf"\textbf{{{row['calls_per_run']}}}"
        formatted_rows.append(formatted_row)
    return formatted_rows


def _backend_template_row(
    row: dict[str, Any],
    backend_tool_rows: list[dict[str, Any]],
) -> dict[str, str]:
    backend = str(row["backend"])
    tool_calls = sum(
        int(tool_row["call_count"])
        for tool_row in backend_tool_rows
        if str(tool_row["backend"]) == backend
    )
    run_count = int(row["run_count"])
    calls_for_tool = {
        str(tool_row["tool"]): int(tool_row["call_count"])
        for tool_row in backend_tool_rows
        if str(tool_row["backend"]) == backend
    }
    return {
        **_stage_template_row({"track": "all", "stage": "all", **row}),
        "tool_calls_per_run": f"{_safe_divide(tool_calls, run_count):.1f}",
        "terminology_calls_per_run": (
            f"{_safe_divide(calls_for_tool.get('terminology_lookup', 0), run_count):.1f}"
        ),
        "search_calls_per_run": (
            f"{_safe_divide(calls_for_tool.get('search_guidelines', 0), run_count):.1f}"
        ),
        "read_calls_per_run": (
            f"{_safe_divide(calls_for_tool.get('read_guideline', 0), run_count):.1f}"
        ),
    }


def _stage_template_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "backend": _latex_escape(str(row["backend"])),
        "track": _latex_escape(str(row["track"])),
        "stage": _latex_escape(str(row["stage"])),
        "track_md": str(row["track"]),
        "stage_md": str(row["stage"]),
        "traces": str(row["trace_count"]),
        "cases": str(row["case_count"]),
        "runs": str(row["run_count"]),
        "runs_per_case": _runs_per_case(int(row["run_count"]), int(row["case_count"])),
        "cost": f"{float(row['total_cost']):.4f}",
        "cost_per_run": f"{float(row['cost_per_run']):.4f}",
        "input_tokens": str(row["input_tokens"]),
        "output_tokens": str(row["output_tokens"]),
        "cache_read_tokens": str(row["cache_read_tokens"]),
        "model_calls_per_run": f"{float(row['model_calls_per_run']):.1f}",
        "input_tokens_per_run": f"{float(row['input_tokens_per_run']):.0f}",
        "output_tokens_per_run": f"{float(row['output_tokens_per_run']):.0f}",
        "cache_read_tokens_per_run": f"{float(row['cache_read_tokens_per_run']):.0f}",
        "latency": f"{float(row['mean_latency_seconds']):.1f}",
    }


def _tool_template_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "backend": _latex_escape(str(row["backend"])),
        "track": _latex_escape(str(row["track"])),
        "stage": _latex_escape(str(row["stage"])),
        "tool": _latex_escape(str(row["tool"])),
        "track_md": str(row["track"]),
        "stage_md": str(row["stage"]),
        "tool_md": str(row["tool"]),
        "calls": str(row["call_count"]),
        "runs": str(row["stage_run_count"]),
        "runs_per_case": _runs_per_case(
            int(row["stage_run_count"]),
            int(row["stage_case_count"]),
        ),
        "cases": str(row["stage_case_count"]),
        "runs_with_tool": str(row["runs_with_tool"]),
        "cases_with_tool": str(row["cases_with_tool"]),
        "calls_per_run": f"{float(row['calls_per_run']):.1f}",
        "latency": f"{float(row['mean_latency_seconds']):.2f}",
    }


def _backend_tool_template_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "backend": _latex_escape(str(row["backend"])),
        "tool": _latex_escape(str(row["tool"])),
        "tool_md": str(row["tool"]),
        "calls": str(row["call_count"]),
        "runs": str(row["backend_run_count"]),
        "runs_per_case": _runs_per_case(
            int(row["backend_run_count"]),
            int(row["backend_case_count"]),
        ),
        "cases": str(row["backend_case_count"]),
        "runs_with_tool": str(row["runs_with_tool"]),
        "cases_with_tool": str(row["cases_with_tool"]),
        "calls_per_run": f"{float(row['calls_per_run']):.1f}",
        "latency": f"{float(row['mean_latency_seconds']):.2f}",
    }


def _safe_divide(numerator: float | int, denominator: int) -> float:
    return float(numerator) / denominator if denominator else 0.0


def _runs_per_case(run_count: int, case_count: int) -> str:
    if not case_count:
        return "--"
    value = run_count / case_count
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _normalized_tool_name(tool_name: str) -> str:
    return tool_name.removeprefix("monolithic_")


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _render_template(template_name: str, context: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(_TEMPLATE_DIR),
        autoescape=select_autoescape(default=False),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(template_name).render(**context).rstrip()


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _stage_from_name(name: str) -> str:
    return name.removeprefix("eval.").split(".")[-1] if name else "unknown"


def _optional_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _int_or_zero(value: SupportsInt | str | None) -> int:
    return int(value) if value is not None else 0


def _float_or_zero(value: SupportsFloat | str | None) -> float:
    return float(value) if value is not None else 0.0


if __name__ == "__main__":
    main()
