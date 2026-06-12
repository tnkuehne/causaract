"""Agents for guideline-derived artificial patient case generation."""

from __future__ import annotations

import json
from ast import literal_eval
from difflib import SequenceMatcher
from pathlib import Path

from pydantic_ai import Agent

from causaract.config import agent_model
from causaract.guideline_cases.models import GuidelineDerivedNote, GuidelineDerivedTrajectory
from causaract.source_quotes import resolve_source_quote

_TRAJECTORY_SYSTEM_PROMPT = (Path(__file__).parent / "trajectory_system_prompt.md").read_text()
_NOTE_SYSTEM_PROMPT = (Path(__file__).parent / "note_system_prompt.md").read_text()
_MAX_SOURCE_QUOTE_ERRORS_IN_FEEDBACK = 20


class TrajectorySourceQuoteValidationError(ValueError):
    """Raised when generated trajectory source quotes do not resolve in the guideline text."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


trajectory_agent: Agent[None, GuidelineDerivedTrajectory] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=GuidelineDerivedTrajectory,
    system_prompt=_TRAJECTORY_SYSTEM_PROMPT,
)

note_agent: Agent[None, GuidelineDerivedNote] = Agent(  # ty: ignore[invalid-assignment]
    agent_model(),
    output_type=GuidelineDerivedNote,
    system_prompt=_NOTE_SYSTEM_PROMPT,
)


def build_trajectory_prompt(
    *,
    guideline_id: str,
    markdown_path: Path,
    guideline_markdown: str,
    validation_feedback: str | None = None,
) -> str:
    payload = {
        "originating_guideline_id": guideline_id,
        "source_markdown_path": str(markdown_path),
        "guideline_markdown": guideline_markdown,
    }
    if validation_feedback is not None:
        payload["validation_feedback"] = validation_feedback
    return json.dumps(payload, indent=2)


def build_note_prompt(
    trajectory: GuidelineDerivedTrajectory,
    *,
    validation_feedback: str | None = None,
) -> str:
    payload = {
        "trajectory": trajectory.model_dump(mode="json"),
    }
    if validation_feedback is not None:
        payload["validation_feedback"] = validation_feedback
    return json.dumps(payload, indent=2)


async def generate_trajectory(
    *,
    guideline_id: str,
    markdown_path: Path,
    guideline_markdown: str,
    max_attempts: int = 3,
    quote_repair_debug_dir: Path | None = None,
) -> GuidelineDerivedTrajectory:
    result = await trajectory_agent.run(
        build_trajectory_prompt(
            guideline_id=guideline_id,
            markdown_path=markdown_path,
            guideline_markdown=guideline_markdown,
        )
    )
    trajectory = result.output
    errors = validate_trajectory_source_quotes(guideline_markdown, trajectory)
    if not errors:
        return trajectory

    current = trajectory
    last_errors = errors
    for attempt in range(1, max_attempts + 1):
        current = await _repair_trajectory_source_quotes(
            guideline_markdown=guideline_markdown,
            trajectory=current,
            errors=last_errors,
            markdown_path=markdown_path,
            attempt=attempt,
            quote_repair_debug_dir=quote_repair_debug_dir,
        )
        last_errors = validate_trajectory_source_quotes(guideline_markdown, current)
        if not last_errors:
            return current

    raise TrajectorySourceQuoteValidationError(last_errors)


async def generate_note(
    trajectory: GuidelineDerivedTrajectory,
    *,
    validation_feedback: str | None = None,
) -> GuidelineDerivedNote:
    result = await note_agent.run(
        build_note_prompt(trajectory, validation_feedback=validation_feedback)
    )
    return result.output


def validate_trajectory_source_quotes(
    guideline_markdown: str,
    trajectory: GuidelineDerivedTrajectory,
) -> list[str]:
    """Return validation errors for missing or non-exact generated trajectory source quotes."""
    errors: list[str] = []
    for fact_index, fact in enumerate(trajectory.facts):
        location = f"facts[{fact_index}] {fact.fact_id!r}"
        errors.extend(
            _quote_errors(
                guideline_markdown,
                fact.evidence.source_quotes,
                location=location,
            )
        )
    for event_index, event in enumerate(trajectory.events):
        location = f"events[{event_index}] {event.event_id!r}"
        errors.extend(
            _quote_errors(
                guideline_markdown,
                event.evidence.source_quotes,
                location=location,
            )
        )
    return errors


def _quote_errors(source_text: str, quotes: list[str], *, location: str) -> list[str]:
    if not quotes:
        return [f"{location}: evidence.source_quotes must contain at least one exact quote."]

    errors: list[str] = []
    for quote_index, quote in enumerate(quotes):
        if not resolve_source_quote(source_text, quote).is_valid:
            errors.append(
                f"{location}: evidence.source_quotes[{quote_index}] does not match the "
                f"provided guideline markdown, ignoring capitalization only: {quote!r}"
            )
    return errors


async def _repair_trajectory_source_quotes(
    *,
    guideline_markdown: str,
    trajectory: GuidelineDerivedTrajectory,
    errors: list[str],
    markdown_path: Path,
    attempt: int,
    quote_repair_debug_dir: Path | None,
) -> GuidelineDerivedTrajectory:
    from causaract.guideline_cases.source_quote_repair import (
        apply_trajectory_source_quote_patch,
        repair_trajectory_source_quotes,
    )

    snippets = _source_quote_snippets(guideline_markdown, errors)
    patch = await repair_trajectory_source_quotes(
        source_text=guideline_markdown,
        trajectory=trajectory,
        validation_errors=errors,
        source_snippets=snippets,
    )
    patched = apply_trajectory_source_quote_patch(trajectory, patch)
    remaining_errors = validate_trajectory_source_quotes(guideline_markdown, patched)
    _write_trajectory_quote_repair_debug(
        debug_dir=quote_repair_debug_dir,
        markdown_path=markdown_path,
        attempt=attempt,
        validation_errors=errors,
        source_snippets=snippets,
        patch=patch.model_dump(mode="json"),
        remaining_errors=remaining_errors,
    )
    return patched


def _source_quote_snippets(
    source_text: str,
    errors: list[str],
) -> list[dict[str, object]]:
    return [
        {
            "error": error,
            "failed_quote": _failed_quote_from_error(error),
            "nearest_source_snippet": _nearest_source_snippet(
                source_text,
                _failed_quote_from_error(error),
            ),
            "exact_fragment_snippets": _exact_fragment_snippets(
                source_text,
                _failed_quote_from_error(error),
            ),
        }
        for error in errors[:_MAX_SOURCE_QUOTE_ERRORS_IN_FEEDBACK]
    ]


def _failed_quote_from_error(error: str) -> str | None:
    marker = "provided guideline markdown: "
    if marker not in error:
        return None
    quote_repr = error.split(marker, maxsplit=1)[-1]
    try:
        value = literal_eval(quote_repr)
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, str) else None


def _nearest_source_snippet(source_text: str, quote: str | None) -> str | None:
    if quote is None:
        return None
    blocks = [block.strip() for block in source_text.split("\n\n") if block.strip()]
    if not blocks:
        return None
    ranked = sorted(
        blocks,
        key=lambda block: SequenceMatcher(None, quote.casefold(), block.casefold()).ratio(),
        reverse=True,
    )
    return ranked[0][:2000]


def _exact_fragment_snippets(source_text: str, quote: str | None) -> list[str]:
    if quote is None:
        return []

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


def _write_trajectory_quote_repair_debug(
    *,
    debug_dir: Path | None,
    markdown_path: Path,
    attempt: int,
    validation_errors: list[str],
    source_snippets: list[dict[str, object]],
    patch: dict[str, object],
    remaining_errors: list[str],
) -> None:
    if debug_dir is None:
        return

    payload: dict[str, object] = {
        "source_path": str(markdown_path),
        "attempt": attempt,
        "validation_errors": validation_errors,
        "source_snippets": source_snippets,
        "patch": patch,
        "remaining_errors_after_patch": remaining_errors,
    }
    safe_stem = markdown_path.name.removesuffix(".filtered.md").removesuffix(".md")
    debug_path = debug_dir / f"{safe_stem}.trajectory_quote_repair_attempt_{attempt}.json"
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"trajectory source quote repair patch saved to {debug_path}")
    print(json.dumps(patch, indent=2))
