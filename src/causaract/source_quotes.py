"""Deterministic helpers for resolving quote-only source citations."""

from __future__ import annotations

from pydantic import BaseModel


class SourceQuoteSpan(BaseModel):
    start_char: int
    end_char: int


class ResolvedSourceQuote(BaseModel):
    quote: str
    occurrence_count: int
    spans: list[SourceQuoteSpan]

    @property
    def is_valid(self) -> bool:
        return self.occurrence_count > 0

    @property
    def is_unambiguous(self) -> bool:
        return self.occurrence_count == 1


def resolve_source_quote(text: str, quote: str) -> ResolvedSourceQuote:
    """Find all source occurrences of a quote, ignoring capitalization only."""
    if not quote:
        return ResolvedSourceQuote(quote=quote, occurrence_count=0, spans=[])

    spans: list[SourceQuoteSpan] = []
    normalized_text = text.lower()
    normalized_quote = quote.lower()
    start = 0
    while True:
        index = normalized_text.find(normalized_quote, start)
        if index == -1:
            break
        end = index + len(quote)
        spans.append(SourceQuoteSpan(start_char=index, end_char=end))
        start = index + 1

    return ResolvedSourceQuote(
        quote=quote,
        occurrence_count=len(spans),
        spans=spans,
    )


def resolve_source_quotes(text: str, quotes: list[str]) -> list[ResolvedSourceQuote]:
    """Resolve source quotes against one known source text, ignoring capitalization only."""
    return [resolve_source_quote(text, quote) for quote in quotes]


def span_distance(left: SourceQuoteSpan, right: SourceQuoteSpan) -> int:
    """Return zero for overlapping spans, otherwise the character gap between them."""
    if left.end_char < right.start_char:
        return right.start_char - left.end_char
    if right.end_char < left.start_char:
        return left.start_char - right.end_char
    return 0


def span_iou(left: SourceQuoteSpan, right: SourceQuoteSpan) -> float:
    """Return intersection-over-union for two source quote spans."""
    intersection = max(
        0,
        min(left.end_char, right.end_char) - max(left.start_char, right.start_char),
    )
    if intersection == 0:
        return 0.0
    union = max(left.end_char, right.end_char) - min(left.start_char, right.start_char)
    return intersection / union if union else 0.0


def span_containment_coverage(left: SourceQuoteSpan, right: SourceQuoteSpan) -> float:
    """Return overlap divided by the shorter span length."""
    intersection = max(
        0,
        min(left.end_char, right.end_char) - max(left.start_char, right.start_char),
    )
    if intersection == 0:
        return 0.0
    shorter_length = min(
        left.end_char - left.start_char,
        right.end_char - right.start_char,
    )
    return intersection / shorter_length if shorter_length else 0.0


def closest_quote_distance(
    left_quotes: list[ResolvedSourceQuote],
    right_quotes: list[ResolvedSourceQuote],
) -> int | None:
    """Return the closest distance between any resolved span from two quote sets."""
    distances = [
        span_distance(left_span, right_span)
        for left_quote in left_quotes
        for right_quote in right_quotes
        for left_span in left_quote.spans
        for right_span in right_quote.spans
    ]
    return min(distances) if distances else None


def best_quote_iou(
    left_quotes: list[ResolvedSourceQuote],
    right_quotes: list[ResolvedSourceQuote],
) -> float | None:
    """Return the highest span IoU between any resolved span from two quote sets."""
    scores = [
        span_iou(left_span, right_span)
        for left_quote in left_quotes
        for right_quote in right_quotes
        for left_span in left_quote.spans
        for right_span in right_quote.spans
    ]
    return max(scores) if scores else None


def best_quote_containment_coverage(
    left_quotes: list[ResolvedSourceQuote],
    right_quotes: list[ResolvedSourceQuote],
) -> float | None:
    """Return the highest shorter-span coverage between any resolved quote spans."""
    scores = [
        span_containment_coverage(left_span, right_span)
        for left_quote in left_quotes
        for right_quote in right_quotes
        for left_span in left_quote.spans
        for right_span in right_quote.spans
    ]
    return max(scores) if scores else None


def has_exact_quote_match(left_quotes: list[str], right_quotes: list[str]) -> bool:
    """Return true when citation sets contain the same quote, ignoring capitalization only."""
    return bool(
        {quote.lower() for quote in left_quotes} & {quote.lower() for quote in right_quotes}
    )
