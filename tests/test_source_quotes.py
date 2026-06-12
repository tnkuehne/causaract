from causaract.source_quotes import (
    best_quote_containment_coverage,
    best_quote_iou,
    closest_quote_distance,
    has_exact_quote_match,
    resolve_source_quote,
    resolve_source_quotes,
    span_containment_coverage,
    span_iou,
)


def test_resolve_source_quote_finds_exact_occurrences() -> None:
    resolved = resolve_source_quote("alpha beta alpha", "alpha")

    assert resolved.occurrence_count == 2
    assert [span.start_char for span in resolved.spans] == [0, 11]
    assert resolved.is_valid
    assert not resolved.is_unambiguous


def test_resolve_source_quote_ignores_capitalization_only() -> None:
    resolved = resolve_source_quote("there was a strong consensus", "There was")

    assert resolved.occurrence_count == 1
    assert resolved.spans[0].start_char == 0
    assert resolved.is_valid


def test_resolve_source_quote_marks_missing_quote_invalid() -> None:
    resolved = resolve_source_quote("alpha beta", "gamma")

    assert resolved.occurrence_count == 0
    assert resolved.spans == []
    assert not resolved.is_valid
    assert not resolved.is_unambiguous


def test_closest_quote_distance_uses_overlap_as_zero() -> None:
    left = resolve_source_quotes("surveillance imaging every 6 months", ["imaging every"])
    right = resolve_source_quotes("surveillance imaging every 6 months", ["every 6 months"])

    assert closest_quote_distance(left, right) == 0


def test_closest_quote_distance_returns_gap_for_non_overlapping_spans() -> None:
    left = resolve_source_quotes("alpha beta gamma", ["alpha"])
    right = resolve_source_quotes("alpha beta gamma", ["gamma"])

    assert closest_quote_distance(left, right) == 6


def test_has_exact_quote_match_compares_quote_strings() -> None:
    assert has_exact_quote_match(["alpha", "beta"], ["gamma", "beta"])
    assert has_exact_quote_match(["There was"], ["there was"])
    assert not has_exact_quote_match(["alpha"], ["alpha "])


def test_span_iou_scores_overlap_strength() -> None:
    resolved = resolve_source_quotes("annual low-dose chest CT", ["annual low-dose", "low-dose"])

    assert span_iou(resolved[0].spans[0], resolved[1].spans[0]) == 8 / 15


def test_best_quote_iou_returns_highest_pairwise_overlap() -> None:
    left = resolve_source_quotes("annual low-dose chest CT", ["annual low-dose", "chest"])
    right = resolve_source_quotes("annual low-dose chest CT", ["low-dose", "CT"])

    assert best_quote_iou(left, right) == 8 / 15


def test_span_containment_coverage_scores_shorter_quote_coverage() -> None:
    resolved = resolve_source_quotes("annual low-dose chest CT", ["annual low-dose", "low-dose"])

    assert span_containment_coverage(resolved[0].spans[0], resolved[1].spans[0]) == 1.0


def test_best_quote_containment_coverage_returns_highest_pairwise_coverage() -> None:
    left = resolve_source_quotes("annual low-dose chest CT", ["annual low-dose", "chest"])
    right = resolve_source_quotes("annual low-dose chest CT", ["low-dose", "CT"])

    assert best_quote_containment_coverage(left, right) == 1.0
