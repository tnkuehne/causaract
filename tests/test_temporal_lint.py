"""Tests for temporal graph linting."""

from datetime import date

from causaract.models import (
    GroupTimelineRelation,
    TemporalEvent,
    TemporalGroup,
    TemporalResult,
    TimelineRelation,
    TimelineRelationType,
)
from causaract.temporal_lint import lint_temporal_result


def test_lint_flags_missing_order_backbone() -> None:
    draft = TemporalResult(
        events=[
            TemporalEvent(event_id="evt_001", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_002", timestamp=date(2024, 1, 2)),
            TemporalEvent(event_id="evt_003", timestamp=date(2024, 1, 3)),
        ],
        timeline_relations=[],
    )

    result = lint_temporal_result(draft)

    assert result.timeline_relation_count == 0
    assert {warning.kind for warning in result.warnings} >= {
        "missing_timeline_backbone",
        "unlinked_adjacent_dated_groups",
    }


def test_lint_flags_timestamp_contradiction_and_cycle() -> None:
    draft = TemporalResult(
        events=[
            TemporalEvent(event_id="evt_001", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_002", timestamp=date(2024, 1, 2)),
        ],
        timeline_relations=[
            TimelineRelation(
                event_a="evt_002",
                event_b="evt_001",
                relation=TimelineRelationType.before,
            ),
            TimelineRelation(
                event_a="evt_001",
                event_b="evt_002",
                relation=TimelineRelationType.before,
            ),
        ],
    )

    result = lint_temporal_result(draft)

    assert {warning.kind for warning in result.warnings} >= {
        "timestamp_order_contradiction",
        "timeline_cycle",
    }


def test_lint_accepts_sparse_readable_backbone() -> None:
    draft = TemporalResult(
        events=[
            TemporalEvent(event_id="evt_001", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_002", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_003", timestamp=date(2024, 1, 2)),
            TemporalEvent(event_id="evt_004", timestamp=date(2024, 1, 3)),
        ],
        timeline_relations=[
            TimelineRelation(
                event_a="evt_001",
                event_b="evt_003",
                relation=TimelineRelationType.before,
            ),
            TimelineRelation(
                event_a="evt_003",
                event_b="evt_004",
                relation=TimelineRelationType.before,
            ),
        ],
    )

    result = lint_temporal_result(draft)

    assert "timestamp_order_contradiction" not in {warning.kind for warning in result.warnings}
    assert "missing_timeline_backbone" not in {warning.kind for warning in result.warnings}


def test_lint_accepts_group_timeline_backbone() -> None:
    draft = TemporalResult(
        events=[
            TemporalEvent(event_id="evt_001", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_002", timestamp=date(2024, 1, 1)),
            TemporalEvent(event_id="evt_003", timestamp=date(2024, 1, 2)),
            TemporalEvent(event_id="evt_004", timestamp=date(2024, 1, 3)),
        ],
        timeline_relations=[],
        groups=[
            TemporalGroup(
                group_id="grp_001",
                label="Initial visit",
                member_event_ids=["evt_001", "evt_002"],
                start_date=date(2024, 1, 1),
                end_date=date(2024, 1, 1),
            ),
            TemporalGroup(
                group_id="grp_002",
                label="Follow-up",
                member_event_ids=["evt_003"],
                start_date=date(2024, 1, 2),
                end_date=date(2024, 1, 2),
            ),
            TemporalGroup(
                group_id="grp_003",
                label="Treatment",
                member_event_ids=["evt_004"],
                start_date=date(2024, 1, 3),
                end_date=date(2024, 1, 3),
            ),
        ],
        group_timeline_relations=[
            GroupTimelineRelation(
                group_a="grp_001",
                group_b="grp_002",
                relation=TimelineRelationType.before,
            ),
            GroupTimelineRelation(
                group_a="grp_002",
                group_b="grp_003",
                relation=TimelineRelationType.before,
            ),
        ],
    )

    result = lint_temporal_result(draft)

    warning_kinds = {warning.kind for warning in result.warnings}
    assert "missing_timeline_backbone" not in warning_kinds
    assert "missing_group_timeline" not in warning_kinds
