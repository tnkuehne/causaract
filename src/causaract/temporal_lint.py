"""Interpretability linting for temporal clinical event timelines."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from causaract.models import TemporalResult, TimelineRelationType

LintSeverity = Literal["low", "medium", "high"]


class TemporalGraphLintWarning(BaseModel):
    severity: LintSeverity
    kind: str
    message: str
    event_ids: list[str] = Field(default_factory=list)


class TemporalGraphLintResult(BaseModel):
    event_count: int
    timeline_relation_count: int
    group_count: int
    group_timeline_relation_count: int
    timeline_component_count: int
    dated_group_count: int
    warnings: list[TemporalGraphLintWarning]


def lint_temporal_result(draft: TemporalResult) -> TemporalGraphLintResult:
    """Return timeline-quality warnings without changing the temporal result."""
    event_ids = [event.event_id for event in draft.events]
    event_id_set = set(event_ids)
    relation_count = len(draft.timeline_relations)
    group_relation_count = len(draft.group_timeline_relations)
    warnings: list[TemporalGraphLintWarning] = []

    unknown_relation_refs = sorted(
        {
            event_id
            for relation in draft.timeline_relations
            for event_id in (relation.event_a, relation.event_b)
            if event_id not in event_id_set
        }
    )
    if unknown_relation_refs:
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="unknown_timeline_event_reference",
                message="Some timeline relations reference event IDs that are not present.",
                event_ids=unknown_relation_refs,
            )
        )

    unknown_group_refs = sorted(
        {
            event_id
            for group in draft.groups
            for event_id in group.member_event_ids
            if event_id not in event_id_set
        }
    )
    if unknown_group_refs:
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="unknown_group_event_reference",
                message="Some temporal groups reference event IDs that are not present.",
                event_ids=unknown_group_refs,
            )
        )

    group_ids = {group.group_id for group in draft.groups}
    unknown_group_relation_refs = sorted(
        {
            group_id
            for relation in draft.group_timeline_relations
            for group_id in (relation.group_a, relation.group_b)
            if group_id not in group_ids
        }
    )
    if unknown_group_relation_refs:
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="unknown_group_timeline_reference",
                message="Some group timeline relations reference group IDs that are not present.",
                event_ids=unknown_group_relation_refs,
            )
        )

    if _duplicate_relations(draft):
        warnings.append(
            TemporalGraphLintWarning(
                severity="low",
                kind="duplicate_timeline_relation",
                message=(
                    "The timeline contains duplicate relations that do not add interpretive value."
                ),
            )
        )

    implied_edges = _implied_timeline_edges(draft)
    timeline_component_count = _timeline_component_count(event_ids, implied_edges)
    dated_groups = _events_by_date(draft)
    dated_group_count = len(dated_groups)
    implied_relation_count = len(implied_edges)

    if event_ids and implied_relation_count == 0 and dated_group_count > 1:
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="missing_timeline_backbone",
                message=(
                    "The result has multiple dated parts of the journey but no BEFORE/AFTER "
                    "event or group timeline relations, so it cannot be followed as a timeline."
                ),
            )
        )
    elif event_ids and implied_relation_count / len(event_ids) < 0.2 and dated_group_count > 2:
        warnings.append(
            TemporalGraphLintWarning(
                severity="medium",
                kind="thin_timeline_backbone",
                message=(
                    "The result has very few implied BEFORE/AFTER relations compared with the "
                    "number of events and dated groups. It may be difficult to inspect as a "
                    "patient journey."
                ),
            )
        )

    if event_ids and implied_relation_count / len(event_ids) > 2.5:
        warnings.append(
            TemporalGraphLintWarning(
                severity="medium",
                kind="dense_timeline",
                message=(
                    "The timeline contains many ordering relations per event. A dense pairwise "
                    "timeline may be hard to inspect visually."
                ),
            )
        )

    if len(event_ids) >= 10 and timeline_component_count > max(4, len(event_ids) // 5):
        warnings.append(
            TemporalGraphLintWarning(
                severity="medium",
                kind="fragmented_timeline",
                message=(
                    "The BEFORE/AFTER timeline is highly fragmented. Groups can explain local "
                    "structure, but the timeline should still show how the episode progresses."
                ),
            )
        )

    if len(draft.groups) > 1 and group_relation_count == 0:
        warnings.append(
            TemporalGraphLintWarning(
                severity="medium",
                kind="missing_group_timeline",
                message=(
                    "The result has multiple groups but no group_timeline_relations. The grouped "
                    "patient journey may not have a readable backbone."
                ),
            )
        )

    timestamp_contradictions = _timestamp_contradictions(draft)
    if timestamp_contradictions:
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="timestamp_order_contradiction",
                message="Some BEFORE/AFTER relations contradict the resolved event timestamps.",
                event_ids=timestamp_contradictions[:12],
            )
        )

    if _has_timeline_cycle(draft):
        warnings.append(
            TemporalGraphLintWarning(
                severity="high",
                kind="timeline_cycle",
                message=(
                    "The BEFORE/AFTER relations contain a cycle, so the timeline is contradictory."
                ),
            )
        )

    missing_adjacent_groups = _missing_adjacent_dated_group_links(draft)
    if missing_adjacent_groups:
        warnings.append(
            TemporalGraphLintWarning(
                severity="medium",
                kind="unlinked_adjacent_dated_groups",
                message=(
                    "Some adjacent dated groups are not connected through BEFORE/AFTER relations. "
                    "The timeline may not show progression between successive parts of the note."
                ),
                event_ids=missing_adjacent_groups[:12],
            )
        )

    return TemporalGraphLintResult(
        event_count=len(event_ids),
        timeline_relation_count=relation_count,
        group_count=len(draft.groups),
        group_timeline_relation_count=group_relation_count,
        timeline_component_count=timeline_component_count,
        dated_group_count=dated_group_count,
        warnings=warnings,
    )


def _duplicate_relations(draft: TemporalResult) -> set[tuple[str, str, TimelineRelationType]]:
    seen: set[tuple[str, str, TimelineRelationType]] = set()
    duplicates: set[tuple[str, str, TimelineRelationType]] = set()
    for relation in draft.timeline_relations:
        key = (relation.event_a, relation.event_b, relation.relation)
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return duplicates


def _timeline_component_count(
    event_ids: list[str],
    edges: set[tuple[str, str]],
) -> int:
    if not event_ids:
        return 0
    parent = {event_id: event_id for event_id in event_ids}

    def find(event_id: str) -> str:
        while parent[event_id] != event_id:
            parent[event_id] = parent[parent[event_id]]
            event_id = parent[event_id]
        return event_id

    def union(event_a: str, event_b: str) -> None:
        if event_a not in parent or event_b not in parent:
            return
        root_a = find(event_a)
        root_b = find(event_b)
        if root_a != root_b:
            parent[root_b] = root_a

    for event_a, event_b in edges:
        union(event_a, event_b)
    return len({find(event_id) for event_id in event_ids})


def _timeline_edges(draft: TemporalResult) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    valid_event_ids = {event.event_id for event in draft.events}
    for relation in draft.timeline_relations:
        if relation.event_a not in valid_event_ids or relation.event_b not in valid_event_ids:
            continue
        if relation.relation == TimelineRelationType.before:
            edges.add((relation.event_a, relation.event_b))
        elif relation.relation == TimelineRelationType.after:
            edges.add((relation.event_b, relation.event_a))
    return edges


def _implied_timeline_edges(draft: TemporalResult) -> set[tuple[str, str]]:
    edges = set(_timeline_edges(draft))
    groups_by_id = {group.group_id: group for group in draft.groups}
    valid_event_ids = {event.event_id for event in draft.events}
    for relation in draft.group_timeline_relations:
        group_a = groups_by_id.get(relation.group_a)
        group_b = groups_by_id.get(relation.group_b)
        if group_a is None or group_b is None:
            continue
        if relation.relation == TimelineRelationType.before:
            earlier_group = group_a
            later_group = group_b
        else:
            earlier_group = group_b
            later_group = group_a
        for event_a in earlier_group.member_event_ids:
            if event_a not in valid_event_ids:
                continue
            for event_b in later_group.member_event_ids:
                if event_b in valid_event_ids and event_a != event_b:
                    edges.add((event_a, event_b))
    return edges


def _timestamp_contradictions(draft: TemporalResult) -> list[str]:
    timestamp_by_event = {
        event.event_id: event.timestamp for event in draft.events if event.timestamp is not None
    }
    contradictions: list[str] = []
    for earlier, later in _implied_timeline_edges(draft):
        earlier_timestamp = timestamp_by_event.get(earlier)
        later_timestamp = timestamp_by_event.get(later)
        if (
            earlier_timestamp is not None
            and later_timestamp is not None
            and earlier_timestamp > later_timestamp
        ):
            contradictions.extend([earlier, later])
    return list(dict.fromkeys(contradictions))


def _has_timeline_cycle(draft: TemporalResult) -> bool:
    graph: dict[str, set[str]] = {event.event_id: set() for event in draft.events}
    indegree = {event.event_id: 0 for event in draft.events}
    for earlier, later in _implied_timeline_edges(draft):
        if earlier not in graph or later not in graph or later in graph[earlier]:
            continue
        graph[earlier].add(later)
        indegree[later] += 1
    queue = deque(event_id for event_id, degree in indegree.items() if degree == 0)
    visited = 0
    while queue:
        event_id = queue.popleft()
        visited += 1
        for target in graph[event_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    return visited != len(graph)


def _events_by_date(draft: TemporalResult) -> dict[date, list[str]]:
    dated_groups: dict[date, list[str]] = defaultdict(list)
    for event in draft.events:
        if event.timestamp is not None:
            dated_groups[event.timestamp].append(event.event_id)
    return dated_groups


def _missing_adjacent_dated_group_links(draft: TemporalResult) -> list[str]:
    dated_groups = _events_by_date(draft)
    if len(dated_groups) < 3:
        return []

    closure = _transitive_closure(_implied_timeline_edges(draft))
    missing: list[str] = []
    sorted_dates = sorted(dated_groups)
    for earlier_date, later_date in zip(sorted_dates, sorted_dates[1:], strict=False):
        earlier_events = dated_groups[earlier_date]
        later_events = dated_groups[later_date]
        has_forward_link = any(
            (earlier_event, later_event) in closure
            for earlier_event in earlier_events
            for later_event in later_events
        )
        has_reverse_link = any(
            (later_event, earlier_event) in closure
            for earlier_event in earlier_events
            for later_event in later_events
        )
        if not has_forward_link and not has_reverse_link:
            missing.extend([earlier_events[0], later_events[0]])
    return list(dict.fromkeys(missing))


def _transitive_closure(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    successors: dict[str, set[str]] = defaultdict(set)
    for source, target in edges:
        successors[source].add(target)

    closure = set(edges)
    for source in list(successors):
        stack = list(successors[source])
        seen: set[str] = set()
        while stack:
            target = stack.pop()
            if target in seen:
                continue
            seen.add(target)
            closure.add((source, target))
            stack.extend(successors.get(target, set()) - seen)
    return closure
