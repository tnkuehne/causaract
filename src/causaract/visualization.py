"""Graphviz DOT rendering for temporal clinical event graphs."""

from collections.abc import Mapping

from graphviz import Digraph

from causaract.models import EventCategory, ExtractionResult, TemporalResult

_CATEGORY_COLORS: dict[EventCategory, str] = {
    EventCategory.symptom: "#FF6B6B",
    EventCategory.diagnosis: "#4ECDC4",
    EventCategory.procedure: "#45B7D1",
    EventCategory.medication: "#96CEB4",
    EventCategory.lab_result: "#FFEAA7",
    EventCategory.finding: "#DDA0DD",
}


def render_temporal_graph(extraction: ExtractionResult, temporal: TemporalResult) -> str:
    """Render the temporal event graph as a DOT source string."""
    dot = Digraph(comment="Clinical Temporal Graph")
    dot.attr(rankdir="LR")

    events_by_id = {e.event_id: e for e in extraction.events}

    for event in extraction.events:
        color = _CATEGORY_COLORS.get(event.category, "#CCCCCC")
        label = f"{event.event_id}\\n{event.description}"
        dot.node(
            event.event_id,
            label=label,
            style="filled",
            fillcolor=color,
            shape="box",
            fontsize="10",
        )

    for rel in temporal.timeline_relations:
        if rel.event_a in events_by_id and rel.event_b in events_by_id:
            dot.edge(rel.event_a, rel.event_b, label=rel.relation.value, fontsize="9")

    for group in temporal.groups:
        with dot.subgraph(name=f"cluster_{group.group_id}") as cluster:
            cluster.attr(label=group.label, style="rounded,dashed", color="#888888")
            for event_id in group.member_event_ids:
                if event_id in events_by_id:
                    cluster.node(event_id)

    groups_by_id = {group.group_id: group for group in temporal.groups}
    for rel in temporal.group_timeline_relations:
        group_a = groups_by_id.get(rel.group_a)
        group_b = groups_by_id.get(rel.group_b)
        if group_a is None or group_b is None:
            continue
        event_a = _first_visible_member(group_a.member_event_ids, events_by_id)
        event_b = _first_visible_member(group_b.member_event_ids, events_by_id)
        if event_a is not None and event_b is not None:
            dot.edge(
                event_a,
                event_b,
                label=f"group {rel.relation.value}",
                fontsize="9",
                style="dashed",
            )

    return dot.source


def _first_visible_member(
    member_event_ids: list[str],
    events_by_id: Mapping[str, object],
) -> str | None:
    return next((event_id for event_id in member_event_ids if event_id in events_by_id), None)
