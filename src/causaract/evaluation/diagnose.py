"""Diagnose CUI accuracy gaps and temporal coverage for a single document.

Usage:
    uv run python -m causaract.evaluation.diagnose EN100017
"""

from __future__ import annotations

import sys
from pathlib import Path

from causaract.evaluation.ground_truth import (
    E3CDocument,
    parse_xmi,
)
from causaract.evaluation.scorer import (
    _find_span_in_sofa,
    _span_overlap_score,
)
from causaract.models import ClinicalEvent, ProcessResult

E3C_DIR = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "E3C-Corpus"
    / "data_annotation"
    / "English"
    / "layer1"
)
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "eval_cache"

_BEFORE_ROLES = {"BEFORE"}
_COTEMPORAL_ROLES = {"CONTAINS", "OVERLAP", "SIMULTANEOUS", "BEGINS-ON", "ENDS-ON"}


def _load_predicted(doc_id: str) -> ProcessResult:
    path = CACHE_DIR / f"{doc_id}.json"
    if not path.exists():
        print(f"Error: cached output not found at {path}")
        sys.exit(1)
    return ProcessResult.model_validate_json(path.read_text())


def _build_gold_cui_map(doc: E3CDocument) -> dict[str, str]:
    """Map gold event xmi_id -> CUI via overlapping CLINENTITY."""
    gold_cui: dict[str, str] = {}
    for entity in doc.clinical_entities:
        if not entity.entity_id:
            continue
        for event in doc.events:
            if _span_overlap_score(event.begin, event.end, entity.begin, entity.end) > 0.0:
                gold_cui[event.xmi_id] = entity.entity_id
    return gold_cui


def _match_events(
    predicted_events: list[ClinicalEvent],
    doc: E3CDocument,
) -> tuple[dict[str, str], dict[str, str]]:
    """Match predicted events to gold events by span overlap.

    Returns:
        pred_to_gold: {predicted_event_id: gold_xmi_id}
        gold_to_pred: {gold_xmi_id: predicted_event_id}
    """
    candidates: list[tuple[float, ClinicalEvent, int, int]] = []
    for pred in predicted_events:
        offsets = _find_span_in_sofa(pred.text_span, doc.sofa_string)
        if offsets is None:
            continue
        pred_begin, pred_end = offsets
        for gold in doc.events:
            iou = _span_overlap_score(pred_begin, pred_end, gold.begin, gold.end)
            if iou > 0.5:
                candidates.append((iou, pred, gold.begin, gold.end))

    gold_by_span: dict[tuple[int, int], list[str]] = {}
    for g in doc.events:
        key = (g.begin, g.end)
        gold_by_span.setdefault(key, []).append(g.xmi_id)

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_gold: set[str] = set()
    matched_pred: set[str] = set()
    pred_to_gold: dict[str, str] = {}
    gold_to_pred: dict[str, str] = {}

    for _iou, pred, g_begin, g_end in candidates:
        if pred.event_id in matched_pred:
            continue
        key = (g_begin, g_end)
        gold_ids = gold_by_span.get(key, [])
        for gid in gold_ids:
            if gid not in matched_gold:
                matched_gold.add(gid)
                matched_pred.add(pred.event_id)
                pred_to_gold[pred.event_id] = gid
                gold_to_pred[gid] = pred.event_id
                break

    return pred_to_gold, gold_to_pred


def _print_cui_table(
    predicted: ProcessResult,
    doc: E3CDocument,
    pred_to_gold: dict[str, str],
    gold_cui_map: dict[str, str],
) -> None:
    """Print table of matched events comparing agent CUI vs gold CUI."""
    events_by_id = {e.event_id: e for e in predicted.extraction.events}
    gold_events_by_id = {e.xmi_id: e for e in doc.events}

    rows: list[tuple[str, str, str, str | None, str, str]] = []
    for pred_id, gold_id in sorted(pred_to_gold.items(), key=lambda x: x[0]):
        if gold_id not in gold_cui_map:
            continue
        pred_evt = events_by_id[pred_id]
        gold_evt = gold_events_by_id[gold_id]
        gold_c = gold_cui_map[gold_id]
        agent_c = pred_evt.terminology_code
        match_label = "MATCH" if agent_c == gold_c else "MISMATCH"
        rows.append((pred_id, gold_evt.text_span, gold_c, agent_c, match_label, pred_evt.text_span))

    match_count = sum(1 for r in rows if r[4] == "MATCH")
    mismatch_count = sum(1 for r in rows if r[4] == "MISMATCH")

    print(f"\n{'=' * 100}")
    print("CUI COMPARISON FOR MATCHED EVENTS")
    print(f"{'=' * 100}")
    print(
        f"  Total with gold CUI: {len(rows)},  Matches: {match_count},"
        f"  Mismatches: {mismatch_count}"
    )
    print()

    header = (
        f"{'Pred ID':<10} {'Gold Text':<30} {'Gold CUI':<12}"
        f" {'Agent CUI':<12} {'Status':<10} {'Agent Text'}"
    )
    print(header)
    print("-" * len(header) + "-" * 30)
    for pred_id, gold_text, gold_c, agent_c, status, agent_text in rows:
        gt = gold_text[:28] + ".." if len(gold_text) > 30 else gold_text
        at = agent_text[:48] + ".." if len(agent_text) > 50 else agent_text
        ac = agent_c or "(null)"
        print(f"{pred_id:<10} {gt:<30} {gold_c:<12} {ac:<12} {status:<10} {at}")

    if mismatch_count > 0:
        print(f"\n{'=' * 100}")
        print("MISMATCH DETAILS")
        print(f"{'=' * 100}")
        for pred_id, gold_text, gold_c, agent_c, status, agent_text in rows:
            if status == "MISMATCH":
                print(f"\n  {pred_id}:")
                print(f'    Gold event text:  "{gold_text}"')
                print(f'    Agent text_span:  "{agent_text}"')
                print(f"    Gold CUI:  {gold_c}")
                print(f"    Agent CUI: {agent_c or '(null)'}")
                evt = events_by_id[pred_id]
                if evt.terminology_display:
                    print(f"    Agent display: {evt.terminology_display}")


def _print_temporal_not_covered(
    predicted: ProcessResult,
    doc: E3CDocument,
    pred_to_gold: dict[str, str],
    gold_to_pred: dict[str, str],
) -> None:
    """Print gold temporal pairs that are not covered by the agent."""
    from causaract.models import TimelineRelationType

    gold_events_by_id = {e.xmi_id: e for e in doc.events}

    _BEFORE_TYPES = {TimelineRelationType.before}
    _AFTER_TYPES = {TimelineRelationType.after}

    # Build agent's ordering/grouped-event views mapped to gold xmi_ids
    pred_before: set[tuple[str, str]] = set()
    pred_cotemporal: set[frozenset[str]] = set()

    for rel in predicted.temporal.timeline_relations:
        gold_a = pred_to_gold.get(rel.event_a)
        gold_b = pred_to_gold.get(rel.event_b)
        if gold_a is None or gold_b is None:
            continue
        if rel.relation in _BEFORE_TYPES:
            pred_before.add((gold_a, gold_b))
        elif rel.relation in _AFTER_TYPES:
            pred_before.add((gold_b, gold_a))

    for group in predicted.temporal.groups:
        mapped_members = [
            pred_to_gold[event_id]
            for event_id in group.member_event_ids
            if event_id in pred_to_gold
        ]
        for index, event_a in enumerate(mapped_members):
            for event_b in mapped_members[index + 1 :]:
                pred_cotemporal.add(frozenset({event_a, event_b}))

    groups_by_id = {group.group_id: group for group in predicted.temporal.groups}
    for rel in predicted.temporal.group_timeline_relations:
        group_a = groups_by_id.get(rel.group_a)
        group_b = groups_by_id.get(rel.group_b)
        if group_a is None or group_b is None:
            continue
        if rel.relation in _BEFORE_TYPES:
            earlier_group = group_a
            later_group = group_b
        elif rel.relation in _AFTER_TYPES:
            earlier_group = group_b
            later_group = group_a
        else:
            continue
        mapped_earlier = [
            pred_to_gold[event_id]
            for event_id in earlier_group.member_event_ids
            if event_id in pred_to_gold
        ]
        mapped_later = [
            pred_to_gold[event_id]
            for event_id in later_group.member_event_ids
            if event_id in pred_to_gold
        ]
        for event_a in mapped_earlier:
            for event_b in mapped_later:
                if event_a != event_b:
                    pred_before.add((event_a, event_b))

    # Collect not-covered ordering pairs
    ordering_not_covered: list[tuple[str, str, str]] = []
    cotemporal_not_covered: list[tuple[str, str, str]] = []

    for link in doc.temporal_links:
        if link.link_type != "event_tlink":
            continue
        if not link.source_xmi_id or not link.target_xmi_id:
            continue

        src_id = link.source_xmi_id
        tgt_id = link.target_xmi_id

        if link.role in _BEFORE_ROLES:
            if (src_id, tgt_id) not in pred_before:
                if not (
                    (tgt_id, src_id) in pred_before
                    or frozenset({src_id, tgt_id}) in pred_cotemporal
                ):
                    reason = _classify_not_covered(src_id, tgt_id, gold_to_pred)
                    ordering_not_covered.append((src_id, tgt_id, reason))
        elif link.role in _COTEMPORAL_ROLES:
            pair = frozenset({src_id, tgt_id})
            if pair not in pred_cotemporal:
                if not ((src_id, tgt_id) in pred_before or (tgt_id, src_id) in pred_before):
                    reason = _classify_not_covered(src_id, tgt_id, gold_to_pred)
                    cotemporal_not_covered.append((src_id, tgt_id, reason))

    print(f"\n{'=' * 100}")
    print("TEMPORAL PAIRS NOT COVERED BY AGENT")
    print(f"{'=' * 100}")

    print(f"\n--- Ordering (BEFORE) not covered: {len(ordering_not_covered)} ---")
    for src_id, tgt_id, reason in ordering_not_covered:
        src_text = gold_events_by_id[src_id].text_span if src_id in gold_events_by_id else "?"
        tgt_text = gold_events_by_id[tgt_id].text_span if tgt_id in gold_events_by_id else "?"
        src_mapped = "mapped" if src_id in gold_to_pred else "UNMAPPED"
        tgt_mapped = "mapped" if tgt_id in gold_to_pred else "UNMAPPED"
        print(
            f'  [{reason}] "{src_text}" ({src_id},{src_mapped})'
            f' BEFORE "{tgt_text}" ({tgt_id},{tgt_mapped})'
        )

    print(f"\n--- Co-temporal not covered: {len(cotemporal_not_covered)} ---")
    for src_id, tgt_id, reason in cotemporal_not_covered:
        src_text = gold_events_by_id[src_id].text_span if src_id in gold_events_by_id else "?"
        tgt_text = gold_events_by_id[tgt_id].text_span if tgt_id in gold_events_by_id else "?"
        src_mapped = "mapped" if src_id in gold_to_pred else "UNMAPPED"
        tgt_mapped = "mapped" if tgt_id in gold_to_pred else "UNMAPPED"
        print(
            f'  [{reason}] "{src_text}" ({src_id},{src_mapped})'
            f' CO-TEMPORAL "{tgt_text}" ({tgt_id},{tgt_mapped})'
        )


def _classify_not_covered(src_id: str, tgt_id: str, gold_to_pred: dict[str, str]) -> str:
    """Classify why a gold pair is not covered."""
    src_mapped = src_id in gold_to_pred
    tgt_mapped = tgt_id in gold_to_pred
    if not src_mapped and not tgt_mapped:
        return "both_unmapped"
    if not src_mapped:
        return "src_unmapped"
    if not tgt_mapped:
        return "tgt_unmapped"
    return "mapped_but_no_rel"


def main(doc_id: str) -> None:
    xmi_path = E3C_DIR / f"{doc_id}.xml"
    if not xmi_path.exists():
        print(f"Error: {xmi_path} not found")
        sys.exit(1)

    doc = parse_xmi(xmi_path)
    predicted = _load_predicted(doc_id)

    print(f"Document: {doc.doc_name}")
    print(f"  Gold events: {len(doc.events)}")
    print(f"  Gold entities with CUI: {sum(1 for e in doc.clinical_entities if e.entity_id)}")
    print(f"  Agent events: {len(predicted.extraction.events)}")
    print(f"  Agent timeline relations: {len(predicted.temporal.timeline_relations)}")
    print(f"  Agent temporal groups: {len(predicted.temporal.groups)}")
    print(f"  Agent group timeline relations: {len(predicted.temporal.group_timeline_relations)}")

    gold_cui_map = _build_gold_cui_map(doc)
    pred_to_gold, gold_to_pred = _match_events(predicted.extraction.events, doc)

    print(f"  Matched events: {len(pred_to_gold)}")
    print(f"  Gold events with CUI (among all gold): {len(gold_cui_map)}")

    _print_cui_table(predicted, doc, pred_to_gold, gold_cui_map)
    _print_temporal_not_covered(predicted, doc, pred_to_gold, gold_to_pred)


if __name__ == "__main__":
    doc_id = sys.argv[1] if len(sys.argv) > 1 else "EN100017"
    main(doc_id)
