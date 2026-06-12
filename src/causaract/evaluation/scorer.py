"""Compare agent output against E3C ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field

from causaract.evaluation.ground_truth import E3CDocument, E3CEvent, E3CTemporalLink
from causaract.models import (
    ClinicalEvent,
    EventAssertion,
    GroupTimelineRelation,
    ProcessResult,
    TemporalGroup,
    TimelineRelation,
    TimelineRelationType,
)
from causaract.umls.repository import UmlsLookup


@dataclass
class EventScores:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    assertion_correct: int = 0
    assertion_total: int = 0
    cui_correct: int = 0
    cui_related: int = 0
    cui_total: int = 0
    matched_pairs: list[tuple[str, str]] = field(default_factory=list)

    @property
    def precision(self) -> float:
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total else 0.0

    @property
    def recall(self) -> float:
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def assertion_accuracy(self) -> float:
        return self.assertion_correct / self.assertion_total if self.assertion_total else 0.0

    @property
    def cui_accuracy(self) -> float:
        return self.cui_correct / self.cui_total if self.cui_total else 0.0

    @property
    def cui_relaxed_accuracy(self) -> float:
        """Exact matches + hierarchy-related matches."""
        return (self.cui_correct + self.cui_related) / self.cui_total if self.cui_total else 0.0


@dataclass
class TemporalScores:
    # Ordering consistency: does the agent agree with gold on "A before B"?
    ordering_consistent: int = 0
    ordering_contradicted: int = 0
    ordering_not_covered: int = 0
    # Co-temporality: does the agent agree on "A and B are co-temporal"?
    cotemporal_consistent: int = 0
    cotemporal_contradicted: int = 0
    cotemporal_not_covered: int = 0
    # Coverage
    gold_ordering_pairs: int = 0
    gold_cotemporal_pairs: int = 0
    pred_relations_evaluated: int = 0
    unmappable_gold: int = 0

    @property
    def ordering_accuracy(self) -> float:
        evaluated = self.ordering_consistent + self.ordering_contradicted
        return self.ordering_consistent / evaluated if evaluated else 0.0

    @property
    def ordering_coverage(self) -> float:
        return (
            self.ordering_consistent / self.gold_ordering_pairs if self.gold_ordering_pairs else 0.0
        )

    @property
    def cotemporal_accuracy(self) -> float:
        evaluated = self.cotemporal_consistent + self.cotemporal_contradicted
        return self.cotemporal_consistent / evaluated if evaluated else 0.0

    @property
    def cotemporal_coverage(self) -> float:
        return (
            self.cotemporal_consistent / self.gold_cotemporal_pairs
            if self.gold_cotemporal_pairs
            else 0.0
        )


@dataclass
class EvalResult:
    doc_name: str
    event_scores: EventScores
    temporal_scores: TemporalScores


def score(
    predicted: ProcessResult,
    ground_truth: E3CDocument,
    *,
    hierarchy: UmlsLookup | None = None,
) -> EvalResult:
    """Score agent output against E3C ground truth."""
    event_scores, pred_to_gold = _score_events(
        predicted.extraction.events, ground_truth, hierarchy=hierarchy
    )
    temporal_scores = _score_temporal(
        predicted.temporal.timeline_relations,
        predicted.temporal.groups,
        predicted.temporal.group_timeline_relations,
        ground_truth.temporal_links,
        pred_to_gold,
    )
    return EvalResult(
        doc_name=ground_truth.doc_name,
        event_scores=event_scores,
        temporal_scores=temporal_scores,
    )


def _span_overlap_score(a_begin: int, a_end: int, b_begin: int, b_end: int) -> float:
    """Score how well spans overlap: max of IoU and containment ratio.

    This handles E3C's single-word gold spans contained within the agent's
    longer phrase spans (e.g. gold "puffiness" inside predicted "facial puffiness").
    """
    overlap = max(0, min(a_end, b_end) - max(a_begin, b_begin))
    if overlap == 0:
        return 0.0
    union = max(a_end, b_end) - min(a_begin, b_begin)
    iou = overlap / union if union else 0.0
    # Containment: fraction of the smaller span that is covered
    smaller = min(a_end - a_begin, b_end - b_begin)
    containment = overlap / smaller if smaller else 0.0
    return max(iou, containment)


def _find_span_in_sofa(text_span: str, sofa: str) -> tuple[int, int] | None:
    """Find character offsets of a text_span in the sofa string.

    Tries exact match first, then case-insensitive.
    """
    # Exact match
    idx = sofa.find(text_span)
    if idx != -1:
        return idx, idx + len(text_span)
    # Case-insensitive
    idx = sofa.lower().find(text_span.lower())
    if idx != -1:
        return idx, idx + len(text_span)
    return None


def _map_assertion(polarity: str, modality: str) -> EventAssertion:
    if polarity == "NEG":
        return EventAssertion.absent
    if modality == "HEDGED":
        return EventAssertion.suspected
    if modality in ("HYPOTHETICAL-OTHER", "HYPOTHETICAL-IF"):
        return EventAssertion.ruled_out
    return EventAssertion.present


def _score_events(
    predicted_events: list[ClinicalEvent],
    doc: E3CDocument,
    *,
    hierarchy: UmlsLookup | None = None,
) -> tuple[EventScores, dict[str, str]]:
    """Match predicted events to gold events by span overlap.

    Returns scores and a mapping {predicted_event_id: gold_event_xmi_id}.
    """
    scores = EventScores()

    # Build CUI lookup: for each gold event, find overlapping CLINENTITY CUI
    gold_cui: dict[str, str] = {}
    for entity in doc.clinical_entities:
        if not entity.entity_id:
            continue
        for event in doc.events:
            if _span_overlap_score(event.begin, event.end, entity.begin, entity.end) > 0.0:
                gold_cui[event.xmi_id] = entity.entity_id

    # Compute IoU for all (predicted, gold) pairs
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

    # Store gold event info indexed by (begin, end) for lookup
    gold_by_span: dict[tuple[int, int], list[str]] = {}
    for g in doc.events:
        key = (g.begin, g.end)
        gold_by_span.setdefault(key, []).append(g.xmi_id)

    gold_event_map: dict[str, E3CEvent] = {g.xmi_id: g for g in doc.events}

    # Greedy matching by IoU
    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_gold: set[str] = set()
    matched_pred: set[str] = set()
    pred_to_gold: dict[str, str] = {}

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
                scores.matched_pairs.append((pred.event_id, gid))
                scores.true_positives += 1

                # Score assertion
                gold_event = gold_event_map[gid]
                expected = _map_assertion(gold_event.polarity, gold_event.contextual_modality)
                scores.assertion_total += 1
                if pred.assertion == expected:
                    scores.assertion_correct += 1

                # Score CUI
                if gid in gold_cui:
                    scores.cui_total += 1
                    pred_cui = pred.terminology_code
                    gold_c = gold_cui[gid]
                    if pred_cui == gold_c:
                        scores.cui_correct += 1
                    elif (
                        pred_cui
                        and hierarchy
                        and hierarchy.are_hierarchically_related(pred_cui, gold_c)
                    ):
                        scores.cui_related += 1

                break

    scores.false_positives = len(predicted_events) - scores.true_positives
    scores.false_negatives = len(doc.events) - scores.true_positives

    return scores, pred_to_gold


_BEFORE_ROLES = {"BEFORE"}
_COTEMPORAL_ROLES = {"CONTAINS", "OVERLAP", "SIMULTANEOUS", "BEGINS-ON", "ENDS-ON"}
_BEFORE_TYPES = {TimelineRelationType.before}
_AFTER_TYPES = {TimelineRelationType.after}


def _transitive_closure_ordering(
    before: set[tuple[str, str]],
) -> set[tuple[str, str]]:
    """Compute transitive closure: if A<B and B<C then A<C."""
    # Build adjacency list: successors[x] = {nodes after x}
    successors: dict[str, set[str]] = {}
    for a, b in before:
        successors.setdefault(a, set()).add(b)

    # For each node, BFS/DFS to find all reachable nodes
    closed: set[tuple[str, str]] = set()
    for start in successors:
        visited: set[str] = set()
        stack = list(successors.get(start, set()))
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            closed.add((start, node))
            stack.extend(successors.get(node, set()))
    return closed


def _transitive_closure_cotemporal(
    cotemporal: set[frozenset[str]],
) -> set[frozenset[str]]:
    """Compute transitive closure: if A~B and A~C then B~C."""
    # Build equivalence classes via union-find
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for pair in cotemporal:
        items = list(pair)
        if len(items) == 2:  # noqa: PLR2004
            union(items[0], items[1])

    # Rebuild: all pairs within same equivalence class
    groups: dict[str, list[str]] = {}
    all_nodes = {n for pair in cotemporal for n in pair}
    for node in all_nodes:
        root = find(node)
        groups.setdefault(root, []).append(node)

    closed: set[frozenset[str]] = set()
    for members in groups.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                closed.add(frozenset({a, b}))
    return closed


def _score_temporal(
    predicted_rels: list[TimelineRelation],
    predicted_groups: list[TemporalGroup],
    predicted_group_rels: list[GroupTimelineRelation],
    gold_links: list[E3CTemporalLink],
    pred_to_gold: dict[str, str],
) -> TemporalScores:
    """Score temporal ordering consistency between agent and gold.

    Instead of requiring exact relation type matches, we check:
    1. Ordering: if gold says A BEFORE B, does the agent agree (not contradict)?
    2. Co-temporality: if gold says A and B are co-temporal, does the agent agree?
    """
    scores = TemporalScores()

    # Build gold ordering and co-temporal pairs (using gold xmi_ids)
    gold_before: set[tuple[str, str]] = set()  # (a, b) means a is before b
    gold_cotemporal: set[frozenset[str]] = set()  # {a, b} means co-temporal

    for link in gold_links:
        if link.link_type != "event_tlink":
            continue
        if not link.source_xmi_id or not link.target_xmi_id:
            continue
        if link.role in _BEFORE_ROLES:
            gold_before.add((link.source_xmi_id, link.target_xmi_id))
        elif link.role in _COTEMPORAL_ROLES:
            gold_cotemporal.add(frozenset({link.source_xmi_id, link.target_xmi_id}))
        else:
            scores.unmappable_gold += 1

    scores.gold_ordering_pairs = len(gold_before)
    scores.gold_cotemporal_pairs = len(gold_cotemporal)

    # Build agent's ordering and grouped-event views (mapped to gold xmi_ids)
    pred_before: set[tuple[str, str]] = set()
    pred_cotemporal: set[frozenset[str]] = set()

    for rel in predicted_rels:
        gold_a = pred_to_gold.get(rel.event_a)
        gold_b = pred_to_gold.get(rel.event_b)
        if gold_a is None or gold_b is None:
            continue
        scores.pred_relations_evaluated += 1
        if rel.relation in _BEFORE_TYPES:
            pred_before.add((gold_a, gold_b))
        elif rel.relation in _AFTER_TYPES:
            pred_before.add((gold_b, gold_a))  # AFTER(a,b) = BEFORE(b,a)

    for group in predicted_groups:
        mapped_members = [
            pred_to_gold[event_id]
            for event_id in group.member_event_ids
            if event_id in pred_to_gold
        ]
        for index, event_a in enumerate(mapped_members):
            for event_b in mapped_members[index + 1 :]:
                pred_cotemporal.add(frozenset({event_a, event_b}))

    groups_by_id = {group.group_id: group for group in predicted_groups}
    for rel in predicted_group_rels:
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
        if mapped_earlier and mapped_later:
            scores.pred_relations_evaluated += 1
        for event_a in mapped_earlier:
            for event_b in mapped_later:
                if event_a != event_b:
                    pred_before.add((event_a, event_b))

    # Transitive closure: infer additional relations
    pred_before = _transitive_closure_ordering(pred_before)
    pred_cotemporal = _transitive_closure_cotemporal(pred_cotemporal)

    # Score ordering: for each gold "A before B", check agent
    for a, b in gold_before:
        if (a, b) in pred_before:
            scores.ordering_consistent += 1
        elif (b, a) in pred_before:
            scores.ordering_contradicted += 1
        elif frozenset({a, b}) in pred_cotemporal:
            scores.ordering_contradicted += 1
        else:
            scores.ordering_not_covered += 1

    # Score co-temporality: for each gold co-temporal pair, check agent
    for pair in gold_cotemporal:
        pair_tuple = tuple(pair)
        if len(pair_tuple) != 2:  # noqa: PLR2004
            continue
        a, b = pair_tuple
        if pair in pred_cotemporal:
            scores.cotemporal_consistent += 1
        elif (a, b) in pred_before or (b, a) in pred_before:
            scores.cotemporal_contradicted += 1
        else:
            scores.cotemporal_not_covered += 1

    return scores
