"""Deterministic event extraction baselines."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from causaract.models import ClinicalEvent, EventAssertion, EventCategory, ExtractionResult
from causaract.umls._constants import DB_PATH

_SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]|\n|$)")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+/-]*|\d+(?:[./-]\d+)*")
_EXACT_TERM_SQL = """\
SELECT t.cui, c.preferred_term, t.term
FROM term t
JOIN concept c ON c.cui = t.cui
WHERE t.term = ? COLLATE NOCASE
GROUP BY t.cui
ORDER BY length(t.term), t.cui
LIMIT 1
"""

_NEGATION_RE = re.compile(r"\b(no|not|denies|denied|without|negative for|free of)\b", re.I)
_SUSPECTED_RE = re.compile(
    r"\b(possible|suspected|concern(?:ing)? for|cannot exclude|likely)\b",
    re.I,
)
_RULED_OUT_RE = re.compile(r"\b(ruled out|excluded)\b", re.I)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}
_DENYLIST = {
    "date",
    "day",
    "female",
    "male",
    "patient",
    "year",
    "years",
}
_SHORT_ALLOWED = {"ct", "mri", "pet", "cbc", "ecg", "ekg", "ace", "arb"}


@dataclass(frozen=True)
class _TokenSpan:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _MentionCandidate:
    text_span: str
    start: int
    end: int
    cui: str
    preferred_term: str


class UmlsExactMatcher:
    """Exact UMLS term matcher over note n-grams."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._conn = sqlite3.connect(db_path)
        self._cache: dict[str, tuple[str, str] | None] = {}

    def close(self) -> None:
        self._conn.close()

    def extract(self, note_text: str, *, max_ngram: int = 6) -> ExtractionResult:
        tokens = list(_token_spans(note_text))
        candidates: list[_MentionCandidate] = []
        for start_index in range(len(tokens)):
            for end_index in range(start_index + 1, min(len(tokens), start_index + max_ngram) + 1):
                token_slice = tokens[start_index:end_index]
                if not _valid_ngram(token_slice):
                    continue
                phrase = note_text[token_slice[0].start : token_slice[-1].end]
                match = self._lookup(phrase)
                if match is None:
                    continue
                candidates.append(
                    _MentionCandidate(
                        text_span=phrase,
                        start=token_slice[0].start,
                        end=token_slice[-1].end,
                        cui=match[0],
                        preferred_term=match[1],
                    )
                )
        selected = _select_non_overlapping_mentions(candidates)
        return ExtractionResult(
            events=[
                ClinicalEvent(
                    event_id=f"evt_{index:03d}",
                    category=EventCategory.finding,
                    assertion=_assertion_for_text(
                        _sentence_containing(note_text, candidate.start, candidate.end)
                    ),
                    description=candidate.preferred_term,
                    text_span=candidate.text_span,
                    terminology_code=candidate.cui,
                    terminology_display=candidate.preferred_term,
                    temporal_expression=None,
                )
                for index, candidate in enumerate(selected, start=1)
            ],
            notes="Deterministic exact UMLS n-gram mention baseline.",
        )

    def _lookup(self, phrase: str) -> tuple[str, str] | None:
        key = _normalize_phrase(phrase)
        if key in self._cache:
            return self._cache[key]
        row = self._conn.execute(_EXACT_TERM_SQL, (phrase,)).fetchone()
        match = (str(row[0]), str(row[1])) if row is not None else None
        self._cache[key] = match
        return match


def sentence_segmentation_baseline(note_text: str) -> ExtractionResult:
    events: list[ClinicalEvent] = []
    for sentence in _candidate_sentences(note_text):
        events.append(
            ClinicalEvent(
                event_id=f"evt_{len(events) + 1:03d}",
                category=EventCategory.finding,
                assertion=_assertion_for_text(sentence),
                description=_compact_whitespace(sentence),
                text_span=_compact_whitespace(sentence),
                terminology_code=None,
                terminology_display=None,
                temporal_expression=None,
            )
        )
    return ExtractionResult(
        events=events,
        notes="Deterministic sentence segmentation baseline.",
    )


def terminology_mention_baseline(note_text: str, *, db_path: Path = DB_PATH) -> ExtractionResult:
    matcher = UmlsExactMatcher(db_path)
    try:
        return matcher.extract(note_text)
    finally:
        matcher.close()


def _sentences(text: str) -> list[str]:
    return [_compact_whitespace(match.group(0)) for match in _SENTENCE_RE.finditer(text)]


def _candidate_sentences(text: str) -> list[str]:
    return _sentences(text)


def _assertion_for_text(text: str) -> EventAssertion:
    if _RULED_OUT_RE.search(text):
        return EventAssertion.ruled_out
    if _NEGATION_RE.search(text):
        return EventAssertion.absent
    if _SUSPECTED_RE.search(text):
        return EventAssertion.suspected
    return EventAssertion.present


def _token_spans(text: str) -> list[_TokenSpan]:
    return [
        _TokenSpan(text=match.group(0), start=match.start(), end=match.end())
        for match in _TOKEN_RE.finditer(text)
    ]


def _valid_ngram(tokens: list[_TokenSpan]) -> bool:
    normalized = [_normalize_phrase(token.text) for token in tokens]
    if not normalized:
        return False
    if normalized[0] in _STOPWORDS or normalized[-1] in _STOPWORDS:
        return False
    if all(token in _STOPWORDS for token in normalized):
        return False
    phrase = " ".join(normalized)
    if phrase in _DENYLIST:
        return False
    if len(tokens) == 1:
        token = normalized[0]
        return token in _SHORT_ALLOWED or (len(token) >= 5 and token not in _DENYLIST)
    return any(token not in _STOPWORDS for token in normalized)


def _select_non_overlapping_mentions(
    candidates: list[_MentionCandidate],
    *,
    max_mentions: int = 200,
) -> list[_MentionCandidate]:
    ordered = sorted(
        candidates,
        key=lambda candidate: (-(candidate.end - candidate.start), candidate.start, candidate.end),
    )
    selected: list[_MentionCandidate] = []
    occupied: list[tuple[int, int]] = []
    for candidate in ordered:
        if any(candidate.start < end and candidate.end > start for start, end in occupied):
            continue
        selected.append(candidate)
        occupied.append((candidate.start, candidate.end))
        if len(selected) >= max_mentions:
            break
    return sorted(selected, key=lambda candidate: (candidate.start, candidate.end))


def _sentence_containing(text: str, start: int, end: int) -> str:
    for match in _SENTENCE_RE.finditer(text):
        if match.start() <= start and end <= match.end():
            return _compact_whitespace(match.group(0))
    return text[start:end]


def _compact_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def _normalize_phrase(text: str) -> str:
    return " ".join(match.group(0).casefold() for match in _TOKEN_RE.finditer(text))
