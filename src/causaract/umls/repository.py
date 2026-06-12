import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from causaract.terminology import TerminologyMatch
from causaract.umls._constants import DB_PATH

_EXACT_SQL = """\
SELECT t.cui, c.preferred_term, t.term
FROM term t
JOIN concept c ON c.cui = t.cui
WHERE t.term = ? COLLATE NOCASE
GROUP BY t.cui
LIMIT ?
"""

_FTS_SQL = """\
WITH fts_matches AS (
    SELECT
        t.id AS term_id,
        t.cui AS cui,
        c.preferred_term AS preferred_term,
        t.term AS term,
        bm25(term_fts) AS score
    FROM term_fts
    JOIN term t ON t.id = term_fts.rowid
    JOIN concept c ON c.cui = t.cui
    WHERE term_fts MATCH ?
),
ranked_matches AS (
    SELECT
        term_id,
        cui,
        preferred_term,
        term,
        score,
        ROW_NUMBER() OVER (
            PARTITION BY cui
            ORDER BY score, length(term), term_id
        ) AS concept_rank
    FROM fts_matches
)
SELECT cui, preferred_term, term
FROM ranked_matches
WHERE concept_rank = 1
ORDER BY score, length(term), cui
LIMIT ?
"""


_ANCESTORS_SQL = """\
WITH RECURSIVE ancestors(cui, depth) AS (
    SELECT parent_cui, 1
    FROM hierarchy
    WHERE child_cui = ?
  UNION
    SELECT h.parent_cui, a.depth + 1
    FROM hierarchy h
    JOIN ancestors a ON a.cui = h.child_cui
    WHERE a.depth < ?
)
SELECT cui FROM ancestors
"""

_ANCESTORS_WITH_DEPTH_SQL = """\
WITH RECURSIVE ancestors(cui, depth) AS (
    SELECT parent_cui, 1
    FROM hierarchy
    WHERE child_cui = ?
  UNION
    SELECT h.parent_cui, a.depth + 1
    FROM hierarchy h
    JOIN ancestors a ON a.cui = h.child_cui
    WHERE a.depth < ?
)
SELECT cui, MIN(depth) AS depth
FROM ancestors
GROUP BY cui
"""

_SOURCE_CODE_SQL = """\
SELECT cui
FROM source_code
WHERE source = ? AND code = ?
ORDER BY cui
"""

_ASSOCIATIVE_RELATION_SQL = """\
SELECT 1
FROM umls_associative_relation
WHERE (cui_a = ? AND cui_b = ?)
   OR (cui_a = ? AND cui_b = ?)
LIMIT 1
"""

_ASSOCIATIVE_RELATION_EVIDENCE_SQL = """\
SELECT cui_a, cui_b, relation, relation_attribute, source
FROM umls_associative_relation
WHERE (cui_a = ? AND cui_b = ?)
   OR (cui_a = ? AND cui_b = ?)
ORDER BY relation_attribute, source, cui_a, cui_b
"""

_TOKEN_PATTERN = re.compile(r"\w+")


@dataclass(frozen=True)
class AssociativeRelationEvidence:
    cui_a: str
    cui_b: str
    relation: str
    relation_attribute: str
    source: str


class UmlsLookup:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        return self._conn

    def are_hierarchically_related(self, cui_a: str, cui_b: str, *, max_hops: int = 2) -> bool:
        """Check if two CUIs are related within *max_hops* in the hierarchy.

        Returns True if cui_a is an ancestor of cui_b, cui_b is an ancestor of
        cui_a, or they share a common parent (sibling check at depth 1).
        """
        if cui_a == cui_b:
            return True
        conn = self._connection()
        # Check if A is ancestor of B (B's ancestors include A)
        ancestors_b = {row[0] for row in conn.execute(_ANCESTORS_SQL, (cui_b, max_hops)).fetchall()}
        if cui_a in ancestors_b:
            return True
        # Check if B is ancestor of A
        ancestors_a = {row[0] for row in conn.execute(_ANCESTORS_SQL, (cui_a, max_hops)).fetchall()}
        if cui_b in ancestors_a:
            return True
        # Check for shared parent (sibling)
        if ancestors_a & ancestors_b:
            return True
        return False

    def hierarchy_distance(self, cui_a: str, cui_b: str, *, max_hops: int = 2) -> int | None:
        if cui_a == cui_b:
            return 0

        ancestors_a = self._ancestors_with_depth(cui_a, max_hops=max_hops)
        ancestors_b = self._ancestors_with_depth(cui_b, max_hops=max_hops)

        distances: list[int] = []
        if cui_a in ancestors_b:
            distances.append(ancestors_b[cui_a])
        if cui_b in ancestors_a:
            distances.append(ancestors_a[cui_b])
        for shared_cui in ancestors_a.keys() & ancestors_b.keys():
            distances.append(max(ancestors_a[shared_cui], ancestors_b[shared_cui]))
        return min(distances) if distances else None

    def _ancestors_with_depth(self, cui: str, *, max_hops: int) -> dict[str, int]:
        cursor = self._connection().execute(_ANCESTORS_WITH_DEPTH_SQL, (cui, max_hops))
        return {str(row[0]): int(row[1]) for row in cursor.fetchall()}

    def are_associatively_related(self, cui_a: str, cui_b: str) -> bool:
        if cui_a == cui_b:
            return True
        row = (
            self._connection()
            .execute(
                _ASSOCIATIVE_RELATION_SQL,
                (cui_a, cui_b, cui_b, cui_a),
            )
            .fetchone()
        )
        return row is not None

    def associative_relation_evidence(
        self, cui_a: str, cui_b: str
    ) -> list[AssociativeRelationEvidence]:
        cursor = self._connection().execute(
            _ASSOCIATIVE_RELATION_EVIDENCE_SQL,
            (cui_a, cui_b, cui_b, cui_a),
        )
        return [
            AssociativeRelationEvidence(
                cui_a=str(row[0]),
                cui_b=str(row[1]),
                relation=str(row[2]),
                relation_attribute=str(row[3]),
                source=str(row[4]),
            )
            for row in cursor.fetchall()
        ]

    def search(self, term: str, *, max_results: int = 10) -> list[TerminologyMatch]:
        # Try exact match first
        results = self._query(_EXACT_SQL, term, max_results)
        if results:
            return results
        # Fall back to tokenized full-text search so extra query words do not block matches.
        fts_query = _build_fts_query(term)
        if fts_query is None:
            return []
        return self._query(_FTS_SQL, fts_query, max_results)

    def _query(self, sql: str, param: str, max_results: int) -> list[TerminologyMatch]:
        cursor = self._connection().execute(sql, (param, max_results))
        return [
            TerminologyMatch(
                code=row[0],
                preferred_term=row[1],
                matched_term=row[2],
            )
            for row in cursor.fetchall()
        ]

    def cuis_for_source_code(self, source: str, code: str) -> list[str]:
        cursor = self._connection().execute(_SOURCE_CODE_SQL, (source, code))
        return [str(row[0]) for row in cursor.fetchall()]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _build_fts_query(term: str) -> str | None:
    tokens = _tokenize(term)
    if not tokens:
        return None
    return " OR ".join(_quote_fts_token(token) for token in tokens)


def _tokenize(term: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.finditer(term.casefold()):
        token = match.group(0)
        if len(token) == 1 and not token.isdigit():
            continue
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _quote_fts_token(token: str) -> str:
    escaped = token.replace('"', '""')
    return f'"{escaped}"'
