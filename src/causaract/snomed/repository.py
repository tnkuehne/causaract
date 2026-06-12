import sqlite3
from pathlib import Path

from causaract.snomed._constants import DB_PATH, FULLY_SPECIFIED_NAME_TYPE_ID
from causaract.terminology import TerminologyMatch

_SEARCH_SQL = """\
SELECT d.concept_id, fsn.term, d.term
FROM description d
JOIN description fsn ON fsn.concept_id = d.concept_id AND fsn.type_id = ?
WHERE d.term = ? COLLATE NOCASE
GROUP BY d.concept_id
LIMIT ?
"""


class SnomedLookup:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        return self._conn

    def search(self, term: str, *, max_results: int = 10) -> list[TerminologyMatch]:
        cursor = self._connection().execute(
            _SEARCH_SQL,
            (FULLY_SPECIFIED_NAME_TYPE_ID, term, max_results),
        )
        return [
            TerminologyMatch(
                code=row[0],
                preferred_term=row[1],
                matched_term=row[2],
            )
            for row in cursor.fetchall()
        ]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
