"""Build UMLS source-vocabulary code mappings from MRCONSO.RRF."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from causaract.umls._constants import DB_PATH, MRCONSO_FILE, SOURCE_CODE_SCHEMA_SQL

BATCH_SIZE = 50_000
DEFAULT_SOURCES = frozenset({"SNOMEDCT_US", "LNC", "RXNORM"})

# MRCONSO.RRF column indices
CUI = 0
LAT = 1
SAB = 11
CODE = 13
STR = 14
SUPPRESS = 16


def build_source_code_map(
    mrconso_file: Path = MRCONSO_FILE,
    db_path: Path = DB_PATH,
    *,
    sources: frozenset[str] = DEFAULT_SOURCES,
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SOURCE_CODE_SCHEMA_SQL)
        conn.execute("DELETE FROM source_code")
        _load_source_codes(conn, mrconso_file, sources=sources)
    finally:
        conn.close()


def _load_source_codes(
    conn: sqlite3.Connection,
    path: Path,
    *,
    sources: frozenset[str],
) -> None:
    batch: list[tuple[str, str, str, str]] = []
    total = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("|")
            source = fields[SAB]
            if source not in sources:
                continue
            if fields[LAT] != "ENG":
                continue
            if fields[SUPPRESS] == "O":
                continue

            code = fields[CODE]
            if not code:
                continue

            batch.append((source, code, fields[CUI], fields[STR]))
            if len(batch) >= BATCH_SIZE:
                _flush_source_codes(conn, batch)
                total += len(batch)
                batch.clear()
                print(f"  {total:,} source-code rows scanned...")

    if batch:
        _flush_source_codes(conn, batch)
        total += len(batch)
    conn.commit()
    row_count = conn.execute("SELECT COUNT(*) FROM source_code").fetchone()[0]
    print(f"  {row_count:,} source-code mappings loaded from {total:,} candidate rows.")


def _flush_source_codes(conn: sqlite3.Connection, batch: list[tuple[str, str, str, str]]) -> None:
    conn.executemany(
        """
        INSERT OR IGNORE INTO source_code (source, code, cui, term)
        VALUES (?, ?, ?, ?)
        """,
        batch,
    )


def main() -> None:
    print(f"Building UMLS source-code map in {DB_PATH}")
    print(f"  Source: {MRCONSO_FILE}")
    print(f"  Vocabularies: {', '.join(sorted(DEFAULT_SOURCES))}")
    build_source_code_map()
    print("Done.")


if __name__ == "__main__":
    main()
