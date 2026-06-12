"""Build a SQLite lookup database from UMLS MRCONSO.RRF.

Filters to English, non-suppressed terms only.

MRCONSO.RRF columns (pipe-delimited, no header):
 0: CUI    1: LAT    2: TS     3: LUI    4: STT    5: SUI
 6: ISPREF  7: AUI    8: SAUI   9: SCUI  10: SDUI  11: SAB
12: TTY   13: CODE   14: STR   15: SRL   16: SUPPRESS  17: CVF
"""

import sqlite3
from pathlib import Path

from causaract.umls._constants import DB_PATH, MRCONSO_FILE, SCHEMA_SQL

BATCH_SIZE = 50_000

# Column indices
CUI = 0
LAT = 1
TTY = 12
STR = 14
SAB = 11
SUPPRESS = 16


def build_database(
    mrconso_file: Path = MRCONSO_FILE,
    db_path: Path = DB_PATH,
) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        _load(conn, mrconso_file)
        _optimize_fts(conn)
    finally:
        conn.close()


def _load(conn: sqlite3.Connection, path: Path) -> None:
    preferred: dict[str, str] = {}
    term_batch: list[tuple[str, str, str, str]] = []
    seen_terms: set[tuple[str, str]] = set()
    total = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("|")
            if fields[LAT] != "ENG":
                continue
            if fields[SUPPRESS] == "O":
                continue

            cui = fields[CUI]
            term = fields[STR]
            source = fields[SAB]
            term_type = fields[TTY]

            # Track preferred term per CUI (TTY=PT preferred, else first seen)
            if cui not in preferred:
                preferred[cui] = term
            elif term_type == "PT":
                preferred[cui] = term

            # Deduplicate (cui, term) pairs
            key = (cui, term)
            if key in seen_terms:
                continue
            seen_terms.add(key)

            term_batch.append((cui, term, source, term_type))
            if len(term_batch) >= BATCH_SIZE:
                _flush_terms(conn, term_batch)
                total += len(term_batch)
                term_batch.clear()
                print(f"  {total:,} terms loaded...")

    if term_batch:
        _flush_terms(conn, term_batch)
        total += len(term_batch)
    conn.commit()
    print(f"  {total:,} terms loaded (final).")

    # Insert concepts with preferred terms
    concept_batch: list[tuple[str, str]] = []
    cuis_in_terms = {row[0] for row in conn.execute("SELECT DISTINCT cui FROM term")}
    for cui in cuis_in_terms:
        pt = preferred.get(cui, "")
        concept_batch.append((cui, pt))
        if len(concept_batch) >= BATCH_SIZE:
            conn.executemany(
                "INSERT INTO concept (cui, preferred_term) VALUES (?, ?)",
                concept_batch,
            )
            concept_batch.clear()
    if concept_batch:
        conn.executemany(
            "INSERT INTO concept (cui, preferred_term) VALUES (?, ?)",
            concept_batch,
        )
    conn.commit()
    print(f"  {len(cuis_in_terms):,} concepts loaded.")


def _flush_terms(conn: sqlite3.Connection, batch: list[tuple[str, str, str, str]]) -> None:
    conn.executemany(
        "INSERT INTO term (cui, term, source, term_type) VALUES (?, ?, ?, ?)",
        batch,
    )


def _optimize_fts(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO term_fts(term_fts) VALUES ('optimize')")
    conn.commit()


def main() -> None:
    print(f"Building UMLS database at {DB_PATH}")
    print(f"  Source: {MRCONSO_FILE}")
    build_database()
    print("Done.")


if __name__ == "__main__":
    main()
