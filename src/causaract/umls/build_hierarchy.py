"""Add hierarchy table to the UMLS SQLite database from MRREL.RRF.

Extracts parent-child CUI pairs from PAR relationships.

MRREL.RRF columns (pipe-delimited, no header):
 0: CUI1   1: AUI1   2: STYPE1   3: REL   4: CUI2
 5: AUI2   6: STYPE2  7: RELA    8: RUI   9: SRUI
10: SAB   11: SL     12: RG     13: DIR  14: SUPPRESS  15: CVF
"""

import sqlite3
from pathlib import Path

from causaract.umls._constants import DB_PATH, HIERARCHY_SCHEMA_SQL, MRREL_FILE

BATCH_SIZE = 50_000

# Column indices
CUI1 = 0
REL = 3
CUI2 = 4
SUPPRESS = 14


def build_hierarchy(
    mrrel_file: Path = MRREL_FILE,
    db_path: Path = DB_PATH,
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(HIERARCHY_SCHEMA_SQL)
        _load(conn, mrrel_file)
    finally:
        conn.close()


def _load(conn: sqlite3.Connection, path: Path) -> None:
    seen: set[tuple[str, str]] = set()
    batch: list[tuple[str, str]] = []
    total = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("|")
            if fields[REL] != "PAR":
                continue
            if fields[SUPPRESS] == "O":
                continue
            # REL describes CUI2's relationship TO CUI1
            # PAR means CUI2 is parent of CUI1
            parent = fields[CUI2]
            child = fields[CUI1]
            key = (parent, child)
            if key in seen:
                continue
            seen.add(key)

            batch.append(key)
            if len(batch) >= BATCH_SIZE:
                conn.executemany(
                    "INSERT OR IGNORE INTO hierarchy (parent_cui, child_cui) VALUES (?, ?)",
                    batch,
                )
                total += len(batch)
                batch.clear()
                print(f"  {total:,} pairs loaded...")

    if batch:
        conn.executemany(
            "INSERT OR IGNORE INTO hierarchy (parent_cui, child_cui) VALUES (?, ?)",
            batch,
        )
        total += len(batch)
    conn.commit()
    print(f"  {total:,} pairs loaded (final).")


def main() -> None:
    print(f"Adding hierarchy to {DB_PATH}")
    print(f"  Source: {MRREL_FILE}")
    build_hierarchy()
    print("Done.")


if __name__ == "__main__":
    main()
