"""Build curated non-hierarchical UMLS relation mappings from MRREL.RRF."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from causaract.umls._constants import ASSOCIATIVE_RELATION_SCHEMA_SQL, DB_PATH, MRREL_FILE

BATCH_SIZE = 50_000

ALLOWED_RELATION_ATTRIBUTES = frozenset(
    {
        "active_ingredient_of",
        "active_moiety_of",
        "basis_of_strength_substance_of",
        "component_of",
        "consists_of",
        "constitutes",
        "has_active_ingredient",
        "has_active_moiety",
        "has_basis_of_strength_substance",
        "has_component",
        "has_ingredient",
        "has_precise_active_ingredient",
        "ingredient_of",
        "measured_by",
        "measures",
        "precise_active_ingredient_of",
    }
)

# MRREL.RRF column indices
CUI1 = 0
REL = 3
CUI2 = 4
RELA = 7
SAB = 10
SUPPRESS = 14


def build_associative_relations(
    mrrel_file: Path = MRREL_FILE,
    db_path: Path = DB_PATH,
    *,
    relation_attributes: frozenset[str] = ALLOWED_RELATION_ATTRIBUTES,
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(ASSOCIATIVE_RELATION_SCHEMA_SQL)
        conn.execute("DELETE FROM umls_associative_relation")
        _load(conn, mrrel_file, relation_attributes=relation_attributes)
    finally:
        conn.close()


def _load(
    conn: sqlite3.Connection,
    path: Path,
    *,
    relation_attributes: frozenset[str],
) -> None:
    batch: list[tuple[str, str, str, str, str]] = []
    total = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("|")
            relation_attribute = fields[RELA]
            if fields[REL] != "RO":
                continue
            if relation_attribute not in relation_attributes:
                continue
            if fields[SUPPRESS] == "O":
                continue

            batch.append(
                (
                    fields[CUI1],
                    fields[CUI2],
                    fields[REL],
                    relation_attribute,
                    fields[SAB],
                )
            )
            if len(batch) >= BATCH_SIZE:
                _flush(conn, batch)
                total += len(batch)
                batch.clear()
                print(f"  {total:,} associative relation rows scanned...")

    if batch:
        _flush(conn, batch)
        total += len(batch)
    conn.commit()
    row_count = conn.execute("SELECT COUNT(*) FROM umls_associative_relation").fetchone()[0]
    print(f"  {row_count:,} associative relations loaded from {total:,} candidate rows.")


def _flush(conn: sqlite3.Connection, batch: list[tuple[str, str, str, str, str]]) -> None:
    conn.executemany(
        """
        INSERT OR IGNORE INTO umls_associative_relation
            (cui_a, cui_b, relation, relation_attribute, source)
        VALUES (?, ?, ?, ?, ?)
        """,
        batch,
    )


def main() -> None:
    print(f"Building curated UMLS associative relations in {DB_PATH}")
    print(f"  Source: {MRREL_FILE}")
    print(f"  Relation attributes: {', '.join(sorted(ALLOWED_RELATION_ATTRIBUTES))}")
    build_associative_relations()
    print("Done.")


if __name__ == "__main__":
    main()
