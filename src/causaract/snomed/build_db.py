import csv
import sqlite3
import sys
from pathlib import Path

from causaract.snomed._constants import (
    CONCEPT_FILE,
    DB_PATH,
    DESCRIPTION_FILE,
    FULLY_SPECIFIED_NAME_TYPE_ID,
    SCHEMA_SQL,
    SYNONYM_TYPE_ID,
)

csv.field_size_limit(sys.maxsize)

BATCH_SIZE = 10_000

ALLOWED_TYPE_IDS = {FULLY_SPECIFIED_NAME_TYPE_ID, SYNONYM_TYPE_ID}


def build_database(
    concept_file: Path = CONCEPT_FILE,
    description_file: Path = DESCRIPTION_FILE,
    db_path: Path = DB_PATH,
) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        _load_concepts(conn, concept_file)
        _load_descriptions(conn, description_file)
    finally:
        conn.close()


def _load_concepts(conn: sqlite3.Connection, path: Path) -> None:
    batch: list[tuple[str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["active"] != "1":
                continue
            batch.append((row["id"],))
            if len(batch) >= BATCH_SIZE:
                conn.executemany("INSERT INTO concept (id) VALUES (?)", batch)
                batch.clear()
    if batch:
        conn.executemany("INSERT INTO concept (id) VALUES (?)", batch)
    conn.commit()


def _load_descriptions(conn: sqlite3.Connection, path: Path) -> None:
    batch: list[tuple[str, str, str, str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["active"] != "1":
                continue
            if row["typeId"] not in ALLOWED_TYPE_IDS:
                continue
            batch.append((row["id"], row["conceptId"], row["typeId"], row["term"]))
            if len(batch) >= BATCH_SIZE:
                conn.executemany(
                    "INSERT INTO description (id, concept_id, type_id, term) VALUES (?, ?, ?, ?)",
                    batch,
                )
                batch.clear()
    if batch:
        conn.executemany(
            "INSERT INTO description (id, concept_id, type_id, term) VALUES (?, ?, ?, ?)",
            batch,
        )
    conn.commit()


def main() -> None:
    print(f"Building SNOMED database at {DB_PATH}")
    print(f"  Concept file:     {CONCEPT_FILE}")
    print(f"  Description file: {DESCRIPTION_FILE}")
    build_database()
    print("Done.")


if __name__ == "__main__":
    main()
