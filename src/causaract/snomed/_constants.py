from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONCEPT_FILE = (
    PROJECT_ROOT
    / "data"
    / "SnomedCT_InternationalRF2_PRODUCTION_20260201T120000Z"
    / "Snapshot"
    / "Terminology"
    / "sct2_Concept_Snapshot_INT_20260201.txt"
)

DESCRIPTION_FILE = (
    PROJECT_ROOT
    / "data"
    / "SnomedCT_InternationalRF2_PRODUCTION_20260201T120000Z"
    / "Snapshot"
    / "Terminology"
    / "sct2_Description_Snapshot-en_INT_20260201.txt"
)

DB_PATH = PROJECT_ROOT / "data" / "snomed.db"

FULLY_SPECIFIED_NAME_TYPE_ID = "900000000000003001"
SYNONYM_TYPE_ID = "900000000000013009"

SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS concept (
    id TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE IF NOT EXISTS description (
    id TEXT PRIMARY KEY NOT NULL,
    concept_id TEXT NOT NULL,
    type_id TEXT NOT NULL,
    term TEXT NOT NULL COLLATE NOCASE,
    FOREIGN KEY (concept_id) REFERENCES concept(id)
);

CREATE INDEX IF NOT EXISTS idx_description_term ON description(term COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_description_concept_id ON description(concept_id);
"""
