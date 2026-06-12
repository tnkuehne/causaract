from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MRCONSO_FILE = PROJECT_ROOT / "data" / "2025AB" / "META" / "MRCONSO.RRF"
MRREL_FILE = PROJECT_ROOT / "data" / "2025AB" / "META" / "MRREL.RRF"

DB_PATH = PROJECT_ROOT / "data" / "umls.db"

SOURCE_CODE_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS source_code (
    source TEXT NOT NULL,
    code TEXT NOT NULL,
    cui TEXT NOT NULL,
    term TEXT NOT NULL COLLATE NOCASE,
    PRIMARY KEY (source, code, cui)
);

CREATE INDEX IF NOT EXISTS idx_source_code_code ON source_code(source, code);
CREATE INDEX IF NOT EXISTS idx_source_code_cui ON source_code(cui);
"""

SCHEMA_SQL = f"""\
CREATE TABLE IF NOT EXISTS concept (
    cui TEXT PRIMARY KEY NOT NULL,
    preferred_term TEXT NOT NULL COLLATE NOCASE
);

CREATE TABLE IF NOT EXISTS term (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cui TEXT NOT NULL,
    term TEXT NOT NULL COLLATE NOCASE,
    source TEXT NOT NULL,
    term_type TEXT NOT NULL,
    FOREIGN KEY (cui) REFERENCES concept(cui)
);

CREATE INDEX IF NOT EXISTS idx_term_text ON term(term COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_term_cui ON term(cui);

{SOURCE_CODE_SCHEMA_SQL}

CREATE VIRTUAL TABLE IF NOT EXISTS term_fts USING fts5(
    term,
    content='term',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS term_ai AFTER INSERT ON term BEGIN
    INSERT INTO term_fts(rowid, term) VALUES (new.id, new.term);
END;

CREATE TRIGGER IF NOT EXISTS term_ad AFTER DELETE ON term BEGIN
    INSERT INTO term_fts(term_fts, rowid, term) VALUES ('delete', old.id, old.term);
END;

CREATE TRIGGER IF NOT EXISTS term_au AFTER UPDATE ON term BEGIN
    INSERT INTO term_fts(term_fts, rowid, term) VALUES ('delete', old.id, old.term);
    INSERT INTO term_fts(rowid, term) VALUES (new.id, new.term);
END;
"""

HIERARCHY_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS hierarchy (
    parent_cui TEXT NOT NULL,
    child_cui TEXT NOT NULL,
    PRIMARY KEY (parent_cui, child_cui)
);

CREATE INDEX IF NOT EXISTS idx_hierarchy_child ON hierarchy(child_cui);
"""

ASSOCIATIVE_RELATION_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS umls_associative_relation (
    cui_a TEXT NOT NULL,
    cui_b TEXT NOT NULL,
    relation TEXT NOT NULL,
    relation_attribute TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (cui_a, cui_b, relation, relation_attribute, source)
);

CREATE INDEX IF NOT EXISTS idx_umls_associative_relation_a
ON umls_associative_relation(cui_a);

CREATE INDEX IF NOT EXISTS idx_umls_associative_relation_b
ON umls_associative_relation(cui_b);
"""
