from pathlib import Path

from causaract.umls.build_db import build_database
from causaract.umls.repository import UmlsLookup


def test_umls_lookup_uses_exact_match_then_fts_fallback(tmp_path: Path) -> None:
    mrconso_path = tmp_path / "MRCONSO.RRF"
    db_path = tmp_path / "umls.db"
    mrconso_path.write_text(
        "\n".join(
            [
                _mrconso_row("C0001", "metformin", tty="PT"),
                _mrconso_row("C0002", "cisplatin", tty="PT"),
                _mrconso_row("C0003", "etoposide", tty="PT"),
                _mrconso_row("C0004", "GLP-1 receptor agonist", tty="PT"),
                _mrconso_row("C0005", "chest CT", tty="PT"),
                _mrconso_row("C0006", "CT of chest", tty="PT"),
                _mrconso_row("C0007", "FDG PET CT", tty="PT"),
                _mrconso_row("C0008", "low-dose CT screening", tty="PT"),
                _mrconso_row("C0009", "cisplatin plus etoposide", tty="PT"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    build_database(mrconso_file=mrconso_path, db_path=db_path)

    lookup = UmlsLookup(db_path)
    try:
        assert lookup.search("metformin")[0].matched_term == "metformin"
        assert lookup.search("cisplatin")[0].matched_term == "cisplatin"
        assert lookup.search("etoposide")[0].matched_term == "etoposide"

        assert lookup.search("GLP-1 receptor agonist therapy")
        assert lookup.search("contrast-enhanced CT of the chest and abdomen")
        assert lookup.search("cisplatin plus etoposide")
        assert lookup.search("FDG PET CT")
        assert lookup.search("low-dose CT screening")

        chest_ct_matches = {
            match.matched_term
            for match in lookup.search("contrast-enhanced CT of the chest and abdomen")
        }
        assert chest_ct_matches & {"chest CT", "CT of chest"}
    finally:
        lookup.close()


def _mrconso_row(cui: str, term: str, *, tty: str) -> str:
    fields = [""] * 18
    fields[0] = cui
    fields[1] = "ENG"
    fields[11] = "TEST"
    fields[12] = tty
    fields[14] = term
    fields[16] = "N"
    return "|".join(fields)
