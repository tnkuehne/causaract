"""One-off cleanup for unstable PDF text artifacts in guideline text files."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPLACEMENTS: dict[str, str] = {
    "\u00a0": " ",  # non-breaking space
    "\u00ad": "",  # soft hyphen
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2212": "-",  # minus sign
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2026": "...",
    "\u2022": "-",
    "\u2020": "",
    "\u2021": "",
    "\u00a7": " section ",
    "\u00b6": " paragraph ",
    "\u00a9": "(c)",
    "\u00ae": "(R)",
    "\u2122": "TM",
    "\u2116": "No.",
    "\u00b0": " degrees",
    "\u00b1": "+/-",
    "\u00b5": "micro",
    "\u00b7": ".",
    "\u00a1": "!",
    "\u00a3": "GBP",
    "\u00a5": "JPY",
    "\u00bf": "?",
    "\u00d7": "x",
    "\u00f7": "/",
    "\u00bc": "1/4",
    "\u00bd": "1/2",
    "\u00aa": "a",
    "\u00c6": "AE",
    "\u00d8": "O",
    "\u00df": "ss",
    "\u00e6": "ae",
    "\u00f8": "o",
    "\u0141": "L",
    "\u0142": "l",
    "\u0152": "OE",
    "\u0153": "oe",
    "\u00fe": "th",
    "\u0131": "i",
    "\u20ac": "EUR",
    "\u03a6": "Phi",
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u03b5": "epsilon",
    "\u03ba": "kappa",
    "\u03bc": "micro",
    "\u03bd": "nu",
    "\u03c0": "pi",
    "\u03c1": "rho",
    "\u03c3": "sigma",
    "\u03c4": "tau",
    "\u03c5": "upsilon",
    "\u03cd": "upsilon",
    "\u03c6": "phi",
    "\u03c7": "chi",
    "\u03c9": "omega",
    "\u0394": "Delta",
    "\u03a9": "Omega",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2191": "up",
    "\u2193": "down",
    "\u2190": "<-",
    "\u2192": "->",
    "\u2194": "<->",
    "\u2205": "empty",
    "\u2217": "*",
    "\u221e": "infinity",
    "\u2225": "parallel",
    "\u221a": "sqrt",
    "\u223c": "~",
    "\u2248": "~",
    "\u2295": "(+)",
    "\u2296": "(-)",
    "\u2299": "(dot)",
    "\u22c0": "and",
    "\u22c2": "intersection",
    "\u22cd": "~",
    "\u22d2": "~",
    "\u22ee": "...",
    "\u22ef": "...",
    "\u2a7d": "<=",
    "\u2a7e": ">=",
    "\u25cb": "o",
    "\u25a0": "[square]",
    "\u25a1": "[square]",
    "\u25aa": "-",
    "\u25cf": "-",
    "\u25c6": "[diamond]",
    "\u25c7": "[diamond]",
    "\u2666": "[diamond]",
    "\u25b6": ">",
    "\u25ce": "circle",
    "\u2610": "[ ]",
    "\u2611": "[x]",
    "\u2605": "star",
    "\u2606": "star",
    "\u2640": "female",
    "\u2642": "male",
    "\u2713": "check",
    "\u2714": "check",
    "\u2717": "x",
    "\u2718": "x",
    "\u27a2": "->",
    "\u26a0": "warning",
    "\u26be": "baseball",
    "\u2080": "0",
    "\u2081": "1",
    "\u2082": "2",
    "\u2083": "3",
    "\u2084": "4",
    "\u2085": "5",
    "\u2086": "6",
    "\u2087": "7",
    "\u2088": "8",
    "\u2089": "9",
    "\u208b": "-",
    "\u00b2": "2",
    "\u00b3": "3",
    "\u2070": "0",
    "\u00b9": "1",
    "\u2074": "4",
    "\u2075": "5",
    "\u2076": "6",
    "\u2077": "7",
    "\u2078": "8",
    "\u2079": "9",
    "\u207a": "+",
    "\u207b": "-",
    "\u207d": "(",
    "\u207e": ")",
    "\u207f": "n",
    "\u2090": "a",
    "\u2095": "h",
    "\u2097": "l",
    "\u2099": "n",
    "\u209a": "p",
    "\u209c": "t",
    "\u1d43": "a",
    "\u1d47": "b",
    "\u1d48": "d",
    "\u1d49": "e",
    "\u1d4a": "e",
    "\u1d4b": "e",
    "\u1d4c": "e",
    "\u1d4d": "g",
    "\u1d4e": "",
    "\u1d4f": "k",
    "\u1d50": "m",
    "\u1d51": "n",
    "\u1d52": "o",
    "\u1d53": "o",
    "\u1d54": "",
    "\u1d55": "",
    "\u1d56": "p",
    "\u1d57": "t",
    "\u1d58": "u",
    "\u1d59": "u",
    "\u1d5b": "v",
    "\u1d61": "x",
    "\u1d5e": "gamma",
    "\u1d5f": "delta",
    "\u1d62": "i",
    "\u1d63": "r",
    "\u1d9c": "c",
    "\u1da0": "f",
    "\u02b0": "h",
    "\u02b1": "h",
    "\u02b2": "j",
    "\u02b3": "r",
    "\u02b9": "'",
    "\u02c2": "<",
    "\u02c3": ">",
    "\u02e1": "l",
    "\u02e2": "s",
    "\u02e3": "x",
    "\u02e4": "h",
    "\u2032": "'",
    "\u2044": "/",
    "\u2016": "parallel",
    "\u2003": " ",
    "\u2061": "",
    "\u0308": "",
    "\ufe0e": "",
    "\ufe0f": "",
    "\u300b": '"',
    "\u24f9": "5",
    "\u5706": "yuan",
    "\u53ea": "zhi",
    "\u4e0d": "bu",
    "\u8fc7": "guo",
    "\u534e": "Hua",
    "\u1f00": "a",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


@dataclass(frozen=True)
class FileNormalization:
    path: Path
    replacements: Counter[str]

    @property
    def replacement_count(self) -> int:
        return sum(self.replacements.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directories",
        nargs="+",
        type=Path,
        help="Directories containing text files to normalize.",
    )
    parser.add_argument(
        "--glob",
        default="*.md",
        help="File glob to normalize within each directory. Defaults to '*.md'.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Rewrite files in place. Without this flag, only report planned changes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Parse files as JSON and normalize string values without breaking JSON escaping.",
    )
    return parser.parse_args()


def iter_text_files(directories: Iterable[Path], *, file_glob: str) -> list[Path]:
    paths: set[Path] = set()
    for directory in directories:
        paths.update(path for path in directory.rglob(file_glob) if path.is_file())
    return sorted(paths)


def normalize_text(text: str) -> tuple[str, Counter[str]]:
    replacements: Counter[str] = Counter()
    normalized_chars: list[str] = []
    for char in text:
        replacement = _replacement_for_char(char)
        if replacement is not None:
            replacements[char] += 1
            normalized_chars.append(replacement)
        elif _is_disallowed_control_char(char):
            replacements[char] += 1
        else:
            normalized_chars.append(char)
    return "".join(normalized_chars), replacements


def _is_disallowed_control_char(char: str) -> bool:
    codepoint = ord(char)
    return (codepoint < 32 and char not in {"\n", "\r", "\t"}) or codepoint == 127


def _replacement_for_char(char: str) -> str | None:
    if char in REPLACEMENTS:
        return REPLACEMENTS[char]
    if ascii_replacement := _ascii_compatibility_replacement(char):
        return ascii_replacement
    if ord(char) >= 128:
        # Last-resort removal keeps generated artifacts ASCII-only. The report
        # still shows the exact character so new meaningful cases can be mapped.
        return ""
    return None


def _ascii_compatibility_replacement(char: str) -> str | None:
    normalized = unicodedata.normalize("NFKD", char)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    if ascii_text and ascii_text != char:
        return ascii_text
    return None


def normalize_file(path: Path, *, write: bool) -> FileNormalization | None:
    text = path.read_text()
    normalized, replacements = normalize_text(text)
    if not replacements:
        return None
    if write:
        path.write_text(normalized)
    return FileNormalization(path=path, replacements=replacements)


def normalize_json_file(path: Path, *, write: bool) -> FileNormalization | None:
    data = json.loads(path.read_text())
    normalized, replacements = normalize_json_value(data)
    if not replacements:
        return None
    if write:
        path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n")
    return FileNormalization(path=path, replacements=replacements)


def normalize_json_value(value: Any) -> tuple[Any, Counter[str]]:
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, list):
        replacements: Counter[str] = Counter()
        normalized_items: list[Any] = []
        for item in value:
            normalized_item, item_replacements = normalize_json_value(item)
            normalized_items.append(normalized_item)
            replacements.update(item_replacements)
        return normalized_items, replacements
    if isinstance(value, dict):
        replacements = Counter()
        normalized_dict: dict[str, Any] = {}
        for key, item in value.items():
            normalized_item, item_replacements = normalize_json_value(item)
            normalized_dict[key] = normalized_item
            replacements.update(item_replacements)
        return normalized_dict, replacements
    return value, Counter()


def format_char(char: str) -> str:
    if _is_disallowed_control_char(char):
        return f"U+{ord(char):04X}"
    return f"{char!r} U+{ord(char):04X}"


def main() -> None:
    args = parse_args()
    files = iter_text_files(args.directories, file_glob=args.glob)
    changed: list[FileNormalization] = []
    total_replacements: Counter[str] = Counter()
    normalize = normalize_json_file if args.json else normalize_file
    for path in files:
        result = normalize(path, write=args.write)
        if result is None:
            continue
        changed.append(result)
        total_replacements.update(result.replacements)

    mode = "rewrote" if args.write else "would rewrite"
    print(f"{mode} {len(changed)} of {len(files)} files matching {args.glob!r}")
    print(f"total replacements: {sum(total_replacements.values())}")
    for char, count in total_replacements.most_common():
        replacement = _replacement_for_char(char) or ""
        print(f"{format_char(char)} -> {replacement!r}: {count}")


if __name__ == "__main__":
    main()
