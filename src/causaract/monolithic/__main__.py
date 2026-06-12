"""Run the experimental monolithic agent on a text file."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from causaract.monolithic.agent import run_monolithic_pipeline
from causaract.umls.repository import UmlsLookup


def _parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the experimental monolithic agent on a clinical note.",
    )
    parser.add_argument("note_path", type=Path, help="Path to a text or Markdown clinical note.")
    parser.add_argument(
        "--document-date",
        default=None,
        help="Optional document date anchor, for example 2026-02-03.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path. Defaults to stdout.",
    )
    return parser.parse_args(args)


async def _run(args: argparse.Namespace) -> None:
    note_text = args.note_path.read_text()
    lookup = UmlsLookup()
    try:
        result = await run_monolithic_pipeline(
            note_text,
            terminology=lookup,
            document_date=args.document_date,
        )
    finally:
        lookup.close()

    output_json = result.model_dump_json(indent=2) + "\n"
    if args.output is None:
        print(output_json, end="")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output_json)
    print(args.output)


def main() -> None:
    asyncio.run(_run(_parse_args(sys.argv[1:])))


if __name__ == "__main__":
    main()
