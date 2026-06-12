"""Main entry point for causaract."""

from __future__ import annotations

import sys

from causaract.ecri_ocr import run_cli


def main() -> None:
    """Run the causaract command-line interface."""
    raise SystemExit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
