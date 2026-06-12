"""Tests for main module."""

import pytest

from causaract.main import main


def test_main() -> None:
    """Main should surface argparse exit when no subcommand is provided."""
    with pytest.raises(SystemExit):
        main()
