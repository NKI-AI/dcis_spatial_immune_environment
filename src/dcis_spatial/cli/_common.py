"""Shared command-line checks, so that input mistakes end in a short message, not a traceback."""

from __future__ import annotations

import argparse
import functools
import sys
from collections.abc import Callable
from pathlib import Path

from dcis_spatial import public_data


def check_config(ap: argparse.ArgumentParser, path: Path, *, public_ok: bool = False) -> None:
    """`--config` must be an existing file; the public data file only where `public_ok`."""
    if not Path(path).is_file():
        ap.error(f"--config: file not found: {path}")
    if not public_ok and public_data.is_public_file(Path(path)):
        ap.error("--config: this command needs the config YAML, not the public data file")


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def clean_file_errors(main: Callable[[], None]) -> Callable[[], None]:
    """A missing input file (usually a path in the config) ends with its name, not a traceback."""

    @functools.wraps(main)
    def wrapper() -> None:
        try:
            main()
        except FileNotFoundError as err:
            sys.exit(
                f"error: file not found: {err.filename or err}\n"
                "Check the paths in your config (README, 'Full pipeline')."
            )

    return wrapper
