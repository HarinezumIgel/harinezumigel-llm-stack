#!/usr/bin/env python3
"""Run unittest discovery from the repository root."""

import os
from pathlib import Path
import sys


def main() -> None:
    python = os.environ.get("PYTHON") or "python3"
    os.chdir(Path(__file__).absolute().parent)
    try:
        os.execvp(
            python,
            [python, "-m", "unittest", "discover", "-s", "tests", "-b", *sys.argv[1:]],
        )
    except OSError as exc:
        print(f"Cannot execute {python!r}: {exc}", file=sys.stderr)
        sys.exit(127 if isinstance(exc, FileNotFoundError) else 126)


if __name__ == "__main__":
    main()
