#!/usr/bin/env python3
"""Run unittest discovery from the repository root."""

import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from hls_terminal import terminal_style


def main() -> None:
    """Replace this process with unittest and pass on all arguments."""
    python = os.environ.get("PYTHON") or "python3"
    os.chdir(Path(__file__).absolute().parent)
    print(
        terminal_style(
            "WARNING: Tests create and delete temporary files and directories. "
            "They are not sandboxed.\n"
            f"Runner's default temporary directory: {tempfile.gettempdir()}",
            code="33",
            file=sys.stderr,
        ),
        file=sys.stderr,
        flush=True,
    )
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
