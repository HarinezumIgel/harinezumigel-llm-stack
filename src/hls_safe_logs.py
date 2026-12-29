#!/usr/bin/env python3
"""Safely open log paths without following symbolic links."""

import os
from pathlib import Path
import stat
import sys

DOCKER_LOG_ROOT = Path("/var/lib/docker")


def open_directory_no_symlinks(path: Path) -> int:
    """Open an absolute directory by walking every component without symlinks."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an absolute path without '..': {path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = os.open("/", flags)
    try:
        # Opening relative to the previous descriptor prevents path-swap races.
        for component in path.parts[1:]:
            next_directory = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = next_directory
        # The caller now owns the descriptor, so finally must not close it.
        result = directory
        directory = -1
        return result
    finally:
        if directory >= 0:
            os.close(directory)


def clean_docker_log(path: Path, *, dry_run: bool) -> str:
    """Inspect or truncate a regular Docker log using one no-follow file handle."""
    if (
        not path.is_absolute()
        or ".." in path.parts
        or not path.is_relative_to(DOCKER_LOG_ROOT)
        or path.suffix != ".log"
    ):
        raise ValueError(f"Not a Docker log path: {path}")
    directory = open_directory_no_symlinks(path.parent)
    try:
        flags = os.O_RDONLY if dry_run else os.O_WRONLY
        flags |= os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        descriptor = os.open(path.name, flags, dir_fd=directory)
        try:
            # Inspect and truncate the same descriptor, never the checked pathname.
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Not a regular log file: {path}")
            if dry_run:
                return "preview"
            if info.st_size == 0:
                return "empty"
            os.ftruncate(descriptor, 0)
            return "cleaned"
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)


def _main() -> int:
    """Run one preview or cleanup; meant to be called through sudo."""
    if len(sys.argv) != 3 or sys.argv[1] not in ("--dry-run", "--clean"):
        print("Usage: hls_safe_logs.py (--dry-run | --clean) PATH", file=sys.stderr)
        return 2
    try:
        print(clean_docker_log(Path(sys.argv[2]), dry_run=sys.argv[1] == "--dry-run"))
    except (OSError, ValueError) as error:
        print(f"Refusing to clean Docker log: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
