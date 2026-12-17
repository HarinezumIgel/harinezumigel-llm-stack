"""Installation path validation."""

from pathlib import Path
import re
import shlex


class InstallationPathError(ValueError):
    """The installation directory is too broad or otherwise unsafe."""


def read_install_root(example: Path) -> Path:
    """Read the unique, literal INSTALL_ROOT from a checkout environment file."""
    assignments = [
        line.partition("=")[2].strip()
        for line in example.read_text(encoding="utf-8").splitlines()
        if re.match(r"^\s*(?:export\s+)?INSTALL_ROOT=", line)
    ]
    if len(assignments) != 1:
        raise ValueError(f"{example} must contain exactly one INSTALL_ROOT assignment.")
    values = shlex.split(assignments[0], comments=True)
    if len(values) != 1 or not values[0]:
        raise ValueError(f"Cannot safely read INSTALL_ROOT in {example}.")
    return Path(values[0])


def validate_install_dir(path: Path) -> None:
    """Require a safe absolute installation path ending in ``hls_llm_stack``."""
    if not path.is_absolute() or ".." in path.parts or len(path.parts) < 3:
        raise InstallationPathError(
            f"Installation directory must have at least two path components: {path}"
        )
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise InstallationPathError(
            f"Installation directory cannot be resolved: {path}: {exc}"
        ) from None
    if len(resolved.parts) < 3:
        raise InstallationPathError(
            f"Installation directory resolves to an unsafe path: {resolved}"
        )
    if path.name != "hls_llm_stack" or resolved.name != "hls_llm_stack":
        raise InstallationPathError(
            f"Installation directory must end with 'hls_llm_stack': {path}"
        )
