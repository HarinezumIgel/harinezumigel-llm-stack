"""Inspect LiteLLM environments without importing or executing their packages."""

from __future__ import annotations

import argparse
import platform
import re
import sys
from email.parser import Parser
from pathlib import Path

SAFE_VERSION = "1.108.28"
# PyPI artifact identities for the reviewed LiteLLM 1.108 LTS release.
SAFE_WHEELS = {
    ("glibc", "aarch64"): (
        "46/92/af8682ec360869a12270cf40c1574d8ce272ce8ef6e90cdad4a073e6cd61/"
        "litellm-1.108.28-cp310-abi3-manylinux_2_28_aarch64.whl",
        "4a3384567168fcb116fb8b487f6bbad7e0c925c091860c09f96c3072412606c5",
    ),
    ("glibc", "x86_64"): (
        "3d/16/cce2a5e0a49a2b1a09205e023aa4484cb7dd4c6a4b26bf9108e8d56f0071/"
        "litellm-1.108.28-cp310-abi3-manylinux_2_28_x86_64.whl",
        "6c93e459ef7a2edd8b421211f7396f5b837a1de6f8d9dc4e7d4f1ae38761d192",
    ),
    ("musl", "aarch64"): (
        "e1/91/543116c90709d4e8755d09970112d318a2da70a0fa243395f7e9c41a2b59/"
        "litellm-1.108.28-cp310-abi3-musllinux_1_2_aarch64.whl",
        "2e42c933fa230394b37ad8517f0c39044c71e7ab541a70e6d36cb50f10b231ea",
    ),
    ("musl", "x86_64"): (
        "31/ee/c1980609d13deb7fd742606fe55d17bec53555fdf3d9ffaa61fd50ebf441/"
        "litellm-1.108.28-cp310-abi3-musllinux_1_2_x86_64.whl",
        "874af895d4935610288e19f7ef878ce771faadf031955ec7fd5bf5a00bf10175",
    ),
}
ADVISORY_URL = "https://docs.litellm.ai/blog/security-incident-oct-21-2026"
INCIDENT_RESPONSE = (
    "Do not run this environment's Python, pip, or LiteLLM. Stop affected "
    "services, isolate and investigate the host, and rotate all exposed API "
    "keys, SSH keys, cloud credentials, and other secrets from a clean machine. "
    "Rebuild the environment on a trusted host; an upgrade alone does not "
    f"remediate credential theft or persistence. Advisory: {ADVISORY_URL}"
)


class LiteLLMSecurityError(RuntimeError):
    """The configured environment cannot safely be used."""


class InstallationPathError(ValueError):
    """The installation directory is too broad or otherwise unsafe."""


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


def safe_requirement() -> str:
    """Select a hash-pinned Linux wheel without falling back to another release."""
    libc = platform.libc_ver()[0]
    if not libc and any(Path("/lib").glob("ld-musl-*.so.1")):
        libc = "musl"
    key = (libc, platform.machine())
    if sys.platform != "linux" or key not in SAFE_WHEELS:
        raise LiteLLMSecurityError(
            f"No reviewed LiteLLM wheel for {sys.platform}/{key}; "
            "supported platforms are Linux glibc/musl on aarch64/x86_64."
        )
    path, digest = SAFE_WHEELS[key]
    return (
        f"litellm[proxy] @ https://files.pythonhosted.org/packages/{path}"
        f"#sha256={digest}"
    )


def check_litellm_environment(
    venv: Path, *, allow_missing: bool = False, require_pinned: bool = False
) -> str | None:
    """Read metadata and known compromise indicators without starting Python."""
    try:
        if not venv.exists():
            if allow_missing and not require_pinned:
                return None
            raise LiteLLMSecurityError(f"LiteLLM environment is missing: {venv}")

        sites: set[Path] = set()
        for library in (venv / "lib", venv / "lib64"):
            if library.is_dir():
                for directory in library.iterdir():
                    site = directory / "site-packages"
                    if directory.name.startswith("python") and site.is_dir():
                        sites.add(site.resolve())

        versions: list[str] = []
        package_present = False
        for site in sorted(sites):
            package_present = package_present or (site / "litellm").exists()
            markers = [
                site / name
                for name in (
                    "cook.pth",
                    "cook.py",
                    "cook.pyc",
                    "sitecustomize.py",
                    "sitecustomize.pyc",
                    "litellm_init.pth",
                )
            ]
            cache = site / "__pycache__"
            if cache.is_dir():
                markers.extend(cache.glob("cook.*.pyc"))
                markers.extend(cache.glob("sitecustomize.*.pyc"))
            for marker in markers:
                if marker.exists() or marker.is_symlink():
                    raise LiteLLMSecurityError(
                        f"SECURITY WARNING: Potential LiteLLM compromise indicator "
                        f"found: {marker}. Custom sitecustomize files can also be "
                        "legitimate; investigate without executing them. "
                        + INCIDENT_RESPONSE
                    )
            for entry in site.iterdir():
                if not (
                    entry.name.lower().startswith("litellm-")
                    and entry.name.endswith(".dist-info")
                ):
                    continue
                metadata = Parser().parsestr(
                    (entry / "METADATA").read_text(encoding="utf-8")
                )
                version = metadata.get("Version", "").strip()
                match = re.fullmatch(
                    r"(?:0!)?v?(\d+)\.(\d+)\.(\d+)([a-zA-Z0-9.+_-]*)", version
                )
                if metadata.get("Name", "").lower() != "litellm" or match is None:
                    raise LiteLLMSecurityError(
                        f"Cannot verify LiteLLM metadata in {entry}; refusing to run."
                    )
                release = tuple(int(match[index]) for index in (1, 2, 3))
                if release in ((1, 107, 0), (1, 82, 7), (1, 82, 8)):
                    raise LiteLLMSecurityError(
                        f"SECURITY WARNING: Compromised LiteLLM {version} in {venv}. "
                        + INCIDENT_RESPONSE
                    )
                versions.append(version)

        config = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
        if re.search(r"(?im)^\s*include-system-site-packages\s*=\s*true\s*$", config):
            raise LiteLLMSecurityError(
                f"Cannot verify inherited system packages in {venv}; "
                "recreate it without --system-site-packages."
            )
        if (
            not versions
            and not package_present
            and allow_missing
            and not require_pinned
        ):
            return None
        if len(versions) != 1:
            raise LiteLLMSecurityError(
                f"Expected exactly one LiteLLM installation in {venv}; "
                f"found {len(versions)}. Recreate the environment."
            )
        if require_pinned and versions[0] != SAFE_VERSION:
            raise LiteLLMSecurityError(
                f"Expected pinned LiteLLM {SAFE_VERSION}, found {versions[0]} in {venv}."
            )
        return versions[0]
    except (OSError, UnicodeError) as error:
        raise LiteLLMSecurityError(
            f"Cannot inspect LiteLLM environment {venv}: {error}"
        ) from error


def main() -> int:
    """Provide an isolated, stdlib-only checker for the installer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "requirement"))
    parser.add_argument("venv", nargs="?", type=Path)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--require-pinned", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "requirement":
            print(safe_requirement())
            return 0
        if args.venv is None:
            parser.error("check requires a virtual environment path")
        version = check_litellm_environment(
            args.venv,
            allow_missing=args.allow_missing,
            require_pinned=args.require_pinned,
        )
        if version is not None:
            print(version)
    except LiteLLMSecurityError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
