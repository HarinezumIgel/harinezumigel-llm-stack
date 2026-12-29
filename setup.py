#!/usr/bin/env python3
"""Install the stack without importing packages from an existing environment."""

from __future__ import annotations

import copy
import ipaddress
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import termios
import tty
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from getpass import getpass
from pathlib import Path
from typing import TYPE_CHECKING, IO, Any, Callable, Iterator, TextIO, cast

if TYPE_CHECKING:
    from yaml.nodes import MappingNode, ScalarNode

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from hls_terminal import (
    RISK_WARNING,
    STYLE_ACCENT,
    STYLE_RISK,
    STYLE_SUCCESS,
    STYLE_WARNING,
    terminal_print as print,
    terminal_style,
)
from hls_backup import write_config_backup
from hls_model_validation import required_setting_warning
from hls_env import expand_env_references, parse_env_assignment, read_env_file
from hls_caddy_tls import CaddyTLS
from hls_unix_sockets import validate_socket_root
from hls_install_format import (
    INSTALL_FORMAT_FILE,
    INSTALL_FORMAT_VERSION,
    validate_installation_format,
)

from hls_paths import (
    InstallationPathError,
    read_install_root,
    validate_install_dir,
)

REPOSITORY = Path(__file__).resolve().parent
RUNTIME_MODULES = (
    "hls_env.py",
    "hls_backup.py",
    "hls_stack_base.py",
    "hls_stack_support.py",
    "hls_stack_config.py",
    "hls_stack_docker.py",
    "hls_stack_status.py",
    "hls_stack_logs.py",
    "hls_stack_vllm.py",
    "hls_stack_litellm.py",
    "hls_stack_caddy.py",
    "hls_stack_cli.py",
    "hls_stack_parser.py",
    "hls_install_format.py",
    "hls_caddy.py",
    "hls_caddy_tls.py",
    "hls_container_security.py",
    "hls_litellm_socket.py",
    "hls_paths.py",
    "hls_model_validation.py",
    "hls_image_checks.py",
    "hls_preflight.py",
    "hls_safe_logs.py",
    "hls_selection.py",
    "hls_startup.py",
    "hls_terminal.py",
    "hls_unix_sockets.py",
    "hls_version.py",
    "harinezumigel-llm-stack.py",
    "test_configured_models.py",
)


# Kept in place when an existing installation is replaced.
RETAINED_ENTRIES = ("logs", "install_logs", "old_configs", "sockets", "Caddy")


class InstallError(RuntimeError):
    """Installation cannot continue safely."""


def _validate_install_root(path: Path) -> None:
    """Require a safe path that is short enough for Unix sockets."""
    validate_install_dir(path)
    validate_socket_root(path.resolve() / "sockets")


def _configured_install_root(repository: Path) -> Path:
    """Read the default installation root from env.example."""
    example = repository / "config" / "env.example"
    if not example.is_file():
        raise InstallError(
            f"Missing {example}; run setup.py from a complete repository checkout."
        )
    install_root = read_install_root(example)
    _validate_install_root(install_root)
    return install_root


def _is_current_installation(install_dir: Path) -> bool:
    """Return whether the directory has the current format marker."""
    marker = install_dir / INSTALL_FORMAT_FILE
    if marker.is_symlink():
        raise InstallError(
            f"Installation format marker must not be a symlink: {marker}"
        )
    try:
        return marker.read_text(encoding="ascii").strip() == INSTALL_FORMAT_VERSION
    except FileNotFoundError:
        return False


def _replace_file(path: Path, text: str) -> None:
    """Write a private (0600) file atomically.

    The temporary file is in the same directory, so os.replace() is one rename
    and readers see either the old or the new file, never a partial one.
    """
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as output:
            temporary = output.name
            output.write(text)
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _terminal_stream(stream: TextIO) -> TextIO:
    """Return the real terminal behind a stream that is copied to the log."""
    return stream.terminal if isinstance(stream, _Tee) else stream


def _require_nonempty_config(path: Path) -> None:
    """Raise InstallError if a configuration file is missing or empty."""
    if not path.is_file() or path.stat().st_size == 0:
        raise InstallError(f"Configuration is missing or empty: {path}")


class _Tee:
    """Write output to the terminal and to the install log."""

    def __init__(self, terminal: TextIO, log: IO[str]) -> None:
        self.terminal = terminal
        self.log = log

    def write(self, text: str) -> int:
        count = self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return count

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()


def _confirm(question: str, log: IO[str] | None = None) -> bool:
    """Ask a yes/no question that defaults to no, optionally logging the answer."""
    return _ask_yes_no(question, default=False, log=log)


def _run(command: list[str], *, capture: bool = False) -> str:
    """Run a command and return its output if ``capture`` is set.

    Otherwise the output is printed line by line, so it also reaches the log.
    """
    if capture:
        return subprocess.run(
            command, check=True, text=True, capture_output=True
        ).stdout
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)
    return ""


def _platform_hint() -> None:
    """Explain what to check if the PyYAML download fails."""
    print(
        "Platform compatibility: reviewed artifacts support Linux glibc/musl "
        "on arm64 and amd64. Check Python, libc, architecture, Docker and "
        "NVIDIA driver compatibility. For a hash mismatch, stop and investigate "
        "the artifact; do not bypass verification."
    )


def _mounted_paths() -> set[Path]:
    """Return all current mount points."""
    mounts: set[Path] = set()
    for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            raise InstallError("Cannot safely parse mount information.")
        # The fifth field is the mount point. Spaces and other special characters
        # are written as octal numbers, for example \040.
        name = re.sub(
            r"\\([0-7]{3})",
            lambda match: chr(int(match.group(1), 8)),
            fields[4],
        )
        mounts.add(Path(name))
    return mounts


class Installer:
    """Install the launcher; run() calls the other steps in order."""

    def __init__(
        self, repository: Path, install_dir: Path, home: Path, log: IO[str]
    ) -> None:
        self.repository = repository
        self.install_dir = install_dir
        self.home = home
        self.log = log
        self.config = install_dir / "config"
        self.backups: dict[Path, Path] = {}
        self.caddy_ca_setting: str | None = None

    def ask(self, question: str) -> bool:
        """Ask a yes/no question and log the answer."""
        return _confirm(question, self.log)

    def validate_sources(self) -> None:
        """Check that the checkout is complete before changing anything."""
        paths = [self.repository / "src" / name for name in RUNTIME_MODULES]
        paths += [
            self.repository / "config" / name
            for name in (
                "env.example",
                "config.yaml.example",
                "installer-pyyaml-requirements.txt",
            )
        ]
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                raise InstallError(f"Missing or empty {path}; use a complete checkout.")
        if not (self.repository / "setup.py").is_file():
            raise InstallError("Missing setup.py; use a complete checkout.")

    def check_prerequisites(self) -> None:
        """Require Python, Docker and, unless declined, an NVIDIA GPU."""
        if sys.version_info < (3, 10):
            raise InstallError("Python 3.10 or higher is required.")
        if not shutil.which("docker"):
            raise InstallError("Docker is not installed.")
        try:
            _run(["docker", "info"], capture=True)
        except subprocess.CalledProcessError as exc:
            raise InstallError(
                "Docker check failed. Ensure the Docker daemon is running and "
                "your user has permission to access it; run 'docker info' for details."
            ) from exc
        if shutil.which("nvidia-smi"):
            try:
                info = _run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version,memory.total",
                        "--format=csv,noheader",
                    ],
                    capture=True,
                )
                if info.strip():
                    print(f"NVIDIA GPU information:\n{info.rstrip()}")
                    return
            except subprocess.CalledProcessError:
                pass
        print("WARNING: nvidia-smi unavailable or no NVIDIA GPU detected.")
        if not self.ask("Continue without a detected GPU?"):
            raise InstallError("Aborted; install NVIDIA drivers and nvidia-smi.")

    def create_install_dir(self) -> None:
        """Create the directory with sudo, or clean an existing one."""
        _validate_install_root(self.install_dir)
        if self.install_dir.is_dir():
            self.remove_existing_installation()
        else:
            if not self.ask(f"Create {self.install_dir}?"):
                raise InstallError("Aborted; installation directory not created.")
            _run(["sudo", "mkdir", "-p", str(self.install_dir)])
            _run(
                [
                    "sudo",
                    "chown",
                    f"{os.getuid()}:{os.getgid()}",
                    str(self.install_dir),
                ]
            )

    def remove_existing_installation(self) -> None:
        """Back up the configuration and delete the old installation.

        Safety: nothing is changed before the path checks, the typed confirmation
        and the mount check have passed. Do not reorder these steps.
        """
        root = self.install_dir
        validate_install_dir(root)
        self._require_safe_reinstall_target(root)
        self._confirm_reinstall(root)
        self._remember_caddy_ca_setting()
        entries = self._entries_to_delete(root)
        self._backup_existing_configs(root)
        self._delete_entries(root, entries)
        print(
            f"Removed old installation contents; retained logs, sockets, Caddy state "
            f"and config backups in {root}."
        )

    def _require_safe_reinstall_target(self, root: Path) -> None:
        """Refuse system directories, symlinks and mounted directories."""
        if (
            not root.is_absolute()
            or root.is_symlink()
            or root.resolve() != root
            or root
            in (
                Path("/"),
                Path("/opt"),
                Path.home().resolve(),
                self.repository.resolve(),
            )
            or os.path.ismount(root)
        ):
            raise InstallError(
                f"Refusing to clean unsafe installation directory: {root}"
            )
        if not shutil.rmtree.avoids_symlink_attacks:
            raise InstallError(
                "Safe directory deletion is unavailable on this platform."
            )
        backup_dir = root / "old_configs"
        if backup_dir.is_symlink() or (backup_dir.exists() and not backup_dir.is_dir()):
            raise InstallError(
                f"Refusing unsafe configuration backup directory: {backup_dir}"
            )
        state_dir = root / "Caddy"
        for path in (state_dir, state_dir / "data"):
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise InstallError(f"Refusing unsafe Caddy state directory: {path}")

    @staticmethod
    def _confirm_reinstall(root: Path) -> None:
        """Explain what will be deleted and require the typed word DELETE."""
        print(
            _warn(
                f"Reinstalling replaces the contents of {root} with a fresh installation.\n"
                "Kept: logs/, install_logs/, sockets/, Caddy/ "
                "(including Caddy CA private keys), and existing old_configs/ backups.\n"
                "Before deletion, current and legacy configuration files are backed up "
                "in old_configs/.\n"
                "Everything else is deleted. Configuration is initialized from "
                "the checkout examples, except for the retained CADDY_CA_DIR."
            )
        )
        confirmation = input(
            terminal_style(
                f"Type DELETE to back up configuration and reinstall {root}: ",
                code=STYLE_WARNING,
            )
        ).strip()
        if confirmation != "DELETE":
            raise InstallError("Aborted; existing installation remains unchanged.")

    def _remember_caddy_ca_setting(self) -> None:
        """Keep CADDY_CA_DIR, so the new installation finds the existing CA."""
        env_file = self.config / "env"
        if env_file.is_file():
            loaded: dict[str, str] = {}
            for line in env_file.read_text(encoding="utf-8").splitlines():
                assignment = parse_env_assignment(line)
                if assignment is None:
                    continue
                name, value = assignment
                if name == "CADDY_CA_DIR" and name in loaded:
                    raise InstallError("Duplicate CADDY_CA_DIR assignments in env.")
                loaded[name] = expand_env_references(value, {**os.environ, **loaded})
            self.caddy_ca_setting = loaded.get("CADDY_CA_DIR")

    @staticmethod
    def _entries_to_delete(root: Path) -> list[Path]:
        """Return everything except retained data; refuse to delete mounts."""
        entries = [
            path for path in root.iterdir() if path.name not in RETAINED_ENTRIES
        ]
        for mount in _mounted_paths():
            if mount == root or any(
                mount == path or path in mount.parents for path in entries
            ):
                raise InstallError(f"Refusing to delete mounted path: {mount}")
        return entries

    def _backup_existing_configs(self, root: Path) -> None:
        """Back up the current and all legacy configuration files."""
        for source in (
            self.config / "env",
            self.config / "config.yaml",
            self.config / ".env",
            root / "env",
            root / ".env",
            root / "config.yaml",
        ):
            if source.is_file():
                self.backup_config(source)

    @staticmethod
    def _delete_entries(root: Path, entries: list[Path]) -> None:
        """Delete the entries; for a symlink only the link itself is removed."""
        for path in entries:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                if path.resolve(strict=True).parent != root:
                    raise InstallError(f"Refusing to delete unsafe path: {path}")
                shutil.rmtree(path)

    def install_launcher_pyyaml(self) -> None:
        """Install PyYAML, if missing, with apt or dnf, or else with pip.

        pip installs only the reviewed version, verified by its hash.
        """
        try:
            _run([sys.executable, "-c", "import yaml"], capture=True)
            print("PyYAML is available for the launcher.")
            return
        except subprocess.CalledProcessError:
            print("PyYAML is missing; installing it for the launcher.")
        if shutil.which("apt"):
            _run(["sudo", "apt", "update", "-qq"])
            _run(["sudo", "apt", "install", "-y", "python3-yaml"])
        elif shutil.which("dnf"):
            _run(["sudo", "dnf", "install", "-y", "python3-pyyaml"])
        else:
            try:
                _run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "--isolated",
                        "install",
                        "--user",
                        "--break-system-packages",
                        "--no-cache-dir",
                        "--require-hashes",
                        "--only-binary=:all:",
                        "--index-url",
                        "https://pypi.org/simple",
                        "-r",
                        str(
                            self.repository
                            / "config"
                            / "installer-pyyaml-requirements.txt"
                        ),
                    ]
                )
            except subprocess.CalledProcessError:
                _platform_hint()
                raise
        try:
            _run([sys.executable, "-c", "import yaml"], capture=True)
        except subprocess.CalledProcessError as exc:
            raise InstallError("PyYAML is still unavailable to the launcher.") from exc

    def backup_config(self, source: Path) -> Path:
        """Back up a file once per run and return the backup's path."""
        if source in self.backups:
            return self.backups[source]
        backup_dir = self.install_dir / "old_configs"
        backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = write_config_backup(source, source.read_bytes(), backup_dir)
        self.backups[source] = path
        return path

    def configure_files(self) -> None:
        """Create or, if confirmed, replace env and config.yaml."""
        self.config.mkdir(parents=True, exist_ok=True)
        for legacy in (
            self.config / ".env",
            self.install_dir / "env",
            self.install_dir / ".env",
            self.install_dir / "config.yaml",
        ):
            if legacy.is_file():
                self.backup_config(legacy)
        for name in ("env", "config.yaml"):
            destination = self.config / name
            example = self.repository / "config" / f"{name}.example"
            replace = not destination.exists() or destination.stat().st_size == 0
            if not replace:
                question = (
                    f"replace {destination} with the content of {example.name}?"
                    if name == "env"
                    else f"Replace {destination} with content of {example.name}?"
                )
                replace = self.ask(question)
            if replace:
                if destination.is_file():
                    self.backup_config(destination)
                shutil.copyfile(example, destination)
                destination.chmod(0o600)
                if name == "env" and self.caddy_ca_setting is not None:
                    text = destination.read_text(encoding="utf-8")
                    text = _update_environment(text, {"CADDY_CA_DIR": self.caddy_ca_setting})
                    destination.write_text(text, encoding="utf-8")
                print(f"Initialized {destination}")
            else:
                print(f"Keeping {destination}")

    def install_launcher(self) -> None:
        """Copy the modules and link both commands into ~/.local/bin."""
        target_dir = self.install_dir / "src"
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in RUNTIME_MODULES:
            source, target = self.repository / "src" / name, target_dir / name
            if target.exists() and os.path.samefile(source, target):
                continue
            shutil.copyfile(source, target)
            target.chmod(0o644)
        for name in ("harinezumigel-llm-stack.py", "test_configured_models.py"):
            (target_dir / name).chmod(0o755)
        bin_dir = self.home / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        for command, script in (
            ("harinezumigel-llm-stack", "harinezumigel-llm-stack.py"),
            ("test_configured_models", "test_configured_models.py"),
        ):
            link = bin_dir / command
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                target = target_dir / script
                print(
                    _warn(
                        f"WARNING: {link} is not a symlink; leaving it unchanged.\n"
                        "Move or remove it yourself, then create the launcher "
                        f"symlink manually with: ln -s {shlex.quote(str(target))} "
                        f"{shlex.quote(str(link))}"
                    )
                )
                continue
            link.symlink_to(target_dir / script)
            print(f"Created command symlink {link} -> {target_dir / script}")
        if str(bin_dir) not in os.environ.get("PATH", "").split(os.pathsep):
            print("WARNING: Add $HOME/.local/bin to your PATH.")

    def update_install_root(self) -> None:
        """Set INSTALL_ROOT in config/env to the selected directory."""
        env = self.config / "env"
        text = env.read_text(encoding="utf-8")
        assignment = f"INSTALL_ROOT={shlex.quote(str(self.install_dir))}\n"
        lines = text.splitlines(keepends=True)
        matches = [
            index
            for index, line in enumerate(lines)
            if re.match(r"^\s*(?:export\s+)?INSTALL_ROOT=", line)
        ]
        if len(matches) > 1:
            raise InstallError(f"Duplicate INSTALL_ROOT assignments in {env}.")
        if matches:
            lines[matches[0]] = assignment
        else:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(assignment)
        updated = "".join(lines)
        if updated != text:
            self.backup_config(env)
            _replace_file(env, updated)
        print(f"Updated installation root in {env}")

    def run_wizard(self) -> None:
        """Run the configuration wizard in a separate process.

        Its output goes directly to the terminal, so no secrets reach the log.
        """
        print("Running interactive deployment setup; its prompts are not logged.")
        self.log.write(
            "[setup prompts and answers are not included in the install log]\n"
        )
        self.log.flush()
        subprocess.run(
            [
                sys.executable,
                str(self.repository / "setup.py"),
                "--configure-only",
                "--install-root",
                str(self.install_dir),
            ],
            stdout=_terminal_stream(sys.stdout),
            stderr=_terminal_stream(sys.stderr),
            check=True,
        )
        for name in ("env", "config.yaml"):
            _require_nonempty_config(self.config / name)

    def write_install_format(self) -> None:
        """Mark the installation as complete for this format version."""
        marker = self.install_dir / INSTALL_FORMAT_FILE
        _replace_file(marker, f"{INSTALL_FORMAT_VERSION}\n")

    def report(self) -> None:
        """Print the next steps and all backups."""
        print("Setup complete. Download models, pull a compatible vLLM image,")
        print("review the configuration, then run harinezumigel-llm-stack --list.")
        print("Previous configuration backups:")
        if not self.backups:
            print("  None; no existing configuration files needed backing up.")
        for backup in self.backups.values():
            print(f"  {backup}")

    def offer_config_views(self) -> None:
        """Offer to open both configuration files in an editor."""
        print(
            "Configuration files may contain secrets; editor sessions are not logged."
        )
        for name in ("env", "config.yaml"):
            path = self.config / name
            if _confirm(f"Open {path} for viewing/editing?"):
                _require_nonempty_config(path)
                editor = shlex.split(os.environ.get("EDITOR", "nano"))
                if not editor:
                    raise InstallError("EDITOR must name an executable.")
                subprocess.run([*editor, str(path)], check=True)

    def prepare_caddy_ca_directory(self) -> None:
        """Create the CA directory selected in config/env."""
        env_file = self.config / "env"
        if not env_file.is_file():
            raise InstallError(f"Configuration is missing: {env_file}")
        backup = _prepare_configured_caddy_ca(self.install_dir, env_file, self.ask)
        if backup is not None:
            self.backups.setdefault(env_file, backup)

    def run(self) -> None:
        """Run all installation steps; each may raise InstallError."""
        _validate_install_root(self.install_dir)
        print(_heading("Checking prerequisites"))
        self.validate_sources()
        self.check_prerequisites()
        print(_heading("Preparing the installation directory"))
        self.create_install_dir()
        print(_heading("Installing launcher dependency"))
        self.install_launcher_pyyaml()
        print(_heading("Preparing configuration files"))
        self.configure_files()
        print(_heading("Installing the launcher"))
        self.install_launcher()
        self.update_install_root()
        self.write_install_format()
        validate_installation_format(self.install_dir, allow_empty=False)
        print(_heading("Configuring deployment"))
        self.run_wizard()


@contextmanager
def install_log(repository: Path, install_dir: Path) -> Iterator[IO[str]]:
    """Copy all output of the installation to a private log file.

    The log is also copied to the installation directory, even after a failure.
    """
    directory = repository / "install_logs"
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
        log_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"install-{datetime.now():%Y%m%d-%H%M%S}-",
            suffix=".log",
            dir=directory,
            delete=False,
        )
    except OSError as exc:
        raise InstallError(
            f"Could not create install log in {directory}: {exc}"
        ) from exc
    path = Path(log_file.name)
    status = 1
    try:
        with log_file:
            with redirect_stdout(_Tee(sys.stdout, log_file.file)), redirect_stderr(
                _Tee(sys.stderr, log_file.file)
            ):
                print(f"Install log: {path}")
                try:
                    yield log_file.file
                    status = 0
                except BaseException as exc:
                    log_file.write(f"Installation failed: {type(exc).__name__}\n")
                    raise
                finally:
                    log_file.write(
                        f"\n=== installer finished {datetime.now().astimezone().isoformat()}, "
                        f"exit status {status} ===\n"
                    )
    finally:
        if install_dir.is_dir() and install_dir.stat().st_uid == os.getuid():
            try:
                copy_dir = install_dir / "install_logs"
                copy_dir.mkdir(mode=0o700, exist_ok=True)
                copy_dir.chmod(0o700)
                shutil.copy2(path, copy_dir / path.name)
            except OSError as exc:
                print(f"WARNING: Could not copy install log: {exc}", file=sys.stderr)
        print(f"Install log: {path}")


def _install_main() -> int:
    """Ask for the directory, install, and return the exit status."""
    if os.geteuid() == 0:
        print(
            "ERROR: Do not run as root; the installer uses sudo when needed.",
            file=sys.stderr,
        )
        return 1
    try:
        default_root = _configured_install_root(REPOSITORY)
        print(
            "Choose an absolute installation root with at least two directory "
            "components below '/', ending in 'hls_llm_stack'."
        )

        def _valid_install_root(value: str) -> bool:
            path = Path(value)
            try:
                _validate_install_root(path)
            except ValueError as exc:
                print(f"ERROR: {exc}")
                return False
            if path.is_symlink() or path.resolve() != path:
                print("ERROR: Installation root must not use symlinks.")
                return False
            return True

        install_dir = Path(
            _ask_value(
                "Installation root directory", str(default_root), _valid_install_root
            )
        )
        _validate_install_root(install_dir)
        print(f"Installation destination: {install_dir}")
        with install_log(REPOSITORY, install_dir) as log:
            installer = Installer(REPOSITORY, install_dir, Path.home(), log)
            installer.run()
            with redirect_stdout(_terminal_stream(sys.stdout)), redirect_stderr(
                _terminal_stream(sys.stderr)
            ):
                installer.offer_config_views()
            installer.prepare_caddy_ca_directory()
            installer.report()
    except (
        InstallError,
        InstallationPathError,
        ValueError,
        OSError,
        UnicodeError,
        subprocess.CalledProcessError,
        EOFError,
        KeyboardInterrupt,
    ) as exc:
        detail = str(exc) or (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "input ended"
        )
        print(f"ERROR: Installation did not complete: {detail}", file=sys.stderr)
        return 1
    return 0


EXAMPLE_BIND_HOST = "192.168.100.50"
# Caddy must be recreated if one of these settings changes.
INGRESS_KEYS = (
    "CADDY_BIND_HOST",
    "CADDY_HTTP_PORT",
    "CADDY_HTTPS_PORT",
    "CADDY_INGRESS_MODE",
)
PLACEHOLDER_KEYS = ("", "sk-change-me")
ENV_KEYS = (
    "MODEL_ROOT",
    "CADDY_BIND_HOST",
    "CADDY_HTTP_PORT",
    "CADDY_HTTPS_PORT",
    "CADDY_INGRESS_MODE",
    "CADDY_ALLOW_UI",
    "CADDY_MAX_REQUEST_MB",
    "CADDY_DOCKER_IMAGE",
    "LITELLM_DOCKER_IMAGE",
    "VLLM_DOCKER_IMAGE",
    "VLLM_MODEL_VOLUME",
    "VLLM_CACHE_VOLUME",
    "LITELLM_MASTER_KEY",
    "LOCAL_VLLM_API_KEY",
)


def _read_environment(text: str, *, keys: tuple[str, ...] = ENV_KEYS) -> dict[str, str]:
    """Read the given settings from env text, expanding references.

    This is stricter than hls_env: unclear or duplicate values raise ValueError,
    because the wizard is going to rewrite them.
    """
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if not match or match[1] not in keys:
            continue
        key = match[1]
        if key in values:
            raise ValueError(f"Duplicate {key} assignments in env; resolve them first.")
        parts = shlex.split(match[2], comments=True)
        if len(parts) > 1:
            raise ValueError(f"Cannot safely read {key} in env; edit it manually.")
        value = parts[0] if parts else ""
        values[key] = expand_env_references(value, {**os.environ, **values})
    missing = [key for key in keys if key not in values]
    if missing:
        raise ValueError(f"Missing env settings: {', '.join(missing)}.")
    return values


def _docker_image_presence(image: str) -> tuple[bool | None, str | None]:
    """Return whether an image exists locally.

    The first value is None if that is unknown; the second one then says why.
    """
    command = ["docker", "image", "inspect", "--format={{.Id}}", image]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        return None, str(exc)
    if result.returncode == 0:
        return True, None

    detail = result.stderr.strip()
    if "no such image" in detail.lower() or "no such object" in detail.lower():
        return False, None
    return (
        None,
        detail or f"docker image inspect exited with status {result.returncode}",
    )


def _configured_model_docker_images(text: str) -> dict[str, list[tuple[str, str]]]:
    """Return model-specific images with their (model, directory) users."""
    import yaml

    raw: object = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("config.yaml must contain a mapping.")
    data = cast(dict[str, Any], raw)
    models = data.get("model_list")
    if not isinstance(models, list):
        raise ValueError("config.yaml model_list must be a list.")

    images: dict[str, list[tuple[str, str]]] = {}
    for index, raw_entry in enumerate(cast(list[Any], models), 1):
        if not isinstance(raw_entry, dict):
            continue
        entry = cast(dict[str, Any], raw_entry)
        info = entry.get("model_info")
        if not isinstance(info, dict):
            continue
        image = cast(dict[str, Any], info).get("docker_image")
        if image is None:
            continue
        name = entry.get("model_name")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(
                f"model_list entry {index}: model_info.docker_image must be a string."
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"model_list entry {index}: model_name is required for docker_image."
            )
        model_dir = cast(dict[str, Any], info).get("model_dir")
        if not isinstance(model_dir, str) or not model_dir.strip():
            raise ValueError(
                f"{name}: model_info.model_dir is required for docker_image."
            )
        images.setdefault(image.strip(), []).append((name.strip(), model_dir.strip()))
    return images


def _report_docker_image(
    image: str, configured_for: list[tuple[str, Path | None]]
) -> None:
    """Print whether an image exists and how to download it."""
    hint_color = "38;5;141"
    presence, detail = _docker_image_presence(image)
    context = "; ".join(label for label, _ in configured_for)
    target_directories = [target for _, target in configured_for if target is not None]
    target_comment = (
        "  # target directory: "
        + ", ".join(str(target) for target in target_directories)
        if target_directories
        else ""
    )
    if presence is True:
        print(f"Docker image found: {image} ({context})")
    elif presence is False:
        print(f"Docker image not found: {image} ({context})")
    else:
        print(f"WARNING: Could not check Docker image {image!r} ({context}): {detail}")
    for label, target in configured_for:
        if target is not None:
            print(
                terminal_style(
                    f"Target directory for {label}: {target}",
                    code=hint_color,
                )
            )
    if presence is False:
        pull = shlex.join(["docker", "pull", image])
        print(
            terminal_style(
                f"Download command: {pull}{target_comment}", code=hint_color
            )
        )
    elif presence is None:
        pull = shlex.join(["docker", "pull", image])
        print(
            terminal_style(
                f"If missing, download with: {pull}{target_comment}",
                code=hint_color,
            )
        )


def _report_configured_docker_images(
    shared_image: str,
    suggested_image: str,
    model_images: dict[str, list[tuple[str, str]]],
    model_root: Path,
) -> None:
    """Report the shared and all model-specific images once each."""
    images: dict[str, list[tuple[str, Path | None]]] = {}
    images.setdefault(suggested_image, []).append(("suggested shared image", None))
    images.setdefault(shared_image, []).append(("selected VLLM_DOCKER_IMAGE", None))
    for image, models in model_images.items():
        for name, model_dir in models:
            images.setdefault(image, []).append(
                (f"model-specific image for {name}", model_root / model_dir)
            )

    print()
    print(_heading("Docker image availability"))
    print("Checking local images only; setup will not download images.")
    for image, configured_images in images.items():
        _report_docker_image(image, configured_images)


def _update_environment(text: str, values: dict[str, str]) -> str:
    """Replace existing assignments, keeping all other lines unchanged."""
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)=", line)
        if match and match[2] in values:
            newline = (
                "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            )
            lines[index] = (
                f"{match[1]}{match[2]}={shlex.quote(values[match[2]])}{newline}"
            )
    return "".join(lines)


def _node_value(mapping: MappingNode, name: str) -> Any:
    """Return the YAML node of a key, or None; reject duplicate keys."""
    from yaml.nodes import ScalarNode

    matches = [
        value
        for key, value in mapping.value
        if isinstance(key, ScalarNode) and key.value == name
    ]
    if len(matches) > 1:
        raise ValueError(f"Duplicate YAML key {name!r}; resolve it first.")
    return matches[0] if matches else None


def _model_info_node(text: str, model_name: str) -> MappingNode:
    """Return the model_info node, which knows its position in the text."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
    finally:
        loader.dispose()  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(root, MappingNode):
        raise ValueError("config.yaml must contain a mapping.")
    entries = _node_value(root, "model_list")
    if not isinstance(entries, SequenceNode):
        raise ValueError("config.yaml model_list must be a list.")
    matches: list[MappingNode] = []
    for item in entries.value:
        if isinstance(item, MappingNode):
            name = _node_value(item, "model_name")
            if isinstance(name, ScalarNode) and name.value == model_name:
                matches.append(item)
    if len(matches) != 1:
        raise ValueError(f"config.yaml must contain exactly one {model_name!r} entry.")
    info = _node_value(matches[0], "model_info")
    if not isinstance(info, MappingNode):
        raise ValueError(f"{model_name}: model_info must be a mapping.")
    return info


def _setting_node(text: str, model_name: str, setting: str) -> ScalarNode | MappingNode:
    """Return the setting's value node, or the model_info node for insertion."""
    from yaml.nodes import ScalarNode

    info = _model_info_node(text, model_name)
    node = _node_value(info, setting)
    if node is None:
        if info.flow_style or not info.value:
            raise ValueError(
                f"Add {model_name} model_info.{setting} as a YAML boolean "
                "before running setup."
            )
        return info
    if not isinstance(node, ScalarNode) or node.tag != "tag:yaml.org,2002:bool":
        raise ValueError(
            f"{model_name} model_info.{setting} must be an explicit YAML "
            "boolean; fix it manually before running setup."
        )
    return node


def _required_model_settings(text: str) -> list[dict[str, Any]]:
    """Scan config.yaml for settings the configured models declare as required."""
    import yaml

    raw: object = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("config.yaml model_list must be a list.")
    data = cast(dict[str, Any], raw)
    if not isinstance(data.get("model_list"), list):
        raise ValueError("config.yaml model_list must be a list.")
    findings: list[dict[str, Any]] = []
    for entry in cast(list[Any], data["model_list"]):
        if not isinstance(entry, dict):
            continue
        entry = cast(dict[str, Any], entry)
        name = entry.get("model_name")
        info = entry.get("model_info")
        if not isinstance(name, str) or not isinstance(info, dict):
            continue
        info = cast(dict[str, Any], info)
        required = info.get("required_settings")
        if required is None:
            continue
        if not isinstance(required, dict):
            raise ValueError(f"{name}: model_info.required_settings must be a mapping.")
        for setting, requirement in cast(dict[str, Any], required).items():
            if not isinstance(requirement, dict):
                raise ValueError(
                    f"{name}: required_settings.{setting} needs a boolean " "value."
                )
            requirement = cast(dict[str, Any], requirement)
            if not isinstance(requirement.get("value"), bool):
                raise ValueError(
                    f"{name}: required_settings.{setting} needs a boolean " "value."
                )
            _setting_node(text, name, setting)
            findings.append(
                {
                    "model": name,
                    "setting": setting,
                    "required": requirement["value"],
                    "message": required_setting_warning(setting),
                    "configured": bool(info.get(setting, False)),
                    "explicit": setting in info,
                }
            )
    return findings


def _ask_value(
    label: str, default: str, valid: Callable[[str], bool], *, highlight: str = ""
) -> str:
    """Ask until the answer is valid; an empty answer selects the default."""
    suffix = f" [{default}]" if default else ""
    prompt = f"{label}{suffix}: "
    if highlight:
        before, _, after = prompt.partition(highlight)
        prompt = (
            terminal_style(before, code=STYLE_ACCENT)
            + terminal_style(highlight, code=STYLE_WARNING)
            + terminal_style(after, code=STYLE_ACCENT)
        )
    else:
        prompt = terminal_style(prompt, code=STYLE_ACCENT)
    while True:
        answer = input(prompt).strip() or default
        if (
            "\n" not in answer
            and "\r" not in answer
            and "\0" not in answer
            and valid(answer)
        ):
            return answer
        print("Invalid value; please try again.")


def _update_model_setting(
    text: str, model_name: str, setting: str, enabled: bool
) -> str:
    """Set one boolean in config.yaml and return the new text.

    The text is edited directly, because writing parsed YAML would drop comments
    and formatting. The result is parsed again to prove that nothing else changed.
    """
    import yaml
    from yaml.nodes import MappingNode

    data = cast(dict[str, Any], yaml.safe_load(text))
    node = _setting_node(text, model_name, setting)
    if isinstance(node, MappingNode):
        first_key = node.value[0][0]
        column = first_key.start_mark.column
        position = first_key.start_mark.index - column
        updated = (
            text[:position]
            + " " * column
            + f"{setting}: {str(enabled).lower()}\n"
            + text[position:]
        )
    else:
        updated = (
            text[: node.start_mark.index]
            + str(enabled).lower()
            + text[node.end_mark.index :]
        )
    expected = copy.deepcopy(data)
    for entry in cast(list[Any], expected["model_list"]):
        if isinstance(entry, dict):
            entry = cast(dict[str, Any], entry)
            if entry.get("model_name") == model_name:
                entry["model_info"][setting] = enabled
    if yaml.safe_load(updated) != expected:
        raise ValueError(
            f"Cannot safely update {model_name} {setting} without changing "
            "other YAML values."
        )
    return updated


def _ask_yes_no(label: str, *, default: bool, log: IO[str] | None = None) -> bool:
    """Ask until the answer is yes, no or empty; empty means the default."""
    suffix = "[Y/n]" if default else "[y/N]"
    prompt = terminal_style(f"{label} {suffix}: ", code=STYLE_ACCENT)
    while True:
        answer = input(prompt).strip().lower()
        if log is not None:
            log.write(f"[answer: {answer!r}]\n")
            log.flush()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Enter yes or no.")


def _heading(text: str) -> str:
    """Highlight a section title."""
    return terminal_style(text, code=STYLE_ACCENT)


def _warn(text: str) -> str:
    """Highlight a warning."""
    return terminal_style(text, code=STYLE_WARNING)


def _print_socket_migration_notice() -> None:
    """Remind the user of the firewall and of rejected model options."""
    print(
        _warn(
            "WARNING: Caddy uses host networking; restrict access with host firewall rules. "
            "The vLLM socket launcher rejects "
            "privileged containers and shared IPC. Run "
            "harinezumigel-llm-stack --check-config "
            "before starting models."
        )
    )


# Control characters that a terminal sends in cbreak mode.
CTRL_D = "\x04"
CTRL_U = "\x15"
ESCAPE = "\x1b"
BACKSPACE_KEYS = ("\b", "\x7f")


def _masked_secret(prompt: str) -> str:
    """Read a secret from the terminal, showing * for each character."""
    try:
        terminal = open("/dev/tty", "r", encoding="utf-8")
    except OSError:
        return getpass(prompt)

    with terminal, open("/dev/tty", "w", encoding="utf-8") as output:
        fd = terminal.fileno()
        settings = termios.tcgetattr(fd)
        chars: list[str] = []
        escape = ""
        try:
            tty.setcbreak(fd)
            output.write(prompt)
            output.flush()
            while True:
                char = terminal.read(1)
                if not char or char == CTRL_D:
                    raise EOFError
                # Skip sequences such as ESC [ D, which arrow keys send. They end
                # with a character between @ and ~.
                if escape:
                    escape += char
                    if len(escape) == 2 and char not in "[O":
                        escape = ""
                    elif len(escape) > 2 and "@" <= char <= "~":
                        escape = ""
                    continue
                if char == ESCAPE:
                    escape = char
                elif char in ("\n", "\r"):
                    return "".join(chars)
                elif char in BACKSPACE_KEYS:
                    if chars:
                        chars.pop()
                        output.write("\b \b")
                elif char == CTRL_U:
                    output.write("\b \b" * len(chars))
                    chars.clear()
                elif char.isprintable():
                    chars.append(char)
                    output.write("*")
                output.flush()
        finally:
            # Always restore the terminal, or it would stay without echo.
            termios.tcsetattr(fd, termios.TCSADRAIN, settings)
            output.write("\n")
            output.flush()


def _ask_secret(key: str) -> str:
    """Ask for a key until it is empty or neither a placeholder nor malformed."""
    while True:
        answer = _masked_secret(
            terminal_style(
                f"Enter your {key} (masked; Enter leaves it blank): ", code=STYLE_ACCENT
            )
        ).strip()
        if not answer:
            return ""
        if not re.search(r"\s", answer) and answer not in PLACEHOLDER_KEYS:
            return answer
        print(_warn("Enter a non-placeholder key without whitespace."))


def _backup_and_write(path: Path, text: str, backup_dir: Path) -> Path:
    """Back up a file, replace it atomically and return the backup's path."""
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    backup_path = write_config_backup(path, path.read_bytes(), backup_dir)
    _replace_file(path, text)
    return backup_path


def _prepare_configured_caddy_ca(
    install_dir: Path, env_path: Path, ask_sudo: Callable[[str], bool]
) -> Path | None:
    """Create or validate the CA directory, asking for it if necessary.

    Returns:
        The backup of config/env if CADDY_CA_DIR was changed there.
    """
    env_text = env_path.read_text(encoding="utf-8")
    assignments = [
        assignment for line in env_text.splitlines()
        if (assignment := parse_env_assignment(line)) is not None
        and assignment[0] == "CADDY_CA_DIR"
    ]
    if len(assignments) > 1:
        raise ValueError("Duplicate CADDY_CA_DIR assignments in env; resolve them first.")
    environment = {**os.environ, **read_env_file(str(env_path))}
    try:
        directory = CaddyTLS.resolve_directory(install_dir, environment)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        directory = None

    def exists(path: Path) -> bool:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"Caddy CA directory must not be a symlink: {path}")
        return True

    if directory is not None and exists(directory):
        CaddyTLS.validate_directory(directory)
        print(f"Existing Caddy CA directory will be used: {directory}")
        return None
    if directory is not None:
        print(f"Caddy CA directory does not exist: {directory}")

    def valid_directory(value: str) -> bool:
        try:
            CaddyTLS.resolve_directory(install_dir, {**environment, "CADDY_CA_DIR": value})
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}")
            return False
        return True

    default = str(directory) if directory is not None else environment.get("CADDY_CA_DIR", "")
    selected = _ask_value("Caddy CA directory (certificate and private key)", default, valid_directory)
    selected_dir = CaddyTLS.resolve_directory(install_dir, {**environment, "CADDY_CA_DIR": selected})
    if exists(selected_dir):
        CaddyTLS.validate_directory(selected_dir)
        print(f"Existing Caddy CA directory will be used: {selected_dir}")
    else:
        CaddyTLS.prepare_directory(selected_dir, ask_sudo)

    if directory == selected_dir and assignments:
        return None
    if assignments:
        updated = _update_environment(env_text, {"CADDY_CA_DIR": str(selected_dir)})
    else:
        updated = env_text
        if updated and not updated.endswith("\n"):
            updated += "\n"
        updated += f"CADDY_CA_DIR={shlex.quote(str(selected_dir))}\n"
    backup = _backup_and_write(env_path, updated, install_dir / "old_configs")
    print(f"Updated {env_path}; backup: {backup}")
    return backup


def _valid_model_root(value: str) -> bool:
    """Return whether the path can be used as a Docker volume source."""
    path = Path(value)
    if not path.is_absolute() or ":" in value or any(c in value for c in "\n\r\0"):
        return False
    try:
        return path.resolve() != Path("/")
    except (OSError, RuntimeError, ValueError):
        return False


def _valid_ip_address(value: str) -> bool:
    """Return whether value is an IPv4 address or an unscoped IPv6 address."""
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not isinstance(address, ipaddress.IPv6Address) or address.scope_id is None


def _valid_ingress_port(value: str) -> bool:
    """Return whether a non-root process may listen on the port."""
    if not value.isascii() or not value.isdigit():
        return False
    try:
        return 1024 <= int(value) <= 65535
    except ValueError:
        return False


def _print_ingress_urls(values: dict[str, str]) -> None:
    """Print both client URLs and whether each listener is enabled."""
    address = ipaddress.ip_address(values["CADDY_BIND_HOST"])
    host = "<host-ip>" if address.is_unspecified else (
        f"[{address}]" if address.version == 6 else str(address)
    )
    mode = values["CADDY_INGRESS_MODE"]
    for scheme, setting in (("http", "CADDY_HTTP_PORT"), ("https", "CADDY_HTTPS_PORT")):
        enabled = mode in (scheme, "both")
        print(f"{scheme.upper()} URL: {scheme}://{host}:{values[setting]}/v1 "
              f"({'enabled' if enabled else 'disabled'})")


def run_setup(install_dir: Path) -> None:
    """Run the interactive wizard and write a private, secret-free setup log."""
    import yaml

    _validate_install_root(install_dir)
    validate_installation_format(install_dir, allow_empty=False)
    env_path = install_dir / "config" / "env"
    env_text = env_path.read_text(encoding="utf-8")
    try:
        values = _read_environment(env_text, keys=("INSTALL_ROOT",))
        configured_root = Path(values["INSTALL_ROOT"])
        _validate_install_root(configured_root)
    except ValueError as exc:
        raise ValueError(f"Invalid INSTALL_ROOT in {env_path}: {exc}") from exc
    if configured_root.resolve() != install_dir.resolve():
        raise ValueError(
            f"INSTALL_ROOT in {env_path} does not match the located installation "
            f"directory {install_dir}."
        )
    try:
        model_root = _read_environment(env_text, keys=("MODEL_ROOT",))["MODEL_ROOT"]
    except ValueError as exc:
        raise ValueError(f"Invalid MODEL_ROOT in {env_path}: {exc}") from exc
    if not _valid_model_root(model_root):
        raise ValueError(
            f"Invalid MODEL_ROOT in {env_path}: use an absolute path that does not "
            "resolve to / and does not contain ':'."
        )
    log_dir = install_dir / "logs"
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"setup_{datetime.now():%Y%m%d_%H%M%S}_",
        suffix=".log",
        dir=log_dir,
        delete=False,
    ) as log:
        log_path = Path(log.name)
        log.write(f"Setup started: {datetime.now().astimezone().isoformat()}\n")
        log.flush()
        print(f"Setup log: {log_path} (configuration values are not logged)")
        try:
            _configure(install_dir, log.file)
            _prepare_configured_caddy_ca(install_dir, env_path, _confirm)
        except (
            OSError,
            ValueError,
            UnicodeError,
            yaml.YAMLError,
            subprocess.CalledProcessError,
            EOFError,
            KeyboardInterrupt,
        ) as exc:
            log.write(f"Setup failed: {type(exc).__name__}\n")
            raise
        log.write(f"Setup completed: {datetime.now().astimezone().isoformat()}\n")


def _configure(install_dir: Path, log: IO[str]) -> None:
    """Ask for all settings, then write the changed configuration files.

    Nothing is written before the last question has been answered.
    """
    env_path = install_dir / "config" / "env"
    yaml_path = install_dir / "config" / "config.yaml"
    env_text = env_path.read_text(encoding="utf-8")
    yaml_text = yaml_path.read_text(encoding="utf-8")
    existing_values = _read_environment(env_text)
    requirements = _required_model_settings(yaml_text)
    new_values = existing_values.copy()
    print(_heading("Every value below can be overridden."))
    print(
        "Press Enter to accept a suggested value shown in brackets, or type "
        "your own value. The Caddy bind host must be entered explicitly. "
        "Everything can also be changed later "
        f"in {install_dir / 'config'}."
    )
    print()
    print("The model volume must mount the model root at /models in the container.")
    new_values["MODEL_ROOT"] = _ask_value(
        "Model root directory",
        existing_values["MODEL_ROOT"],
        _valid_model_root,
    )
    _ask_ingress_settings(new_values, existing_values)
    _ask_image_and_volumes(new_values, existing_values, yaml_text)
    print()
    print(_heading("API keys"))
    print(
        "LITELLM_MASTER_KEY authenticates callers (clients) to LiteLLM; "
        "LOCAL_VLLM_API_KEY authenticates LiteLLM to the vLLM backends."
    )
    for key in ("LITELLM_MASTER_KEY", "LOCAL_VLLM_API_KEY"):
        _ask_api_key(key, new_values, existing_values[key], env_path)
    updated_yaml = _ask_model_requirements(yaml_text, requirements)

    changed = {
        key: value for key, value in new_values.items() if value != existing_values[key]
    }
    updated_env = _update_environment(env_text, changed)
    for path, old, updated in (
        (env_path, env_text, updated_env),
        (yaml_path, yaml_text, updated_yaml),
    ):
        if updated != old:
            backup = _backup_and_write(path, updated, install_dir / "old_configs")
            log.write(f"Updated {path.name}; previous configuration backed up.\n")
            log.flush()
            print(f"Updated {path}; backup: {backup}")
    if "LOCAL_VLLM_API_KEY" in changed or updated_yaml != yaml_text:
        print("Recreate affected existing vLLM containers to apply the changes.")
    if any(key in changed for key in INGRESS_KEYS):
        print(
            "Recreate Caddy to apply ingress changes: "
            "harinezumigel-llm-stack caddy --start --recreate"
        )
    print(_heading("Review before starting:"))
    print(f"Model root: {new_values['MODEL_ROOT']}")
    print(f"Configuration: {yaml_path}")
    print(f"Environment: {env_path}")
    _print_socket_migration_notice()


def _ask_ingress_settings(
    new_values: dict[str, str], existing_values: dict[str, str]
) -> None:
    """Ask for Caddy's address, ports and mode; ask again if they conflict."""
    print()
    print(_heading("Caddy bind address (deployment specific)"))
    print(
        "Clients connect through Caddy at the configured HTTP or HTTPS port. "
        "This address depends on YOUR network: 127.0.0.1 "
        "permits host-local clients only.\nFor access from outside this host, "
        "specify an IP address assigned to this host and ensure the host is "
        "reachable over the network. Restrict LAN access with firewall rules."
    )
    if existing_values["CADDY_BIND_HOST"] == EXAMPLE_BIND_HOST:
        print(
            _warn(
                f"The example value {EXAMPLE_BIND_HOST} is a placeholder, not "
                "your address. Enter this host's IP (see: ip -brief addr)."
            )
        )
    new_values["CADDY_BIND_HOST"] = _ask_value(
        "Caddy bind host (127.0.0.1 or External IP of this host)",
        "",
        _valid_ip_address,
        highlight="127.0.0.1 or External IP of this host",
    )
    new_values["CADDY_HTTP_PORT"] = _ask_value(
        "Caddy HTTP port (used in http or both mode)",
        existing_values["CADDY_HTTP_PORT"],
        _valid_ingress_port,
    )
    new_values["CADDY_HTTPS_PORT"] = _ask_value(
        "Caddy HTTPS port (used in https or both mode)",
        existing_values["CADDY_HTTPS_PORT"],
        _valid_ingress_port,
    )
    new_values["CADDY_INGRESS_MODE"] = _ask_value(
        "Caddy ingress mode (https, both, or http)",
        "",
        lambda value: value in ("https", "both", "http"),
    )
    if new_values["CADDY_INGRESS_MODE"] in ("https", "both"):
        if ipaddress.ip_address(new_values["CADDY_BIND_HOST"]).is_unspecified:
            print(_warn("HTTPS requires a specific bind IP, not a wildcard."))
            new_values["CADDY_BIND_HOST"] = _ask_value(
                "Caddy bind host (specific IP required for HTTPS)",
                "",
                lambda value: _valid_ip_address(value)
                and not ipaddress.ip_address(value).is_unspecified,
            )
    if new_values["CADDY_INGRESS_MODE"] == "both" and (
        int(new_values["CADDY_HTTPS_PORT"]) == int(new_values["CADDY_HTTP_PORT"])
    ):
        print(
            _warn(
                "HTTP and HTTPS ports must be different when both listeners are enabled."
            )
        )
        new_values["CADDY_HTTPS_PORT"] = _ask_value(
            "Caddy HTTPS port (used in https or both mode)",
            new_values["CADDY_HTTPS_PORT"],
            lambda value: _valid_ingress_port(value)
            and int(value) != int(new_values["CADDY_HTTP_PORT"]),
        )
    if new_values["CADDY_INGRESS_MODE"] in ("http", "both"):
        print(_warn("WARNING: HTTP sends API keys and requests without encryption."))
    _print_ingress_urls(new_values)


def _ask_image_and_volumes(
    new_values: dict[str, str], existing_values: dict[str, str], yaml_text: str
) -> None:
    """Ask for the shared vLLM image and the model and cache volumes."""
    print(
        "Select a vLLM image compatible with your NVIDIA driver; verify its digest.\n"
        "This is the shared image used by all defined models unless explicitly "
        "overridden by model_info.docker_image in config.yaml."
    )
    suggested_image = existing_values["VLLM_DOCKER_IMAGE"]
    new_values["VLLM_DOCKER_IMAGE"] = _ask_value(
        "vLLM Docker image", suggested_image, bool
    )
    _report_configured_docker_images(
        new_values["VLLM_DOCKER_IMAGE"],
        suggested_image,
        _configured_model_docker_images(yaml_text),
        Path(new_values["MODEL_ROOT"]),
    )
    print(
        "MODEL_ROOT is the model directory on this host. The vLLM model volume "
        "mounts that directory at /models inside each container; :ro makes it "
        "read-only and :rw makes it read-write."
    )
    model_volume = existing_values["VLLM_MODEL_VOLUME"]
    old_volume = f'{existing_values["MODEL_ROOT"]}:/models'
    if model_volume in (old_volume, f"{old_volume}:ro", f"{old_volume}:rw"):
        # Follow the changed model root, but keep a :ro or :rw suffix.
        mount_mode = model_volume.removeprefix(old_volume)
        model_volume = f'{new_values["MODEL_ROOT"]}:/models{mount_mode}'
    new_values["VLLM_MODEL_VOLUME"] = _ask_value(
        "Model volume",
        model_volume,
        lambda value: value
        in (
            f'{new_values["MODEL_ROOT"]}:/models',
            f'{new_values["MODEL_ROOT"]}:/models:ro',
            f'{new_values["MODEL_ROOT"]}:/models:rw',
        ),
    )
    new_values["VLLM_CACHE_VOLUME"] = _ask_value(
        "Cache volume", existing_values["VLLM_CACHE_VOLUME"], bool
    )


def _ask_api_key(
    key: str, new_values: dict[str, str], existing_key: str, env_path: Path
) -> None:
    """Generate, keep or ask for one API key; its value is never printed."""
    placeholder = existing_key in PLACEHOLDER_KEYS
    print()
    if existing_key == "sk-change-me":
        print(_warn(f"{key} is a public placeholder and must be replaced."))
    if key == "LITELLM_MASTER_KEY":
        print(
            _warn(
                "Generating a random master key requires updating every "
                "caller with the new key."
            )
        )
        print(
            "Decline to keep or enter your own key instead, so caller "
            "configurations stay unchanged after installation."
        )
    else:
        print(
            _warn(
                "Changing this key requires recreating all existing vLLM "
                "backend containers."
            )
        )
    if _ask_yes_no(f"Generate a random {key}?", default=placeholder):
        new_values[key] = "sk-" + secrets.token_urlsafe(32)
        if key == "LITELLM_MASTER_KEY":
            print(
                _warn(
                    "Update your callers with the new master key from "
                    f"{env_path} before they reconnect."
                )
            )
    elif placeholder or not _ask_yes_no(f"Keep the existing {key}?", default=True):
        new_values[key] = _ask_secret(key)
    if not new_values[key]:
        print(
            _warn(
                f"WARNING: {key} is blank. Authentication may be disabled "
                "or fail; use a strong key to protect the service."
            )
        )
    elif (
        key == "LOCAL_VLLM_API_KEY"
        and new_values[key] == new_values["LITELLM_MASTER_KEY"]
    ):
        print(
            _warn(
                "WARNING: LITELLM_MASTER_KEY and LOCAL_VLLM_API_KEY "
                "are the same. Using separate secrets is recommended "
                "to limit compromise of one service to the other."
            )
        )


def _ask_model_requirements(yaml_text: str, requirements: list[dict[str, Any]]) -> str:
    """Ask about each required model setting and return the updated YAML text."""
    updated_yaml = yaml_text
    print()
    if not requirements:
        print("No configured model declares required settings; nothing to opt into.")
    else:
        print(_heading("Model-required settings"))
        print(
            "These are declared model requirements, not an exhaustive safety audit. "
            "Choose whether to keep, enable, or disable each setting during setup. "
            "Starts never prompt and stop if a requirement is not met."
        )
        for item in requirements:
            print()
            print(_heading(f"Model {item['model']}: {item['setting']}"))
            print(
                terminal_style(
                    f"Configured value: {str(item['configured']).lower()}; the "
                    f"model requires {str(item['required']).lower()} to run.",
                    code="38;5;130",
                )
            )
            print(item["message"])
            print(terminal_style(RISK_WARNING, code=STYLE_RISK))
            choice = _ask_value(
                f"{item['setting']} for {item['model']}: "
                "1=keep current, 2=enable (true), 3=disable (false)",
                "1",
                lambda value: value in ("1", "2", "3"),
            )
            if choice != "1":
                updated_yaml = _update_model_setting(
                    updated_yaml, item["model"], item["setting"], choice == "2"
                )
    return updated_yaml


def _main() -> int:
    """Parse the arguments and return the exit status (2 for wrong usage)."""
    arguments = sys.argv[1:]
    if arguments[:1] == ["--configure-only"] and (
        len(arguments) == 1
        or (len(arguments) == 3 and arguments[1] == "--install-root")
    ):
        return _configure_only_main(arguments)
    if arguments:
        print(
            "Usage: python3 setup.py [--configure-only [--install-root PATH]]",
            file=sys.stderr,
        )
        return 2
    return _install_main()


def _configure_only_main(arguments: list[str]) -> int:
    """Check an existing installation, then run only the configuration wizard."""
    try:
        install_dir = (
            Path(arguments[2])
            if len(arguments) == 3
            else _configured_install_root(REPOSITORY)
        )
        validate_install_dir(install_dir)
    except (InstallError, OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: Cannot determine installation root: {exc}", file=sys.stderr)
        return 1
    try:
        mode = install_dir.stat().st_mode
    except FileNotFoundError:
        print(
            f"ERROR: {install_dir} does not exist. Run ./setup.py without "
            "--configure-only to install first.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"ERROR: Cannot inspect {install_dir}: {exc}", file=sys.stderr)
        return 1
    if not stat.S_ISDIR(mode):
        print(f"ERROR: {install_dir} is not a directory.", file=sys.stderr)
        return 1
    try:
        is_current_format = _is_current_installation(install_dir)
    except (InstallError, OSError, UnicodeError) as exc:
        print(f"ERROR: Cannot verify installation format: {exc}", file=sys.stderr)
        return 1
    if not is_current_format:
        print(
            f"ERROR: {install_dir} is an old or incomplete installation. "
            "TCP/native installations are unsupported; no migration was performed.",
            file=sys.stderr,
        )
        return 1
    try:
        validate_installation_format(install_dir, allow_empty=False)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        import yaml
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        print("ERROR: PyYAML is required for deployment setup.", file=sys.stderr)
        return 1

    try:
        run_setup(install_dir)
    except (
        OSError,
        ValueError,
        UnicodeError,
        yaml.YAMLError,
        EOFError,
        KeyboardInterrupt,
        InstallError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: Setup did not complete: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    """Run setup and add recovery instructions if it failed."""
    status = _main()
    # Status 2 means wrong usage; reinstalling would not help.
    if status and status != 2:
        install_command = terminal_style(
            "python3 setup.py", code=STYLE_SUCCESS, file=sys.stderr
        )
        clone_command = terminal_style(
            "git clone https://github.com/HarinezumIgel/"
            'harinezumigel-llm-stack.git "$HOME/hls-llm-stack-fresh"',
            code=STYLE_SUCCESS,
            file=sys.stderr,
        )
        retry_command = terminal_style(
            'cd "$HOME/hls-llm-stack-fresh" && python3 setup.py',
            code=STYLE_SUCCESS,
            file=sys.stderr,
        )
        print(
            "\nTo recover if the error persists, run a fresh installation "
            "from a repository checkout:\n"
            f"  {install_command}\n"
            "Version-1, unmarked, and TCP/native installations are not migrated.\n"
            "Reinstallation replaces existing contents after confirmation; "
            "configuration is backed up.\n"
            "If the error persists after reinstalling, get a fresh checkout "
            "including config from GitHub:\n"
            f"  {clone_command}\n"
            f"  {retry_command}",
            file=sys.stderr,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
