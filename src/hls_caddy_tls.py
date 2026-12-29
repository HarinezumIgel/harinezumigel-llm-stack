"""Caddy TLS certificate storage and verification."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import ssl
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from hls_unix_sockets import (
    _open_trusted_directory,
)  # pyright: ignore[reportPrivateUsage]

MAX_CA_FILE_BYTES = 1024 * 1024
# The script exits with this status if it needs to be run again with sudo.
EXIT_PERMISSION_DENIED = 77
# Runs as a separate process, possibly as root through sudo. It therefore uses only
# the standard library and must not import modules from this project.
# Each directory is opened relative to its parent and without following symlinks, so
# nobody can replace a path component between the check and its use.
_CREATE_CA_DIRECTORY_SCRIPT = r"""
import os
import stat
import sys

path, uid, gid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
fd = os.open("/", flags)
try:
    parts = path.split("/")[1:]
    for index, name in enumerate(parts):
        created = False
        try:
            os.mkdir(name, 0o700, dir_fd=fd)
            created = True
        except FileExistsError:
            pass
        child = os.open(name, flags, dir_fd=fd)
        os.close(fd)
        fd = child
        if created:
            if os.geteuid() == 0:
                os.fchown(fd, uid, gid)
            os.fchmod(fd, 0o700)
        info = os.fstat(fd)
        sticky_root = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
        if info.st_uid not in (0, uid) or (info.st_mode & 0o022 and not sticky_root):
            raise ValueError(f"Untrusted Caddy CA parent: /{'/'.join(parts[:index + 1])}")
        if index == len(parts) - 1 and (
            info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700
        ):
            raise ValueError(f"Caddy CA directory must be user-owned and mode 0700: {path}")
except PermissionError as exc:
    print(exc, file=sys.stderr)
    sys.exit(77)
except (OSError, ValueError) as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
finally:
    os.close(fd)
"""

CAState = Literal["matching", "internal-only", "saved-only", "missing"]


@dataclass(frozen=True)
class CaddyTLS:
    """Manage Caddy's working CA and its persistent copy."""

    data_dir: Path
    saved_dir: Path
    CA_DIRECTORY: ClassVar[Path] = Path("caddy/pki/authorities/local")
    CERTIFICATE: ClassVar[str] = "root.crt"
    PRIVATE_KEY: ClassVar[str] = "root.key"

    @classmethod
    def from_environment(
        cls, install_root: Path, environment: Mapping[str, str]
    ) -> CaddyTLS:
        """Locate both CA copies of an installation."""
        return cls(
            install_root / "Caddy" / "data",
            cls.resolve_directory(install_root, environment),
        )

    @staticmethod
    def resolve_directory(install_root: Path, environment: Mapping[str, str]) -> Path:
        """Return the directory for the persistent CA copy without creating it.

        Raises:
            ValueError: If the path is unsafe or inside the installation, where a
                reinstallation could delete it.
        """
        configured = environment.get("CADDY_CA_DIR", "").strip()
        variables = {**os.environ, **environment}

        def expand(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(2)
            if not variables.get(name):
                raise ValueError(
                    f"CADDY_CA_DIR references missing environment variable {name}"
                )
            return variables[name]

        configured = re.sub(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
            expand,
            configured,
        )
        identity = hashlib.sha256(os.fsencode(install_root)).hexdigest()[:32]
        path = (
            Path(configured) if configured else Path.home() / f".hls-caddy-{identity}"
        )
        if not path.is_absolute() or ".." in path.parts or "," in str(path):
            raise ValueError(
                "CADDY_CA_DIR must be an absolute path without '..' or commas"
            )
        resolved = path.resolve()
        if resolved == Path("/"):
            raise ValueError("CADDY_CA_DIR must not be the filesystem root")
        root = install_root.resolve()
        if resolved == Path.home().resolve() or (
            resolved == root
            or resolved.is_relative_to(root)
            or root.is_relative_to(resolved)
        ):
            raise ValueError("CADDY_CA_DIR must be outside the installation root")
        return path

    @staticmethod
    def _validate_private_directory(fd: int, directory: Path) -> None:
        """Require that only this user can access the opened directory."""
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError(
                f"Caddy CA directory must be user-owned and mode 0700: {directory}"
            )

    @classmethod
    def validate_directory(cls, directory: Path) -> None:
        """Raise ValueError unless the directory exists and is private."""
        try:
            fd = _open_trusted_directory(directory)
        except FileNotFoundError as exc:
            raise ValueError(
                f"Caddy CA directory does not exist: {directory}. "
                "Create it with user ownership and mode 0700, or run the installer."
            ) from exc
        try:
            cls._validate_private_directory(fd, directory)
        finally:
            os.close(fd)

    @classmethod
    def prepare_directory(
        cls, directory: Path, ask_sudo: Callable[[str], bool]
    ) -> None:
        """Create the private CA directory.

        ``ask_sudo`` is called only if the user may not create it without sudo.
        """
        command = [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _CREATE_CA_DIRECTORY_SCRIPT,
            str(directory),
            str(os.getuid()),
            str(os.getgid()),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            if result.returncode != EXIT_PERMISSION_DENIED:
                raise ValueError(
                    f"Cannot prepare Caddy CA directory {directory}: {result.stderr.strip()}"
                )
            if not ask_sudo(f"Use sudo to create the Caddy CA directory {directory}?"):
                raise ValueError("Aborted; Caddy CA directory not created.")
            subprocess.run(["sudo", "-A", "/usr/bin/python3", *command[1:]], check=True)
        cls.validate_directory(directory)
        print(f"Caddy CA directory ready: {directory}")

    @property
    def certificate(self) -> Path:
        """The public certificate to distribute to clients."""
        return self.saved_dir / self.CERTIFICATE

    @property
    def internal_certificate(self) -> Path:
        """The certificate in Caddy's own data directory."""
        return self.data_dir / self.CA_DIRECTORY / self.CERTIFICATE

    def client_context(self, *, internal: bool = False) -> ssl.SSLContext:
        """Return a TLS context that trusts only this CA."""
        certificate = self.internal_certificate if internal else self.certificate
        return ssl.create_default_context(cafile=str(certificate))

    @classmethod
    def _read_pair(cls, directory: Path) -> tuple[bytes, bytes] | None:
        """Return (certificate, private key), or None if neither file exists.

        Raises:
            ValueError: If only one file exists or a file is not private.
        """
        try:
            parent = _open_trusted_directory(directory)
        except FileNotFoundError:
            return None
        try:
            cls._validate_private_directory(parent, directory)
            values: list[bytes | None] = []
            for name in (cls.CERTIFICATE, cls.PRIVATE_KEY):
                try:
                    fd = os.open(
                        name,
                        # O_NONBLOCK keeps open() from hanging on a named pipe.
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                        dir_fd=parent,
                    )
                except FileNotFoundError:
                    values.append(None)
                    continue
                with os.fdopen(fd, "rb") as file:
                    info = os.fstat(file.fileno())
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o600
                    ):
                        raise ValueError(
                            f"Caddy CA file must be user-owned and mode 0600: {directory / name}"
                        )
                    # Read one extra byte to detect a file above the limit.
                    value = file.read(MAX_CA_FILE_BYTES + 1)
                    if not value or len(value) > MAX_CA_FILE_BYTES:
                        raise ValueError(
                            f"Invalid Caddy CA file size: {directory / name}"
                        )
                    values.append(value)
            if values == [None, None]:
                return None
            cert, key = values
            if cert is None or key is None:
                raise ValueError(
                    f"Caddy CA certificate and private key must both exist in {directory}"
                )
            return cert, key
        finally:
            os.close(parent)

    def fingerprint(self) -> str:
        """Return the saved certificate's SHA-256 fingerprint as AA:BB:..."""
        pair = self._read_pair(self.saved_dir)
        if pair is None:
            raise ValueError(
                f"Caddy CA certificate and private key are missing from {self.saved_dir}"
            )
        try:
            pem = pair[0].decode("ascii")
            if (
                pem.count("-----BEGIN CERTIFICATE-----") != 1
                or pem.count("-----END CERTIFICATE-----") != 1
            ):
                raise ValueError("Expected one PEM certificate")
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(cadata=pem)
            der = ssl.PEM_cert_to_DER_cert(pem)
        except (UnicodeDecodeError, ValueError, ssl.SSLError) as exc:
            raise ValueError(
                f"Invalid Caddy CA certificate: {self.certificate}"
            ) from exc
        digest = hashlib.sha256(der).hexdigest().upper()
        return ":".join(digest[index : index + 2] for index in range(0, len(digest), 2))

    def check(self) -> CAState:
        """Compare Caddy's working CA with its persistent copy without modifying either."""
        self.validate_directory(self.saved_dir)
        internal = self._read_pair(self.data_dir / self.CA_DIRECTORY)
        saved = self._read_pair(self.saved_dir)
        if internal and saved:
            if not all(hmac.compare_digest(a, b) for a, b in zip(internal, saved)):
                raise ValueError(
                    f"Caddy CA differs from the persistent copy in {self.saved_dir}"
                )
            return "matching"
        if internal:
            return "internal-only"
        if saved:
            return "saved-only"
        return "missing"

    @staticmethod
    def _private_child(parent: int, name: str) -> int:
        """Create or open a private directory below an opened one."""
        created = False
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
            created = True
        except FileExistsError:
            pass
        fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent,
        )
        try:
            if created:
                os.fchmod(fd, 0o700)
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError(
                    f"Caddy directory must be user-owned and mode 0700: {name}"
                )
        except (OSError, ValueError):
            os.close(fd)
            raise
        return fd

    @classmethod
    def _write_pair(cls, directory: Path, pair: tuple[bytes, bytes]) -> None:
        """Write both files, or neither: existing files are never replaced."""
        parent = _open_trusted_directory(directory)
        created: list[str] = []
        try:
            for name, value in zip((cls.CERTIFICATE, cls.PRIVATE_KEY), pair):
                fd = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=parent,
                )
                created.append(name)
                with os.fdopen(fd, "wb") as file:
                    os.fchmod(file.fileno(), 0o600)
                    file.write(value)
        except OSError:
            for name in created:
                os.unlink(name, dir_fd=parent)
            raise
        finally:
            os.close(parent)

    def save(self) -> None:
        """Copy Caddy's CA to the persistent directory and verify the copy."""
        pair = self._read_pair(self.data_dir / self.CA_DIRECTORY)
        if pair is None:
            raise ValueError("Caddy did not create its CA certificate and private key")
        self.validate_directory(self.saved_dir)
        self._write_pair(self.saved_dir, pair)
        if self.check() != "matching":
            raise ValueError("Cannot verify the saved Caddy CA")

    def restore(self) -> None:
        """Copy the persistent CA back to Caddy and verify the copy."""
        pair = self._read_pair(self.saved_dir)
        if pair is None:
            raise ValueError(f"Persistent Caddy CA is missing from {self.saved_dir}")
        directory = _open_trusted_directory(self.data_dir)
        try:
            for part in self.CA_DIRECTORY.parts:
                child = self._private_child(directory, part)
                os.close(directory)
                directory = child
        finally:
            os.close(directory)
        self._write_pair(self.data_dir / self.CA_DIRECTORY, pair)
        if self.check() != "matching":
            raise ValueError("Cannot verify the restored Caddy CA")
