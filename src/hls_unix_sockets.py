"""Names for per-model Unix sockets."""

import hashlib
import os
from pathlib import Path
import socket
import stat


def model_socket_path(socket_root: Path, model_name: str) -> Path:
    """Derive a short, stable socket path from the configured model name."""
    if not socket_root.is_absolute() or ".." in socket_root.parts:
        raise ValueError("Socket root must be an absolute path without '..'")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name must be a nonempty string")
    if "\0" in model_name:
        raise ValueError("Model name must not contain a NUL byte")
    try:
        digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:32]
        path = socket_root / f"m-{digest}" / "model.sock"
        encoded = os.fsencode(path)
    except UnicodeError as exc:
        raise ValueError("Model name or socket root cannot be encoded") from exc
    if b"\0" in encoded:
        raise ValueError("Socket path must not contain a NUL byte")
    if len(encoded) >= 108:
        raise ValueError("Unix socket path must be at most 107 bytes on Linux")
    return path


def validate_socket_root(socket_root: Path) -> None:
    """Validate the socket root before installing or launching containers."""
    model_socket_path(socket_root, "model")
    if "," in os.fspath(socket_root):
        raise ValueError("Socket directory cannot contain a comma in a Docker mount")


def _open_trusted_directory(path: Path) -> int:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid directory path: {path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = os.open("/", flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
            info = os.fstat(directory)
            sticky_root = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
            if info.st_uid not in (0, os.geteuid()) or (
                info.st_mode & 0o022 and not sticky_root
            ):
                raise ValueError(
                    f"Untrusted directory path (unsafe ownership or permissions): {path}"
                )
        result = directory
        directory = -1
        return result
    finally:
        if directory >= 0:
            os.close(directory)


def _validate_socket_directory(fd: int, component: str, *, tighten: bool) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid():
        raise ValueError(
            f"Socket directory must be owned by this user and mode 0700: {component}"
        )
    if tighten and stat.S_IMODE(info.st_mode) == 0o777:
        os.fchmod(fd, 0o700)
        info = os.fstat(fd)
    if stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError(
            f"Socket directory must be owned by this user and mode 0700: {component}"
        )


def _prepare_socket_directory(socket_path: Path) -> int:
    root = socket_path.parent.parent
    parent = _open_trusted_directory(root.parent)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        for component, tighten in ((root.name, False), (socket_path.parent.name, True)):
            created = False
            try:
                os.mkdir(component, 0o700, dir_fd=parent)
                created = True
            except FileExistsError:
                pass
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
            if created:
                os.fchmod(parent, 0o700)
            _validate_socket_directory(parent, component, tighten=tighten)
        result = parent
        parent = -1
        return result
    finally:
        if parent >= 0:
            os.close(parent)


def prepare_socket_directory(socket_path: Path) -> None:
    """Prepare a socket's directories without disturbing an active socket."""
    os.close(_prepare_socket_directory(socket_path))


def prepare_model_socket(socket_path: Path) -> None:
    """Create private socket directories and remove only an inactive socket."""
    parent = _prepare_socket_directory(socket_path)
    try:
        try:
            info = os.stat(socket_path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(info.st_mode):
            raise ValueError(f"Refusing to remove non-socket path: {socket_path}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            try:
                probe.connect(str(socket_path))
            except ConnectionRefusedError:
                os.unlink(socket_path.name, dir_fd=parent)
            else:
                raise ValueError(f"Socket is already in use: {socket_path}")
    finally:
        os.close(parent)


def secure_model_socket(socket_path: Path) -> bool:
    """Verify the socket and its private directories; tighten the socket to 0600.

    Returns False while the socket does not exist yet. Raises ValueError when the
    directory chain or the socket node is not exactly what the launcher created.
    """
    root = socket_path.parent.parent
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = _open_trusted_directory(root.parent)
    try:
        for component, tighten in ((root.name, False), (socket_path.parent.name, True)):
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
            _validate_socket_directory(directory, component, tighten=tighten)
        try:
            info = os.stat(socket_path.name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError(
                f"Socket must be a socket owned by this user: {socket_path}"
            )
        if stat.S_IMODE(info.st_mode) != 0o600:
            # The private parent chain keeps this by-name change from being redirected.
            os.chmod(socket_path.name, 0o600, dir_fd=directory)
            info = os.stat(socket_path.name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISSOCK(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise ValueError(f"Cannot restrict socket permissions: {socket_path}")
        return True
    finally:
        os.close(directory)
