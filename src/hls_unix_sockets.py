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
        raise ValueError(f"Invalid socket parent: {path}")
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
                raise ValueError(f"Untrusted socket parent directory: {path}")
        result = directory
        directory = -1
        return result
    finally:
        if directory >= 0:
            os.close(directory)


def prepare_model_socket(socket_path: Path) -> None:
    """Create private socket directories and remove only an inactive socket."""
    root = socket_path.parent.parent
    parent = _open_trusted_directory(root.parent)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        # Containers lack DAC override; the private parent protects this writable mount.
        for component, mode in ((root.name, 0o700), (socket_path.parent.name, 0o777)):
            created = False
            try:
                os.mkdir(component, mode, dir_fd=parent)
                created = True
            except FileExistsError:
                pass
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
            if created:
                os.fchmod(parent, mode)
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != mode:
                raise ValueError(
                    f"Socket directory must be owned by this user and mode {mode:04o}: {component}"
                )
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
