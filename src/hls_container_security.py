"""Comparison of non-secret Docker container security requirements."""

from collections.abc import Iterable, Mapping
import json
import os
import re
import sys
from typing import Any, cast

from hls_terminal import terminal_print

BindMount = tuple[str, str, bool]


def require_non_root_invocation() -> None:
    """Reject managed container launches from a real or effective root UID."""
    if os.getuid() == 0 or os.geteuid() == 0:
        raise ValueError("Managed containers must be launched by a non-root user")


def reject_root_command(command: str) -> None:
    """Reject root before a command accesses configuration or creates files."""
    try:
        require_non_root_invocation()
    except ValueError:
        terminal_print(
            f"ERROR: {command} cannot run as root. Run it without sudo as your normal user.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


def container_user_setting(actual: Any) -> tuple[str, Any, Any]:
    """Return the expected launcher UID:GID comparison."""
    return ("user", actual, f"{os.getuid()}:{os.getgid()}")


def bind_mount_settings(
    mounts: list[dict[str, Any]], expected: set[BindMount]
) -> list[tuple[str, Any, Any]]:
    """Return mount count and bind-mount comparisons for a container."""
    actual = {
        (mount["Source"], mount["Destination"], mount["RW"])
        for mount in mounts
        if mount["Type"] == "bind"
    }
    return [
        ("mount count", len(mounts), len(expected)),
        ("bind mounts", sorted(actual), sorted(expected)),
    ]


def bind_mount_arguments(mounts: Iterable[BindMount]) -> list[str]:
    """Return ``--mount`` options; mounts are read-only unless writable."""
    arguments: list[str] = []
    for source, destination, writable in mounts:
        option = f"type=bind,src={source},dst={destination}"
        arguments.extend(["--mount", option if writable else f"{option},readonly"])
    return arguments


def environment_arguments(environment: Mapping[str, str]) -> list[str]:
    """Return ``--env NAME=value`` options for non-secret container settings."""
    arguments: list[str] = []
    for name, value in environment.items():
        arguments.extend(["--env", f"{name}={value}"])
    return arguments


def format_bind_mounts(mounts: Iterable[BindMount]) -> str:
    """Return one readable line for each mount."""
    return "\n".join(
        f"    {source} -> {destination} ({'read-write' if writable else 'read-only'})"
        for source, destination, writable in mounts
    )


def managed_container_identity(
    inspection: str,
    name: str,
    label: str,
    identity: str,
    *,
    allowed_states: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    """Verify Docker inspection data before managing a named container."""
    data = json.loads(inspection)
    container_id = data["Id"]
    state = data["State"]["Status"]
    labels = data["Config"]["Labels"]
    if (
        data["Name"] != f"/{name}"
        or not isinstance(container_id, str)
        or re.fullmatch(r"[0-9a-f]{64}", container_id) is None
        or not isinstance(state, str)
        or not state
        or (allowed_states is not None and state not in allowed_states)
        or not isinstance(labels, dict)
        or cast(dict[str, Any], labels).get(label) != identity
    ):
        raise ValueError("container identity does not match this installation")
    return container_id, state


def sandbox_arguments(*, network_mode: str, tmpfs: dict[str, str]) -> list[str]:
    """Return the ``docker run`` isolation options shared by Caddy and LiteLLM.

    Keep this in step with sandbox_settings(), which verifies the same options
    before an existing container is reused.
    """
    arguments = [
        f"--network={network_mode}",
        "--ipc=private",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit",
        "128",
        "--log-driver=json-file",
        "--log-opt=max-size=10m",
        "--log-opt=max-file=3",
    ]
    for mount_point, options in tmpfs.items():
        arguments.extend(["--tmpfs", f"{mount_point}:{options}"])
    return arguments


def sandbox_settings(
    host: dict[str, Any], *, network_mode: str, tmpfs: dict[str, str]
) -> list[tuple[str, Any, Any]]:
    """Return shared, non-secret isolation requirements for Caddy and LiteLLM."""
    return [
        ("network mode", host["NetworkMode"], network_mode),
        ("privileged", host["Privileged"], False),
        ("read-only root filesystem", host["ReadonlyRootfs"], True),
        ("dropped capabilities", host["CapDrop"], ["ALL"]),
        ("added capabilities", bool(host.get("CapAdd")), False),
        ("security options", host["SecurityOpt"], ["no-new-privileges"]),
        ("published ports", bool(host.get("PortBindings")), False),
        ("automatic container removal", host["AutoRemove"], False),
        ("IPC mode", host["IpcMode"], "private"),
        ("PID mode is private", host.get("PidMode") in ("", "private"), True),
        ("devices", bool(host.get("Devices")), False),
        ("device requests", bool(host.get("DeviceRequests")), False),
        ("PID limit", host["PidsLimit"], 128),
        ("restart policy", host["RestartPolicy"]["Name"], "no"),
        ("logging driver", host["LogConfig"]["Type"], "json-file"),
        (
            "logging options",
            host["LogConfig"]["Config"],
            {"max-size": "10m", "max-file": "3"},
        ),
        ("tmpfs", host["Tmpfs"], tmpfs),
    ]


def require_container_settings(settings: Iterable[tuple[str, Any, Any]]) -> None:
    """Report each mismatch; callers must not pass secret values."""
    mismatches = [
        f"{name}: expected {expected!r}, found {actual!r}"
        for name, actual, expected in settings
        if actual != expected
    ]
    if mismatches:
        raise ValueError("; ".join(mismatches))
