"""Comparison of non-secret Docker container security requirements."""

from collections.abc import Iterable
import json
import re
from typing import Any, cast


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
