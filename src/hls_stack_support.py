"""Shared, side-effect-free launcher runtime helpers and data models."""

from __future__ import annotations

import builtins
import argparse
import copy
import datetime
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, NoReturn, cast
from urllib.parse import ParseResult, urlparse
import yaml
from hls_env import parse_env_assignment
from hls_startup import (
    BackendHandle,
    StartupJob,
    container_started_at,
    group_startup_jobs,
    run_startup,
    startup_category,
)
from hls_selection import load_groups, select_models
from hls_unix_sockets import (
    model_socket_path,
    prepare_model_socket,
    secure_model_socket,
    validate_socket_root,
)
from hls_preflight import PreflightChecks
from hls_safe_logs import DOCKER_LOG_ROOT, open_directory_no_symlinks
from hls_model_validation import (
    is_json_object as _is_json_object,
    is_nonempty_string as _is_nonempty_string,
    is_positive_integer as _is_positive_integer,
    model_info_errors,
    required_setting_errors,
)
from hls_terminal import (
    RISK_RECREATE_WARNING,
    RISK_WARNING,
    STYLE_ACCENT,
    STYLE_ERROR,
    STYLE_ERROR_BOLD,
    STYLE_RISK,
    STYLE_SUCCESS,
    STYLE_WARNING,
    terminal_print as print,
    terminal_style,
)

# Re-exported for other launcher modules, which access these through this module.
__all__ = [
    "BackendHandle",
    "Callable",
    "DOCKER_LOG_ROOT",
    "NoReturn",
    "ParseResult",
    "PreflightChecks",
    "RISK_RECREATE_WARNING",
    "RISK_WARNING",
    "STYLE_ACCENT",
    "STYLE_ERROR",
    "STYLE_ERROR_BOLD",
    "STYLE_RISK",
    "STYLE_SUCCESS",
    "STYLE_WARNING",
    "StartupJob",
    "_is_json_object",
    "_is_nonempty_string",
    "_is_positive_integer",
    "argparse",
    "container_started_at",
    "copy",
    "datetime",
    "group_startup_jobs",
    "ipaddress",
    "load_groups",
    "math",
    "open_directory_no_symlinks",
    "parse_env_assignment",
    "partial",
    "prepare_model_socket",
    "secure_model_socket",
    "replace",
    "run_startup",
    "select_models",
    "shlex",
    "startup_category",
    "stat",
    "tempfile",
    "time",
    "urlparse",
    "validate_socket_root",
    "yaml",
]

INSTALLED_BASE = Path(__file__).resolve().parent.parent


def style_help(text: str, program: str) -> str:
    """Style completed help lines so ANSI escapes cannot affect column alignment."""
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n")
        ending = line[len(content) :]
        stripped = content.strip()
        if content.startswith(f"    {program} "):
            command, separator, comment = content.partition(" #")
            command_text = command.rstrip()
            padding = command[len(command_text) :]
            content = terminal_style(command_text, accent=True) + padding
            if separator:
                content += separator + comment
        elif (
            stripped.endswith(":")
            or stripped == f"{program} — Unified LiteLLM + vLLM Launcher"
        ):
            content = terminal_style(content)
        lines.append(content + ending)
    return "".join(lines)


LITELLM_TARGETS = ("litellm", "llm-lite", "lite-llm")
# Service names that may appear in model_groups next to real models.
SERVICE_TARGETS = (*LITELLM_TARGETS, "caddy")
# Names that a model or alias in a group must never use.
RESERVED_TARGETS = (*SERVICE_TARGETS, "all")
VLLM_CONTAINER_PREFIX = "vllm-"
LITELLM_CONTAINER_LABEL = "org.harinezumigel.llm-stack.installation"
LITELLM_CONFIG_LABEL = "org.harinezumigel.llm-stack.proxy-config"
MODEL_SECURITY_WARNINGS = {
    "privileged": "uses Docker --privileged, granting broad host access.",
    "trust_remote_code": (
        "enables trust_remote_code, allowing model-provided code to execute."
    ),
}
ANSI_STYLE_PATTERN = re.compile(r"\x1b\[[0-9;:]*m")
VLLM_STARTUP_COMPLETE_PATTERNS = (
    re.compile(r"\bINFO:\s+Application startup complete\.\s*$"),
    re.compile(r"\bINFO\s+.*?\s+OpenAI server is ready to accept requests(?:\s|$)"),
)


def resolve_env_value(value: Any) -> Any:
    """Resolve LiteLLM-style os.environ/VAR and shell-style env refs.

    Handles:
    - os.environ/VAR_NAME (LiteLLM convention)
    - $VAR or ${VAR} (shell-style)
    """
    if value is None:
        return ""

    if not isinstance(value, str):
        return value

    value = os.path.expandvars(value)

    if value.startswith("os.environ/"):
        env_name = value.split("/", 1)[1]
        return os.environ.get(env_name, "")

    return value


def docker_safe_name(name: str) -> str:
    """Make a Docker-safe container-name fragment."""
    name = name.lower()
    name = re.sub(r"[^a-z0-9_.-]+", "-", name)
    name = re.sub(r"-+", "-", name)
    return name.strip("-")


def vllm_socket_path(model_name: str) -> Path:
    """Return the host socket path for a configured model."""
    return model_socket_path(INSTALLED_BASE / "sockets", model_name)


def vllm_container_name(model_name: str) -> str:
    """Derive a stable name without relying on a backend port."""
    identity = vllm_socket_path(model_name).parent.name
    return f"{VLLM_CONTAINER_PREFIX}{docker_safe_name(model_name)[:40]}-{identity}"


def litellm_container_identity() -> str:
    """Derive a stable installation-specific container identity."""
    return hashlib.sha256(os.fsencode(INSTALLED_BASE)).hexdigest()


def litellm_container_name() -> str:
    """Return this installation's reserved LiteLLM container name."""
    return f"hls-litellm-{litellm_container_identity()[:32]}"


def litellm_socket_path() -> Path:
    """Return the host-side Unix socket used by LiteLLM ingress."""
    return INSTALLED_BASE / "sockets" / "proxy" / "model.sock"


def backend_model_without_provider(model: str) -> str:
    """Strip a LiteLLM provider prefix such as openai/foo."""
    if not model:
        return ""

    if "/" in model:
        return model.split("/", 1)[1]

    return model


def as_int(value: Any, default: int | None = None) -> int | None:
    """Safely cast a value to int."""
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float | None = None) -> float | None:
    """Safely cast a value to float."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any, default: bool = False) -> bool:
    """Safely cast common config values to bool."""
    if value is None:
        return default

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes", "on")

    return bool(value)


def docker_ipc_arg(value: Any) -> str | None:
    """Normalize model_info.ipc to a Docker --ipc flag.

    Accepted forms:
    - host
    - --ipc=host
    - ipc=host
    """
    if value is None:
        return None

    ipc_value = str(value).strip()

    if not ipc_value:
        return None

    if ipc_value.startswith("--ipc="):
        return ipc_value

    if ipc_value.startswith("ipc="):
        ipc_value = ipc_value.split("=", 1)[1].strip()
        if not ipc_value:
            return None

    return f"--ipc={ipc_value}"


def validate_socket_isolation(model_name: str, info: dict[str, Any]) -> None:
    """Reject model options that bypass socket isolation."""
    if as_bool(info.get("privileged", False)):
        raise ValueError(
            f"Model '{model_name}': privileged containers cannot use socket isolation"
        )
    if docker_ipc_arg(info.get("ipc")) not in (None, "--ipc=private", "--ipc=none"):
        raise ValueError(
            f"Model '{model_name}': shared IPC cannot use socket isolation"
        )


def format_sampling_parameters(
    override_gen_config: dict[str, Any], litellm_params: dict[str, Any]
) -> list[str]:
    """Format sampling parameters with source labels.

    Args:
        override_gen_config: Parameters from model_info.override_generation_config
        litellm_params: Parameters from litellm_params

    Returns:
        List of formatted strings like "temperature=0.7(proxy default)"
    """
    sampling_parts: list[str] = []
    for param_name in [
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
    ]:
        override_val = override_gen_config.get(param_name)
        litellm_val = litellm_params.get(param_name)
        final_val = override_val if override_val is not None else litellm_val
        if final_val is not None:
            source = "backend default" if override_val is not None else "proxy default"
            sampling_parts.append(f"{param_name}={final_val}({source})")
    return sampling_parts


def run_command(
    command: list[str],
    *,
    capture: bool = True,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command with consistent defaults."""
    return subprocess.run(
        command,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        check=check,
    )


def inspect_container(container: str) -> subprocess.CompletedProcess[str]:
    """Return Docker's full JSON description of one container.

    The caller checks the exit status, because each service reports failures
    with its own message.
    """
    return run_command(
        ["docker", "inspect", "-f", "{{json .}}", container], capture=True
    )


def require_container_id(docker_output: str, service: str) -> str:
    """Return the full container ID printed by ``docker run`` or ``docker start``."""
    container_id = docker_output.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise RuntimeError(f"Docker returned an invalid {service} container ID")
    return container_id


def remove_replaced_container(container_id: str, service: str) -> None:
    """Remove a stopped service container so --recreate can build a new one."""
    result = run_command(["docker", "rm", container_id], capture=True)
    if result.returncode:
        raise RuntimeError(
            f"Cannot remove {service} container: {result.stderr.strip()}"
        )
    print(f"Recreation removed the previous {service} container and its Docker logs.")


def print_container_settings(
    service: str, image: str, *, network: str, environment_note: str, tmpfs_note: str
) -> None:
    """Show the isolation settings required for the Caddy or LiteLLM container."""
    print(f"{service} required container settings:")
    print(f"  Image: {image}")
    print(f"  User: {os.getuid()}:{os.getgid()}; network: {network}; IPC: private")
    print(
        "  Read-only root; all capabilities dropped; no-new-privileges; PID limit: 128"
    )
    print(
        "  Not privileged; no added capabilities, published ports or devices; "
        "private PID namespace"
    )
    print(
        "  Restart policy: no; automatic removal: false; "
        f"environment verified {environment_note}"
    )
    print(f"  tmpfs: {tmpfs_note}; Docker logs: json-file, 10m x 3")


def print_styled(text: str, style: str) -> None:
    """Print one message in a STYLE_* color when the terminal supports it."""
    print(terminal_style(text, code=style))


def exit_if_command_failed(
    result: subprocess.CompletedProcess[str],
    message: str,
    *,
    exit_code: int | None = None,
) -> None:
    """Print the message and the command's stderr, then exit, if it failed."""
    if result.returncode == 0:
        return
    print(f"ERROR: {message}")
    print(result.stderr.strip())
    sys.exit(result.returncode if exit_code is None else exit_code)


def _format_human_log_line(obj_dict: dict[str, Any]) -> str:
    """Render a JSON log object in a compact human-readable form."""
    timestamp = str(obj_dict.get("timestamp", "-"))
    level = str(obj_dict.get("level", "LOG")).upper()
    component = str(obj_dict.get("component", "-"))
    logger = str(obj_dict.get("logger", "-"))
    message = str(obj_dict.get("message", "")).strip()

    lines = [f"[{timestamp}] {level:<7} {component} ({logger})"]

    if message:
        lines.append(message)

    known_keys = {
        "timestamp",
        "level",
        "component",
        "logger",
        "message",
        "stacktrace",
    }
    extra_keys = [key for key in obj_dict if key not in known_keys]

    if extra_keys:
        shown_parts: list[str] = []

        for key in extra_keys[:5]:
            value = obj_dict.get(key)
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            else:
                rendered = str(value)

            rendered = rendered.replace("\n", "\\n")
            if len(rendered) > 100:
                rendered = rendered[:97] + "..."

            shown_parts.append(f"{key}={rendered}")

        lines.append("  " + " | ".join(shown_parts))

        remaining = len(extra_keys) - 5
        if remaining > 0:
            lines.append(f"  ... +{remaining} more fields")

    stacktrace = obj_dict.get("stacktrace")
    if stacktrace:
        lines.append("stacktrace:")
        lines.append(str(stacktrace))

    return "\n".join(lines)


def _format_log_line(line: str, *, pretty_debug: bool = False) -> str:
    """Expand escaped newlines in a JSON log line's stacktrace field.

    LiteLLM json_logs mode serialises multi-line stack traces as a single JSON
    string with \\n escape sequences.  This function detects that pattern and
    emits the stacktrace separately so it is readable in the terminal.
    """
    try:
        obj = json.loads(line)
        if not isinstance(obj, dict):
            return line
        obj_dict = cast(dict[str, Any], obj)

        if pretty_debug:
            return _format_human_log_line(obj_dict)

        stacktrace = obj_dict.get("stacktrace")
        if stacktrace:
            without_trace = {k: v for k, v in obj_dict.items() if k != "stacktrace"}
            return json.dumps(without_trace) + "\n" + str(stacktrace)
        return line
    except (json.JSONDecodeError, ValueError):
        return line


def _stream_formatted_logs(  # pyright: ignore[reportUnusedFunction]
    command: list[str],
    *,
    pretty_debug: bool = False,
    redact_values: tuple[str, ...] = (),
    source: str | None = None,
) -> int:
    """Run *command* and stream its merged stdout/stderr with log formatting."""
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        assert proc.stdout is not None
        for raw in proc.stdout:
            for secret in redact_values:
                if secret:
                    raw = raw.replace(secret, "***REDACTED***")
            formatted = _format_log_line(raw.rstrip("\n"), pretty_debug=pretty_debug)
            if source is not None:
                prefix = f"[{source}] "
                formatted = prefix + formatted.replace("\n", "\n" + prefix)
            builtins.print(formatted, flush=True)
        proc.wait()
    return proc.returncode


def redact_command(command: list[str]) -> list[str]:
    """Redact secret values in a printed command.

    Replaces values following --api-key, --token, or --password flags
    with ***REDACTED*** for safe logging.

    Security: Prevents accidental exposure of API keys in logs.
    """
    safe_command: list[str] = []
    redact_next = False

    for part in command:
        if redact_next:
            safe_command.append("***REDACTED***")
            redact_next = False
            continue

        safe_command.append(part)

        if part in ("--api-key", "--token", "--password"):
            redact_next = True

    return safe_command


def require_model_int(model_name: str, model_info: dict[str, Any], key: str) -> int:
    """Require an integer model_info field."""
    value = as_int(model_info.get(key), None)

    if value is None:
        print(f"ERROR: model_info.{key} missing or invalid for {model_name}")
        sys.exit(1)

    return value


def require_model_float(model_name: str, model_info: dict[str, Any], key: str) -> float:
    """Require a float model_info field."""
    value = as_float(model_info.get(key), None)

    if value is None:
        print(f"ERROR: model_info.{key} missing or invalid for {model_name}")
        sys.exit(1)

    return value


def validate_model_info(
    model_name: str, model_info: dict[str, Any], *, require_fields: bool = False
) -> None:
    """Reject invalid model metadata before lifecycle operations."""
    errors = model_info_errors(model_name, model_info, require_fields=require_fields)
    if errors:
        print(f"ERROR: {errors[0]}")
        sys.exit(1)


def validate_model_requirements(model_name: str, model_info: dict[str, Any]) -> None:
    """Reject unmet model-declared settings before starting the selected model."""
    errors = required_setting_errors(model_name, model_info)
    if errors:
        print(f"ERROR: {errors[0]}")
        sys.exit(1)


def critical_model_settings(model_info: dict[str, Any]) -> set[str]:
    """Find declared requirements and configured security-sensitive settings."""
    requirements = cast(dict[str, Any], model_info.get("required_settings", {}))
    return set(requirements) | (model_info.keys() & MODEL_SECURITY_WARNINGS.keys())


@dataclass
class ModelDeployment:  # pylint: disable=too-many-instance-attributes
    """A model deployment loaded from LiteLLM config.yaml.

    Represents a single model's deployment configuration including
    API endpoints, resource limits, and runtime parameters.
    """

    name: str
    backend_model: str
    api_base: str
    api_key: str
    api_base_host: str
    api_base_port: int | None
    litellm_params: dict[str, Any]
    model_info: dict[str, Any]
    context_length: int
    max_input_tokens: int
    max_output_tokens: int
    gpu_memory_utilization: float
    max_num_seqs: int | None
    dtype: str
    license: str | None
    upstream: str | None
    alias: str | None
    description: str | None
    detail: str | None
    allow_rebuild: bool
    rebuild_key_present: bool = False

    def display_mode(self) -> str:
        """Resolve the informational category without changing backend behavior."""
        mode = self.model_info.get("mode", "inference")
        if not isinstance(mode, str) or not mode.strip():
            print(
                f"ERROR: Model '{self.name}': model_info.mode must be a nonempty string"
            )
            sys.exit(1)
        mode = mode.strip().lower()
        return "inference" if mode == "chat" else mode

    def generation_settings(self) -> tuple[str, str | None]:
        """Resolve and validate generation defaults before lifecycle operations."""
        source = self.model_info.get("generation_config", "vllm")
        if not isinstance(source, str) or not source.strip():
            print(
                f"ERROR: Model '{self.name}': model_info.generation_config "
                "must be a non-empty string."
            )
            sys.exit(1)

        overrides = self.model_info.get("override_generation_config")
        if overrides is None:
            return source, None
        if not isinstance(overrides, dict):
            print(
                f"ERROR: Model '{self.name}': "
                "model_info.override_generation_config must be a mapping."
            )
            sys.exit(1)

        generation_overrides = cast(dict[object, object], overrides)
        duplicates = sorted(
            str(key) for key in generation_overrides if key in self.litellm_params
        )
        if duplicates:
            print(
                f"ERROR: Model '{self.name}': duplicate generation parameters in "
                "litellm_params and model_info.override_generation_config: "
                f"{', '.join(duplicates)}. Define each default in one location only; "
                "prefer model_info.override_generation_config for backend defaults."
            )
            sys.exit(1)

        try:
            overrides_arg = json.dumps(
                overrides, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            print(
                f"ERROR: Model '{self.name}': "
                f"Invalid model_info.override_generation_config: {exc}"
            )
            sys.exit(1)
        return source, overrides_arg


@dataclass(frozen=True)
class StartOptions:
    """Options for starting or recreating a vLLM backend."""

    port: int | None
    runtime: dict[str, int | float | str | None]
    dry_run: bool
    reuse_existing: bool
    recreate: bool
    memory_capacity_only: bool = False


@dataclass
class ConfigImageGroup:
    """Image diagnostics and associated models for check-config output."""

    image: str
    image_id: str | None
    models: list[str]
    errors: range
    warnings: range
    note: str | None
    services: list[str] = field(default_factory=list)


@dataclass
class ConfigCheck:
    """Read-only configuration diagnostics and names available for status."""

    errors: list[str]
    warnings: list[str]
    model_names: list[str]
    image_ids: dict[str, str] | None = None
    image_notes: dict[str, str] | None = None
    image_groups: list[ConfigImageGroup] = field(default_factory=list[ConfigImageGroup])
    model_display: dict[str, tuple[str, str]] = field(
        default_factory=dict[str, tuple[str, str]]
    )


def program_name() -> str:
    """Return the invoked filename, preserving renamed scripts and symlinks."""
    return Path(sys.argv[0]).name
