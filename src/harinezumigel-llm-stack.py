#!/usr/bin/env python3
# pylint: disable=too-many-lines,too-few-public-methods
"""harinezumigel-llm-stack - Unified LiteLLM + vLLM launcher.

This script provides a unified interface for managing LiteLLM proxy servers and
vLLM model backends running in Docker containers.

DISCLAIMER: This project is not affiliated with LLMStack (llmstack.ai / Promptly)

## Overview

The script reads configuration from two sources:
- Deployment settings: $INSTALL_ROOT/config/env
- Model runtime settings: $INSTALL_ROOT/config/config.yaml

It manages:
1. LiteLLM proxy server (network-isolated Docker container)
2. vLLM model backends (network-isolated Docker containers)

## Features

- Start/stop LiteLLM proxy and vLLM model containers
- Per-model Unix-socket endpoints
- Container reuse to avoid unnecessary rebuilds
- Dry-run mode for safe testing
- Log viewing and inspection
- Runtime parameter overrides (context length, GPU memory, etc.)

## Safety

- Only manages containers with 'vllm-' prefix
- Respects --dry-run flag for all destructive operations
- Requires explicit --recreate flag to remove containers
  ! Do NOT store models or any non-reproducible data inside containers.
  ! Using `--recreate` removes containers, and any internal container data will be permanently lost.
  ! Always use host-mounted directories or Docker volumes for persistence.
- Shows detailed information before making changes
- Does not modify model files

## Usage Examples

    # List configured models (shows model names and aliases)
    harinezumigel-llm-stack --list

    # Show configured model and LiteLLM status with Docker details
    harinezumigel-llm-stack --status

    # Start a model (reuses existing container if available)
    harinezumigel-llm-stack mistral_7b --start

    # Start using an alias (if configured in model_info.alias)
    harinezumigel-llm-stack coder --start

    # Start a model and stream logs (stays attached)
    harinezumigel-llm-stack mistral_7b --start --stream-log

    # Preview changes without executing
    harinezumigel-llm-stack mistral_7b --start --dry-run

    # Start LiteLLM proxy
    harinezumigel-llm-stack litellm --start

    # Stop LiteLLM proxy
    harinezumigel-llm-stack litellm --stop

    # View logs (container must be running, works with alias)
    harinezumigel-llm-stack qwen-coder --show-log
    harinezumigel-llm-stack coder --show-log --follow  # using alias

    # Show log file paths
    harinezumigel-llm-stack qwen-coder --show-log-path
    harinezumigel-llm-stack litellm --show-log-path
    harinezumigel-llm-stack all --show-log-path
    harinezumigel-llm-stack all --show-log  # shows vLLM + LiteLLM log paths

    # Clean log files (truncate to free space)
    harinezumigel-llm-stack qwen-coder --clean-log
    harinezumigel-llm-stack litellm --clean-log
    harinezumigel-llm-stack all --clean-log

    # Check container status (works with alias)
    harinezumigel-llm-stack qwen-coder --ps
    harinezumigel-llm-stack coder --ps  # using alias
    harinezumigel-llm-stack all --ps

    # Stop containers (works with alias)
    harinezumigel-llm-stack qwen-coder --stop
    harinezumigel-llm-stack coder --stop  # using alias
    harinezumigel-llm-stack all --stop
The script does not hardcode public bind hosts, Docker image names, or
model paths. All values come from env and config.yaml files.

See README.md for configuration details.

Author: harinezumigel-llm-stack contributors
License: MIT
"""

from __future__ import annotations

import argparse
import builtins
import copy
import datetime
import errno
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import socket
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

# Resolve the source directory so renamed/symlinked commands find sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hls_startup import (
    BackendHandle,
    StartupError,
    StartupJob,
    container_started_at,
    group_startup_jobs,
    startup_category,
    run_startup,
)
from hls_selection import load_groups, select_models
from hls_unix_sockets import model_socket_path, prepare_model_socket, validate_socket_root
from hls_preflight import PreflightChecks
from hls_request_logging import RequestLogging
from hls_safe_logs import DOCKER_LOG_ROOT, open_directory_no_symlinks
from hls_paths import InstallationPathError, validate_install_dir
from hls_model_validation import (
    is_json_object as _is_json_object,
    is_nonempty_string as _is_nonempty_string,
    is_positive_integer as _is_positive_integer,
    model_info_errors,
    required_setting_errors,
)
from hls_terminal import (
    print_banner,
    RISK_RECREATE_WARNING,
    RISK_WARNING,
    terminal_style,
    terminal_print as print,
)

from hls_version import __version__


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
try:
    INSTALLED_BASE = Path(__file__).resolve().parent.parent
except (OSError, RuntimeError) as exc:
    print(f"ERROR: Cannot locate the installation directory: {exc}")
    sys.exit(1)

DIAGNOSTIC_MODE = __name__ == "__main__" and sys.argv[1:] in (
    ["--check-config"],
    ["--status"],
)

try:
    validate_install_dir(INSTALLED_BASE)
except (InstallationPathError, OSError) as exc:
    if not INSTALLED_BASE.is_absolute():
        print(f"ERROR: INSTALLED_BASE must be an absolute path: {INSTALLED_BASE}")
    else:
        print(f"ERROR: {exc}")
    sys.exit(1)

if not INSTALLED_BASE.is_dir() and not DIAGNOSTIC_MODE:
    print(f"ERROR: LiteLLM deployment directory does not exist: {INSTALLED_BASE}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Environment loading
# ---------------------------------------------------------------------------
# These functions safely load and parse environment variables from env files
# and provide type-safe access with validation.


def _strip_env_comment(value: str) -> str:
    """Remove whitespace-separated comments outside quoted env values."""
    quote: str | None = None
    escaped = False

    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()

    return value


def load_env_file(path: str) -> None:
    """Load a shell-style KEY=value env file into os.environ.

    Supported forms:
      KEY=value
      export KEY=value
      KEY=${OTHER_KEY}
      KEY=$OTHER_KEY
      KEY=value # inline comment (outside quotes)

    Values from the env file override already-set process variables. This keeps
    $INSTALL_ROOT/config/env authoritative for this launcher.

    Safety: This function only reads files and sets environment variables.
    It does not execute shell commands or modify files.
    """
    env_path = Path(path)

    if not env_path.exists():
        return

    loaded: dict[str, str] = {}

    with env_path.open("r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith("export "):
                line = line[len("export ") :].strip()

            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = _strip_env_comment(value.strip()).strip()
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]

            # Build environment for variable expansion (current env + newly loaded)
            expansion_env = dict(os.environ)
            expansion_env.update(loaded)

            def make_replacer(current_env: dict[str, str]):
                """Create a replacer bound to the current environment snapshot."""

                def replace_var(match: re.Match[str]) -> str:
                    """Expand one shell-style environment variable reference."""
                    var_name = match.group(1) or match.group(2)
                    return current_env.get(var_name, "")

                return replace_var

            # Expand shell-style variable references: ${VAR} or $VAR
            value = re.sub(
                r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
                make_replacer(expansion_env),
                value,
            )

            loaded[key] = value

    # Apply all loaded variables to the process environment
    for key, value in loaded.items():
        os.environ[key] = value


def env_string(name: str, default: str | None = None, *, required: bool = False) -> str:
    """Read a string environment variable."""
    value = os.environ.get(name, default)

    if required and not value:
        print(f"ERROR: Required environment variable is not set: {name}")
        sys.exit(1)

    return value or ""


def env_int(name: str, default: str | None = None, *, required: bool = False) -> int:
    """Read an integer environment variable."""
    value = env_string(name, default, required=required)

    try:
        return int(value)
    except (TypeError, ValueError):
        print(f"ERROR: Environment variable {name} must be an integer.")
        print(f"Current value: {value}")
        sys.exit(1)


# Load environment variables early (before AppConfig initialization)
try:
    load_env_file(str(INSTALLED_BASE / "config" / "env"))
except (OSError, UnicodeError):
    if not DIAGNOSTIC_MODE:
        raise

_configured_install_root = os.environ.get("INSTALL_ROOT")
if not _configured_install_root:
    print(f"ERROR: INSTALL_ROOT must be set in {INSTALLED_BASE / 'config' / 'env'}.")
    sys.exit(1)
configured_install_root = Path(_configured_install_root)
try:
    validate_install_dir(configured_install_root)
    if configured_install_root.resolve() != INSTALLED_BASE:
        print(
            f"ERROR: INSTALL_ROOT {configured_install_root} does not match "
            f"the located installation directory {INSTALLED_BASE}."
        )
        sys.exit(1)
except (InstallationPathError, OSError) as exc:
    print(f"ERROR: Invalid INSTALL_ROOT: {exc}")
    sys.exit(1)


@dataclass(frozen=True)
class AppConfig:  # pylint: disable=too-many-instance-attributes
    """Application-wide settings read from env.

    This dataclass holds all deployment configuration such as paths,
    ports, and Docker settings. Values are loaded from environment
    variables set by load_env_file().
    """

    env_file: str
    litellm_config: str
    model_root: str
    litellm_bind_host: str
    litellm_port: int
    vllm_host: str
    vllm_bind_host: str
    vllm_container_port: int
    vllm_docker_image: str
    vllm_model_volume: str
    vllm_cache_volume: str
    litellm_docker_image: str = ""

    @classmethod
    def from_env(cls, *, diagnostic: bool = False) -> "AppConfig":
        """Build AppConfig from environment variables."""

        def _integer(name: str) -> int:
            if diagnostic:
                try:
                    return int(os.environ.get(name, ""))
                except ValueError:
                    return 0
            return env_int(name, required=True)

        return cls(
            env_file=str(INSTALLED_BASE / "config" / "env"),
            litellm_config=str(INSTALLED_BASE / "config" / "config.yaml"),
            model_root=env_string("MODEL_ROOT", required=not diagnostic),
            litellm_bind_host=env_string("LITELLM_BIND_HOST", required=not diagnostic),
            litellm_port=_integer("LITELLM_PORT"),
            vllm_host=env_string("VLLM_HOST", required=False),
            vllm_bind_host=env_string("VLLM_BIND_HOST", required=False),
            vllm_container_port=0,
            vllm_docker_image=env_string("VLLM_DOCKER_IMAGE", required=not diagnostic),
            vllm_model_volume=env_string("VLLM_MODEL_VOLUME", required=not diagnostic),
            vllm_cache_volume=env_string("VLLM_CACHE_VOLUME", required=not diagnostic),
            litellm_docker_image=env_string(
                "LITELLM_DOCKER_IMAGE", required=not diagnostic
            ),
        )


# Global application configuration (initialized from environment)
APP = AppConfig.from_env(diagnostic=DIAGNOSTIC_MODE)


# ---------------------------------------------------------------------------
# Pure utility functions
# ---------------------------------------------------------------------------
# These functions carry no instance state and have no dependency on AppConfig
# or model data. They remain at module level.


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


def litellm_ingress_unit() -> str:
    """Return this installation's transient user-service name."""
    return f"hls-ingress-{litellm_container_identity()[:32]}.service"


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
        raise ValueError(f"Model '{model_name}': shared IPC cannot use socket isolation")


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


def port_in_use(port: int, host: str) -> bool:
    """Return True if host:port is already in use.

    Attempts to bind to the port to check availability.
    Other bind errors are reported explicitly and stop the launcher.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        sock.bind((host, port))
        return False
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return True
        print(f"ERROR: Could not check port {port} on {host}: {exc}")
        sys.exit(1)
    finally:
        sock.close()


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


def start_background_process(command: list[str]) -> None:
    """Start a long-running background process.

    A context manager is intentionally not used here. The child process should
    continue running after this CLI script exits.

    Safety: This creates detached processes (servers, containers) that persist
    after the script completes. This is the intended behavior.
    """
    # pylint: disable=consider-using-with
    subprocess.Popen(command)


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


def _stream_formatted_logs(
    command: list[str],
    *,
    pretty_debug: bool = False,
    redact_values: tuple[str, ...] = (),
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
            builtins.print(
                _format_log_line(raw.rstrip("\n"), pretty_debug=pretty_debug),
                flush=True,
            )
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


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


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
    enable_log_requests: bool = False


@dataclass
class ConfigImageGroup:
    """Image diagnostics and associated models for check-config output."""

    image: str
    image_id: str | None
    models: list[str]
    errors: range
    warnings: range
    note: str | None


@dataclass
class ConfigCheck:
    """Read-only configuration diagnostics and names available for status."""

    errors: list[str]
    warnings: list[str]
    model_names: list[str]
    image_ids: dict[str, str] | None = None
    image_notes: dict[str, str] | None = None
    image_groups: list[ConfigImageGroup] = field(default_factory=list[ConfigImageGroup])
    model_display: dict[str, tuple[str, str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# LLMStack
# ---------------------------------------------------------------------------


class LLMStack:
    """Unified manager for LiteLLM proxy and vLLM Docker backends.

    Holds all deployment configuration and model data, and exposes methods for
    the full lifecycle of both LiteLLM and vLLM: starting, stopping, log
    viewing, and status inspection.

    Typical usage::

        stack = LLMStack(APP)
        stack.run(parse_args())
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.preflight_checks = PreflightChecks(config.vllm_docker_image, run_command)
        self._startup_image_updates_checked: set[str] = set()
        self.request_logging = RequestLogging(run_command)
        self.models: dict[str, ModelDeployment] = {}
        self.model_groups: dict[str, list[str]] = {}
        self.litellm_keep_alive: float | None = None
        self.litellm_debug: bool = False
        self.litellm_detailed_debug: bool = False

    # ------------------------------------------------------------------
    # Configuration loading
    # ------------------------------------------------------------------

    def _check_config_image(self, image: str, report: ConfigCheck) -> None:
        checks = PreflightChecks(image, run_command)
        try:
            image_id = checks.check_image_available(
                include_id=report.image_ids is not None
            )
        except RuntimeError as exc:
            report.errors.append(str(exc))
            image_warning = None
        else:
            if report.image_ids is not None and image_id is not None:
                report.image_ids[image] = image_id
            image_warning = checks.check_image_update()
        tag_warning = checks.check_newer_image_tags(include_digests=True)
        if tag_warning is None and report.image_notes is not None:
            filters = (
                f" (filters applied: {', '.join(checks.newer_tag_filters)})"
                if checks.newer_tag_filters
                else ""
            )
            report.image_notes[image] = (
                f"No newer matching tags found for {image!r}{filters}."
            )
        warnings = [
            warning
            for warning in (
                image_warning,
                tag_warning,
            )
            if warning
        ]
        if warnings:
            report.warnings.append("\nWARNING: ".join(warnings))

    def check_config(
        self,
        *,
        image_models: set[str] | None = None,
        include_image_details: bool = False,
    ) -> ConfigCheck:
        """Inspect the configured YAML and environment without starting services."""
        report = ConfigCheck(
            [],
            [],
            [],
            image_ids={} if include_image_details else None,
            image_notes={} if include_image_details else None,
        )
        environment = dict(os.environ)
        definitions: dict[str, str] = {}
        env_pattern = re.compile(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)"
        )
        try:
            with Path(self.config.env_file).open("r", encoding="utf-8") as env_file:
                for raw_line in env_file:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[len("export ") :].strip()
                    if "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = _strip_env_comment(value.strip()).strip()
                    if (
                        len(value) >= 2
                        and value[0] in ("'", '"')
                        and value[-1] == value[0]
                    ):
                        value = value[1:-1]

                    def _expand(match: re.Match[str]) -> str:
                        name = match.group(1) or match.group(2)
                        if not environment.get(name):
                            report.errors.append(
                                f"Environment variable {name} referenced by {key} is missing or empty."
                            )
                        return environment.get(name, "")

                    value = env_pattern.sub(_expand, value)
                    definitions[key] = value
                    environment[key] = value
        except OSError as exc:
            report.errors.append(
                f"Cannot read environment file: {exc.strerror or exc}."
            )
        except UnicodeError:
            report.errors.append("Environment file is not valid UTF-8.")

        for name in (
            "MODEL_ROOT",
            "LITELLM_BIND_HOST",
            "LITELLM_PORT",
            "LITELLM_DOCKER_IMAGE",
            "VLLM_DOCKER_IMAGE",
            "VLLM_MODEL_VOLUME",
            "VLLM_CACHE_VOLUME",
        ):
            value = environment.get(name, "")
            if not value:
                report.errors.append(
                    f"Required environment variable {name} is missing or empty."
                )
            elif name == "LITELLM_PORT":
                try:
                    valid_port = 1 <= int(value) <= 65535
                except ValueError:
                    valid_port = False
                if not valid_port:
                    report.errors.append(
                        f"Environment variable {name} must be a valid port."
                    )

        try:
            with Path(self.config.litellm_config).open("r", encoding="utf-8") as file:
                raw_config: Any = yaml.safe_load(file)
        except OSError as exc:
            report.errors.append(f"Cannot read LiteLLM config: {exc.strerror or exc}.")
            return report
        except UnicodeError:
            report.errors.append("LiteLLM config is not valid UTF-8.")
            return report
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            location = f" at line {mark.line + 1}" if mark is not None else ""
            report.errors.append(f"Invalid LiteLLM YAML{location}.")
            return report
        if not isinstance(raw_config, dict):
            report.errors.append("LiteLLM config must be a mapping.")
            return report
        config = cast(dict[str, Any], raw_config)
        settings = config.get("litellm_settings")
        if settings is not None:
            if not isinstance(settings, dict):
                report.errors.append("litellm_settings must be a mapping.")
            else:
                keep_alive = cast(dict[str, Any], settings).get("keep_alive")
                if keep_alive is not None:
                    seconds = as_float(keep_alive)
                    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
                        report.errors.append(
                            "litellm_settings.keep_alive must be a finite positive number."
                        )

        def _check_references(value: Any, seen: set[int]) -> None:
            if isinstance(value, str):
                refs = [
                    match.group(1) or match.group(2)
                    for match in env_pattern.finditer(value)
                ]
                if value.startswith("os.environ/"):
                    refs.append(value[len("os.environ/") :])
                for name in refs:
                    if not environment.get(name):
                        report.errors.append(
                            f"Referenced environment variable {name} is missing or empty."
                        )
            elif isinstance(value, (dict, list)):
                identity = id(cast(object, value))
                if identity in seen:
                    return
                seen.add(identity)
                items = (
                    cast(dict[object, Any], value).values()
                    if isinstance(value, dict)
                    else cast(list[Any], value)
                )
                for item in items:
                    _check_references(item, seen)

        _check_references(config, set())
        raw_models = config.get("model_list")
        if not isinstance(raw_models, list):
            report.errors.append("model_list must be a list.")
            return report
        models = cast(list[Any], raw_models)
        ports: dict[int, str] = {}
        aliases: dict[str, str | None] = {}
        seen_aliases: set[str] = set()
        images: dict[str, list[tuple[str, str]]] = {}
        for index, raw_entry in enumerate(models, 1):
            if not isinstance(raw_entry, dict):
                report.errors.append(f"model_list entry {index} must be a mapping.")
                continue
            entry = cast(dict[str, Any], raw_entry)
            raw_info = entry.get("model_info")
            name = entry.get("model_name")
            if not isinstance(name, str) or not name.strip():
                report.errors.append(f"model_list entry {index} requires a model_name.")
                continue
            if isinstance(raw_info, dict):
                image_info = cast(dict[str, Any], raw_info)
                image_alias = image_info.get("alias")
                if (
                    image_models is None
                    or name in image_models
                    or (isinstance(image_alias, str) and image_alias in image_models)
                ):
                    image = image_info.get(
                        "docker_image", environment.get("VLLM_DOCKER_IMAGE")
                    )
                    if isinstance(image, str) and image.strip():
                        image_source = (
                            "custom image override"
                            if "docker_image" in image_info
                            else "shared VLLM_DOCKER_IMAGE"
                        )
                        images.setdefault(image, []).append((name, image_source))
            if name in aliases:
                report.errors.append(f"Duplicate model name '{name}'.")
            else:
                report.model_names.append(name)
            info: dict[str, Any] = {}
            if not isinstance(raw_info, dict):
                report.errors.append(f"Model '{name}': model_info must be a mapping.")
            else:
                info = cast(dict[str, Any], raw_info)
                report.errors.extend(model_info_errors(name, info, require_fields=True))
                try:
                    validate_socket_isolation(name, info)
                except ValueError as exc:
                    report.errors.append(str(exc))
                if not _is_nonempty_string(info.get("model_dir")):
                    report.errors.append(
                        f"Model '{name}': model_info.model_dir is required."
                    )
                counts = [
                    info.get(key)
                    for key in (
                        "context_length",
                        "max_input_tokens",
                        "max_output_tokens",
                    )
                ]
                if all(_is_positive_integer(count) for count in counts):
                    lengths = cast(list[int], counts)
                    if lengths[1] + lengths[2] > lengths[0]:
                        report.errors.append(
                            f"Model '{name}': input and output tokens exceed context_length."
                        )
            alias = info.get("alias")
            if name not in report.model_display:
                label = alias if isinstance(alias, str) and alias.strip() else name
                mode = info.get("mode", "inference")
                if not isinstance(mode, str) or not mode.strip():
                    mode = "Unknown"
                else:
                    mode = mode.strip().lower()
                    if mode == "chat":
                        mode = "inference"
                report.model_display[name] = (label, mode)
            if isinstance(alias, str) and alias.strip():
                if alias in seen_aliases:
                    report.errors.append(f"Duplicate alias '{alias}'.")
                seen_aliases.add(alias)
                aliases[name] = alias
            else:
                aliases[name] = None
            raw_params = entry.get("litellm_params")
            if not isinstance(raw_params, dict):
                report.errors.append(
                    f"Model '{name}': litellm_params must be a mapping."
                )
                continue
            params = cast(dict[str, Any], raw_params)
            backend = params.get("model")
            if not isinstance(backend, str) or not backend.strip():
                report.errors.append(
                    f"Model '{name}': litellm_params.model is required."
                )
            overrides = info.get("override_generation_config")
            if isinstance(overrides, dict):
                duplicate = set(cast(dict[str, Any], overrides)).intersection(params)
                if duplicate:
                    report.errors.append(
                        f"Model '{name}': generation defaults duplicate litellm_params: {', '.join(sorted(duplicate))}."
                    )
            reasoning = info.get("reasoning_config")
            if isinstance(reasoning, str) and _is_json_object(reasoning):
                reasoning = json.loads(reasoning)
            if isinstance(reasoning, dict):
                reasoning_config = cast(dict[str, Any], reasoning)
                if (
                    "enable_reasoning" in reasoning_config
                    or "enable_thinking" in reasoning_config
                ):
                    report.errors.append(
                        f"Model '{name}': model_info.reasoning_config contains legacy reasoning flags."
                    )
                nested_parser = reasoning_config.get("reasoning_parser")
                parser = info.get("reasoning_parser")
                if nested_parser and parser and nested_parser != parser:
                    report.errors.append(
                        f"Model '{name}': conflicting reasoning parsers."
                    )
            api_base = params.get("api_base")
            if not isinstance(api_base, str) or not api_base.strip():
                continue
            if api_base.startswith("os.environ/"):
                api_base = environment.get(api_base[len("os.environ/") :], "")
            else:
                api_base = env_pattern.sub(
                    lambda match: environment.get(match.group(1) or match.group(2), ""),
                    api_base,
                )
            try:
                parsed = urlparse(api_base)
                port = parsed.port
                if port is None:
                    port = 443 if parsed.scheme == "https" else 80
                if (
                    parsed.scheme not in ("http", "https")
                    or not parsed.hostname
                    or not 1 <= port <= 65535
                ):
                    raise ValueError
            except ValueError:
                report.errors.append(
                    f"Model '{name}': litellm_params.api_base is not a valid HTTP(S) URL."
                )
                continue
            if port in ports:
                report.warnings.append(
                    f"Models '{ports[port]}' and '{name}' use port {port}."
                )
            else:
                ports[port] = name

        model_width = max(
            (len(name) for names in images.values() for name, _ in names),
            default=len("Model"),
        )
        model_width = max(model_width, len("Model"))
        proxy_image = environment.get("LITELLM_DOCKER_IMAGE", "")
        if proxy_image:
            try:
                PreflightChecks(proxy_image, run_command).check_image_available()
            except RuntimeError as exc:
                report.errors.append(f"LiteLLM image: {exc}")
        for image, names in images.items():
            previous_errors = len(report.errors)
            previous_warnings = len(report.warnings)
            self._check_config_image(image, report)
            if len(report.errors) > previous_errors:
                report.errors[-1] += "\nConfigured for model(s): " + ", ".join(
                    name for name, _ in names
                )
            if len(report.warnings) > previous_warnings:
                affected_models = ["Affected models:"]
                source_groups = [
                    ("custom image override", "  Custom model image override:"),
                    ("shared VLLM_DOCKER_IMAGE", "  Shared VLLM_DOCKER_IMAGE:"),
                ]
                for source, label in source_groups:
                    source_models = [
                        name for name, image_source in names if image_source == source
                    ]
                    if source_models:
                        affected_models.append(label)
                        affected_models.append(f"    {'Model':<{model_width}}  Alias")
                        for name in source_models:
                            alias = aliases.get(name) or "(none)"
                            affected_models.append(
                                f"    {name:<{model_width}}  {alias}"
                            )
                report.warnings[-1] += "\n" + "\n".join(affected_models)
            if report.image_ids is not None and report.image_notes is not None:
                report.image_groups.append(
                    ConfigImageGroup(
                        image=image,
                        image_id=report.image_ids.get(image),
                        models=[name for name, _ in names],
                        errors=range(previous_errors, len(report.errors)),
                        warnings=range(previous_warnings, len(report.warnings)),
                        note=report.image_notes.get(image),
                    )
                )

        try:
            load_groups(
                config.get("model_groups", {}),
                aliases,
                (*LITELLM_TARGETS, "all"),
                LITELLM_TARGETS,
            )
        except ValueError as exc:
            report.errors.append(str(exc))
        for name, value in definitions.items():
            if not name.endswith("_PORT") or name in (
                "LITELLM_PORT",
                "VLLM_CONTAINER_PORT",
            ):
                continue
            try:
                port = int(value)
            except ValueError:
                report.errors.append(
                    f"Environment variable {name} must be a valid port."
                )
                continue
            if not 1 <= port <= 65535:
                report.errors.append(
                    f"Environment variable {name} must be a valid port."
                )
            elif port not in ports:
                report.warnings.append(
                    f"Environment variable {name} defines port {port} with no configured model."
                )
        return report

    def _parse_api_base(self, api_base: str) -> tuple[str, int]:
        """Extract host and port from an api_base URL."""
        resolved = resolve_env_value(api_base)
        parsed = cast(ParseResult, urlparse(resolved))

        host: str = parsed.hostname or self.config.vllm_host

        if parsed.port:
            port: int = parsed.port
        elif parsed.scheme == "https":
            port = 443
        else:
            port = 80

        return host, port

    def _load_litellm_runtime_settings(self, cfg: dict[str, Any]) -> None:
        """Load LiteLLM startup settings from top-level litellm_settings."""
        raw_settings: Any = cfg.get("litellm_settings")

        if raw_settings is None:
            raw_settings = {}

        if not isinstance(raw_settings, dict):
            print("ERROR: litellm_settings must be a key/value mapping")
            sys.exit(1)

        settings = cast(dict[str, Any], raw_settings)
        raw_keep_alive = settings.get("keep_alive")
        keep_alive = as_float(raw_keep_alive, None)

        if raw_keep_alive is not None and keep_alive is None:
            print("ERROR: litellm_settings.keep_alive must be numeric (seconds)")
            sys.exit(1)

        if keep_alive is not None and keep_alive <= 0:
            print("ERROR: litellm_settings.keep_alive must be greater than 0")
            sys.exit(1)

        self.litellm_keep_alive = keep_alive
        self.litellm_detailed_debug = as_bool(settings.get("detailed_debug"), False)
        self.litellm_debug = as_bool(
            settings.get("debug"),
            as_bool(settings.get("set_verbose"), False),
        )

    def _load_litellm_runtime_settings_from_file(self) -> None:
        """Best-effort reload of LiteLLM runtime settings from config file."""
        config_path = Path(self.config.litellm_config)

        if not config_path.exists():
            return

        try:
            with config_path.open("r", encoding="utf-8") as fh:
                cfg: Any = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError):
            return

        if not isinstance(cfg, dict):
            return

        cfg_dict = cast(dict[str, Any], cfg)
        raw_settings = cfg_dict.get("litellm_settings")
        if not isinstance(raw_settings, dict):
            return

        settings = cast(dict[str, Any], raw_settings)
        self.litellm_detailed_debug = as_bool(settings.get("detailed_debug"), False)
        self.litellm_debug = as_bool(
            settings.get("debug"),
            as_bool(settings.get("set_verbose"), False),
        )

    def load_models(self) -> None:
        """Load model deployments from config.yaml into self.models.

        Parses the LiteLLM configuration file and extracts model deployment
        information including API endpoints, context lengths, and resource
        limits.

        Raises:
            SystemExit: If config file not found or required fields missing.
        """
        config_path = Path(self.config.litellm_config)

        if not config_path.exists():
            print(f"ERROR: LiteLLM config not found: {self.config.litellm_config}")
            sys.exit(1)

        with config_path.open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh) or {}

        self._load_litellm_runtime_settings(cfg)

        deployments: dict[str, ModelDeployment] = {}

        for entry in cfg.get("model_list", []):
            model_name = entry.get("model_name")
            params = entry.get("litellm_params", {})
            raw_model_info = entry.get("model_info", {})

            if not model_name:
                continue

            if not isinstance(raw_model_info, dict):
                print(f"ERROR: Model '{model_name}': model_info must be a mapping.")
                sys.exit(1)
            model_info = cast(dict[str, Any], raw_model_info)
            validate_model_info(model_name, model_info, require_fields=True)

            api_base = resolve_env_value(params.get("api_base", ""))
            api_key = resolve_env_value(params.get("api_key", ""))
            backend_model = resolve_env_value(params.get("model", ""))
            license_info = model_info.get("license")
            upstream = model_info.get("upstream")
            alias = model_info.get("alias") or None
            description = model_info.get("description")
            detail = model_info.get("detail")
            rebuild_key_present = "rebuild" in entry
            rebuild_flag = entry.get("rebuild")
            allow_rebuild = as_bool(rebuild_flag, False)

            if api_base:
                api_base_host, api_base_port = self._parse_api_base(api_base)
            else:
                api_base_host, api_base_port = self.config.vllm_host, None

            deployments[model_name] = ModelDeployment(
                name=model_name,
                backend_model=backend_model,
                api_base=api_base,
                api_key=api_key,
                api_base_host=api_base_host,
                api_base_port=api_base_port,
                litellm_params=params,
                model_info=model_info,
                context_length=require_model_int(
                    model_name, model_info, "context_length"
                ),
                max_input_tokens=require_model_int(
                    model_name, model_info, "max_input_tokens"
                ),
                max_output_tokens=require_model_int(
                    model_name, model_info, "max_output_tokens"
                ),
                gpu_memory_utilization=require_model_float(
                    model_name, model_info, "gpu_memory_utilization"
                ),
                max_num_seqs=as_int(model_info.get("max_num_seqs"), None),
                dtype=str(model_info.get("dtype", "auto")),
                license=license_info,
                upstream=upstream,
                alias=alias,
                description=description,
                detail=detail,
                allow_rebuild=allow_rebuild,
                rebuild_key_present=rebuild_key_present,
            )
            deployments[model_name].generation_settings()

        # Validate alias uniqueness
        seen_aliases: dict[str, str] = {}
        for model_name, deployment in deployments.items():
            if deployment.alias:
                if deployment.alias in seen_aliases:
                    print(
                        f"ERROR: Duplicate alias '{deployment.alias}' on models "
                        f"'{seen_aliases[deployment.alias]}' and '{model_name}'."
                    )
                    sys.exit(1)
                seen_aliases[deployment.alias] = model_name

        self.models = deployments
        try:
            self.model_groups = load_groups(
                cfg.get("model_groups", {}),
                {name: model.alias for name, model in deployments.items()},
                (*LITELLM_TARGETS, "all"),
                LITELLM_TARGETS,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)

    # ------------------------------------------------------------------
    # Internal model helpers
    # ------------------------------------------------------------------

    def _resolve_model_name(self, user_input: str) -> str | None:
        """Resolve user input to a configured model name (exact match only).

        Checks both model_name and model_info.alias.
        """
        for model_name, model in self.models.items():
            if model_name == user_input:
                return model_name
            if model.alias and model.alias == user_input:
                print(f"Resolved alias '{user_input}' to model '{model_name}'")
                return model_name

        return None

    def _find_model_dir(self, model: ModelDeployment, *, dry_run: bool = False) -> Path:
        """Find the local model directory for a deployment.

        Requires model_info.model_dir to be set explicitly in config.yaml.

        Returns:
            Path to the model directory

        Raises:
            RuntimeError: If model_dir is not configured or the directory does not exist

        Safety: This function only reads directories, never modifies them.
        """
        explicit_model_dir = model.model_info.get("model_dir")

        if not explicit_model_dir:
            raise RuntimeError(
                f"model_info.model_dir is not set for model '{model.name}'. "
                f"Add model_dir to the model_info section in config.yaml."
            )

        explicit_path = Path(self.config.model_root) / explicit_model_dir

        if explicit_path.is_dir():
            return explicit_path

        raise RuntimeError(
            f"Model directory does not exist for '{model.name}': {explicit_path}"
        )

    # ------------------------------------------------------------------
    # Docker helpers
    # ------------------------------------------------------------------

    def _docker_container_state(self, name: str) -> str | None:
        """Return Docker container state or None if not found."""
        result = run_command(
            ["docker", "inspect", "-f", "{{.State.Status}}", name],
            capture=True,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip() or None

    def _docker_security_settings(self, name: str) -> tuple[bool, bool]:
        """Read security settings from a reusable launcher-managed container."""
        result = run_command(
            [
                "docker",
                "inspect",
                "-f",
                "{{json .HostConfig.Privileged}} {{json .Config.Cmd}}",
                name,
            ],
            capture=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"Docker inspect failed for {name}: {result.stderr.strip()}"
            )
        try:
            privileged_text, command_text = result.stdout.strip().split(" ", 1)
            privileged = json.loads(privileged_text)
            command = json.loads(command_text)
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid Docker inspection output for {name}") from exc
        if not isinstance(privileged, bool) or not isinstance(command, list):
            raise RuntimeError(f"Cannot determine security settings for {name}")
        command_items = cast(list[object], command)
        if not all(isinstance(arg, str) for arg in command_items) or (
            "hls-request-logging" not in command_items
        ):
            raise RuntimeError(f"Cannot determine security settings for {name}")
        return privileged, "--trust-remote-code" in command_items

    def _warn_model_security_settings(
        self, model: ModelDeployment, container_name: str, *, reuse: bool
    ) -> None:
        configured = {
            setting: as_bool(model.model_info.get(setting, False))
            for setting in MODEL_SECURITY_WARNINGS
        }
        actual: dict[str, bool] | None = None
        if reuse:
            try:
                privileged, trust_remote_code = self._docker_security_settings(
                    container_name
                )
                actual = {
                    "privileged": privileged,
                    "trust_remote_code": trust_remote_code,
                }
            except RuntimeError as exc:
                print(
                    terminal_style(
                        f"WARNING: Cannot determine security settings for reused "
                        f"container {container_name}: {exc}.",
                        code="33",
                    )
                )
        for setting, warning in MODEL_SECURITY_WARNINGS.items():
            sources: list[str] = []
            if configured[setting]:
                sources.append("configuration")
            if actual is not None and actual[setting]:
                sources.append("reused container")
            if not sources:
                continue
            print(
                terminal_style(
                    f"WARNING: Model '{model.name}' ({' and '.join(sources)}) {warning}",
                    code="33",
                )
            )
            print(terminal_style(RISK_WARNING, code="0;91"))
        if actual is not None:
            inactive = [
                setting
                for setting, enabled in configured.items()
                if enabled and not actual[setting]
            ]
            if inactive:
                print(
                    f"NOTE: Existing container '{container_name}' was not recreated. "
                    f"These configured settings are still disabled in it: "
                    f"{', '.join(inactive)}. Recreating it with the current "
                    "configuration will enable them and introduce the risks "
                    "described above."
                )
            retained = [
                setting
                for setting, enabled in actual.items()
                if enabled and not configured[setting]
            ]
            if retained:
                print(
                    f"RECOMMENDATION: Existing container '{container_name}' still "
                    "has these settings enabled although disabled in configuration: "
                    f"{', '.join(retained)}. Recreate it with the current "
                    "configuration to disable these capabilities. Recreation "
                    "removes container-local data; mounted model files are retained."
                )

    def _validate_socket_container(self, model: ModelDeployment, name: str) -> None:
        """Refuse reuse unless Docker confirms the expected isolation."""
        result = run_command(
            ["docker", "inspect", "-f", "{{json .}}", name], capture=True
        )
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip())
            data = json.loads(result.stdout)
            host = data["HostConfig"]
            command = data["Config"]["Cmd"]
            mounts = data["Mounts"]
            networks = data["NetworkSettings"]["Networks"]
            expected_mount = str(vllm_socket_path(model.name).parent)
            if (
                host["NetworkMode"] != "none"
                or host["Privileged"] is not False
                or host["IpcMode"] not in ("private", "none")
                or "ALL" not in host["CapDrop"]
                or bool(host.get("CapAdd"))
                or bool(host.get("PortBindings"))
                or "no-new-privileges" not in host["SecurityOpt"]
                or set(networks) - {"none"}
                or not isinstance(command, list)
                or command.count("--uds") != 1
                or command[command.index("--uds") + 1] != "/run/hls-socket/model.sock"
                or not any(
                    mount["Type"] == "bind"
                    and mount["Source"] == expected_mount
                    and mount["Destination"] == "/run/hls-socket"
                    and mount["RW"] is True
                    for mount in mounts
                )
            ):
                raise ValueError("socket isolation settings do not match")
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"Cannot safely reuse {name}: {exc}") from exc

    def _compare_reused_model_settings(
        self, model: ModelDeployment, container_name: str
    ) -> None:
        """Compare model settings with Docker's stored container configuration."""
        critical = critical_model_settings(model.model_info)
        result = run_command(
            ["docker", "inspect", "-f", "{{json .}}", container_name], capture=True
        )
        try:
            if result.returncode:
                raise ValueError(f"Docker inspect failed: {result.stderr.strip()}")
            inspected: object = json.loads(result.stdout)
            if not isinstance(inspected, dict):
                raise ValueError("invalid Docker inspection output")
            data = cast(dict[str, Any], inspected)
            config = data.get("Config")
            host = data.get("HostConfig")
            if not isinstance(config, dict) or not isinstance(host, dict):
                raise ValueError("missing Docker container configuration")
            docker_config = cast(dict[str, Any], config)
            docker_host = cast(dict[str, Any], host)
            raw_command: object = docker_config.get("Cmd")
            if not isinstance(raw_command, list):
                raise ValueError("missing container command")
            command_items = cast(list[object], raw_command)
            if not all(isinstance(item, str) for item in command_items):
                raise ValueError("invalid container command")
            command = [item for item in command_items if isinstance(item, str)]
            if "hls-request-logging" not in command:
                raise ValueError("unrecognized container command")
        except (ValueError, json.JSONDecodeError) as exc:
            if critical:
                raise RuntimeError(
                    f"Cannot verify critical container settings for {container_name}: "
                    f"{exc}. Reuse is blocked."
                ) from exc
            print(
                terminal_style(
                    f"WARNING: Cannot compare model settings for {container_name}: {exc}.",
                    code="33",
                )
            )
            return

        flags = {
            "tensor_parallel_size": "--tensor-parallel-size",
            "max_model_len": "--max-model-len",
            "max_num_batched_tokens": "--max-num-batched-tokens",
            "max_num_seqs": "--max-num-seqs",
            "gpu_memory_utilization": "--gpu-memory-utilization",
            "dtype": "--dtype",
            "attention_backend": "--attention-backend",
            "attention_config": "--attention-config",
            "compilation_config": "--compilation-config",
            "structured_outputs_config": "--structured-outputs-config",
            "generation_config": "--generation-config",
            "override_generation_config": "--override-generation-config",
            "quantization": "--quantization",
            "load_format": "--load-format",
            "kv_cache_dtype": "--kv-cache-dtype",
            "tool_call_parser": "--tool-call-parser",
            "reasoning_parser": "--reasoning-parser",
            "reasoning_config": "--reasoning-config",
            "speculative_config": "--speculative-config",
        }
        switches = {
            "disable_flashinfer_autotune": "--disable-flashinfer-autotune",
            "enforce_eager": "--enforce-eager",
            "trust_remote_code": "--trust-remote-code",
            "enable_prefix_caching": "--enable-prefix-caching",
            "enable_auto_tool_choice": "--enable-auto-tool-choice",
        }
        json_fields = {
            "attention_config",
            "compilation_config",
            "structured_outputs_config",
            "override_generation_config",
            "reasoning_config",
            "speculative_config",
        }

        def _argument(flag: str) -> tuple[bool, str | None]:
            positions = [index for index, value in enumerate(command) if value == flag]
            if not positions:
                return True, None
            if len(positions) != 1 or positions[0] + 1 >= len(command):
                return False, None
            return True, command[positions[0] + 1]

        def _display_value(key: str, value: object) -> str:
            if value is None:
                return "not passed"
            if key in json_fields:
                if key == "speculative_config" and isinstance(value, dict):
                    speculative = cast(dict[str, Any], value)
                    numeric_keys = {
                        "num_speculative_tokens",
                        "prompt_lookup_min",
                        "prompt_lookup_max",
                    }
                    if all(
                        (name == "method" and item in ("ngram", "mtp", "dflash"))
                        or (name in numeric_keys and _is_positive_integer(item))
                        for name, item in speculative.items()
                    ):
                        return json.dumps(speculative, separators=(",", ":"))
                return "<not displayed>"
            return str(value).replace("\n", "\\n").replace("\r", "\\r")

        mismatches: list[tuple[str, str, str]] = []
        unknown: list[str] = []
        settings = dict(model.model_info)
        for setting in critical & MODEL_SECURITY_WARNINGS.keys():
            settings.setdefault(setting, False)
        for key, configured in settings.items():
            comparable = True
            known = True
            actual: object = None
            expected: object = configured
            if key == "privileged":
                actual = docker_host.get("Privileged")
                known = isinstance(actual, bool)
                expected = as_bool(configured)
            elif key == "docker_image":
                actual = docker_config.get("Image")
                known = isinstance(actual, str)
            elif key == "ipc":
                actual = docker_host.get("IpcMode")
                ipc_arg = docker_ipc_arg(configured)
                expected = ipc_arg.split("=", 1)[1] if ipc_arg else None
                known = isinstance(actual, str)
            elif key == "engine_ready_timeout_s":
                raw_env: object = docker_config.get("Env")
                if isinstance(raw_env, list):
                    env_items = cast(list[object], raw_env)
                    values = [
                        item.split("=", 1)[1]
                        for item in env_items
                        if isinstance(item, str)
                        and item.startswith("VLLM_ENGINE_READY_TIMEOUT_S=")
                    ]
                    known = len(values) <= 1
                    actual = values[0] if values else None
                    expected = str(configured) if configured is not None else None
                else:
                    known = False
            elif key == "use_rust_frontend":
                rust = ("vllm-rs" in command or "vllm" in command) and "serve" in command
                python = "vllm.entrypoints.openai.api_server" in command
                known = rust != python
                actual = rust
                expected = as_bool(configured)
            elif key == "model_dir":
                known, actual = _argument("--model")
                if actual is None and "serve" in command:
                    known, actual = _argument("serve")
                if isinstance(actual, str):
                    actual = Path(actual).name
                expected = Path(str(configured)).name
            elif key in switches:
                flag = switches[key]
                known = command.count(flag) <= 1
                actual = flag in command
                expected = as_bool(configured)
            elif key == "enable_chunked_prefill":
                enabled = "--enable-chunked-prefill" in command
                disabled = "--no-enable-chunked-prefill" in command
                known = not (enabled and disabled)
                actual = True if enabled else False if disabled else None
                expected = as_bool(configured) if configured is not None else None
            elif key in flags or (
                key == "context_length" and not model.model_info.get("max_model_len")
            ):
                flag = flags.get(key, "--max-model-len")
                known, actual = _argument(flag)
                if key in json_fields:
                    try:
                        expected = (
                            json.loads(configured)
                            if isinstance(configured, str)
                            else configured
                        )
                        actual = json.loads(actual) if isinstance(actual, str) else None
                        if key == "reasoning_config" and isinstance(expected, dict):
                            expected = dict(cast(dict[str, Any], expected))
                            nested = expected.pop("reasoning_parser", None)
                            parser_known, parser = _argument("--reasoning-parser")
                            known = known and parser_known
                            if not expected:
                                expected = None
                            if nested is not None:
                                expected = (expected, nested)
                                actual = (actual, parser)
                        elif expected == {} and key != "override_generation_config":
                            expected = None
                    except (ValueError, TypeError):
                        known = False
                else:
                    expected = str(configured) if configured is not None else None
                    if key == "gpu_memory_utilization" and actual is not None:
                        try:
                            expected, actual = float(str(expected)), float(str(actual))
                        except ValueError:
                            known = False
            else:
                comparable = False

            if comparable and not known:
                unknown.append(key)
            elif comparable and actual != expected:
                mismatches.append(
                    (
                        key,
                        _display_value(
                            key,
                            (
                                configured
                                if key not in json_fields
                                else (
                                    json.loads(configured)
                                    if isinstance(configured, str)
                                    else configured
                                )
                            ),
                        ),
                        _display_value(key, actual),
                    )
                )

        if mismatches:
            key_width = max(len("Setting"), *(len(row[0]) for row in mismatches))
            config_width = max(len("Config"), *(len(row[1]) for row in mismatches))
            print("Model settings differ (Docker configuration, not running process):")
            print(f"  {'Setting':<{key_width}}  {'Config':<{config_width}}  Container")
            for key, configured, actual in mismatches:
                print(f"  {key:<{key_width}}  {configured:<{config_width}}  {actual}")
            print(
                terminal_style(
                    f"WARNING: Container settings differ from config: "
                    f"{', '.join(row[0] for row in mismatches)}.",
                    code="33",
                )
            )
            if not model.allow_rebuild:
                print(
                    "First set rebuild: true at the model entry level in config.yaml."
                )
            print(
                "Recreate to apply settings: harinezumigel-llm-stack "
                f"{shlex.quote(model.name)} --start --recreate"
            )
        if unknown:
            print(
                terminal_style(
                    f"WARNING: Cannot compare container settings: {', '.join(unknown)}.",
                    code="33",
                )
            )
        blocked = critical.intersection({row[0] for row in mismatches}.union(unknown))
        if blocked:
            raise RuntimeError(
                "Cannot reuse container: critical settings differ from config or "
                f"could not be verified: {', '.join(sorted(blocked))}."
            )
        if not unknown and not mismatches:
            print(
                terminal_style(
                    "No differences detected between configured settings and "
                    "Docker container configuration.",
                    code="32",
                )
            )

    def _docker_port_in_use(self, port: int) -> bool:
        """Return True if a Docker container already publishes the port."""
        result = run_command(["docker", "ps", "--format", "{{.Ports}}"], capture=True)
        output = result.stdout
        host = self.config.vllm_bind_host

        return (
            f":{port}->" in output
            or f"{host}:{port}->" in output
            or f"0.0.0.0:{port}->" in output
        )

    def _docker_list_container_names(self, *, all_containers: bool) -> list[str]:
        """List Docker container names."""
        command = ["docker", "ps", "--format", "{{.Names}}"]

        if all_containers:
            command = ["docker", "ps", "-a", "--format", "{{.Names}}"]

        result = run_command(command, capture=True)

        if result.returncode != 0:
            print("ERROR: Failed to query Docker containers")
            print(result.stderr.strip())
            sys.exit(1)

        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def _managed_litellm_container(self) -> tuple[str, str] | None:
        """Return the verified container ID and state, refusing name collisions."""
        name = litellm_container_name()
        if name not in self._docker_list_container_names(all_containers=True):
            return None
        result = run_command(
            ["docker", "inspect", "-f", "{{json .}}", name], capture=True
        )
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Docker inspect failed")
            data = json.loads(result.stdout)
            container_id = data["Id"]
            state = data["State"]["Status"]
            labels = data["Config"]["Labels"]
            if (
                data["Name"] != f"/{name}"
                or not isinstance(container_id, str)
                or re.fullmatch(r"[0-9a-f]{64}", container_id) is None
                or not isinstance(state, str)
                or not state
                or not isinstance(labels, dict)
                or labels.get(LITELLM_CONTAINER_LABEL) != litellm_container_identity()
            ):
                raise ValueError("container identity does not match this installation")
        except (ValueError, KeyError, TypeError) as exc:
            print(f"ERROR: Cannot safely manage LiteLLM container {name}: {exc}")
            sys.exit(1)
        return container_id, state

    def _is_managed_vllm_container_name(self, name: str) -> bool:
        """Return True only for container names managed by this tool."""
        return bool(name) and name.startswith(VLLM_CONTAINER_PREFIX)

    def _is_safe_path_under_root(self, path: Path, *, allowed_root: Path) -> bool:
        """Return True only for absolute paths under an allowed root.

        This check is lexical only (no stat/resolve calls) so it remains safe on
        root-owned paths such as /var/lib/docker where permission to traverse may
        be restricted for non-root users.
        """
        if not path.is_absolute():
            return False

        normalized_allowed_root = Path(os.path.normpath(str(allowed_root)))
        normalized_path = Path(os.path.normpath(str(path)))

        try:
            normalized_path.relative_to(normalized_allowed_root)
            return True
        except ValueError:
            return False

    def _is_safe_log_path(self, log_path: Path, *, allowed_root: Path) -> bool:
        """Return True only for absolute .log paths under an allowed root.

        This check is lexical only (no stat/resolve calls) so it remains safe on
        root-owned paths such as /var/lib/docker where permission to traverse may
        be restricted for non-root users.
        """
        if not self._is_safe_path_under_root(log_path, allowed_root=allowed_root):
            return False

        if log_path.suffix != ".log":
            return False

        return True

    def _is_safe_docker_log_path(self, log_path: str) -> bool:
        """Return True only for Docker-managed json-file log paths."""
        return self._is_safe_log_path(Path(log_path), allowed_root=DOCKER_LOG_ROOT)

    def _docker_start_container(self, name: str, *, dry_run: bool = False) -> None:
        """Start an existing Docker container."""
        print(f"Starting existing Docker container: {name}")

        if dry_run:
            print("Dry run only. Container was not started.")
            return

        result = run_command(["docker", "start", name], capture=True)

        if result.returncode != 0:
            print(f"ERROR: Failed to start existing container: {name}")
            print(result.stderr.strip())
            sys.exit(result.returncode)

        print(result.stdout.strip())

    def _docker_stop_container(self, name: str, *, dry_run: bool = False) -> None:
        """Stop a Docker container gracefully."""
        print(f"Stopping Docker container: {name}")

        if dry_run:
            print("Dry run only. Container was not stopped.")
            return

        result = run_command(["docker", "stop", name], capture=True)

        if result.returncode != 0:
            print(f"ERROR: Failed to stop container: {name}")
            print(result.stderr.strip())
            sys.exit(result.returncode)

        print(result.stdout.strip())
        self._wait_for_stop(
            f"Docker container {name}",
            lambda: [
                container
                for container in self._docker_list_container_names(all_containers=False)
                if container == name
            ],
        )

    def _wait_for_stop(self, label: str, remaining: Callable[[], list[str]]) -> None:
        """Confirm shutdown, failing explicitly if a service remains active."""
        deadline = time.monotonic() + 10
        while True:
            active = remaining()
            if not active:
                print(f"Verified stopped: {label}")
                return
            if time.monotonic() >= deadline:
                print(
                    f"ERROR: {label} did not stop within 10 seconds; "
                    f"still running: {', '.join(active)}"
                )
                sys.exit(1)
            time.sleep(0.1)

    def _docker_remove_container(
        self,
        name: str,
        *,
        dry_run: bool = False,
    ) -> None:
        """Remove a Docker container.

        Safety: containers must be stopped before calling this. Respects dry_run flag.
        """
        if not self._is_managed_vllm_container_name(name):
            print(f"ERROR: Refusing to remove unmanaged container: {name}")
            print(f"Allowed prefix: {VLLM_CONTAINER_PREFIX}")
            sys.exit(1)

        command = ["docker", "rm", name]

        print(f"Removing Docker container: {name}")

        if dry_run:
            print("Command:", " ".join(command))
            print("Dry run only. Container was not removed.")
            return

        result = run_command(command, capture=True)

        if result.returncode != 0:
            print(f"ERROR: Failed to remove container: {name}")
            print(result.stderr.strip())
            sys.exit(result.returncode)

        print(result.stdout.strip())

    def _docker_container_log_path(self, name: str) -> str | None:
        """Return Docker container log file path."""
        result = run_command(
            ["docker", "inspect", "-f", "{{.LogPath}}", name],
            capture=True,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip() or None

    def _container_matches_model(self, name: str, model_name: str) -> bool:
        """Match the configured model's socket container."""
        return name == vllm_container_name(model_name)

    def _find_all_vllm_containers(self, model_name: str) -> list[str]:
        """Find all vLLM container names for a model (running and stopped)."""
        return [
            n
            for n in self._docker_list_container_names(all_containers=True)
            if self._container_matches_model(n, model_name)
        ]

    def _find_running_vllm_containers(self, model_name: str) -> list[str]:
        """Find running vLLM container names for a model."""
        return [
            n
            for n in self._docker_list_container_names(all_containers=False)
            if self._container_matches_model(n, model_name)
        ]

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def _vllm_readiness(self, container: str) -> str:
        """Find the startup-complete message in logs from the current run."""
        inspect_command = [
            "docker",
            "inspect",
            "-f",
            "{{.State.StartedAt}} {{.State.Status}}",
            container,
        ]
        inspect = run_command(inspect_command, capture=True)
        state = inspect.stdout.strip().split()
        if inspect.returncode != 0 or len(state) != 2 or state[1] != "running":
            print(f"WARNING: Cannot determine latest start for {container}")
            if inspect.stderr.strip():
                print(inspect.stderr.strip())
            return "unknown"
        started_at = state[0]
        ready = False
        try:
            with subprocess.Popen(
                ["docker", "logs", "--since", started_at, container],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            ) as logs:
                assert logs.stdout is not None
                for line in logs.stdout:
                    line = ANSI_STYLE_PATTERN.sub("", line)
                    if any(
                        pattern.search(line)
                        for pattern in VLLM_STARTUP_COMPLETE_PATTERNS
                    ):
                        ready = True
                returncode = logs.wait()
        except OSError as exc:
            print(f"WARNING: Cannot read startup logs for {container}: {exc}")
            return "unknown"
        if returncode != 0:
            print(
                f"WARNING: Cannot read startup logs for {container} (exit {returncode})"
            )
            return "unknown"
        current = run_command(inspect_command, capture=True)
        if current.returncode != 0 or current.stdout.strip().split() != state:
            print(f"WARNING: Container state changed while checking {container}")
            return "unknown"
        return "ready" if ready else "starting"

    def _litellm_readiness(self, pids: list[str]) -> str:
        """Match timestamped Uvicorn startup messages to current proxy processes."""
        starts: dict[str, float] = {}
        for pid in pids:
            result = run_command(["ps", "-o", "etimes=", "-p", pid], capture=True)
            elapsed = result.stdout.strip()
            if result.returncode != 0 or not elapsed.isascii() or not elapsed.isdigit():
                print(f"WARNING: Cannot determine start time for LiteLLM PID {pid}")
                if result.stderr.strip():
                    print(result.stderr.strip())
                return "unknown"
            starts[pid] = time.time() - int(elapsed) - 2

        logs_dir = self._litellm_logs_dir(create=False)
        states = {pid: "unknown" for pid in pids}
        try:
            paths = sorted(logs_dir.glob("litellm_*.log"))
            for path in paths:
                if path.is_symlink() or not path.is_file():
                    continue
                if path.stat().st_mtime < min(starts.values()):
                    continue
                current_pid: str | None = None
                with path.open(encoding="utf-8", errors="replace") as log:
                    for line in log:
                        try:
                            entry = cast(object, json.loads(line))
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict):
                            continue
                        fields = cast(dict[str, object], entry)
                        if fields.get("event") == "litellm_start_attempt":
                            current_pid = None
                        if fields.get("component") != "uvicorn.error":
                            continue
                        message = fields.get("message")
                        timestamp = fields.get("timestamp")
                        if not isinstance(message, str) or not isinstance(
                            timestamp, str
                        ):
                            continue
                        match = re.fullmatch(
                            r"Started server process \[(\d+)\]", message
                        )
                        if match:
                            current_pid = None
                            pid = match.group(1)
                            try:
                                recorded_at = datetime.datetime.fromisoformat(
                                    timestamp
                                ).timestamp()
                            except ValueError:
                                continue
                            if (
                                pid in starts
                                and starts[pid] <= recorded_at <= time.time()
                            ):
                                current_pid = pid
                                states[pid] = "starting"
                        elif message == "Application startup complete." and current_pid:
                            states[current_pid] = "ready"
        except OSError as exc:
            print(f"WARNING: Cannot read LiteLLM startup logs: {exc}")
            return "unknown"
        if "unknown" in states.values():
            return "unknown"
        if "starting" in states.values():
            return "starting"
        return "ready"

    def show_running_model_connections(
        self,
        model_names: list[str] | None = None,
        *,
        containers: list[dict[str, str]] | None = None,
        proxy: tuple[str, str] | None = None,
        model_display: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """Show connection details for configured backends that are running."""
        if containers is None:
            result = run_command(
                ["docker", "ps", "--format", "{{json .}}"], capture=True
            )
            if result.returncode != 0:
                print("ERROR: Failed to query running Docker containers")
                print(result.stderr.strip())
                sys.exit(1)
            containers = []
            for line in result.stdout.splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"ERROR: Invalid Docker connection response: {exc}")
                    sys.exit(1)
                if not isinstance(item, dict) or not all(
                    isinstance(item.get(field), str)
                    for field in ("Names", "State", "ID")
                ):
                    print("ERROR: Docker connection response is missing text fields")
                    sys.exit(1)
                containers.append(item)
            proxy = self._managed_litellm_container()

        groups: dict[str, list[tuple[str, str, dict[str, str]]]] = {}
        for name in self.models if model_names is None else model_names:
            for container in containers:
                if container["State"] == "running" and self._container_matches_model(
                    container["Names"], name
                ):
                    if model_display is None:
                        model = self.models[name]
                        label, mode = model.alias or name, model.display_mode()
                    else:
                        label, mode = model_display[name]
                    category = startup_category(mode)
                    groups.setdefault(category, []).append((name, label, container))

        print("\n=== Running model connections ===")
        if not groups:
            print("No configured models are running.")
            return
        host = self.config.litellm_bind_host
        if ":" in host:
            host = f"[{host}]"
        published = (
            f"http://{host}:{self.config.litellm_port}/v1"
            if proxy is not None and proxy[1] == "running"
            else "(not published: LiteLLM is not running)"
        )
        for category, members in groups.items():
            print("\n" + terminal_style(category, accent=True))
            for name, label, container in members:
                print(label)
                print(f"  Model: {name}")
                print(f"  Published endpoint: {published}")
                log_path = self._docker_container_log_path(container["ID"])
                print(f"  Log file: {log_path or '(not available)'}")
                print(f"  Socket: {vllm_socket_path(name)}")

    def show_status(
        self,
        model_names: list[str] | None = None,
        *,
        model_display: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """Show container and proxy state and current-run startup readiness."""
        result = run_command(
            ["docker", "ps", "-a", "--format", "{{json .}}"], capture=True
        )
        if result.returncode != 0:
            print("ERROR: Failed to query Docker containers")
            print(result.stderr.strip())
            sys.exit(1)

        fields = ("Names", "State", "ID", "Image", "Status", "CreatedAt", "Ports")
        containers: list[dict[str, str]] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            try:
                container = cast(object, json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"ERROR: Invalid Docker status response: {exc}")
                sys.exit(1)
            if not isinstance(container, dict):
                print("ERROR: Docker status response is missing expected text fields")
                sys.exit(1)
            container_fields = cast(dict[str, object], container)
            if not all(
                isinstance(container_fields.get(field), str) for field in fields
            ):
                print("ERROR: Docker status response is missing expected text fields")
                sys.exit(1)
            containers.append(cast(dict[str, str], container_fields))

        proxy = self._managed_litellm_container()
        print("\n=== Configured Model Status ===\n")
        rows = [
            (
                "MODEL",
                "STATE/READY",
                "CONTAINER",
                "ID",
                "IMAGE",
                "STATUS",
                "CREATED",
                "PORTS",
            )
        ]
        for model_name in sorted(self.models if model_names is None else model_names):
            matches = [
                container
                for container in containers
                if self._container_matches_model(container["Names"], model_name)
            ]
            if not matches:
                rows.append((model_name, "not created", "-", "-", "-", "-", "-", "-"))
            for container in sorted(matches, key=lambda item: item["Names"]):
                state = container["State"]
                readiness = (
                    self._vllm_readiness(container["Names"])
                    if state == "running"
                    else "-"
                )
                try:
                    created_at = datetime.datetime.strptime(
                        " ".join(container["CreatedAt"].split()[:3]),
                        "%Y-%m-%d %H:%M:%S %z",
                    )
                except ValueError as exc:
                    print(
                        "ERROR: Invalid Docker creation timestamp for "
                        f"{container['Names']}: {exc}"
                    )
                    sys.exit(1)
                rows.append(
                    (
                        model_name,
                        f"{state}/{readiness}" if state == "running" else state,
                        container["Names"],
                        container["ID"],
                        container["Image"],
                        container["Status"],
                        created_at.astimezone(datetime.timezone.utc).strftime(
                            "%Y-%m-%d %H:%M:%SZ"
                        ),
                        container["Ports"] or "-",
                    )
                )
        rows[1:] = sorted(
            rows[1:],
            key=lambda row: (
                row[1].startswith(("running/", "restarting")),
                row[0],
                row[2],
            ),
        )
        widths = [max(len(row[index]) for row in rows) for index in range(8)]
        for row in rows:
            line = "  ".join(value.ljust(width) for value, width in zip(row, widths))
            if row[1].startswith("running/"):
                line = terminal_style(
                    line, code="32" if row[1] == "running/ready" else "36"
                )
            elif row[1] == "restarting":
                line = terminal_style(line, code="36")
            # Table data may contain colons; do not restyle it as a label.
            builtins.print(line)

        print("\nReadiness reflects startup logs, not current API health.")
        print("\n=== LiteLLM Status ===\n")
        print(f"LiteLLM: {proxy[1] if proxy else 'not created'}")
        if proxy:
            print(f"  Container: {litellm_container_name()} ({proxy[0][:12]})")
            print("  Readiness: unknown")
        print(f"  Config: {self.config.litellm_config}")
        bind_host = self.config.litellm_bind_host or "(not configured)"
        bind_port = (
            str(self.config.litellm_port)
            if self.config.litellm_port
            else "(not configured)"
        )
        print(f"  Bind: {bind_host}:{bind_port}")
        self.show_running_model_connections(
            model_names, containers=containers, proxy=proxy, model_display=model_display
        )

    def _print_container_reuse_notice(
        self, container_name: str, model_name: str, port: int | None
    ) -> None:
        """Print a notice for reused containers."""
        print()
        print("=== Reusing existing vLLM container ===")
        print(f"Container: {container_name}")
        print(f"Model:     {model_name}")
        print(f"Endpoint:  {vllm_socket_path(model_name)}")
        print()
        print("Important:")
        print("  Existing containers keep original Docker run settings.")
        print("  Use --recreate to rebuild the container with current settings.")
        print()

    def show_container_status(self, model_name: str) -> None:
        """Show container status for a specific model."""
        containers = self._find_all_vllm_containers(model_name)

        if not containers:
            print(f"\nModel: {model_name}")
            print("Status: No container found")
            print(f"\nStart with: {program_name()} {model_name} --start")
            return

        print(f"\nModel: {model_name}")
        print("Containers:")

        for container in containers:
            state = self._docker_container_state(container)
            symbol = "✓" if state == "running" else "✗"

            print(f"  {symbol} {container}")
            print(f"    State: {state or 'unknown'}")

            print()

    def show_all_container_status(self) -> None:
        """Show status for all configured models."""
        print("\n=== Container Status ===\n")

        running_count = 0
        stopped_count = 0
        total = 0

        for model_name in sorted(self.models.keys()):
            for container in self._find_all_vllm_containers(model_name):
                state = self._docker_container_state(container)
                total += 1

                if state == "running":
                    running_count += 1
                    print(f"✓ {model_name:<30} running")
                else:
                    stopped_count += 1
                    print(
                        f"✗ {model_name:<30} {state or 'unknown':<10} {container}"
                    )

        print()
        print(
            f"Total: {total} containers ({running_count} running, {stopped_count} stopped)"
        )
        print()

    def list_models(self) -> None:
        """Print configured model deployments."""
        print("\nModels from LiteLLM config:")
        print("---------------------------")

        interesting_keys = [
            "model_dir",
            "docker_image",
            "privileged",
            "use_rust_frontend",
            "ipc",
            "tensor_parallel_size",
            "engine_ready_timeout_s",
            "max_model_len",
            "disable_flashinfer_autotune",
            "quantization",
            "load_format",
            "kv_cache_dtype",
            "override_generation_config",
            "max_num_batched_tokens",
            "max_num_seqs",
            "attention_backend",
            "attention_config",
            "compilation_config",
            "structured_outputs_config",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "enforce_eager",
            "enable_auto_tool_choice",
            "reasoning_config",
            "tool_call_parser",
            "reasoning_parser",
            "speculative_config",
            "trust_remote_code",
        ]

        for model in self.models.values():
            raw_info = model.model_info
            generation_config, _ = model.generation_settings()
            backend_served = backend_model_without_provider(model.backend_model)

            print(f"{model.name}")
            if model.alias:
                print(f"  alias:                    {model.alias}")
            if model.description:
                print(f"  description:              {model.description}")
            if model.detail:
                print(f"  detail:                   {model.detail}")
            print(f"  api_base:                 {model.api_base}")
            print(f"  api_base_host:            {model.api_base_host}")
            print(f"  api_base_port:            {model.api_base_port}")
            print(f"  vllm_host:                {self.config.vllm_host}")
            print(f"  vllm_bind_host:           {self.config.vllm_bind_host}")
            print(f"  backend_model:            {model.backend_model}")
            print(f"  backend_served_model:     {backend_served}")
            print(f"  context_length:           {model.context_length}")
            print(f"  max_input_tokens:         {model.max_input_tokens}")
            print(f"  max_output_tokens:        {model.max_output_tokens}")
            print(f"  gpu_memory_utilization:   {model.gpu_memory_utilization}")
            print(
                f"  max_num_seqs:             {model.max_num_seqs or '(vLLM default)'}"
            )
            print(f"  generation_config:        {generation_config}")
            sampling_info = format_sampling_parameters(
                cast(dict[str, Any], raw_info.get("override_generation_config") or {}),
                model.litellm_params,
            )
            if sampling_info:
                print(f"  sampling_defaults:        {', '.join(sampling_info)}")

            for key in interesting_keys:
                if key in raw_info:
                    print(f"  {key:<25} {raw_info.get(key)}")

            if model.license:
                print(f"  license:                  {model.license}")
            if model.upstream:
                print(f"  upstream:                 {model.upstream}")

            if model.backend_model and backend_served != model.name:
                print("  WARNING: backend served model does not match model_name")
                print(f"  Recommended: model: openai/{model.name}")

            print()

        self.list_aliases_and_groups()

    def list_aliases_and_groups(self) -> None:
        """Print compact alias and ordered model-group tables."""
        aliases = [
            (m.alias, m.name, m.description) for m in self.models.values() if m.alias
        ]
        print(terminal_style("Aliases"))
        print("-------")
        if aliases:
            col_alias = max(len(a) for a, _, _ in aliases)
            col_name = max(len(n) for _, n, _ in aliases)
            for alias, model_name, description in aliases:
                desc_display = description or "(no description)"
                alias_display = terminal_style(f"{alias:<{col_alias}}", accent=True)
                print(f"  {alias_display}  →  {model_name:<{col_name}}  {desc_display}")
            print()
        else:
            print("  (none configured)\n")

        print(terminal_style("Model groups"))
        print("------------")
        if self.model_groups:
            width = max(len(name) for name in self.model_groups)
            for name, members in self.model_groups.items():
                name_display = terminal_style(f"{name:<{width}}", accent=True)
                print(f"  {name_display}  {', '.join(members)}")
            print()
        else:
            print("  (none configured)\n")

    def generate_help(self) -> str:
        """Generate command help without dumping model runtime configuration."""
        prog = program_name()

        text = f"""
{prog} — Unified LiteLLM + vLLM Launcher
-------------------------------------------

Config:
  {self.config.litellm_config}

Env:
  {self.config.env_file}

Important:
  Runtime values come from env and config.yaml.
  Model aliases can be defined in config.yaml (model_info.alias) for shorter commands.

Examples:
  Show model aliases and groups:
  ------------------------------

    {prog} --list

    Run without arguments to show detailed model settings.

  Show configured model and proxy status:
  ---------------------------------------

    {prog} {"--status":<42} # read-only status with Docker details

  Start models (model name or alias):
  -----------------------------------

    {prog} {"mistral_7b --start":<42} # start using model name
    {prog} {"coder --start":<42} # start using alias (if configured)
    {prog} {"snowflake-embedder --start":<42} # embedding encoder alias (Snowflake)
    {prog} {"mmarco-reranker --start":<42} # cross-encoder alias (mMARCO)
    {prog} {"mistral_7b --start --stream-log":<42} # start and follow logs (stays attached)
    {prog} {"mistral_7b --start --dry-run":<42} # preview what would be done
    {prog} {"mistral_7b --start --recreate":<42} # recreate with request logging
    {prog} {"mistral --start --startup-logs":<42} # bounded startup logs for one model
    {prog} {"mistral --start --request-logging":<42} # log resolved request sampling parameters

  Batch startup:
  --------------

    {prog} {"mistral guard judge --start":<42} # sequential startup with bounded logs
    {prog} {"--group rag --start":<42} # select a configured model group
    {prog} {"--group rag --start --quiet":<42} # progress only; errors still show logs
    {prog} {"--group rag --start --startup-timeout 600":<42} # readiness timeout per model (seconds)

    Readiness timeout defaults to 900 seconds per model.
    Groups use ordered lists under top-level model_groups in config.yaml.
    All selected models are validated before any starts/stops.
    Batch startup logs stop at HTTP readiness.
    --follow/--stream-log: single-model only.
  View logs:
  ----------

    {prog} {"mistral_7b --show-log":<42} # show full saved log history
    {prog} {"mistral_7b --show-log --tail 50":<42} # show only the last 50 lines
    {prog} {"mistral_7b --stream-log":<42} # show and follow logs
    {prog} {"mistral_7b --show-log --follow":<42} # equivalent to --stream-log

  Show log paths:
  ---------------

    {prog} {"mistral_7b --show-log-path":<42} # show Docker log file path
    {prog} {"litellm --show-log-path":<42} # show LiteLLM Docker log path
    {prog} {"all --show-log-path":<42} # show vLLM + LiteLLM log paths
    {prog} {"all --show-log":<42} # shows paths for all logs

  Clean logs:
  -----------

    {prog} {"mistral_7b --clean-log":<42} # truncate log file for one model
    {prog} {"--group rag --clean-log":<42} # clean logs for selected group members
    {prog} {"litellm --clean-log":<42} # remove LiteLLM timestamped logs
    {prog} {"all --clean-log":<42} # truncate vLLM + clean LiteLLM logs

  Stop models:
  ------------

    {prog} mistral_7b --stop
    {prog} {"all --stop":<42} # stop configured vLLM containers and LiteLLM

  LiteLLM proxy:
  --------------

    {prog} litellm --start
    {prog} litellm --show-log
    {prog} litellm --show-log-path
    {prog} litellm --clean-log
    {prog} litellm --stop

"""
        text += "\nCLI options:\n" + _build_argument_parser().format_help()
        return style_help(text, prog)

    # ------------------------------------------------------------------
    # Log operations
    # ------------------------------------------------------------------

    def show_container_logs(
        self,
        container_name: str,
        *,
        tail: str = "200",
        follow: bool = False,
        show_log_path: bool = False,
        since: str | None = None,
        redact_values: tuple[str, ...] = (),
        pretty_debug: bool = False,
    ) -> None:
        """Show Docker logs for one container."""
        state = self._docker_container_state(container_name)

        print()
        print("=== Docker logs ===")
        print(f"Container: {container_name}")
        print(f"State:     {state or 'unknown'}")

        if show_log_path:
            log_path = self._docker_container_log_path(container_name)
            print(f"Log path:  {log_path or '(not available)'}")

        print()

        if since is not None:
            command = ["docker", "logs", "--since", since]
        else:
            command = ["docker", "logs", "--tail", str(tail)]

        if follow:
            if since is None:
                result = run_command(
                    ["docker", "inspect", "-f", "{{.State.StartedAt}}", container_name],
                    capture=True,
                )
                started_at = result.stdout.strip()
                if result.returncode != 0 or not started_at:
                    print(f"ERROR: Cannot determine latest start for {container_name}")
                    print(result.stderr.strip())
                    sys.exit(1)
                command.extend(["--since", started_at])
            command.append("-f")

        command.append(container_name)

        returncode = _stream_formatted_logs(
            command, pretty_debug=pretty_debug, redact_values=redact_values
        )

        if returncode != 0:
            print(f"ERROR: Failed to read logs for container: {container_name}")
            sys.exit(returncode)

    def _litellm_logs_dir(self, *, create: bool = True) -> Path:
        """Use only the logs directory under the existing LiteLLM deployment."""
        logs_dir = INSTALLED_BASE / "logs"
        if logs_dir.is_symlink():
            print(f"ERROR: LiteLLM logs directory must not be a symlink: {logs_dir}")
            sys.exit(1)

        if create:
            try:
                logs_dir.mkdir(exist_ok=True)
            except OSError as exc:
                print(f"ERROR: Failed to create LiteLLM log directory: {logs_dir}")
                print(str(exc))
                sys.exit(1)

        return logs_dir

    def _litellm_log_path(self) -> Path | None:
        """Return the latest managed LiteLLM log path, if present."""
        logs_dir = self._litellm_logs_dir()

        if logs_dir.exists() and logs_dir.is_dir():
            paths = sorted(
                path
                for path in logs_dir.glob("litellm_*.log")
                if path.is_file() and not path.is_symlink()
            )
            if paths:
                return paths[-1]

        return None

    def _new_litellm_log_path(self, *, create: bool = True) -> Path:
        """Return the next timestamped LiteLLM log file path."""
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return self._litellm_logs_dir(create=create) / f"litellm_{stamp}.log"

    def _tail_file_logs(
        self,
        log_path: Path,
        *,
        tail: str,
        follow: bool,
        pretty_debug: bool = False,
    ) -> int:
        """Tail a local log file and stream output through the formatter."""
        if tail.lower() == "all":
            command = ["tail", "-n", "+1"]
        else:
            command = ["tail", "-n", str(tail)]

        if follow:
            command.append("-f")

        command.append(str(log_path))
        return _stream_formatted_logs(command, pretty_debug=pretty_debug)

    def show_litellm_logs(
        self,
        *,
        tail: str,
        follow: bool,
        show_log_path: bool,
    ) -> None:
        """Show logs only for this installation's verified LiteLLM container."""
        proxy = self._managed_litellm_container()
        if proxy is None:
            print("No managed LiteLLM container found.")
            return
        self._load_litellm_runtime_settings_from_file()
        self.show_container_logs(
            proxy[0],
            tail=tail,
            follow=follow,
            show_log_path=show_log_path,
            pretty_debug=self.litellm_debug or self.litellm_detailed_debug,
            redact_values=tuple(
                value
                for value in (
                    os.environ.get("LITELLM_MASTER_KEY", ""),
                    os.environ.get("LOCAL_VLLM_API_KEY", ""),
                )
                if value
            ),
        )

    def show_litellm_log_path(self) -> None:
        """Show the Docker log path of the verified LiteLLM container."""
        proxy = self._managed_litellm_container()
        if proxy is None:
            print("No managed LiteLLM container found.")
            return
        path = self._docker_container_log_path(proxy[0])
        print(f"\n{litellm_container_name()}")
        print(f"  state:    {proxy[1]}")
        print(f"  log_path: {path or '(not available)'}\n")

    def clean_litellm_logs(self, *, dry_run: bool = False) -> None:
        """Clean the managed container log and legacy LiteLLM log files."""
        proxy = self._managed_litellm_container()
        if proxy is not None:
            self._clean_docker_logs([proxy[0]], dry_run=dry_run, require_path=True)
        logs_dir = self._litellm_logs_dir(create=False)

        print()
        print("=== Cleaning LiteLLM logs ===")
        print("litellm")
        print(f"  Logs dir: {logs_dir}")

        try:
            directory = open_directory_no_symlinks(logs_dir)
        except FileNotFoundError:
            print("  Status:   Skipped - logs directory does not exist")
            print()
            return
        except (OSError, ValueError) as exc:
            print(f"  Status:   ✗ Refused unsafe logs directory: {exc}")
            print()
            sys.exit(1)

        removed = 0
        failures: list[str] = []
        try:
            names = sorted(
                name
                for name in os.listdir(directory)
                if name.startswith("litellm_") and name.endswith(".log")
            )
            safe_names: list[str] = []
            for name in names:
                try:
                    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        print(
                            f"  Status:   ✗ Symbolic link rejected: {logs_dir / name}"
                        )
                        sys.exit(1)
                    elif stat.S_ISREG(info.st_mode):
                        safe_names.append(name)
                except OSError as exc:
                    print(f"  Status:   ✗ Failed to inspect {logs_dir / name}: {exc}")
                    sys.exit(1)
            if dry_run:
                print(f"  Action:   Would remove {len(safe_names)} file(s) (dry run)")
            else:
                for name in safe_names:
                    try:
                        # unlinkat removes the entry itself, never a symlink target.
                        os.unlink(name, dir_fd=directory)
                        removed += 1
                    except OSError as exc:
                        failures.append(f"{logs_dir / name}: {exc}")
        finally:
            os.close(directory)

        if failures:
            action = "Would remove" if dry_run else "Removed"
            print(f"  Status:   ✗ {action} {removed}, failed {len(failures)}")
            for failure in failures:
                print(f"            {failure}")
        elif not dry_run:
            if removed:
                print(f"  Status:   ✓ Removed {removed} file(s)")
            else:
                print("  Status:   ✓ Cleaned")

        print()

    def show_all_log_paths(self) -> None:
        """Show log paths for all vLLM containers and LiteLLM."""
        self.show_vllm_log_paths("all")
        self.show_litellm_log_path()

    def clean_all_logs(self, *, dry_run: bool = False) -> None:
        """Clean/truncate all vLLM logs and remove LiteLLM managed logs."""
        self.clean_vllm_logs("all", dry_run=dry_run)
        self.clean_litellm_logs(dry_run=dry_run)

    def _vllm_log_containers(self, target: str) -> list[str]:
        if target == "all":
            containers: list[str] = []
            for model_name in self.models:
                containers.extend(self._find_all_vllm_containers(model_name))
            return sorted(set(containers))

        resolved = self._resolve_model_name(target)
        if resolved is None:
            print(f"ERROR: Unknown model '{target}'")
            sys.exit(1)
        return self._find_all_vllm_containers(resolved)

    def show_vllm_logs(
        self,
        target: str,
        *,
        tail: str,
        follow: bool,
        show_log_path: bool,
    ) -> None:
        """Show logs for one model or all models."""
        containers = self._vllm_log_containers(target)

        if not containers:
            print("No vLLM containers found.")
            return

        if follow and len(containers) > 1:
            print(
                "ERROR: --follow can only be used when exactly one container matches."
            )

            for container in containers:
                print(f"  {container}")

            sys.exit(1)

        for container in containers:
            self.show_container_logs(
                container,
                tail=tail,
                follow=follow,
                show_log_path=show_log_path,
            )

    def show_vllm_log_paths(self, target: str) -> None:
        """Show Docker log file paths."""
        containers = self._vllm_log_containers(target)

        if not containers:
            print("No vLLM containers found.")
            return

        print()
        print("=== Docker log paths ===")

        for container in containers:
            state = self._docker_container_state(container)
            path = self._docker_container_log_path(container)

            print(f"{container}")
            print(f"  state:    {state or 'unknown'}")
            print(f"  log_path: {path or '(not available)'}")
            print()

    def clean_vllm_logs(self, target: str, *, dry_run: bool = False) -> None:
        """Clean/truncate Docker log files for vLLM containers.

        Safety:
            - Requires sudo permissions to truncate Docker log files
            - Only affects containers for models in configuration
            - Respects dry_run flag
        """
        containers = self._vllm_log_containers(target)

        if not containers:
            print("No vLLM containers found.")
            return

        self._clean_docker_logs(containers, dry_run=dry_run)

    def _clean_docker_logs(
        self, containers: list[str], *, dry_run: bool, require_path: bool = False
    ) -> None:
        """Safely truncate Docker logs for previously verified containers."""
        print()
        print("=== Cleaning Docker logs ===")

        for container in containers:
            log_path = self._docker_container_log_path(container)

            if not log_path:
                print(f"{container}: No log path found")
                if require_path:
                    sys.exit(1)
                continue

            print(f"{container}")
            print(f"  Log path: {log_path}")

            if not self._is_safe_docker_log_path(log_path):
                print(f"  Status:   ✗ Skipped — unexpected log path: {log_path}")
                print(f"            Allowed root: {DOCKER_LOG_ROOT}")
                sys.exit(1)
            result = run_command(
                [
                    "sudo",
                    "-A",
                    "/usr/bin/python3",
                    "-I",
                    "-S",
                    str(Path(__file__).resolve().with_name("hls_safe_logs.py")),
                    "--dry-run" if dry_run else "--clean",
                    log_path,
                ],
                capture=True,
            )
            status = result.stdout.strip()
            if result.returncode != 0:
                detail = (
                    result.stderr.strip() or f"helper exited with {result.returncode}"
                )
                print(f"  Status:   ✗ Failed to clean Docker log - {detail}")
                sys.exit(1)
            elif status == "preview" and dry_run:
                print("  Action:   Would truncate (dry run)")
            elif status == "empty" and not dry_run:
                print("  Status:   ✓ Already empty")
            elif status == "cleaned" and not dry_run:
                state = self._docker_container_state(container)
                print("  Status:   ✓ Cleaned")
                if state == "running":
                    # docker logs caches the old EOF offset; restart resets the reader
                    print(
                        "  Warning:  'docker logs' won't show new entries "
                        "until the container is restarted."
                    )
                    print(
                        terminal_style(
                            f"            Run: docker restart {container}",
                            code="33",
                        )
                    )
            else:
                print(f"  Status:   ✗ Unexpected cleanup helper response: {status!r}")
                sys.exit(1)

            print()

    # ------------------------------------------------------------------
    # vLLM lifecycle
    # ------------------------------------------------------------------

    def _model_preflight_checks(self, model: ModelDeployment) -> PreflightChecks:
        image = model.model_info.get("docker_image")
        return (
            PreflightChecks(image, run_command)
            if image is not None
            else self.preflight_checks
        )

    def _build_vllm_command(
        self,
        model: ModelDeployment,
        model_dir: Path,
        port: int | None,
        runtime: dict[str, int | float | str | None],
        *,
        enable_log_requests: bool = False,
    ) -> list[str]:
        """Build the Docker command for a vLLM backend."""
        raw_info = model.model_info
        validate_model_info(model.name, raw_info)
        validate_socket_isolation(model.name, raw_info)
        ipc_arg = docker_ipc_arg(raw_info.get("ipc"))
        validate_socket_root(INSTALLED_BASE / "sockets")
        socket_path = vllm_socket_path(model.name)
        cache_parts = self.config.vllm_cache_volume.split(":")
        if len(cache_parts) not in (2, 3) or not all(cache_parts):
            raise ValueError("VLLM_CACHE_VOLUME must be SOURCE:DESTINATION[:OPTIONS]")
        accessible_cache = ":".join(
            [cache_parts[0], "/tmp/hls-hf-cache", *cache_parts[2:]]
        )

        command = [
            "docker",
            "run",
            "-d",
            "--pull=never",
            "--name",
            vllm_container_name(model.name),
            "--runtime=nvidia",
            "--gpus=all",
            "--network=none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ]

        command.append(ipc_arg or "--ipc=private")

        engine_ready_timeout = raw_info.get("engine_ready_timeout_s")
        if engine_ready_timeout is not None:
            command.extend(
                ["-e", f"VLLM_ENGINE_READY_TIMEOUT_S={engine_ready_timeout}"]
            )

        image = raw_info.get("docker_image", self.config.vllm_docker_image)
        command.extend(
            [
                "--mount",
                f"type=bind,src={socket_path.parent},dst=/run/hls-socket",
                "-v",
                self.config.vllm_model_volume,
                "-v",
                self.config.vllm_cache_volume,
                "-v",
                accessible_cache,
                "-v",
                "/etc/timezone:/etc/timezone:ro",
                "-v",
                "/etc/localtime:/etc/localtime:ro",
                "-e",
                "VLLM_CONFIGURE_LOGGING=1",
                "-e",
                "HOME=/tmp",
                "-e",
                "HF_HOME=/tmp/hls-hf-cache",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "HF_MODULES_CACHE=/tmp/hls-hf-modules",
                "--label",
                f"{RequestLogging.LABEL}=1",
                "--entrypoint",
                "sh",
                image,
                "-c",
                RequestLogging.STARTUP,
                "hls-request-logging",
                "on" if enable_log_requests else "off",
                # Some NVIDIA images export internal VLLM_* vars that newer vLLM
                # versions don't recognize. Remove them for a clean startup.
                "env",
                "-u",
                "VLLM_VERSION",
                "-u",
                "VLLM_FLASH_ATTN_SRC_DIR",
                "-u",
                "VLLM_LOG_LEVEL",
            ]
        )
        if as_bool(raw_info.get("use_rust_frontend", False)):
            command.extend(["vllm-rs", "serve", f"/models/{model_dir.name}"])
        else:
            command.extend([
                "python3", "-u", "-m", "vllm.entrypoints.openai.api_server",
                "--model", f"/models/{model_dir.name}",
            ])
        command.extend(
            [
                "--served-model-name",
                model.name,
                "--dtype",
                str(runtime.get("dtype", "auto")),
                "--max-model-len",
                str(raw_info.get("max_model_len") or runtime["context_length"]),
                "--gpu-memory-utilization",
                str(runtime["gpu_memory_utilization"]),
                "--uds",
                "/run/hls-socket/model.sock",
            ]
        )

        if raw_info.get("tensor_parallel_size") is not None:
            command.extend(
                ["--tensor-parallel-size", str(raw_info["tensor_parallel_size"])]
            )

        if as_bool(raw_info.get("disable_flashinfer_autotune", False)):
            command.append("--disable-flashinfer-autotune")

        max_num_batched_tokens = raw_info.get("max_num_batched_tokens")

        if max_num_batched_tokens is not None:
            command.extend(["--max-num-batched-tokens", str(max_num_batched_tokens)])

        max_num_seqs = runtime.get("max_num_seqs")

        if max_num_seqs is not None:
            command.extend(["--max-num-seqs", str(max_num_seqs)])

        if as_bool(raw_info.get("enforce_eager", False)):
            command.append("--enforce-eager")

        if as_bool(raw_info.get("trust_remote_code", False)):
            command.append("--trust-remote-code")

        if as_bool(raw_info.get("enable_prefix_caching", False)):
            command.append("--enable-prefix-caching")

        if raw_info.get("enable_chunked_prefill") is not None:
            command.append(
                "--enable-chunked-prefill"
                if as_bool(raw_info["enable_chunked_prefill"])
                else "--no-enable-chunked-prefill"
            )

        if raw_info.get("attention_backend"):
            command.extend(["--attention-backend", str(raw_info["attention_backend"])])

        attention_config = raw_info.get("attention_config")

        if attention_config:
            if not isinstance(attention_config, str):
                attention_config = json.dumps(attention_config, separators=(",", ":"))
            command.extend(["--attention-config", attention_config])

        for config_key in ("compilation_config", "structured_outputs_config"):
            config_value = raw_info.get(config_key)
            if config_value:
                if not isinstance(config_value, str):
                    config_value = json.dumps(config_value, separators=(",", ":"))
                command.extend([f"--{config_key.replace('_', '-')}", config_value])

        generation_config, generation_overrides_arg = model.generation_settings()
        command.extend(["--generation-config", generation_config])
        if generation_overrides_arg is not None:
            command.extend(["--override-generation-config", generation_overrides_arg])
        if raw_info.get("quantization"):
            command.extend(["--quantization", str(raw_info["quantization"])])

        if raw_info.get("load_format"):
            command.extend(["--load-format", str(raw_info["load_format"])])

        if raw_info.get("kv_cache_dtype"):
            command.extend(["--kv-cache-dtype", str(raw_info["kv_cache_dtype"])])

        if as_bool(raw_info.get("enable_auto_tool_choice", False)):
            command.append("--enable-auto-tool-choice")

        reasoning_config_value = raw_info.get("reasoning_config")
        reasoning_parser = raw_info.get("reasoning_parser")
        reasoning_config_arg = ""

        if isinstance(reasoning_config_value, str):
            try:
                reasoning_config_value = json.loads(reasoning_config_value)
            except json.JSONDecodeError:
                print("ERROR: model_info.reasoning_config must be valid JSON.")
                sys.exit(1)

        if isinstance(reasoning_config_value, dict):
            normalized_reasoning_config: dict[str, Any] = dict(
                cast(dict[str, Any], reasoning_config_value)
            )

            if (
                "enable_reasoning" in normalized_reasoning_config
                or "enable_thinking" in normalized_reasoning_config
            ):
                print(
                    "ERROR: model_info.reasoning_config no longer accepts "
                    "enable_reasoning/enable_thinking. "
                    "Use reasoning_parser, reasoning_start_str, and/or reasoning_end_str."
                )
                sys.exit(1)

            nested_parser = normalized_reasoning_config.pop("reasoning_parser", None)
            if reasoning_parser and nested_parser and reasoning_parser != nested_parser:
                print(
                    "ERROR: model_info.reasoning_parser conflicts with "
                    "model_info.reasoning_config.reasoning_parser."
                )
                sys.exit(1)
            reasoning_parser = reasoning_parser or nested_parser

            if normalized_reasoning_config:
                reasoning_config_arg = json.dumps(
                    normalized_reasoning_config,
                    separators=(",", ":"),
                )
        elif reasoning_config_value is not None:
            print(
                "ERROR: model_info.reasoning_config must be an object or JSON string, "
                "containing an object."
            )
            sys.exit(1)

        if reasoning_config_arg:
            command.extend(["--reasoning-config", reasoning_config_arg])

        if raw_info.get("tool_call_parser"):
            command.extend(["--tool-call-parser", str(raw_info["tool_call_parser"])])

        if reasoning_parser:
            command.extend(["--reasoning-parser", str(reasoning_parser)])

        speculative_config = raw_info.get("speculative_config")

        if speculative_config:
            if not isinstance(speculative_config, str):
                speculative_config = json.dumps(
                    speculative_config, separators=(",", ":")
                )
            command.extend(["--speculative-config", speculative_config])

        api_key = model.api_key or os.environ.get("LOCAL_VLLM_API_KEY", "")

        if api_key:
            command.extend(["--api-key", api_key])

        return command

    def _print_vllm_start_summary(
        self,
        model: ModelDeployment,
        model_dir: Path,
        port: int | None,
        runtime: dict[str, int | float | str | None],
        command: list[str],
    ) -> None:
        """Print a readable vLLM startup summary."""
        raw_info = model.model_info
        ipc_arg = docker_ipc_arg(raw_info.get("ipc"))
        ipc_mode = (
            f"{ipc_arg.split('=', 1)[1]} (configured)"
            if ipc_arg
            else "private (launcher default)"
        )

        def _option(key: str, *flags: str) -> str:
            value = raw_info.get(key)
            if value is None:
                if key == "trust_remote_code":
                    return "False (vLLM default; --trust-remote-code not passed)"
                return "not set (vLLM default)"
            if key in (
                "enforce_eager",
                "trust_remote_code",
                "enable_prefix_caching",
                "disable_flashinfer_autotune",
                "enable_chunked_prefill",
                "enable_auto_tool_choice",
            ):
                value = as_bool(value)
            if not any(flag in command for flag in flags):
                return f"{value} (configured; flag not passed, vLLM default applies)"
            return f"{value} (configured)"

        def _launcher_option(key: str, value: object) -> str:
            source = (
                "configured" if raw_info.get(key) is not None else "launcher default"
            )
            return f"{value} ({source})"

        privileged = raw_info.get("privileged")
        if privileged is None:
            privileged_display = "False (Docker default; --privileged not passed)"
        elif as_bool(privileged):
            privileged_display = "True (configured)"
        else:
            privileged_display = "False (configured; --privileged not passed)"

        print(f"=== Starting vLLM model: {model.name} ===")
        print(
            terminal_style(
                "WARNING: Existing containers retain their original settings; "
                "configuration changes require --start --recreate.",
                code="33",
            )
        )
        print(
            f"Docker image:             {raw_info.get('docker_image', self.config.vllm_docker_image)} "
            f"({'model override' if raw_info.get('docker_image') is not None else 'shared setting'})"
        )
        print(f"Container:                {vllm_container_name(model.name)}")
        print(f"Docker IPC mode:          {ipc_mode}")
        privileged_line = f"Docker privileged:         {privileged_display}"
        if as_bool(privileged):
            privileged_line = terminal_style(privileged_line, code="33")
        print(privileged_line)
        print(
            f"Rust frontend:             {_launcher_option('use_rust_frontend', as_bool(raw_info.get('use_rust_frontend', False)))}"
        )
        print(f"Model directory:           {model_dir}")
        print(f"Directory basename:        {model_dir.name}")
        print(f"Served model name:         {model.name}")
        print(f"License:                   {model.license}")
        print(f"Upstream:                  {model.upstream}")
        print(f"Socket:                    {vllm_socket_path(model.name)}")
        print(f"Context length:            {runtime['context_length']}")
        print(
            f"vLLM max model length:     {_launcher_option('max_model_len', raw_info.get('max_model_len') or runtime['context_length'])}"
        )
        print(f"Max input tokens:          {runtime['max_input_tokens']}")
        print(f"Max output tokens:         {runtime['max_output_tokens']}")
        print(f"GPU memory utilization:    {runtime['gpu_memory_utilization']}")
        timeout = raw_info.get("engine_ready_timeout_s")
        print(
            "Engine ready timeout:      "
            + (
                f"{timeout} seconds (configured)"
                if timeout is not None
                else "not set (vLLM default)"
            )
        )
        print(
            f"Tensor parallel size:      {_option('tensor_parallel_size', '--tensor-parallel-size')}"
        )
        print(
            f"Max num batched tokens:    {_option('max_num_batched_tokens', '--max-num-batched-tokens')}"
        )
        print(f"Max num seqs:              {_option('max_num_seqs', '--max-num-seqs')}")
        print(
            f"Data type:                 {_launcher_option('dtype', runtime['dtype'])}"
        )
        print(
            f"Enforce eager:             {_option('enforce_eager', '--enforce-eager')}"
        )
        remote_code_line = f"Trust remote code:         {_option('trust_remote_code', '--trust-remote-code')}"
        if as_bool(raw_info.get("trust_remote_code", False)):
            remote_code_line = terminal_style(remote_code_line, code="33")
        print(remote_code_line)
        print(
            f"Enable prefix caching:     {_option('enable_prefix_caching', '--enable-prefix-caching')}"
        )
        print(
            f"Disable FlashInfer autotune: {_option('disable_flashinfer_autotune', '--disable-flashinfer-autotune')}"
        )
        print(
            "Chunked prefill:           "
            f"{_option('enable_chunked_prefill', '--enable-chunked-prefill', '--no-enable-chunked-prefill')}"
        )
        print(
            f"Attention backend:         {_option('attention_backend', '--attention-backend')}"
        )
        print(
            f"Attention config:          {_option('attention_config', '--attention-config')}"
        )
        print(
            f"Compilation config:        {_option('compilation_config', '--compilation-config')}"
        )
        print(
            f"Structured outputs config: {_option('structured_outputs_config', '--structured-outputs-config')}"
        )
        generation_config, _ = model.generation_settings()
        print(
            f"Generation config:         {_launcher_option('generation_config', generation_config)}"
        )

        # Show sampling parameters
        override_gen_config = cast(
            dict[str, Any], raw_info.get("override_generation_config") or {}
        )
        litellm_params = model.litellm_params or {}
        sampling_info = format_sampling_parameters(override_gen_config, litellm_params)

        if sampling_info:
            print(f"Sampling parameters:       {', '.join(sampling_info)}")

        print(
            f"Auto tool choice:          {_option('enable_auto_tool_choice', '--enable-auto-tool-choice')}"
        )
        print(
            f"Reasoning config:          {_option('reasoning_config', '--reasoning-config')}"
        )
        print(
            f"Tool call parser:          {_option('tool_call_parser', '--tool-call-parser')}"
        )
        reasoning_parser = raw_info.get("reasoning_parser")
        if reasoning_parser is None and "--reasoning-parser" in command:
            parser = command[command.index("--reasoning-parser") + 1]
            reasoning_display = f"{parser} (configured in reasoning_config)"
        else:
            reasoning_display = _option("reasoning_parser", "--reasoning-parser")
        print(f"Reasoning parser:          {reasoning_display}")
        print(
            f"Speculative config:        {_option('speculative_config', '--speculative-config')}"
        )
        print(f"Quantization:              {_option('quantization', '--quantization')}")
        print(f"Load format:               {_option('load_format', '--load-format')}")
        print(
            f"KV cache dtype:            {_option('kv_cache_dtype', '--kv-cache-dtype')}"
        )
        print()
        print("Docker run command:")
        print("  " + shlex.join(redact_command(command)))

    def start_vllm(self, model: ModelDeployment, options: StartOptions) -> None:
        """Start a Dockerized vLLM backend.

        Handles checking for existing containers, reusing or recreating them,
        and building and executing the isolated Docker run command.

        Safety:
        - Checks for existing containers before creating new ones
        - Respects --recreate flag (explicit user intent required)
        - Default behavior: reuse existing containers (no data loss)
        - Checks the per-model socket before binding
        - Respects dry_run flag throughout
        """
        validate_model_info(model.name, model.model_info)
        if options.recreate and not model.allow_rebuild:
            if not model.rebuild_key_present:
                print(
                    f"ERROR: --recreate is blocked for model '{model.name}': "
                    "rebuild: true must be specified at the model entry level in config.yaml"
                )
            else:
                print(
                    f"ERROR: --recreate is blocked for model '{model.name}' "
                    "(set top-level rebuild: true in config.yaml to allow recreate)"
                )
            sys.exit(1)

        try:
            model_dir = self._find_model_dir(model, dry_run=options.dry_run)
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)
        container_name = vllm_container_name(model.name)
        try:
            command = self._build_vllm_command(
                model,
                model_dir,
                options.port,
                options.runtime,
                enable_log_requests=options.enable_log_requests,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)

        existing_state = self._docker_container_state(container_name)
        reuse_stopped_container = (
            existing_state is not None
            and existing_state != "running"
            and options.reuse_existing
            and not options.recreate
        )
        self._warn_model_security_settings(
            model,
            container_name,
            reuse=existing_state is not None and not options.recreate,
        )
        if existing_state is not None and not options.recreate:
            try:
                self._validate_socket_container(model, container_name)
                self._compare_reused_model_settings(model, container_name)
            except RuntimeError as exc:
                print(f"ERROR: {exc}")
                print(terminal_style("Review the configuration.", code="0;91"))
                print(terminal_style(RISK_RECREATE_WARNING, code="0;91"))
                sys.exit(1)

        validate_model_requirements(model.name, model.model_info)

        checks = self._model_preflight_checks(model)
        if existing_state != "running" or options.recreate:
            try:
                checks.check_image_available()
            except RuntimeError as exc:
                print(f"ERROR: {exc}")
                sys.exit(1)
            if checks.image not in self._startup_image_updates_checked:
                image_warning = checks.check_image_update()
                tag_warning = checks.check_newer_image_tags()
                self._startup_image_updates_checked.add(checks.image)
                if image_warning or tag_warning:
                    available = (
                        image_warning is not None
                        and "differs from the local image" in image_warning
                    ) or (tag_warning is not None and "Newer tags for " in tag_warning)
                    incomplete = (
                        image_warning is not None
                        and "differs from the local image" not in image_warning
                    ) or (
                        tag_warning is not None and "Newer tags for " not in tag_warning
                    )
                    message = (
                        "Newer images are available; compatibility is not verified."
                        if available
                        else "The image update check could not be completed."
                    )
                    if available and incomplete:
                        message += " Some update checks could not be completed."
                    print(
                        f"WARNING: Image update: {message} "
                        f"Run {program_name()} --check-config for details."
                    )

        if existing_state is not None:
            print()
            print("=== Existing container found ===")
            print(f"Container: {container_name}")
            print(f"State:     {existing_state}")
            print()

            if not options.recreate:
                try:
                    self.request_logging.validate(
                        container_name, existing_state, options.enable_log_requests
                    )
                except RuntimeError as exc:
                    print(f"ERROR: {exc}")
                    sys.exit(1)

            if options.recreate:
                print("--recreate was supplied.")

                if existing_state == "running":
                    self._docker_stop_container(container_name, dry_run=options.dry_run)

                self._docker_remove_container(container_name, dry_run=options.dry_run)

            elif existing_state == "running":
                print(f"Container already running: {container_name}")
                print("No duplicate vLLM instance will be started.")
                self._print_container_reuse_notice(
                    container_name, model.name, options.port
                )
                return

            elif options.reuse_existing:
                print(f"Container exists but is not running: {container_name}")
                print("Reusing it by starting the existing container.")

            else:
                print(
                    f"ERROR: Container already exists but is not running: {container_name}"
                )
                print(f"Use --recreate or docker start {container_name}")
                sys.exit(1)

        gpu_memory_utilization = options.runtime.get("gpu_memory_utilization")
        if not isinstance(gpu_memory_utilization, (int, float)):
            print("ERROR: Missing valid GPU memory utilization for preflight.")
            sys.exit(1)
        if options.memory_capacity_only:
            self.preflight_checks.check_gpu_memory(
                [model.name],
                gpu_memory_utilization,
                dry_run=options.dry_run,
                capacity_only=True,
            )
        else:
            self.preflight_checks.check_gpu_memory(
                [model.name], gpu_memory_utilization, dry_run=options.dry_run
            )
        checks.check_nvidia_driver(dry_run=options.dry_run)
        if not options.dry_run:
            try:
                prepare_model_socket(vllm_socket_path(model.name))
            except (OSError, ValueError) as exc:
                print(f"ERROR: Cannot prepare socket for {model.name}: {exc}")
                sys.exit(1)
        if reuse_stopped_container:
            try:
                self.request_logging.set_mode(
                    container_name,
                    options.enable_log_requests,
                    dry_run=options.dry_run,
                )
            except RuntimeError as exc:
                print(f"ERROR: {exc}")
                sys.exit(1)
            self._docker_start_container(container_name, dry_run=options.dry_run)
            self._print_container_reuse_notice(container_name, model.name, options.port)
            return

        self._print_vllm_start_summary(
            model, model_dir, options.port, options.runtime, command
        )

        if not options.dry_run:
            # docker run -d is bounded: wait for container creation, not model loading.
            result = run_command(command)
            if result.returncode != 0:
                print(f"ERROR: Docker launch failed for {container_name}")
                print(result.stderr.strip())
                sys.exit(result.returncode)
            print(result.stdout.strip())

    def stop_vllm(self, model_name: str, *, dry_run: bool = False) -> None:
        """Stop running vLLM containers for one model.

        Safety:
        - Only stops the configured model's socket container
        - Does not remove containers (can be restarted)
        - Respects dry_run flag
        """
        containers = self._find_running_vllm_containers(model_name)

        if not containers:
            print(f"No running vLLM containers found for model: {model_name}")
            return

        print(f"\n=== Stopping vLLM model: {model_name} ===")

        for container in containers:
            print(f"  {container}")

        if dry_run:
            print("\nDry run only. No containers stopped.")
            return

        result = run_command(["docker", "stop"] + containers, capture=True)

        if result.returncode != 0:
            print("ERROR: Failed to stop container(s)")
            print(result.stderr.strip())
            sys.exit(1)

        print("\nStopped:")
        print(result.stdout.strip())
        self._wait_for_stop(
            f"vLLM model {model_name}",
            partial(self._find_running_vllm_containers, model_name),
        )

    def stop_all_vllm(self, *, dry_run: bool = False) -> None:
        """Stop all running vLLM containers for configured models.

        Safety:
        - Only affects containers for models in configuration
        - Does not stop unrelated Docker containers
        - Respects dry_run flag
        """
        containers: list[str] = []

        for model_name in self.models:
            containers.extend(self._find_running_vllm_containers(model_name))

        unique = sorted(set(containers))

        if not unique:
            print("No running vLLM containers found for configured models.")
            return

        print("\n=== Stopping all configured vLLM containers ===")

        for container in unique:
            print(f"  {container}")

        if dry_run:
            print("\nDry run only. No containers stopped.")
            return

        result = run_command(["docker", "stop"] + unique, capture=True)

        if result.returncode != 0:
            print("ERROR: Failed to stop container(s)")
            print(result.stderr.strip())
            sys.exit(1)

        print("\nStopped:")
        print(result.stdout.strip())
        self._wait_for_stop(
            "all configured vLLM models",
            lambda: [
                container
                for model_name in self.models
                for container in self._find_running_vllm_containers(model_name)
            ],
        )

    # ------------------------------------------------------------------
    # LiteLLM lifecycle
    # ------------------------------------------------------------------

    def _litellm_ingress_state(self) -> str | None:
        """Inspect the installation's transient listener, rejecting collisions."""
        unit = litellm_ingress_unit()
        try:
            result = run_command(
                [
                    "systemctl",
                    "--user",
                    "--no-ask-password",
                    "show",
                    unit,
                    "--property=LoadState,ActiveState,Description,Transient",
                    "--no-pager",
                ],
                capture=True,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Cannot inspect LiteLLM ingress service {unit}: {exc}"
            ) from exc
        if result.returncode:
            raise RuntimeError(
                f"Cannot inspect LiteLLM ingress service {unit}: {result.stderr.strip()}"
            )
        fields: dict[str, str] = {}
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            if not separator or key in fields:
                raise RuntimeError(f"Invalid service inspection response for {unit}")
            fields[key] = value
        if fields.get("LoadState") == "not-found":
            return None
        description = f"HLS LiteLLM ingress {litellm_container_identity()}"
        state = fields.get("ActiveState")
        if (
            fields.get("LoadState") != "loaded"
            or fields.get("Transient") != "yes"
            or fields.get("Description") != description
            or state not in (
                "active",
                "inactive",
                "failed",
                "activating",
                "deactivating",
                "reloading",
            )
        ):
            raise RuntimeError(f"Refusing to manage unrecognized ingress service {unit}")
        return state

    def _start_litellm_ingress(self, socket_path: Path) -> None:
        """Start the host listener and wait until it has bound its address."""
        unit = litellm_ingress_unit()
        if self._litellm_ingress_state() is not None:
            raise RuntimeError(f"LiteLLM ingress service already exists: {unit}")
        command = [
            "systemd-run",
            "--user",
            "--no-ask-password",
            f"--unit={unit}",
            f"--description=HLS LiteLLM ingress {litellm_container_identity()}",
            "--service-type=notify",
            "--property=NotifyAccess=main",
            "--property=TimeoutStartSec=30",
            "--collect",
            "--",
            sys.executable,
            str(Path(__file__).resolve().with_name("hls_proxy_ingress.py")),
            "--host",
            self.config.litellm_bind_host,
            "--port",
            str(self.config.litellm_port),
            "--socket",
            str(socket_path),
        ]
        try:
            result = run_command(command, capture=True)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot start LiteLLM ingress service {unit}: {exc}"
            ) from exc
        if result.returncode:
            raise RuntimeError(
                f"Cannot start LiteLLM ingress service {unit}: {result.stderr.strip()}"
            )
        if self._litellm_ingress_state() != "active":
            raise RuntimeError(f"LiteLLM ingress service did not remain active: {unit}")

    def _stop_litellm_ingress(self, *, dry_run: bool) -> None:
        """Stop the verified listener even if its LiteLLM container is absent."""
        try:
            state = self._litellm_ingress_state()
            if state is None or state in ("inactive", "failed"):
                return
            unit = litellm_ingress_unit()
            print(f"Stopping LiteLLM ingress service: {unit}")
            if dry_run:
                print("Dry run only. LiteLLM ingress was not stopped.")
                return
            result = run_command(
                ["systemctl", "--user", "--no-ask-password", "stop", unit],
                capture=True,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Cannot stop LiteLLM ingress service {unit}: {result.stderr.strip()}"
                )
            state = self._litellm_ingress_state()
            if state not in (None, "inactive", "failed"):
                raise RuntimeError(f"LiteLLM ingress service is still {state}: {unit}")
        except (RuntimeError, OSError) as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)

    def _proxy_configuration(self) -> tuple[str, list[str], str]:
        """Build the container configuration and identify referenced environment keys."""
        try:
            data = yaml.safe_load(Path(self.config.litellm_config).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise RuntimeError(f"Cannot read LiteLLM configuration: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("model_list"), list):
            raise RuntimeError("LiteLLM configuration must contain a model_list")
        settings = data.setdefault("litellm_settings", {})
        if not isinstance(settings, dict):
            raise RuntimeError("litellm_settings must be a mapping")
        callbacks = settings.get("callbacks", [])
        if isinstance(callbacks, str):
            callbacks = [callbacks]
        if not isinstance(callbacks, list) or not all(isinstance(item, str) for item in callbacks):
            raise RuntimeError("litellm_settings.callbacks must be a string or list of strings")
        callback = "hls_litellm_socket.socket_handler"
        if callback not in callbacks:
            callbacks.append(callback)
        settings["callbacks"] = callbacks
        general = data.get("general_settings")
        if not isinstance(general, dict) or not isinstance(general.get("master_key"), str):
            raise RuntimeError("LiteLLM general_settings.master_key is required")
        master_key = resolve_env_value(general["master_key"])
        if not master_key or master_key == "sk-change-me":
            raise RuntimeError("Configure a non-placeholder LiteLLM master key")

        keys: set[str] = set()

        def collect(value: object) -> None:
            if isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)
            elif isinstance(value, str) and value.startswith("os.environ/"):
                name = value.removeprefix("os.environ/")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    raise RuntimeError(f"Invalid environment reference: {value!r}")
                if not os.environ.get(name):
                    raise RuntimeError(f"Missing LiteLLM environment variable: {name}")
                keys.add(name)

        collect(data)
        text = yaml.safe_dump(data, sort_keys=False)
        identity = hashlib.sha256()
        identity.update(text.encode("utf-8"))
        identity.update(self.config.litellm_docker_image.encode("utf-8"))
        identity.update(
            f"{self.config.litellm_bind_host}:{self.config.litellm_port}".encode("utf-8")
        )
        for key in sorted(keys):
            identity.update(key.encode("utf-8") + b"\0" + os.environ[key].encode("utf-8") + b"\0")
        for module in ("hls_litellm_socket.py", "hls_unix_sockets.py"):
            identity.update(Path(__file__).resolve().with_name(module).read_bytes())
        return text, sorted(keys), identity.hexdigest()

    def _validate_proxy_container(self, container_id: str, fingerprint: str) -> None:
        """Verify the immutable configuration and isolation before reuse."""
        result = run_command(["docker", "inspect", "-f", "{{json .}}", container_id], capture=True)
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Docker inspect failed")
            data = json.loads(result.stdout)
            host = data["HostConfig"]
            config = data["Config"]
            mounts = data["Mounts"]
            root = INSTALLED_BASE / "sockets"
            expected = {
                (str(root), "/s", False),
                (str(root / "proxy"), "/s/proxy", True),
                (str(INSTALLED_BASE / "config" / ".litellm-runtime.yaml"), "/plugin/config.yaml", False),
                (str(Path(__file__).resolve().with_name("hls_litellm_socket.py")), "/plugin/hls_litellm_socket.py", False),
                (str(Path(__file__).resolve().with_name("hls_unix_sockets.py")), "/plugin/hls_unix_sockets.py", False),
            }
            actual = {(m["Source"], m["Destination"], m["RW"]) for m in mounts if m["Type"] == "bind"}
            if (
                config["Labels"].get(LITELLM_CONFIG_LABEL) != fingerprint
                or config["Image"] != self.config.litellm_docker_image
                or config["User"] != f"{os.getuid()}:{os.getgid()}"
                or config["Entrypoint"] != ["/app/.venv/bin/uvicorn"]
                or config["Cmd"] != [
                    "litellm.proxy.proxy_server:app", "--uds", "/s/proxy/model.sock"
                ]
                or host["NetworkMode"] != "none"
                or host["Privileged"] is not False
                or host["ReadonlyRootfs"] is not True
                or "ALL" not in host["CapDrop"]
                or bool(host.get("CapAdd"))
                or "no-new-privileges" not in host["SecurityOpt"]
                or bool(host.get("PortBindings"))
                or host.get("IpcMode") not in ("private", "none")
                or host.get("PidMode") not in ("", "private")
                or bool(host.get("Devices"))
                or bool(host.get("DeviceRequests"))
                or set(data["NetworkSettings"]["Networks"]) - {"none"}
                or len(mounts) != len(expected)
                or actual != expected
            ):
                raise ValueError("configuration or isolation differs")
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Cannot reuse LiteLLM container: {exc}; use --start --recreate"
            ) from exc

    def _plan_litellm_start(
        self, *, recreate: bool
    ) -> tuple[str, list[str], str, tuple[str, str] | None]:
        """Check proxy configuration before any batch services are changed."""
        ipaddress.ip_address(self.config.litellm_bind_host)
        if not 1 <= self.config.litellm_port <= 65535:
            raise ValueError("LITELLM_PORT must be between 1 and 65535")
        text, env_keys, fingerprint = self._proxy_configuration()
        image = self.config.litellm_docker_image
        if not image:
            raise RuntimeError("LITELLM_DOCKER_IMAGE is required")
        PreflightChecks(image, run_command).check_image_available()
        proxy = self._managed_litellm_container()
        if proxy and not recreate:
            self._validate_proxy_container(proxy[0], fingerprint)
            config_path = INSTALLED_BASE / "config" / ".litellm-runtime.yaml"
            if config_path.is_symlink() or config_path.read_text(encoding="utf-8") != text:
                raise RuntimeError("Proxy runtime configuration changed; use --start --recreate")
        validate_socket_root(INSTALLED_BASE / "sockets")
        self._litellm_ingress_state()
        return text, env_keys, fingerprint, proxy

    def _wait_for_litellm_socket(
        self, container_id: str, socket_path: Path, *, timeout: float
    ) -> None:
        deadline = time.monotonic() + timeout
        while True:
            state = self._docker_container_state(container_id)
            if state != "running":
                raise RuntimeError(f"LiteLLM container is {state or 'unavailable'}")
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(1)
                    probe.connect(str(socket_path))
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("LiteLLM Unix socket did not become ready")
                time.sleep(0.25)

    def start_litellm(
        self, *, dry_run: bool = False, follow_log: bool = False,
        recreate: bool = False, timeout: float = 900,
    ) -> None:
        """Start the isolated proxy and its host ingress listener."""
        started_container: str | None = None
        try:
            text, env_keys, fingerprint, proxy = self._plan_litellm_start(
                recreate=recreate
            )
            image = self.config.litellm_docker_image
            root = INSTALLED_BASE / "sockets"
            socket_path = litellm_socket_path()
            print(f"LiteLLM container: {litellm_container_name()}")
            print(f"Host ingress: {self.config.litellm_bind_host}:{self.config.litellm_port}")
            print(f"Socket: {socket_path}")
            print("WARNING: Host ingress relies on UFW; verify its rules before allowing clients.")
            if dry_run:
                print("Dry run only. LiteLLM and ingress were not started.")
                return
            if proxy and recreate:
                self.stop_litellm()
                result = run_command(["docker", "rm", proxy[0]], capture=True)
                if result.returncode:
                    raise RuntimeError(f"Cannot remove LiteLLM container: {result.stderr.strip()}")
                proxy = None
            active_container_id = proxy[0] if proxy else None
            if proxy and proxy[1] == "running":
                self._wait_for_litellm_socket(proxy[0], socket_path, timeout=timeout)
                ingress_state = self._litellm_ingress_state()
                if ingress_state is None:
                    self._start_litellm_ingress(socket_path)
                elif ingress_state != "active":
                    raise RuntimeError("Existing LiteLLM ingress is not active")
                print("LiteLLM container is already running.")
            else:
                self._stop_litellm_ingress(dry_run=False)
                prepare_model_socket(socket_path)
                if proxy:
                    result = run_command(["docker", "start", proxy[0]], capture=True)
                else:
                    config_path = INSTALLED_BASE / "config" / ".litellm-runtime.yaml"
                    directory = open_directory_no_symlinks(config_path.parent)
                    os.close(directory)
                    generated = tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=config_path.parent, delete=False
                    )
                    temporary_path = Path(generated.name)
                    try:
                        with generated:
                            generated.write(text)
                        os.replace(temporary_path, config_path)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                    command = [
                        "docker", "run", "-d", "--pull=never", "--name", litellm_container_name(),
                        "--label", f"{LITELLM_CONTAINER_LABEL}={litellm_container_identity()}",
                        "--label", f"{LITELLM_CONFIG_LABEL}={fingerprint}",
                        "--network=none", "--user", f"{os.getuid()}:{os.getgid()}",
                        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
                        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", "--pids-limit", "128",
                        "--log-driver=json-file", "--log-opt=max-size=10m", "--log-opt=max-file=3",
                        "--mount", f"type=bind,src={root},dst=/s,readonly",
                        "--mount", f"type=bind,src={socket_path.parent},dst=/s/proxy",
                        "--mount", f"type=bind,src={config_path},dst=/plugin/config.yaml,readonly",
                    ]
                    for module in ("hls_litellm_socket.py", "hls_unix_sockets.py"):
                        source = Path(__file__).resolve().with_name(module)
                        command.extend(["--mount", f"type=bind,src={source},dst=/plugin/{module},readonly"])
                    for env in env_keys:
                        command.extend(["--env", env])
                    for env in (
                        "PYTHONPATH=/plugin", "HOME=/tmp", "HLS_PROXY_CONFIG=/plugin/config.yaml",
                        "HLS_PROXY_SOCKET_ROOT=/s", "CONFIG_FILE_PATH=/plugin/config.yaml",
                        "LITELLM_LOCAL_MODEL_COST_MAP=True",
                    ):
                        command.extend(["--env", env])
                    command.extend([
                        "--entrypoint", "/app/.venv/bin/uvicorn", image,
                        "litellm.proxy.proxy_server:app", "--uds", "/s/proxy/model.sock",
                    ])
                    result = run_command(command, capture=True)
                if result.returncode:
                    raise RuntimeError(f"Cannot start LiteLLM container: {result.stderr.strip()}")
                container_id = result.stdout.strip()
                if not re.fullmatch(r"[0-9a-f]{64}", container_id):
                    raise RuntimeError("Docker returned an invalid LiteLLM container ID")
                active_container_id = container_id
                started_container = container_id
                self._wait_for_litellm_socket(container_id, socket_path, timeout=timeout)
                self._start_litellm_ingress(socket_path)
                started_container = None
                print("LiteLLM and host ingress started.")
            log_path = (
                self._docker_container_log_path(active_container_id)
                if active_container_id is not None
                else None
            )
            print(f"Log file: {log_path or '(not available)'}")
            if follow_log:
                self.show_litellm_logs(tail="100", follow=True, show_log_path=False)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"ERROR: Cannot start LiteLLM: {exc}")
            if started_container is not None:
                try:
                    self._stop_litellm_ingress(dry_run=False)
                except SystemExit:
                    print("ERROR: Could not verify ingress shutdown after startup failure.")
                result = run_command(["docker", "stop", started_container], capture=True)
                if result.returncode:
                    print(f"ERROR: Could not stop failed LiteLLM container: {result.stderr.strip()}")
            sys.exit(1)

    def _find_litellm_pids(self) -> list[str]:
        """Find LiteLLM process IDs.

        Matches only real LiteLLM CLI processes for this LITELLM_CONFIG.

        Uses ``pgrep -fa`` so we can inspect the full argv for each candidate.
        This avoids false positives from wrapper tools (for example log viewers
        or shell commands) that merely contain "litellm" in their command line.
        """
        pids: list[str] = []
        target_config = os.path.normpath(self.config.litellm_config)
        result = run_command(["pgrep", "-fa", "litellm"], capture=True)

        if result.returncode not in (0, 1):
            print("ERROR: Failed to query LiteLLM processes")
            print(result.stderr.strip())
            sys.exit(1)

        def _extract_config(argv: list[str]) -> str | None:
            """Return the --config value from argv, if present."""
            for index, token in enumerate(argv):
                if token == "--config" and index + 1 < len(argv):
                    return argv[index + 1]
                if token.startswith("--config="):
                    return token.split("=", 1)[1]
            return None

        def _is_litellm_argv(argv: list[str]) -> bool:
            """Return True only for direct LiteLLM CLI process argv forms."""
            if not argv:
                return False

            executable = Path(argv[0]).name

            if executable == "litellm":
                return True

            if executable.startswith("python"):
                if len(argv) > 1 and Path(argv[1]).name == "litellm":
                    return True

                for index, token in enumerate(argv):
                    if token == "-m" and index + 1 < len(argv):
                        module_name = argv[index + 1]
                        if module_name == "litellm" or module_name.startswith(
                            "litellm."
                        ):
                            return True

            return False

        for line in result.stdout.splitlines():
            pid_and_cmd = line.strip().split(maxsplit=1)

            if len(pid_and_cmd) != 2:
                continue

            pid = pid_and_cmd[0]

            if not pid.isdigit():
                continue

            try:
                argv = shlex.split(pid_and_cmd[1])
            except ValueError:
                continue

            if not _is_litellm_argv(argv):
                continue

            config_value = _extract_config(argv)

            if config_value is None:
                continue

            if os.path.normpath(config_value) != target_config:
                continue

            pids.append(pid)

        return sorted(set(pids))

    def stop_litellm(self, *, dry_run: bool = False) -> None:
        """Stop this installation's listener and verified LiteLLM container."""
        self._stop_litellm_ingress(dry_run=dry_run)
        proxy = self._managed_litellm_container()
        if proxy is None or proxy[1] not in ("running", "restarting", "paused"):
            print("No running managed LiteLLM container found.")
            return
        container_id = proxy[0]
        print(f"\n=== Stopping LiteLLM: {litellm_container_name()} ({container_id[:12]}) ===")
        if dry_run:
            print("Dry run only. LiteLLM was not stopped.")
            return
        result = run_command(["docker", "stop", container_id], capture=True)
        if result.returncode != 0:
            print("ERROR: Failed to stop LiteLLM container")
            print(result.stderr.strip())
            sys.exit(1)
        def remaining() -> list[str]:
            inspected = run_command(
                ["docker", "inspect", "-f", "{{.State.Status}}", container_id],
                capture=True,
            )
            if inspected.returncode:
                print(f"ERROR: Cannot verify LiteLLM container state: {inspected.stderr.strip()}")
                sys.exit(1)
            state = inspected.stdout.strip()
            if state not in ("created", "running", "paused", "restarting", "removing", "exited", "dead"):
                print(f"ERROR: Unexpected LiteLLM container state: {state!r}")
                sys.exit(1)
            return [container_id] if state in ("running", "restarting", "paused") else []

        self._wait_for_stop(
            "LiteLLM",
            remaining,
        )

    def _start_litellm_for_batch(
        self, *, dry_run: bool, recreate: bool, timeout: float = 900
    ) -> None:
        """Start the proxy as part of a batch."""
        self.start_litellm(dry_run=dry_run, recreate=recreate, timeout=timeout)

    # ------------------------------------------------------------------
    # CLI handlers
    # ------------------------------------------------------------------

    def _resolve_runtime_settings(
        self,
        model: ModelDeployment,
    ) -> dict[str, int | float | str | None]:
        """Read and validate vLLM runtime settings from config.yaml."""
        context_length = model.context_length
        max_input_tokens = model.max_input_tokens
        max_output_tokens = model.max_output_tokens
        gpu_memory_utilization = model.gpu_memory_utilization
        max_num_seqs = model.max_num_seqs
        dtype = model.dtype

        if context_length < 1:
            print("ERROR: context_length must be >= 1")
            sys.exit(1)

        if max_input_tokens < 1:
            print("ERROR: max_input_tokens must be >= 1")
            sys.exit(1)

        if max_output_tokens < 1:
            print("ERROR: max_output_tokens must be >= 1")
            sys.exit(1)

        if max_input_tokens + max_output_tokens > context_length:
            print("ERROR: max_input_tokens + max_output_tokens exceeds context_length")
            print(f"  max_input_tokens:  {max_input_tokens}")
            print(f"  max_output_tokens: {max_output_tokens}")
            print(f"  context_length:    {context_length}")
            sys.exit(1)

        if gpu_memory_utilization <= 0 or gpu_memory_utilization > 1:
            print("ERROR: gpu_memory_utilization must be > 0 and <= 1")
            sys.exit(1)

        if max_num_seqs is not None and max_num_seqs < 1:
            print("ERROR: max_num_seqs must be >= 1")
            sys.exit(1)

        return {
            "context_length": context_length,
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "dtype": dtype,
        }

    def handle_logs(self, args: argparse.Namespace) -> bool:
        """Handle log-related commands. Return True if handled."""
        if not args.show_log and not args.show_log_path and not args.clean_log:
            return False

        # If --start is specified with --show-log, let run() handle it after starting
        if args.start and args.show_log:
            return False

        if not args.model:
            print(
                "ERROR: --show-log/--show-log-path/--clean-log requires MODEL_NAME or all"
            )
            sys.exit(1)

        target = args.model.lower()

        if target in LITELLM_TARGETS:
            if args.clean_log:
                self.clean_litellm_logs(dry_run=args.dry_run)
                return True

            if args.show_log_path:
                self.show_litellm_log_path()
                return True

            self.show_litellm_logs(
                tail=args.tail, follow=args.follow, show_log_path=False
            )
            return True

        if target == "all":
            if args.clean_log:
                self.clean_all_logs(dry_run=args.dry_run)
                return True

            if args.show_log_path or args.show_log:
                self.show_all_log_paths()
                return True

        if args.clean_log:
            self.clean_vllm_logs(target, dry_run=args.dry_run)
            return True

        if args.show_log_path:
            self.show_vllm_log_paths(target)
            return True

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        if not self._find_all_vllm_containers(resolved):
            print(f"No container found for model '{target}'.")
            print()
            print("Start the model first:")
            print(f"  {program_name()} {target} --start")
            print()
            print("Or start and show logs:")
            print(f"  {program_name()} {target} --start --show-log")
            sys.exit(1)

        self.show_vllm_logs(
            resolved, tail=args.tail, follow=args.follow, show_log_path=False
        )
        return True

    def handle_ps(self, args: argparse.Namespace) -> bool:
        """Handle container status display. Return True if handled."""
        if not args.ps:
            return False

        if not args.model:
            print("ERROR: --ps requires MODEL_NAME or all")
            sys.exit(1)

        target = args.model.lower()

        if target == "all":
            self.show_all_container_status()
            return True
        if target in LITELLM_TARGETS:
            proxy = self._managed_litellm_container()
            print("\n=== LiteLLM Status ===\n")
            print(f"LiteLLM: {proxy[1] if proxy else 'not created'}")
            if proxy:
                print(f"  Container: {litellm_container_name()} ({proxy[0][:12]})")
            return True

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        self.show_container_status(resolved)
        return True

    def handle_stop(self, args: argparse.Namespace) -> bool:
        """Handle stop commands. Return True if handled."""
        if not args.stop:
            return False

        if not args.model:
            print("ERROR: --stop requires MODEL_NAME, all, litellm")
            sys.exit(1)

        target = args.model.lower()

        if target == "all":
            self.stop_litellm(dry_run=args.dry_run)
            self.stop_all_vllm(dry_run=args.dry_run)
            return True

        if target in LITELLM_TARGETS:
            self.stop_litellm(dry_run=args.dry_run)
            return True

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        self.stop_vllm(resolved, dry_run=args.dry_run)
        return True

    def _select_models(self, args: argparse.Namespace) -> list[str]:
        """Resolve the entire selection before any lifecycle or log operation."""
        names = getattr(args, "models", None) or ([args.model] if args.model else [])

        def _resolve_target(name: str) -> str | None:
            if name.lower() in LITELLM_TARGETS:
                return "litellm"
            return self._resolve_model_name(name)

        return select_models(
            names,
            getattr(args, "group", None),
            self.model_groups,
            _resolve_target,
            ("all",),
        )

    @staticmethod
    def _request_logging_enabled(args: argparse.Namespace) -> bool:
        return getattr(args, "enable_log_requests", False)

    def _batch_start_plan(
        self,
        args: argparse.Namespace,
        selected: list[ModelDeployment],
    ) -> list[tuple[ModelDeployment, StartOptions, BackendHandle]]:
        """Validate every model before starting or recreating any containers."""
        if not selected:
            return []
        plan: list[tuple[ModelDeployment, StartOptions, BackendHandle]] = []
        models_to_start: list[ModelDeployment] = []
        recreating_running_model = False
        sockets: set[Path] = set()
        enable_log_requests = self._request_logging_enabled(args)
        for model in selected:
            runtime = self._resolve_runtime_settings(model)
            port = None
            socket_path = vllm_socket_path(model.name)
            if socket_path in sockets:
                raise ValueError(f"Duplicate backend socket for {model.name}")
            sockets.add(socket_path)
            if args.recreate and not model.allow_rebuild:
                raise ValueError(
                    f"--recreate requires top-level rebuild: true for {model.name}"
                )
            model_dir = self._find_model_dir(model, dry_run=args.dry_run)
            self._build_vllm_command(
                model,
                model_dir,
                port,
                runtime,
                enable_log_requests=enable_log_requests,
            )
            container = vllm_container_name(model.name)
            state = self._docker_container_state(container)
            if state != "running" or args.recreate:
                self._model_preflight_checks(model).check_image_available()
            if state is not None and not args.recreate:
                self._validate_socket_container(model, container)
                self.request_logging.validate(container, state, enable_log_requests)
            if (
                state is not None
                and state != "running"
                and args.no_reuse_existing
                and not args.recreate
            ):
                raise ValueError(
                    f"{container} already exists; use --recreate or allow reuse"
                )
            if args.recreate and state == "running":
                recreating_running_model = True
            elif state != "running":
                models_to_start.append(model)
            options = StartOptions(
                port=port,
                runtime=runtime,
                dry_run=args.dry_run,
                reuse_existing=not args.no_reuse_existing,
                recreate=args.recreate,
                enable_log_requests=enable_log_requests,
            )
            plan.append(
                (
                    model,
                    options,
                    BackendHandle(container, socket_path=str(socket_path)),
                )
            )
        total = sum(model.gpu_memory_utilization for model in selected)
        print(f"Selected GPU memory fractions: {total:.2f} (not a guarantee of fit).")
        if total > 1:
            print("WARNING: Combined configured GPU memory fractions exceed 1.0.")
        if (
            len(models_to_start) > 1
            and not recreating_running_model
            and not args.recreate
        ):
            self.preflight_checks.check_gpu_memory(
                [model.name for model in models_to_start],
                sum(model.gpu_memory_utilization for model in models_to_start),
                dry_run=args.dry_run,
            )
        return plan

    def _run_batch(self, args: argparse.Namespace) -> None:
        """Dispatch validated model selections without recursively invoking the CLI."""
        try:
            selected = self._select_models(args)
            selected_models = [
                self.models[name] for name in selected if name != "litellm"
            ]
            if args.enable_log_requests and not selected_models:
                raise ValueError(
                    "--enable-log-requests requires at least one vLLM backend"
                )
            if args.disable_log_requests and not selected_models:
                raise ValueError(
                    "--disable-log-requests requires at least one vLLM backend"
                )
            if args.recreate and not args.start:
                raise ValueError(
                    "--recreate requires --start; use --start --recreate "
                    "to recreate the selected model containers"
                )
            actions = sum(
                bool(getattr(args, key))
                for key in (
                    "start",
                    "stop",
                    "ps",
                    "show_log_path",
                    "clean_log",
                )
            )
            if actions == 0 and args.show_log:
                actions = 1
            if actions != 1 or (
                args.show_log
                and not args.start
                and (args.stop or args.ps or args.show_log_path or args.clean_log)
            ):
                raise ValueError(
                    "Select exactly one batch action: --start, --start --recreate, "
                    "--stop, --ps, --show-log, --show-log-path, or --clean-log"
                )
            if args.follow:
                raise ValueError(
                    "Batch commands cannot follow logs indefinitely; startup logs end "
                    "at readiness. Use MODEL --stream-log separately."
                )
            if not args.start and (
                args.quiet or args.startup_logs or args.wait_for_startup
            ):
                raise ValueError(
                    "--quiet, --startup-logs and --startup-timeout require --start"
                )
            if args.start:
                for model in selected_models:
                    errors = required_setting_errors(model.name, model.model_info)
                    if errors:
                        for selected_model in selected_models:
                            container = vllm_container_name(selected_model.name)
                            self._warn_model_security_settings(
                                selected_model, container, reuse=False
                            )
                        raise ValueError(errors[0])
            if args.start and "litellm" in selected:
                self._plan_litellm_start(recreate=args.recreate)
            plan = self._batch_start_plan(args, selected_models) if args.start else []
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)
        if not args.start:
            for target in selected:
                if target == "litellm":
                    label = "LiteLLM"
                else:
                    model = self.models[target]
                    label = f"{model.alias or model.name} ({model.name})"
                print(f"\n=== {label} ===")
                per_model = copy.copy(args)
                per_model.model = target
                if args.stop:
                    self.handle_stop(per_model)
                elif args.ps:
                    self.handle_ps(per_model)
                else:
                    self.handle_logs(per_model)
            return
        model_jobs = {
            model.name: (model, options, backend) for model, options, backend in plan
        }
        if args.recreate and selected_models:
            running_containers = [
                container
                for model in selected_models
                for container in self._find_running_vllm_containers(model.name)
            ]
            print("\n=== Stopping selected backends before recreation ===")
            for container in running_containers:
                self._docker_stop_container(container, dry_run=args.dry_run)
            capacity_only = args.dry_run and bool(running_containers)
            memory_kwargs = {"capacity_only": True} if capacity_only else {}
            self.preflight_checks.check_gpu_memory(
                [model.name for model in selected_models],
                sum(model.gpu_memory_utilization for model in selected_models),
                dry_run=args.dry_run,
                **memory_kwargs,
            )
            if capacity_only:
                model_jobs = {
                    name: (model, replace(options, memory_capacity_only=True), backend)
                    for name, (model, options, backend) in model_jobs.items()
                }
        jobs: list[StartupJob] = []
        for target in selected:
            if target == "litellm":
                jobs.append(
                    StartupJob(
                        name="litellm",
                        label="LiteLLM",
                        port=None,
                        backend=None,
                        launch=partial(
                            self._start_litellm_for_batch,
                            dry_run=args.dry_run,
                            recreate=args.recreate,
                            timeout=args.startup_timeout,
                        ),
                        reused=False,
                        secrets=(),
                        monitor=False,
                        mode="proxy",
                    )
                )
                continue
            model, options, backend = model_jobs[target]
            jobs.append(
                StartupJob(
                    name=model.name,
                    label=model.alias or model.name,
                    port=options.port,
                    backend=backend,
                    launch=partial(self.start_vllm, model, options),
                    reused=not args.recreate
                    and self._docker_container_state(backend.container) == "running",
                    secrets=(model.api_key, os.environ.get("LOCAL_VLLM_API_KEY", "")),
                    mode=model.display_mode(),
                )
            )
        exit_code = run_startup(
            jobs,
            timeout=args.startup_timeout,
            quiet=args.quiet,
            dry_run=args.dry_run,
            program=program_name(),
            format_line=_format_log_line,
            diagnose=self._show_startup_failure_logs,
            show_connections=partial(
                self.show_running_model_connections,
                [model.name for model in selected_models],
            ),
        )
        if exit_code:
            sys.exit(exit_code)
        if not args.dry_run and selected:
            if args.group is not None or len(args.models) > 1:
                print(
                    "\nTo keep following logs after group/batch startup, "
                    "run a separate command for the model you want:"
                )
            else:
                print("\nTo keep following this model's logs, run:")
            for category, members in group_startup_jobs(jobs).items():
                print("\n" + terminal_style(category, accent=True))
                for job in members:
                    label = "litellm" if job.name == "litellm" else job.label
                    print(f"  {program_name()} {shlex.quote(label)} --stream-log")

    def _show_startup_failure_logs(self, job: StartupJob) -> None:
        """Show diagnostics only if Docker created a container for this launch."""
        if job.backend is None:
            self.show_litellm_logs(tail="100", follow=False, show_log_path=False)
            return
        if self._docker_container_state(job.backend.container) is not None:
            self.show_container_logs(
                job.backend.container,
                tail="100",
                since=container_started_at(job.backend.container),
                redact_values=job.secrets,
            )

    def run(self, args: argparse.Namespace) -> None:
        """Dispatch a parsed argument namespace to the appropriate operation.

        Handles litellm commands before loading model config, then loads
        models and dispatches to the appropriate handler.

        Safety: All destructive operations require explicit flags and respect
        dry-run mode. Default behavior is conservative (reuse, don't recreate).
        """
        self._startup_image_updates_checked.clear()
        if getattr(args, "status", False):
            report = self.check_config()
            if report.errors or report.warnings:
                print(
                    terminal_style(
                        f"WARNING: Configuration issues detected; run {program_name()} --check-config for details.",
                        code="1;31",
                    )
                )
            self.show_status(report.model_names, model_display=report.model_display)
            return

        if getattr(args, "check_config", False):
            report = self.check_config(include_image_details=True)
            image_error_indexes: set[int] = set()
            image_warning_indexes: set[int] = set()
            if report.image_groups:
                print("Configured Docker images:\n")
                for index, group in enumerate(report.image_groups):
                    if index:
                        print("\n__________________\n")
                    widths = [
                        max((len(name) for name in group.models[column::3]), default=0)
                        for column in range(2)
                    ]
                    for offset in range(0, len(group.models), 3):
                        row = group.models[offset : offset + 3]
                        cells = [
                            (
                                f"{name},".ljust(widths[column] + 1)
                                if column < len(row) - 1
                                else name
                            )
                            for column, name in enumerate(row)
                        ]
                        suffix = "," if offset + 3 < len(group.models) else ""
                        prefix = "Models: " if offset == 0 else "        "
                        print(f"{prefix}{' '.join(cells)}{suffix}")
                    print(f"Image:  {group.image}")
                    if group.image_id is not None:
                        print(f"ID:     {group.image_id}")
                    for error_index in group.errors:
                        print(f"ERROR: {report.errors[error_index]}")
                        image_error_indexes.add(error_index)
                    for warning_index in group.warnings:
                        print(f"WARNING: {report.warnings[warning_index]}")
                        image_warning_indexes.add(warning_index)
                    if group.note:
                        print(group.note)
                print()
            for index, error in enumerate(report.errors):
                if index not in image_error_indexes:
                    print(f"ERROR: {error}")
            for index, warning in enumerate(report.warnings):
                if index not in image_warning_indexes:
                    print(f"WARNING: {warning}")
            if report.errors:
                print(terminal_style("Configuration check failed.", code="1;31"))
                sys.exit(1)
            print(terminal_style("Configuration check passed.", code="32"))
            if any(
                not warning.startswith("Image update:") for warning in report.warnings
            ):
                print(
                    terminal_style(
                        "Configuration check passed with warnings.", code="33"
                    )
                )
            if any(
                "Image update: Newer tags for " in warning
                or "differs from the local image" in warning
                for warning in report.warnings
            ):
                print(
                    terminal_style(
                        "Newer images available. Verify model, GPU, and driver "
                        "compatibility before use.",
                        code="33",
                    )
                )
            elif any(
                warning.startswith("Image update:") for warning in report.warnings
            ):
                print(
                    terminal_style(
                        "Image update check incomplete; review warnings above.",
                        code="33",
                    )
                )
            return

        if (
            getattr(args, "group", None) is not None
            or len(getattr(args, "models", [])) > 1
            or getattr(args, "startup_logs", False)
            or getattr(args, "quiet", False)
            or getattr(args, "wait_for_startup", False)
        ):
            self.load_models()
            if args.help:
                print(self.generate_help())
                return
            self._run_batch(args)
            return

        # Handle litellm target
        if args.model and args.model.lower() in LITELLM_TARGETS:
            if args.recreate and not args.start:
                print("ERROR: --recreate requires --start")
                sys.exit(1)

            if args.start:
                # Load models to display their sampling parameters
                self.load_models()
                self.start_litellm(
                    dry_run=args.dry_run, follow_log=args.show_log,
                    recreate=args.recreate,
                )
                return

            if args.stop:
                if args.show_log or args.follow:
                    print(
                        "ERROR: --show-log, --follow, and --stream-log are not allowed with --stop"
                    )
                    sys.exit(1)
                self.stop_litellm(dry_run=args.dry_run)
                return

            if args.clean_log:
                self.clean_litellm_logs(dry_run=args.dry_run)
                return

            if args.show_log_path:
                self.show_litellm_log_path()
                return

            if args.show_log:
                self.show_litellm_logs(
                    tail=args.tail, follow=args.follow, show_log_path=False
                )
                return

            print(
                "ERROR: Specify an action for litellm "
                "(--start, --stop, --show-log, --stream-log, --show-log-path, "
                "or --clean-log)"
            )
            sys.exit(1)

        self.load_models()

        if args.help:
            print(self.generate_help())
            return

        if args.list:
            self.list_aliases_and_groups()
            return

        if args.stop and (args.show_log or args.follow):
            print(
                "ERROR: --show-log, --follow, and --stream-log are not allowed with --stop"
            )
            sys.exit(1)

        if args.recreate and (not args.start or not args.model):
            print("ERROR: --recreate requires --start and a model or alias")
            sys.exit(1)

        if args.recreate and args.stop:
            print("ERROR: --recreate is not allowed when --stop is given")
            sys.exit(1)

        if self.handle_logs(args):
            return

        if self.handle_ps(args):
            return

        if self.handle_stop(args):
            return

        if not args.model:
            self.list_models()
            return

        # Model specified — require an action
        if not args.start and not args.show_log and not args.show_log_path:
            print(f"ERROR: Specify an action for model '{args.model}'")
            sys.exit(1)

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        model = self.models[resolved]
        if args.start and not args.show_log:
            self._run_batch(args)
            return
        runtime = self._resolve_runtime_settings(model)
        port = None

        if args.start:
            log_since = datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="microseconds"
            )
            enable_log_requests = self._request_logging_enabled(args)
            self.start_vllm(
                model,
                StartOptions(
                    port=port,
                    runtime=runtime,
                    dry_run=args.dry_run,
                    reuse_existing=not args.no_reuse_existing,
                    recreate=args.recreate,
                    enable_log_requests=enable_log_requests,
                ),
            )

            if not args.show_log and not args.dry_run:
                print(
                    "\nTo see loading progress and keep following logs, "
                    "add --stream-log to this single-model start command."
                )
                print(
                    f"Or follow logs now: {program_name()} "
                    f"{shlex.quote(args.model)} --stream-log"
                )

            if args.show_log and not args.dry_run:
                container_name = vllm_container_name(model.name)

                print()
                print("Waiting for container to be ready...")

                for _ in range(10):
                    if self._docker_container_state(container_name) == "running":
                        break
                    time.sleep(1)

                print()
                self.show_container_logs(
                    container_name,
                    follow=True,
                    show_log_path=False,
                    since=log_since,
                )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def program_name() -> str:
    """Return the invoked filename, preserving renamed scripts and symlinks."""
    return Path(sys.argv[0]).name


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        print(f"ERROR: {self.prog}: {message}", file=sys.stderr)
        print(f"For help, run {self.prog} --help", file=sys.stderr)
        self.exit(2)


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build the shared CLI parser for parsing and complete option help."""
    parser = _ArgumentParser(
        prog=program_name(),
        add_help=False,
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("models", nargs="*", metavar="MODEL")
    parser.add_argument(
        "--group", help="Select an ordered model_groups entry from config.yaml"
    )
    parser.add_argument(
        "--startup-logs",
        action="store_true",
        help="Show bounded startup logs while waiting for readiness",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress routine batch startup logs, not failure diagnostics",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        help="Readiness timeout per model in seconds (default: 900)",
    )
    parser.add_argument(
        "--start", action="store_true", help="Start the model container"
    )
    request_logging = parser.add_mutually_exclusive_group()
    request_logging.add_argument(
        "--request-logging",
        "--enable-log-requests",
        dest="enable_log_requests",
        action="store_true",
        help=(
            "Enable vLLM per-request logging (requires --start; "
            "may log prompt content)"
        ),
    )
    request_logging.add_argument(
        "--disable-log-requests",
        action="store_true",
        help=("Explicitly disable vLLM per-request logging (requires --start)"),
    )
    parser.add_argument("--stop", action="store_true", help="Stop the model container")
    parser.add_argument("--ps", action="store_true", help="Show container status")
    parser.add_argument(
        "--status",
        action="store_true",
        help=(
            "Show all configured models with Docker details, creation time, and "
            "LiteLLM container status (must be used alone)"
        ),
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Check configuration and environment without starting services (use alone)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the model container with --start (requires rebuild: true)",
    )
    parser.add_argument(
        "--no-reuse-existing",
        action="store_true",
        help="Do not reuse an existing running container during startup",
    )

    parser.add_argument(
        "--show-log",
        action="store_true",
        help="Show logs (for 'all': show vLLM + LiteLLM log paths)",
    )
    parser.add_argument(
        "--stream-log",
        action="store_true",
        help="Show and follow logs (equivalent to --show-log --follow)",
    )
    parser.add_argument(
        "--show-log-path",
        action="store_true",
        help="Show log file paths (Docker + LiteLLM)",
    )
    parser.add_argument(
        "--clean-log",
        action="store_true",
        help="Clean/truncate log files (Docker + LiteLLM)",
    )
    parser.add_argument(
        "--follow",
        "-f",
        action="store_true",
        help="Follow log output (use with --show-log or use --stream-log)",
    )
    parser.add_argument(
        "--tail", default="all", help="Log lines to show (default: all)"
    )

    parser.add_argument(
        "--dry-run", action="store_true", help="Preview actions without making changes"
    )
    parser.add_argument(
        "--list", action="store_true", help="List model aliases and groups"
    )
    parser.add_argument(
        "--help", action="store_true", help="Show examples and all CLI options"
    )
    return parser


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = _build_argument_parser()
    args = parser.parse_intermixed_args()
    if args.status and len(sys.argv[1:]) != 1:
        parser.error("--status must be used alone")
    if args.check_config and len(sys.argv[1:]) != 1:
        parser.error("--check-config must be used alone")
    args.model = args.models[0] if args.models else None
    if args.enable_log_requests and not args.help:
        if not args.start:
            parser.error("--enable-log-requests requires --start")
        if args.stop or args.ps or args.list or args.show_log_path or args.clean_log:
            parser.error("--enable-log-requests is only allowed with a start action")
        if not args.models and args.group is None:
            parser.error("--enable-log-requests requires a model or --group selection")
        if args.models and all(
            model.lower() in LITELLM_TARGETS for model in args.models
        ):
            parser.error("--enable-log-requests is only supported for vLLM backends")
    if args.disable_log_requests and not args.help:
        if not args.start:
            parser.error("--disable-log-requests requires --start")
        if args.stop or args.ps or args.list or args.show_log_path or args.clean_log:
            parser.error("--disable-log-requests is only allowed with a start action")
        if not args.models and args.group is None:
            parser.error("--disable-log-requests requires a model or --group selection")
        if args.models and all(
            model.lower() in LITELLM_TARGETS for model in args.models
        ):
            parser.error("--disable-log-requests is only supported for vLLM backends")
    args.wait_for_startup = args.startup_timeout is not None
    if args.startup_timeout is None:
        args.startup_timeout = 900
    if args.group is not None and args.models:
        parser.error("--group cannot be combined with positional models")
    if not 0 < args.startup_timeout < float("inf"):
        parser.error("--startup-timeout must be finite and greater than zero")
    if args.quiet and args.startup_logs:
        parser.error("--quiet and --startup-logs are mutually exclusive")

    if args.stream_log and args.show_log:
        parser.error("--stream-log is mutually exclusive with --show-log")

    if args.stream_log and args.follow:
        parser.error("--stream-log is mutually exclusive with --follow")

    if args.stream_log:
        args.show_log = True
        args.follow = True

    return args


def main() -> None:
    """Program entry point."""
    print_banner(f"{program_name()} {__version__}")
    LLMStack(APP).run(parse_args())


if __name__ == "__main__":
    main()
