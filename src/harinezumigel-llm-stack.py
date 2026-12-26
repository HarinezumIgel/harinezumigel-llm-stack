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

# Resolve the source directory so renamed/symlinked commands find sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hls_container_security import reject_root_command

if __name__ == "__main__":
    reject_root_command("harinezumigel-llm-stack")

import yaml

from hls_env import AppConfigData, load_env_file, parse_env_assignment
from hls_caddy_tls import CaddyTLS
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
from hls_unix_sockets import (
    model_socket_path,
    prepare_model_socket,
    validate_socket_root,
)
from hls_preflight import PreflightChecks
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
class AppConfig(AppConfigData):
    """Application-wide settings read from env.

    This dataclass holds all deployment configuration such as paths,
    ports, and Docker settings. Values are loaded from environment
    variables set by load_env_file().
    """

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
            caddy_bind_host=env_string("CADDY_BIND_HOST", required=not diagnostic),
            caddy_http_port=_integer("CADDY_HTTP_PORT"),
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


import hls_stack_support

# The launcher's validated location, not the helper's import path, owns runtime data.
hls_stack_support.INSTALLED_BASE = INSTALLED_BASE

from hls_stack_support import (
    ANSI_STYLE_PATTERN,
    ConfigCheck,
    ConfigImageGroup,
    LITELLM_CONFIG_LABEL,
    LITELLM_CONTAINER_LABEL,
    LITELLM_TARGETS,
    MODEL_SECURITY_WARNINGS,
    ModelDeployment,
    StartOptions,
    VLLM_CONTAINER_PREFIX,
    VLLM_STARTUP_COMPLETE_PATTERNS,
    as_bool,
    as_float,
    as_int,
    backend_model_without_provider,
    critical_model_settings,
    docker_ipc_arg,
    docker_safe_name,
    format_sampling_parameters,
    litellm_container_identity,
    litellm_container_name,
    litellm_ingress_unit,
    litellm_socket_path,
    port_in_use,
    redact_command,
    resolve_env_value,
    run_command,
    start_background_process,
    style_help,
    validate_model_info,
    validate_model_requirements,
    validate_socket_isolation,
    vllm_container_name,
    vllm_socket_path,
    _format_log_line,  # pyright: ignore[reportPrivateUsage]
    _format_human_log_line,  # pyright: ignore[reportPrivateUsage]
    _stream_formatted_logs,  # pyright: ignore[reportPrivateUsage]
    require_model_float,
    require_model_int,
)
from hls_stack_config import StackConfiguration
from hls_stack_docker import StackDocker
from hls_stack_status import StackStatus
from hls_stack_logs import StackLogs
from hls_stack_vllm import StackVllm
from hls_stack_litellm import StackLitellm
from hls_stack_caddy import StackCaddy
from hls_stack_cli import StackCLI
from hls_stack_parser import (
    _ArgumentParser,  # pyright: ignore[reportPrivateUsage]
    build_argument_parser as _build_argument_parser,
    parse_args,
    program_name,
)

# Compatibility facade: tests and callers reach these names through the launcher module.
__all__ = [
    "ANSI_STYLE_PATTERN",
    "Any",
    "BackendHandle",
    "Callable",
    "ConfigCheck",
    "ConfigImageGroup",
    "DOCKER_LOG_ROOT",
    "LITELLM_CONFIG_LABEL",
    "LITELLM_CONTAINER_LABEL",
    "LITELLM_TARGETS",
    "MODEL_SECURITY_WARNINGS",
    "ModelDeployment",
    "NoReturn",
    "ParseResult",
    "PreflightChecks",
    "RISK_RECREATE_WARNING",
    "RISK_WARNING",
    "StartOptions",
    "StartupError",
    "StartupJob",
    "VLLM_CONTAINER_PREFIX",
    "VLLM_STARTUP_COMPLETE_PATTERNS",
    "_ArgumentParser",
    "_build_argument_parser",
    "_format_human_log_line",
    "_format_log_line",
    "_is_json_object",
    "_is_nonempty_string",
    "_is_positive_integer",
    "_stream_formatted_logs",
    "argparse",
    "as_bool",
    "as_float",
    "as_int",
    "backend_model_without_provider",
    "builtins",
    "cast",
    "container_started_at",
    "copy",
    "critical_model_settings",
    "datetime",
    "docker_ipc_arg",
    "docker_safe_name",
    "errno",
    "field",
    "format_sampling_parameters",
    "group_startup_jobs",
    "hashlib",
    "ipaddress",
    "json",
    "litellm_container_identity",
    "litellm_container_name",
    "litellm_ingress_unit",
    "litellm_socket_path",
    "load_groups",
    "math",
    "model_info_errors",
    "model_socket_path",
    "open_directory_no_symlinks",
    "parse_env_assignment",
    "partial",
    "port_in_use",
    "prepare_model_socket",
    "re",
    "redact_command",
    "replace",
    "require_model_float",
    "require_model_int",
    "required_setting_errors",
    "resolve_env_value",
    "run_command",
    "run_startup",
    "select_models",
    "shlex",
    "socket",
    "start_background_process",
    "startup_category",
    "stat",
    "style_help",
    "subprocess",
    "tempfile",
    "terminal_style",
    "time",
    "urlparse",
    "validate_model_info",
    "validate_model_requirements",
    "validate_socket_isolation",
    "validate_socket_root",
    "vllm_container_name",
    "vllm_socket_path",
    "yaml",
]


class LLMStack(
    StackConfiguration,
    StackDocker,
    StackStatus,
    StackLogs,
    StackVllm,
    StackLitellm,
    StackCaddy,
    StackCLI,
):
    """Unified manager for the LiteLLM proxy and vLLM Docker backends."""


def main() -> None:
    """Program entry point."""
    print_banner(f"{program_name()} {__version__}")
    args = parse_args()
    if not args.help and not args.check_config:
        try:
            CaddyTLS.validate_directory(
                CaddyTLS.resolve_directory(INSTALLED_BASE, os.environ)
            )
        except (OSError, ValueError) as exc:
            print(f"ERROR: Cannot use Caddy CA directory: {exc}")
            sys.exit(1)
    LLMStack(APP).run(args)


if __name__ == "__main__":
    main()
