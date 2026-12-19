"""StackDocker methods for the launcher runtime."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import hls_stack_support as dependencies
from hls_container_security import managed_container_identity
from hls_env import AppConfigData
from hls_stack_base import StackBase
from hls_stack_support import ModelDeployment

MODEL_VALUE_FLAGS = {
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
MODEL_SWITCH_FLAGS = {
    "disable_flashinfer_autotune": "--disable-flashinfer-autotune",
    "enforce_eager": "--enforce-eager",
    "trust_remote_code": "--trust-remote-code",
    "enable_prefix_caching": "--enable-prefix-caching",
    "enable_auto_tool_choice": "--enable-auto-tool-choice",
}
MODEL_CHUNKED_PREFILL_FLAGS = {
    True: "--enable-chunked-prefill",
    False: "--no-enable-chunked-prefill",
}
MODEL_JSON_FIELDS = {
    "attention_config",
    "compilation_config",
    "structured_outputs_config",
    "override_generation_config",
    "reasoning_config",
    "speculative_config",
}
VLLM_RUNTIME_SETTINGS_LABEL = "org.harinezumigel.llm-stack.vllm-runtime-settings"
MODEL_RUNTIME_FIELDS = (
    set(MODEL_VALUE_FLAGS)
    | set(MODEL_SWITCH_FLAGS)
    | {
        "privileged",
        "ipc",
        "engine_ready_timeout_s",
        "use_rust_frontend",
        "model_dir",
        "context_length",
        "enable_chunked_prefill",
    }
)


def _is_vllm_command(command: list[str]) -> bool:
    for index, arg in enumerate(command[:-1]):
        if arg == "-m" and command[index + 1] == "vllm.entrypoints.openai.api_server":
            return any(
                Path(item).name in ("python", "python3") for item in command[:index]
            )
        if Path(arg).name in ("vllm", "vllm-rs") and command[index + 1] == "serve":
            return True
    return False


def _model_command_argument(command: list[str], flag: str) -> tuple[bool, str | None]:
    """Return whether a flag is unambiguous and its value, if present."""
    positions = [index for index, value in enumerate(command) if value == flag]
    if not positions:
        return True, None
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        return False, None
    return True, command[positions[0] + 1]


def _is_sensitive_model_field(name: object) -> bool:
    normalized = str(name).lower().replace("-", "_")
    return normalized in {
        "key",
        "api_key",
        "apikey",
        "token",
        "password",
        "secret",
        "private",
        "private_key",
    } or normalized.endswith("_api_key")


def _redact_model_value(value: object, secrets: tuple[str, ...]) -> object:
    if isinstance(value, dict):
        return {
            _redact_model_value(name, secrets): (
                "<not displayed>"
                if _is_sensitive_model_field(name)
                else _redact_model_value(item, secrets)
            )
            for name, item in cast(dict[object, object], value).items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _redact_model_value(item, secrets)
            for item in cast(list[object] | tuple[object, ...], value)
        ]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "<not displayed>")
    return value


def _hidden_model_field_differences(
    path: str, configured: object, actual: object, secrets: tuple[str, ...]
) -> list[tuple[str, str, str]]:
    differences: list[tuple[str, str, str]] = []
    missing = object()

    def collect(path: str, configured: object, actual: object) -> None:
        if isinstance(configured, dict) or isinstance(actual, dict):
            left = (
                cast(dict[str, object], configured)
                if isinstance(configured, dict)
                else {}
            )
            right = cast(dict[str, object], actual) if isinstance(actual, dict) else {}
            for name in left.keys() | right.keys():
                left_value, right_value = left.get(name, missing), right.get(
                    name, missing
                )
                field_path = f"{path}.{_redact_model_value(name, secrets)}"
                if _is_sensitive_model_field(name):
                    if left_value != right_value:
                        differences.append(
                            (field_path, "<not displayed>", "<not displayed>")
                        )
                else:
                    collect(field_path, left_value, right_value)
        elif isinstance(configured, (list, tuple)) or isinstance(actual, (list, tuple)):
            left_items = (
                cast(list[object] | tuple[object, ...], configured)
                if isinstance(configured, (list, tuple))
                else ()
            )
            right_items = (
                cast(list[object] | tuple[object, ...], actual)
                if isinstance(actual, (list, tuple))
                else ()
            )
            for index in range(max(len(left_items), len(right_items))):
                collect(
                    f"{path}[{index}]",
                    left_items[index] if index < len(left_items) else missing,
                    right_items[index] if index < len(right_items) else missing,
                )

    collect(path, configured, actual)
    return differences


def _model_redaction_values(
    model: ModelDeployment, command: list[str] | None = None
) -> tuple[str, ...]:
    actual = _model_command_argument(command, "--api-key")[1] if command else None
    return tuple(
        value
        for value in (model.api_key, os.environ.get("LOCAL_VLLM_API_KEY", ""), actual)
        if value
    )


def _display_model_setting(
    key: str, value: object, secrets: tuple[str, ...] = ()
) -> str:
    if key == "backend_api_key":
        return "<not displayed>"
    if value is None:
        return "not passed"
    value = _redact_model_value(value, secrets)
    if key in MODEL_JSON_FIELDS:
        return json.dumps(value, separators=(",", ":"))
    return str(value).replace("\n", "\\n").replace("\r", "\\r")


def _display_configured_model_setting(
    key: str, value: object, secrets: tuple[str, ...]
) -> str:
    if key in MODEL_JSON_FIELDS and isinstance(value, str):
        value = json.loads(value)
    return _display_model_setting(key, value, secrets)


def model_runtime_settings(
    model: ModelDeployment, config: AppConfigData
) -> dict[str, dict[str, str]]:
    """Record runtime setting presence and fingerprints without exposing secrets."""
    settings: dict[str, Any] = {
        key: model.model_info[key]
        for key in MODEL_RUNTIME_FIELDS
        if key in model.model_info
    }
    settings.update(
        effective_docker_image=model.model_info.get(
            "docker_image", config.vllm_docker_image
        ),
        model_root=config.model_root,
        model_volume=config.vllm_model_volume,
        cache_volume=config.vllm_cache_volume,
        backend_api_key=model.api_key or os.environ.get("LOCAL_VLLM_API_KEY", ""),
    )
    result: dict[str, dict[str, str]] = {}
    secrets = _model_redaction_values(model)
    for key, value in sorted(settings.items()):
        serialized = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        result[key] = {
            "fingerprint": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            "display": (
                "<not displayed>"
                if key in MODEL_JSON_FIELDS
                else _display_model_setting(key, value, secrets)
            ),
        }
    return result


def model_runtime_settings_label(model: ModelDeployment, config: AppConfigData) -> str:
    return json.dumps(
        model_runtime_settings(model, config), sort_keys=True, separators=(",", ":")
    )


def _compare_model_json(
    key: str, configured: object, actual: object, known: bool, command: list[str]
) -> tuple[bool, object, object]:
    try:
        expected = json.loads(configured) if isinstance(configured, str) else configured
        actual = json.loads(actual) if isinstance(actual, str) else None
        # The launcher emits the nested reasoning parser as a separate CLI flag.
        if key == "reasoning_config" and isinstance(expected, dict):
            expected = dict(cast(dict[str, Any], expected))
            nested = expected.pop("reasoning_parser", None)
            parser_known, parser = _model_command_argument(
                command, MODEL_VALUE_FLAGS["reasoning_parser"]
            )
            known = known and parser_known
            if not expected:
                expected = None
            if nested is not None:
                expected = (expected, nested)
                actual = (actual, parser)
        elif (
            expected == {}
            and key != "override_generation_config"
            and not isinstance(configured, str)
        ):
            expected = None
        return known, expected, actual
    except (ValueError, TypeError):
        return False, configured, actual


def _model_setting_values(
    key: str,
    configured: object,
    model_info: dict[str, Any],
    docker_config: dict[str, Any],
    docker_host: dict[str, Any],
    command: list[str],
) -> tuple[bool, object, object] | None:
    """Return verification status and expected/actual values, or None for metadata."""
    if key == "privileged":
        actual = docker_host.get("Privileged")
        return isinstance(actual, bool), dependencies.as_bool(configured), actual
    if key == "docker_image":
        actual = docker_config.get("Image")
        return isinstance(actual, str), configured, actual
    if key == "ipc":
        actual = docker_host.get("IpcMode")
        ipc_arg = dependencies.docker_ipc_arg(configured)
        expected = ipc_arg.split("=", 1)[1] if ipc_arg else None
        return isinstance(actual, str), expected, actual
    if key == "engine_ready_timeout_s":
        raw_env: object = docker_config.get("Env")
        if not isinstance(raw_env, list):
            return False, configured, None
        values = [
            item.split("=", 1)[1]
            for item in cast(list[object], raw_env)
            if isinstance(item, str) and item.startswith("VLLM_ENGINE_READY_TIMEOUT_S=")
        ]
        expected = str(configured) if configured is not None else None
        return len(values) <= 1, expected, values[0] if values else None
    if key == "use_rust_frontend":
        rust = ("vllm-rs" in command or "vllm" in command) and "serve" in command
        python = "vllm.entrypoints.openai.api_server" in command
        return rust != python, dependencies.as_bool(configured), rust
    if key == "model_dir":
        known, actual = _model_command_argument(command, "--model")
        # The Rust frontend uses "serve PATH" instead of the Python --model flag.
        if actual is None and "serve" in command:
            known, actual = _model_command_argument(command, "serve")
        expected = f"/models/{Path(str(configured)).name}"
        return known, expected, actual
    if key in MODEL_SWITCH_FLAGS:
        flag = MODEL_SWITCH_FLAGS[key]
        return (
            command.count(flag) <= 1,
            dependencies.as_bool(configured),
            flag in command,
        )
    if key == "enable_chunked_prefill":
        enabled = MODEL_CHUNKED_PREFILL_FLAGS[True] in command
        disabled = MODEL_CHUNKED_PREFILL_FLAGS[False] in command
        expected = dependencies.as_bool(configured) if configured is not None else None
        actual = True if enabled else False if disabled else None
        return not (enabled and disabled), expected, actual
    # max_model_len overrides context_length when building the command.
    if key not in MODEL_VALUE_FLAGS and (
        key != "context_length" or model_info.get("max_model_len")
    ):
        return None

    flag = MODEL_VALUE_FLAGS.get(key, "--max-model-len")
    known, actual = _model_command_argument(command, flag)
    if key in MODEL_JSON_FIELDS:
        return _compare_model_json(key, configured, actual, known, command)
    expected: object = str(configured) if configured is not None else None
    if key == "gpu_memory_utilization" and actual is not None:
        try:
            return known, float(str(expected)), float(actual)
        except ValueError:
            return False, expected, actual
    return known, expected, actual


class StackDocker(StackBase):
    """Docker inspection and container operations."""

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

    def _docker_container_state(self, name: str) -> str | None:
        """Return Docker container state or None if not found."""
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{.State.Status}}", name],
            capture=True,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip() or None

    def _docker_security_settings(self, name: str) -> tuple[bool, bool]:
        """Read security settings from a reusable launcher-managed container."""
        result = dependencies.run_command(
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
        if not all(
            isinstance(arg, str) for arg in command_items
        ) or not _is_vllm_command(
            [arg for arg in command_items if isinstance(arg, str)]
        ):
            raise RuntimeError(f"Cannot determine security settings for {name}")
        return privileged, "--trust-remote-code" in command_items

    def _warn_model_security_settings(
        self, model: ModelDeployment, container_name: str, *, reuse: bool
    ) -> None:
        configured = {
            setting: dependencies.as_bool(model.model_info.get(setting, False))
            for setting in dependencies.MODEL_SECURITY_WARNINGS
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
                dependencies.print(
                    dependencies.terminal_style(
                        f"WARNING: Cannot determine security settings for reused "
                        f"container {container_name}: {exc}.",
                        code="33",
                    )
                )
        for setting, warning in dependencies.MODEL_SECURITY_WARNINGS.items():
            sources: list[str] = []
            if configured[setting]:
                sources.append("configuration")
            if actual is not None and actual[setting]:
                sources.append("reused container")
            if not sources:
                continue
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Model '{model.name}' ({' and '.join(sources)}) {warning}",
                    code="33",
                )
            )
            dependencies.print(
                dependencies.terminal_style(dependencies.RISK_WARNING, code="0;91")
            )
        if actual is not None:
            inactive = [
                setting
                for setting, enabled in configured.items()
                if enabled and not actual[setting]
            ]
            if inactive:
                dependencies.print(
                    f"NOTE: Existing container '{container_name}' was not recreated. "
                    f"These configured settings are still disabled in it: "
                    f"{', '.join(inactive)}."
                )
                if "privileged" in inactive:
                    dependencies.print(
                        "Privileged mode is prohibited by socket isolation and "
                        "cannot be enabled by recreation."
                    )
                if "trust_remote_code" in inactive:
                    dependencies.print(
                        "Recreating with trust_remote_code enabled introduces "
                        "the risks described above."
                    )
            retained = [
                setting
                for setting, enabled in actual.items()
                if enabled and not configured[setting]
            ]
            if retained:
                dependencies.print(
                    f"RECOMMENDATION: Existing container '{container_name}' still "
                    "has these settings enabled although disabled in configuration: "
                    f"{', '.join(retained)}. Recreate it with the current "
                    "configuration to disable these capabilities. Recreation "
                    "removes container-local data; mounted model files are retained."
                )

    def _validate_socket_container(self, model: ModelDeployment, name: str) -> None:
        """Refuse reuse unless Docker confirms the expected isolation."""
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{json .}}", name], capture=True
        )
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip())
            data = json.loads(result.stdout)
            host = data["HostConfig"]
            command = data["Config"]["Cmd"]
            if data["Config"].get("Entrypoint") != ["env"]:
                raise ValueError(
                    "container uses an outdated or unrecognized entrypoint; "
                    f"use {dependencies.program_name()} {shlex.quote(model.name)} --start --recreate"
                    + (
                        ""
                        if model.allow_rebuild
                        else " (first set rebuild: true on the model entry)"
                    )
                )
            mounts = data["Mounts"]
            networks = data["NetworkSettings"]["Networks"]
            expected_mount = str(dependencies.vllm_socket_path(model.name).parent)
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
                or cast("list[object]", command).count("--uds") != 1
                or cast("list[object]", command)[
                    cast("list[object]", command).index("--uds") + 1
                ]
                != "/run/hls-socket/model.sock"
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

    def _report_reused_model_settings(
        self,
        model: ModelDeployment,
        mismatches: list[tuple[str, str, str]],
        unknown: list[str],
    ) -> None:
        if mismatches:
            key_width = max(len("Setting"), *(len(row[0]) for row in mismatches))
            config_width = max(len("Config"), *(len(row[1]) for row in mismatches))
            dependencies.print(
                "Model settings differ (Docker configuration, not running process):"
            )
            dependencies.print(
                f"  {'Setting':<{key_width}}  {'Config':<{config_width}}  Container"
            )
            for key, configured, actual in mismatches:
                row = f"  {key:<{key_width}}  {configured:<{config_width}}  {actual}"
                dependencies.print(
                    dependencies.terminal_style(row, code="31")
                    if key in dependencies.MODEL_SECURITY_WARNINGS
                    else row
                )
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Container settings differ from config: "
                    f"{', '.join(row[0] for row in mismatches)}.",
                    code="33",
                )
            )
        if unknown:
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Cannot compare container settings: {', '.join(unknown)}.",
                    code=(
                        "31"
                        if set(unknown) & dependencies.MODEL_SECURITY_WARNINGS.keys()
                        else "33"
                    ),
                )
            )
        if mismatches or unknown:
            dependencies.print(
                "Review the configuration before recreating the container."
            )
            if dependencies.as_bool(model.model_info.get("privileged", False)):
                dependencies.print(
                    dependencies.terminal_style(
                        "Privileged mode is prohibited by socket isolation; "
                        "disable it before recreating.",
                        code="31",
                    )
                )
            if not model.allow_rebuild:
                dependencies.print(
                    "First set rebuild: true at the model entry level in config.yaml."
                )
            dependencies.print(
                f"Recreate to apply settings: {dependencies.program_name()} "
                f"{shlex.quote(model.name)} --start --recreate"
            )
            blocked = [row[0] for row in mismatches] + unknown
            raise RuntimeError(
                "Cannot reuse container: settings differ from config or "
                f"could not be verified: {', '.join(blocked)}."
            )
        if not unknown and not mismatches:
            dependencies.print(
                dependencies.terminal_style(
                    "No differences detected between configured settings and "
                    "Docker container configuration.",
                    code="32",
                )
            )

    def _inspect_reused_model_settings(
        self, container_name: str
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{json .}}", container_name], capture=True
        )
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
        if not _is_vllm_command(command):
            raise ValueError("unrecognized container command")
        return docker_config, docker_host, command

    def _compare_reused_model_settings(
        self, model: ModelDeployment, container_name: str
    ) -> None:
        """Compare model settings with Docker's stored container configuration."""
        critical = dependencies.critical_model_settings(model.model_info)
        try:
            docker_config, docker_host, command = self._inspect_reused_model_settings(
                container_name
            )
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot compare model settings for {container_name}: {exc}. "
                "Reuse is blocked; review the configuration before recreating with "
                f"{dependencies.program_name()} {shlex.quote(model.name)} --start --recreate."
            ) from exc

        mismatches, unknown = self._collect_reused_model_differences(
            model, critical, docker_config, docker_host, command
        )
        try:
            raw_labels: object = docker_config.get("Labels")
            if not isinstance(raw_labels, dict):
                raise ValueError("missing Docker labels")
            labels = cast(dict[str, object], raw_labels)
            record = labels.get(VLLM_RUNTIME_SETTINGS_LABEL)
            if not isinstance(record, str):
                raise ValueError("missing runtime settings record")
            stored: object = json.loads(record)
            if not isinstance(stored, dict):
                raise ValueError("invalid runtime settings record")
            raw_previous = cast(dict[object, object], stored)
            previous: dict[str, dict[str, str]] = {}
            for key, raw_value in raw_previous.items():
                if not isinstance(key, str) or not isinstance(raw_value, dict):
                    raise ValueError("invalid runtime settings record")
                value = cast(dict[object, object], raw_value)
                display = value.get("display")
                fingerprint = value.get("fingerprint")
                if (
                    set(value) != {"display", "fingerprint"}
                    or not isinstance(display, str)
                    or not isinstance(fingerprint, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                ):
                    raise ValueError("invalid runtime settings record")
                previous[key] = {"display": display, "fingerprint": fingerprint}
            if (
                not {
                    "effective_docker_image",
                    "model_root",
                    "model_volume",
                    "cache_volume",
                    "backend_api_key",
                }
                <= previous.keys()
            ):
                raise ValueError("incomplete runtime settings record")
        except (KeyError, TypeError, ValueError):
            unknown.append("runtime settings record (missing or invalid)")
            self._report_reused_model_settings(model, mismatches, unknown)
            return

        current = model_runtime_settings(model, self.config)
        secrets = _model_redaction_values(model, command)
        differences = {row[0]: row for row in mismatches}
        for key in sorted(current.keys() | previous.keys()):
            configured = current.get(key)
            actual = previous.get(key)
            configured_display = (
                _display_configured_model_setting(key, model.model_info[key], secrets)
                if configured is not None and key in MODEL_JSON_FIELDS
                else (
                    configured["display"]
                    if configured is not None
                    else "not configured"
                )
            )
            if configured is None or actual is None:
                container_display = (
                    actual["display"] if actual is not None else "not configured"
                )
                if key in MODEL_RUNTIME_FIELDS:
                    inspected = _model_setting_values(
                        key,
                        model.model_info.get(key),
                        model.model_info,
                        docker_config,
                        docker_host,
                        command,
                    )
                    if inspected is not None and inspected[0]:
                        docker_value = (
                            (
                                "flag passed"
                                if MODEL_SWITCH_FLAGS[key] in command
                                else "flag not passed"
                            )
                            if key in MODEL_SWITCH_FLAGS
                            else _display_model_setting(key, inspected[2], secrets)
                        )
                        if actual is None and inspected[2] is not None:
                            container_display += f" (Docker: {docker_value})"
                        elif actual is not None and key in MODEL_JSON_FIELDS:
                            container_display = docker_value
                differences[key] = (
                    key,
                    configured_display,
                    container_display,
                )
            elif (
                configured["fingerprint"] != actual["fingerprint"]
                and key not in differences
            ):
                container_display = actual["display"]
                if key in MODEL_JSON_FIELDS:
                    inspected = _model_setting_values(
                        key,
                        model.model_info[key],
                        model.model_info,
                        docker_config,
                        docker_host,
                        command,
                    )
                    if inspected is not None and inspected[0]:
                        container_display = _display_model_setting(
                            key, inspected[2], secrets
                        )
                differences[key] = (key, configured_display, container_display)
        self._report_reused_model_settings(model, list(differences.values()), unknown)

    def _collect_reused_model_differences(
        self,
        model: ModelDeployment,
        critical: set[str],
        docker_config: dict[str, Any],
        docker_host: dict[str, Any],
        command: list[str],
    ) -> tuple[list[tuple[str, str, str]], list[str]]:
        """Compare supported fields, keeping unverifiable fields separate."""
        mismatches: list[tuple[str, str, str]] = []
        unknown: list[str] = []
        secrets = _model_redaction_values(model, command)
        settings = dict(model.model_info)
        for setting in critical & dependencies.MODEL_SECURITY_WARNINGS.keys():
            settings.setdefault(setting, False)
        for setting in MODEL_SWITCH_FLAGS:
            settings.setdefault(setting, False)
        for setting in ("privileged", "use_rust_frontend"):
            settings.setdefault(setting, False)
        settings.setdefault("enable_chunked_prefill", None)
        for setting in MODEL_VALUE_FLAGS.keys() - {
            "dtype",
            "generation_config",
            "max_model_len",
            "reasoning_parser",
        }:
            settings.setdefault(setting, None)
        settings.setdefault("dtype", "auto")
        settings.setdefault("generation_config", "vllm")
        reasoning: object = model.model_info.get("reasoning_config")
        if isinstance(reasoning, str):
            reasoning = json.loads(reasoning)
        if not isinstance(reasoning, dict) or not cast(
            dict[str, object], reasoning
        ).get("reasoning_parser"):
            settings.setdefault("reasoning_parser", None)
        for key, configured in settings.items():
            values = _model_setting_values(
                key, configured, model.model_info, docker_config, docker_host, command
            )
            if values is None:
                continue
            known, expected, actual = values
            if not known:
                unknown.append(key)
            elif actual != expected:
                mismatches.append(
                    (
                        key,
                        (
                            "not configured"
                            if key not in model.model_info
                            else _display_configured_model_setting(
                                key, configured, secrets
                            )
                        ),
                        _display_model_setting(key, actual, secrets),
                    )
                )
                if key in MODEL_JSON_FIELDS:
                    mismatches.extend(
                        _hidden_model_field_differences(key, expected, actual, secrets)
                    )

        image = docker_config.get("Image")
        expected_image = model.model_info.get(
            "docker_image", self.config.vllm_docker_image
        )
        if not isinstance(image, str):
            unknown.append("effective_docker_image")
        elif image != expected_image and not any(
            row[0] == "docker_image" for row in mismatches
        ):
            mismatches.append(("effective_docker_image", str(expected_image), image))

        known, actual_key = _model_command_argument(command, "--api-key")
        expected_key = model.api_key or os.environ.get("LOCAL_VLLM_API_KEY", "") or None
        if not known:
            unknown.append("backend_api_key")
        elif actual_key != expected_key:
            mismatches.append(("backend_api_key", "<not displayed>", "<not displayed>"))

        known, served_name = _model_command_argument(command, "--served-model-name")
        if not known:
            unknown.append("served_model_name")
        elif served_name != model.name:
            mismatches.append(
                ("served_model_name", model.name, served_name or "not passed")
            )

        return mismatches, unknown

    def _docker_port_in_use(self, port: int) -> bool:
        """Return True if a Docker container already publishes the port."""
        result = dependencies.run_command(
            ["docker", "ps", "--format", "{{.Ports}}"], capture=True
        )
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

        result = dependencies.run_command(command, capture=True)

        if result.returncode != 0:
            dependencies.print("ERROR: Failed to query Docker containers")
            dependencies.print(result.stderr.strip())
            sys.exit(1)

        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def _managed_litellm_container(self) -> tuple[str, str] | None:
        """Return the verified container ID and state, refusing name collisions."""
        name = dependencies.litellm_container_name()
        if name not in self._docker_list_container_names(all_containers=True):
            return None
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{json .}}", name], capture=True
        )
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Docker inspect failed")
            return managed_container_identity(
                result.stdout,
                name,
                dependencies.LITELLM_CONTAINER_LABEL,
                dependencies.litellm_container_identity(),
            )
        except (ValueError, KeyError, TypeError) as exc:
            dependencies.print(
                f"ERROR: Cannot safely manage LiteLLM container {name}: {exc}"
            )
            sys.exit(1)

    def _is_managed_vllm_container_name(self, name: str) -> bool:
        """Return True only for container names managed by this tool."""
        return bool(name) and name.startswith(dependencies.VLLM_CONTAINER_PREFIX)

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
        return self._is_safe_log_path(
            Path(log_path), allowed_root=dependencies.DOCKER_LOG_ROOT
        )

    def _docker_start_container(self, name: str, *, dry_run: bool = False) -> None:
        """Start an existing Docker container."""
        dependencies.print(f"Starting existing Docker container: {name}")

        if dry_run:
            dependencies.print("Dry run only. Container was not started.")
            return

        result = dependencies.run_command(["docker", "start", name], capture=True)

        if result.returncode != 0:
            dependencies.print(f"ERROR: Failed to start existing container: {name}")
            dependencies.print(result.stderr.strip())
            sys.exit(result.returncode)

        dependencies.print(result.stdout.strip())

    def _docker_stop_container(self, name: str, *, dry_run: bool = False) -> None:
        """Stop a Docker container gracefully."""
        dependencies.print(f"Stopping Docker container: {name}")

        if dry_run:
            dependencies.print("Dry run only. Container was not stopped.")
            return

        result = dependencies.run_command(["docker", "stop", name], capture=True)

        if result.returncode != 0:
            dependencies.print(f"ERROR: Failed to stop container: {name}")
            dependencies.print(result.stderr.strip())
            sys.exit(result.returncode)

        dependencies.print(result.stdout.strip())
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
                dependencies.print(f"Verified stopped: {label}")
                return
            if time.monotonic() >= deadline:
                dependencies.print(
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
            dependencies.print(f"ERROR: Refusing to remove unmanaged container: {name}")
            dependencies.print(f"Allowed prefix: {dependencies.VLLM_CONTAINER_PREFIX}")
            sys.exit(1)

        command = ["docker", "rm", name]

        dependencies.print(f"Removing Docker container: {name}")

        if dry_run:
            dependencies.print("Command:", " ".join(command))
            dependencies.print("Dry run only. Container was not removed.")
            return

        result = dependencies.run_command(command, capture=True)

        if result.returncode != 0:
            dependencies.print(f"ERROR: Failed to remove container: {name}")
            dependencies.print(result.stderr.strip())
            sys.exit(result.returncode)

        dependencies.print(result.stdout.strip())

    def _docker_container_log_path(self, name: str) -> str | None:
        """Return Docker container log file path."""
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{.LogPath}}", name],
            capture=True,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip() or None

    def _container_matches_model(self, name: str, model_name: str) -> bool:
        """Match the configured model's socket container."""
        return name == dependencies.vllm_container_name(model_name)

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

    def _vllm_readiness(self, container: str) -> str:
        """Find the startup-complete message in logs from the current run."""
        inspect_command = [
            "docker",
            "inspect",
            "-f",
            "{{.State.StartedAt}} {{.State.Status}}",
            container,
        ]
        inspect = dependencies.run_command(inspect_command, capture=True)
        state = inspect.stdout.strip().split()
        if inspect.returncode != 0 or len(state) != 2 or state[1] != "running":
            dependencies.print(
                f"WARNING: Cannot determine latest start for {container}"
            )
            if inspect.stderr.strip():
                dependencies.print(inspect.stderr.strip())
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
                    line = dependencies.ANSI_STYLE_PATTERN.sub("", line)
                    if any(
                        pattern.search(line)
                        for pattern in dependencies.VLLM_STARTUP_COMPLETE_PATTERNS
                    ):
                        ready = True
                returncode = logs.wait()
        except OSError as exc:
            dependencies.print(
                f"WARNING: Cannot read startup logs for {container}: {exc}"
            )
            return "unknown"
        if returncode != 0:
            dependencies.print(
                f"WARNING: Cannot read startup logs for {container} (exit {returncode})"
            )
            return "unknown"
        current = dependencies.run_command(inspect_command, capture=True)
        if current.returncode != 0 or current.stdout.strip().split() != state:
            dependencies.print(
                f"WARNING: Container state changed while checking {container}"
            )
            return "unknown"
        return "ready" if ready else "starting"

    def _litellm_readiness(self, pids: list[str]) -> str:
        """Match timestamped Uvicorn startup messages to current proxy processes."""
        starts: dict[str, float] = {}
        for pid in pids:
            result = dependencies.run_command(
                ["ps", "-o", "etimes=", "-p", pid], capture=True
            )
            elapsed = result.stdout.strip()
            if result.returncode != 0 or not elapsed.isascii() or not elapsed.isdigit():
                dependencies.print(
                    f"WARNING: Cannot determine start time for LiteLLM PID {pid}"
                )
                if result.stderr.strip():
                    dependencies.print(result.stderr.strip())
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
            dependencies.print(f"WARNING: Cannot read LiteLLM startup logs: {exc}")
            return "unknown"
        if "unknown" in states.values():
            return "unknown"
        if "starting" in states.values():
            return "starting"
        return "ready"
