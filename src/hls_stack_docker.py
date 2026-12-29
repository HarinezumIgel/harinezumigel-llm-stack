"""StackDocker methods for the launcher runtime."""

from __future__ import annotations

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


# (setting name, configured value, container value), ready to display.
SettingDifference = tuple[str, str, str]
RECORD_KEYS_ALWAYS_PRESENT = {
    "effective_docker_image",
    "model_root",
    "model_volume",
    "cache_volume",
    "backend_api_key",
}


def _is_vllm_command(command: list[str]) -> bool:
    """Return whether the command starts vLLM's Python or Rust server."""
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
    """Return whether a field's name suggests that it holds a secret."""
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
    """Replace secrets and values of sensitive fields at any depth."""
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
) -> list[SettingDifference]:
    """List nested fields that differ but whose values must not be displayed."""
    differences: list[SettingDifference] = []
    # A unique marker, so an absent field differs from a field set to None.
    missing = object()

    def collect_differences(path: str, configured: object, actual: object) -> None:
        if isinstance(configured, dict) or isinstance(actual, dict):
            configured_fields = (
                cast(dict[str, object], configured)
                if isinstance(configured, dict)
                else {}
            )
            actual_fields = (
                cast(dict[str, object], actual) if isinstance(actual, dict) else {}
            )
            for name in configured_fields.keys() | actual_fields.keys():
                configured_value = configured_fields.get(name, missing)
                actual_value = actual_fields.get(name, missing)
                field_path = f"{path}.{_redact_model_value(name, secrets)}"
                if not _is_sensitive_model_field(name):
                    collect_differences(field_path, configured_value, actual_value)
                elif configured_value != actual_value:
                    differences.append(
                        (field_path, "<not displayed>", "<not displayed>")
                    )
        elif isinstance(configured, (list, tuple)) or isinstance(actual, (list, tuple)):
            configured_items = (
                cast(list[object] | tuple[object, ...], configured)
                if isinstance(configured, (list, tuple))
                else ()
            )
            actual_items = (
                cast(list[object] | tuple[object, ...], actual)
                if isinstance(actual, (list, tuple))
                else ()
            )
            for index in range(max(len(configured_items), len(actual_items))):
                collect_differences(
                    f"{path}[{index}]",
                    (
                        configured_items[index]
                        if index < len(configured_items)
                        else missing
                    ),
                    actual_items[index] if index < len(actual_items) else missing,
                )

    collect_differences(path, configured, actual)
    return differences


def _model_redaction_values(
    model: ModelDeployment, command: list[str] | None = None
) -> tuple[str, ...]:
    """Return all known API keys, including the old one in the container."""
    actual = _model_command_argument(command, "--api-key")[1] if command else None
    return tuple(
        value
        for value in (model.api_key, os.environ.get("LOCAL_VLLM_API_KEY", ""), actual)
        if value
    )


def _display_model_setting(
    key: str, value: object, secrets: tuple[str, ...] = ()
) -> str:
    """Format a setting for output on one line without secrets."""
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
    """Format a setting from config.yaml, where JSON may be text."""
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
    """Return the settings record as stable JSON for a Docker label."""
    return json.dumps(
        model_runtime_settings(model, config), sort_keys=True, separators=(",", ":")
    )


def _compare_model_json(
    key: str,
    configured: object,
    actual: object,
    is_verifiable: bool,
    command: list[str],
) -> tuple[bool, object, object]:
    """Return (is_verifiable, expected, actual) for a setting passed as JSON."""
    try:
        expected = json.loads(configured) if isinstance(configured, str) else configured
        actual = json.loads(actual) if isinstance(actual, str) else None
        # The launcher emits the nested reasoning parser as a separate CLI flag.
        if key == "reasoning_config" and isinstance(expected, dict):
            expected = dict(cast(dict[str, Any], expected))
            nested = expected.pop("reasoning_parser", None)
            parser_verifiable, parser = _model_command_argument(
                command, MODEL_VALUE_FLAGS["reasoning_parser"]
            )
            is_verifiable = is_verifiable and parser_verifiable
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
            # An empty mapping adds no flag, so it equals "not passed".
            expected = None
        return is_verifiable, expected, actual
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
    """Compare one setting with Docker's stored container configuration.

    Returns:
        (is_verifiable, expected, actual). is_verifiable is False if Docker's data
        is ambiguous or incomplete. None means that the key is only metadata.
    """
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
        uses_rust_frontend = "serve" in command and (
            "vllm-rs" in command or "vllm" in command
        )
        uses_python_frontend = "vllm.entrypoints.openai.api_server" in command
        return (
            uses_rust_frontend != uses_python_frontend,
            dependencies.as_bool(configured),
            uses_rust_frontend,
        )
    if key == "model_dir":
        is_verifiable, actual = _model_command_argument(command, "--model")
        # The Rust frontend uses "serve PATH" instead of the Python --model flag.
        if actual is None and "serve" in command:
            is_verifiable, actual = _model_command_argument(command, "serve")
        expected = f"/models/{Path(str(configured)).name}"
        return is_verifiable, expected, actual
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
    is_verifiable, actual = _model_command_argument(command, flag)
    if key in MODEL_JSON_FIELDS:
        return _compare_model_json(key, configured, actual, is_verifiable, command)
    expected: object = str(configured) if configured is not None else None
    if key == "gpu_memory_utilization" and actual is not None:
        try:
            return is_verifiable, float(str(expected)), float(actual)
        except ValueError:
            return False, expected, actual
    return is_verifiable, expected, actual


def _uses_model_socket(command: object) -> bool:
    """Return whether the command has exactly one --uds option with our socket."""
    if not isinstance(command, list):
        return False
    arguments = cast(list[object], command)
    if arguments.count("--uds") != 1:
        return False
    return arguments[arguments.index("--uds") + 1] == "/run/hls-socket/model.sock"


def _has_socket_mount(mounts: list[dict[str, Any]], source: str) -> bool:
    """Return whether the model's socket directory is mounted read-write."""
    return any(
        mount["Type"] == "bind"
        and mount["Source"] == source
        and mount["Destination"] == "/run/hls-socket"
        and mount["RW"] is True
        for mount in mounts
    )


def _read_settings_record(docker_config: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Read the settings that the launcher stored in a label at creation time.

    Raises:
        ValueError: If the label is missing, malformed or incomplete.
    """
    raw_labels: object = docker_config.get("Labels")
    if not isinstance(raw_labels, dict):
        raise ValueError("missing Docker labels")
    record = cast(dict[str, object], raw_labels).get(VLLM_RUNTIME_SETTINGS_LABEL)
    if not isinstance(record, str):
        raise ValueError("missing runtime settings record")
    stored: object = json.loads(record)
    if not isinstance(stored, dict):
        raise ValueError("invalid runtime settings record")
    recorded_settings: dict[str, dict[str, str]] = {}
    for key, raw_value in cast(dict[object, object], stored).items():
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
        recorded_settings[key] = {"display": display, "fingerprint": fingerprint}
    if not RECORD_KEYS_ALWAYS_PRESENT <= recorded_settings.keys():
        raise ValueError("incomplete runtime settings record")
    return recorded_settings


def _settings_with_defaults(
    model: ModelDeployment, critical: set[str]
) -> dict[str, Any]:
    """Return model_info plus the default of every setting that is not configured.

    Without the defaults, an option that was removed from config.yaml but is still
    active in an old container would go unnoticed.
    """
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
    # A parser inside reasoning_config is compared as part of that setting.
    if not isinstance(reasoning, dict) or not cast(dict[str, object], reasoning).get(
        "reasoning_parser"
    ):
        settings.setdefault("reasoning_parser", None)
    return settings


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
        """Warn about risky settings in the configuration or a reused container."""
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
                        code=dependencies.STYLE_WARNING,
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
                    code=dependencies.STYLE_WARNING,
                )
            )
            dependencies.print(
                dependencies.terminal_style(
                    dependencies.RISK_WARNING, code=dependencies.STYLE_RISK
                )
            )
        if actual is not None:
            self._print_inactive_settings_note(container_name, configured, actual)
            self._print_retained_settings_note(container_name, configured, actual)

    @staticmethod
    def _print_inactive_settings_note(
        container_name: str, configured: dict[str, bool], actual: dict[str, bool]
    ) -> None:
        """List settings that are configured but not active in the container."""
        inactive = [
            setting
            for setting, enabled in configured.items()
            if enabled and not actual[setting]
        ]
        if not inactive:
            return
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

    @staticmethod
    def _print_retained_settings_note(
        container_name: str, configured: dict[str, bool], actual: dict[str, bool]
    ) -> None:
        """List settings that are active in the container but no longer configured."""
        retained = [
            setting
            for setting, enabled in actual.items()
            if enabled and not configured[setting]
        ]
        if not retained:
            return
        dependencies.print(
            f"RECOMMENDATION: Existing container '{container_name}' still "
            "has these settings enabled although disabled in configuration: "
            f"{', '.join(retained)}. Recreate it with the current "
            "configuration to disable these capabilities. Recreation "
            "removes container-local data; mounted model files are retained."
        )

    def _validate_socket_container(self, model: ModelDeployment, name: str) -> None:
        """Refuse reuse unless Docker confirms the expected isolation."""
        result = dependencies.inspect_container(name)
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip())
            data = json.loads(result.stdout)
            host_config = data["HostConfig"]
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
                host_config["NetworkMode"] != "none"
                or host_config["Privileged"] is not False
                or host_config["IpcMode"] not in ("private", "none")
                or "ALL" not in host_config["CapDrop"]
                or bool(host_config.get("CapAdd"))
                or bool(host_config.get("PortBindings"))
                or "no-new-privileges" not in host_config["SecurityOpt"]
                or set(networks) - {"none"}
                or not _uses_model_socket(command)
                or not _has_socket_mount(mounts, expected_mount)
            ):
                raise ValueError("socket isolation settings do not match")
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"Cannot safely reuse {name}: {exc}") from exc

    def _report_reused_model_settings(
        self,
        model: ModelDeployment,
        mismatches: list[SettingDifference],
        unverifiable_settings: list[str],
    ) -> None:
        """Print all differences and raise RuntimeError if there are any."""
        mismatched_names = [name for name, _, _ in mismatches]
        if mismatches:
            key_width = max(len("Setting"), *(len(name) for name in mismatched_names))
            config_width = max(
                len("Config"), *(len(configured) for _, configured, _ in mismatches)
            )
            dependencies.print(
                "Model settings differ (Docker configuration, not running process):"
            )
            dependencies.print(
                f"  {'Setting':<{key_width}}  {'Config':<{config_width}}  Container"
            )
            for key, configured, actual in mismatches:
                row = f"  {key:<{key_width}}  {configured:<{config_width}}  {actual}"
                dependencies.print(
                    dependencies.terminal_style(row, code=dependencies.STYLE_ERROR)
                    if key in dependencies.MODEL_SECURITY_WARNINGS
                    else row
                )
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Container settings differ from config: "
                    f"{', '.join(mismatched_names)}.",
                    code=dependencies.STYLE_WARNING,
                )
            )
        if unverifiable_settings:
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Cannot compare container settings: {', '.join(unverifiable_settings)}.",
                    code=(
                        dependencies.STYLE_ERROR
                        if set(unverifiable_settings) & dependencies.MODEL_SECURITY_WARNINGS.keys()
                        else dependencies.STYLE_WARNING
                    ),
                )
            )
        if mismatches or unverifiable_settings:
            dependencies.print(
                "Review the configuration before recreating the container."
            )
            if dependencies.as_bool(model.model_info.get("privileged", False)):
                dependencies.print(
                    dependencies.terminal_style(
                        "Privileged mode is prohibited by socket isolation; "
                        "disable it before recreating.",
                        code=dependencies.STYLE_ERROR,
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
            blocked = mismatched_names + unverifiable_settings
            raise RuntimeError(
                "Cannot reuse container: settings differ from config or "
                f"could not be verified: {', '.join(blocked)}."
            )
        dependencies.print_styled(
            "No differences detected between configured settings and "
            "Docker container configuration.",
            dependencies.STYLE_SUCCESS,
        )

    def _inspect_reused_model_settings(
        self, container_name: str
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """Return the container's Config, HostConfig and command.

        Raises:
            ValueError: If Docker fails or this is not a vLLM container.
        """
        result = dependencies.inspect_container(container_name)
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

        mismatches, unverifiable_settings = self._collect_reused_model_differences(
            model, critical, docker_config, docker_host, command
        )
        try:
            recorded_settings = _read_settings_record(docker_config)
        except (KeyError, TypeError, ValueError):
            unverifiable_settings.append("runtime settings record (missing or invalid)")
            self._report_reused_model_settings(model, mismatches, unverifiable_settings)
            return

        # The record also covers values that cannot be read from the command line,
        # such as the model root, and shows when a secret has changed.
        configured_settings = model_runtime_settings(model, self.config)
        differences = {
            name: (name, configured, actual) for name, configured, actual in mismatches
        }
        for key in sorted(configured_settings.keys() | recorded_settings.keys()):
            configured = configured_settings.get(key)
            recorded = recorded_settings.get(key)
            if configured is not None and recorded is not None:
                if key in differences:
                    continue
                if configured["fingerprint"] == recorded["fingerprint"]:
                    continue
            differences[key] = self._recorded_difference(
                model, key, configured, recorded, docker_config, docker_host, command
            )
        self._report_reused_model_settings(
            model, list(differences.values()), unverifiable_settings
        )

    @staticmethod
    def _recorded_difference(
        model: ModelDeployment,
        key: str,
        configured: dict[str, str] | None,
        recorded: dict[str, str] | None,
        docker_config: dict[str, Any],
        docker_host: dict[str, Any],
        command: list[str],
    ) -> SettingDifference:
        """Describe a setting whose current value differs from the recorded one.

        ``configured`` or ``recorded`` is None if the setting was added or removed
        since the container was created. Docker's own value is shown if it says
        more than the record, which hides JSON values.
        """
        secrets = _model_redaction_values(model, command)
        if configured is None:
            configured_display = "not configured"
        elif key in MODEL_JSON_FIELDS:
            configured_display = _display_configured_model_setting(
                key, model.model_info[key], secrets
            )
        else:
            configured_display = configured["display"]
        container_display = (
            recorded["display"] if recorded is not None else "not configured"
        )

        was_added_or_removed = configured is None or recorded is None
        if key not in MODEL_RUNTIME_FIELDS or not (
            was_added_or_removed or key in MODEL_JSON_FIELDS
        ):
            return key, configured_display, container_display
        setting_values = _model_setting_values(
            key,
            model.model_info.get(key),
            model.model_info,
            docker_config,
            docker_host,
            command,
        )
        if setting_values is None:
            return key, configured_display, container_display
        is_verifiable, _, docker_value = setting_values
        if not is_verifiable:
            return key, configured_display, container_display
        if key not in MODEL_SWITCH_FLAGS:
            docker_display = _display_model_setting(key, docker_value, secrets)
        elif MODEL_SWITCH_FLAGS[key] in command:
            docker_display = "flag passed"
        else:
            docker_display = "flag not passed"
        if recorded is None:
            if docker_value is not None:
                container_display += f" (Docker: {docker_display})"
        elif key in MODEL_JSON_FIELDS:
            container_display = docker_display
        return key, configured_display, container_display

    def _collect_reused_model_differences(
        self,
        model: ModelDeployment,
        critical: set[str],
        docker_config: dict[str, Any],
        docker_host: dict[str, Any],
        command: list[str],
    ) -> tuple[list[SettingDifference], list[str]]:
        """Compare supported fields, keeping unverifiable fields separate."""
        mismatches: list[SettingDifference] = []
        unverifiable_settings: list[str] = []
        secrets = _model_redaction_values(model, command)
        for key, configured in _settings_with_defaults(model, critical).items():
            values = _model_setting_values(
                key, configured, model.model_info, docker_config, docker_host, command
            )
            if values is None:
                continue
            is_verifiable, expected, actual = values
            if not is_verifiable:
                unverifiable_settings.append(key)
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
            unverifiable_settings.append("effective_docker_image")
        elif image != expected_image and not any(
            name == "docker_image" for name, _, _ in mismatches
        ):
            mismatches.append(("effective_docker_image", str(expected_image), image))

        is_verifiable, actual_key = _model_command_argument(command, "--api-key")
        expected_key = model.api_key or os.environ.get("LOCAL_VLLM_API_KEY", "") or None
        if not is_verifiable:
            unverifiable_settings.append("backend_api_key")
        elif actual_key != expected_key:
            mismatches.append(("backend_api_key", "<not displayed>", "<not displayed>"))

        is_verifiable, served_name = _model_command_argument(command, "--served-model-name")
        if not is_verifiable:
            unverifiable_settings.append("served_model_name")
        elif served_name != model.name:
            mismatches.append(
                ("served_model_name", model.name, served_name or "not passed")
            )

        return mismatches, unverifiable_settings

    def _docker_list_container_names(self, *, all_containers: bool) -> list[str]:
        """List Docker container names."""
        command = ["docker", "ps", "--format", "{{.Names}}"]

        if all_containers:
            command = ["docker", "ps", "-a", "--format", "{{.Names}}"]

        result = dependencies.run_command(command, capture=True)

        dependencies.exit_if_command_failed(
            result, "Failed to query Docker containers", exit_code=1
        )

        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def _managed_litellm_container(self) -> tuple[str, str] | None:
        """Return the verified container ID and state, refusing name collisions."""
        name = dependencies.litellm_container_name()
        if name not in self._docker_list_container_names(all_containers=True):
            return None
        result = dependencies.inspect_container(name)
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

        dependencies.exit_if_command_failed(
            result, f"Failed to start existing container: {name}"
        )

        dependencies.print(result.stdout.strip())

    def _docker_stop_container(self, name: str, *, dry_run: bool = False) -> None:
        """Stop a Docker container gracefully."""
        dependencies.print(f"Stopping Docker container: {name}")

        if dry_run:
            dependencies.print("Dry run only. Container was not stopped.")
            return

        result = dependencies.run_command(["docker", "stop", name], capture=True)

        dependencies.exit_if_command_failed(result, f"Failed to stop container: {name}")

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

        dependencies.exit_if_command_failed(
            result, f"Failed to remove container: {name}"
        )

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
            container_name
            for container_name in self._docker_list_container_names(all_containers=True)
            if self._container_matches_model(container_name, model_name)
        ]

    def _find_running_vllm_containers(self, model_name: str) -> list[str]:
        """Find running vLLM container names for a model."""
        return [
            container_name
            for container_name in self._docker_list_container_names(all_containers=False)
            if self._container_matches_model(container_name, model_name)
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
        # The logs belong to another run if the container restarted meanwhile.
        if current.returncode != 0 or current.stdout.strip().split() != state:
            dependencies.print(
                f"WARNING: Container state changed while checking {container}"
            )
            return "unknown"
        return "ready" if ready else "starting"
