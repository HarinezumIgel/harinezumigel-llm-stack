"""StackDocker methods for the launcher runtime."""

from __future__ import annotations

import datetime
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
MODEL_JSON_FIELDS = {
    "attention_config",
    "compilation_config",
    "structured_outputs_config",
    "override_generation_config",
    "reasoning_config",
    "speculative_config",
}


def _is_vllm_command(command: list[str]) -> bool:
    for index, arg in enumerate(command[:-1]):
        if arg == "-m" and command[index + 1] == "vllm.entrypoints.openai.api_server":
            return any(Path(item).name in ("python", "python3") for item in command[:index])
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


def _display_model_setting(key: str, value: object) -> str:
    if value is None:
        return "not passed"
    if key in MODEL_JSON_FIELDS:
        # JSON may contain secrets; only display known-safe speculative options.
        if key == "speculative_config" and isinstance(value, dict):
            speculative = cast(dict[str, Any], value)
            numeric_keys = {
                "num_speculative_tokens", "prompt_lookup_min", "prompt_lookup_max",
            }
            if all(
                (name == "method" and item in ("ngram", "mtp", "dflash"))
                or (
                    name in numeric_keys
                    and dependencies._is_positive_integer(item)  # pyright: ignore[reportPrivateUsage]
                )
                for name, item in speculative.items()
            ):
                return json.dumps(speculative, separators=(",", ":"))
        return "<not displayed>"
    return str(value).replace("\n", "\\n").replace("\r", "\\r")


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
            parser_known, parser = _model_command_argument(command, "--reasoning-parser")
            known = known and parser_known
            if not expected:
                expected = None
            if nested is not None:
                expected = (expected, nested)
                actual = (actual, parser)
        elif expected == {} and key != "override_generation_config":
            expected = None
        return known, expected, actual
    except (ValueError, TypeError):
        return False, configured, actual


def _model_setting_values(
    key: str, configured: object, model_info: dict[str, Any],
    docker_config: dict[str, Any], docker_host: dict[str, Any], command: list[str],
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
        actual_dir = Path(actual).name if actual is not None else None
        return known, Path(str(configured)).name, actual_dir
    if key in MODEL_SWITCH_FLAGS:
        flag = MODEL_SWITCH_FLAGS[key]
        return command.count(flag) <= 1, dependencies.as_bool(configured), flag in command
    if key == "enable_chunked_prefill":
        enabled = "--enable-chunked-prefill" in command
        disabled = "--no-enable-chunked-prefill" in command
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
        if not all(isinstance(arg, str) for arg in command_items) or not _is_vllm_command(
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
            dependencies.print(dependencies.terminal_style(dependencies.RISK_WARNING, code="0;91"))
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
                    "use --start --recreate"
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
                or cast("list[object]", command)[cast("list[object]", command).index("--uds") + 1]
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
        self, model: ModelDeployment, critical: set[str],
        mismatches: list[tuple[str, str, str]], unknown: list[str],
    ) -> None:
        if mismatches:
            key_width = max(len("Setting"), *(len(row[0]) for row in mismatches))
            config_width = max(len("Config"), *(len(row[1]) for row in mismatches))
            dependencies.print("Model settings differ (Docker configuration, not running process):")
            dependencies.print(f"  {'Setting':<{key_width}}  {'Config':<{config_width}}  Container")
            for key, configured, actual in mismatches:
                dependencies.print(f"  {key:<{key_width}}  {configured:<{config_width}}  {actual}")
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Container settings differ from config: "
                    f"{', '.join(row[0] for row in mismatches)}.",
                    code="33",
                )
            )
            if not model.allow_rebuild:
                dependencies.print(
                    "First set rebuild: true at the model entry level in config.yaml."
                )
            dependencies.print(
                "Recreate to apply settings: harinezumigel-llm-stack "
                f"{shlex.quote(model.name)} --start --recreate"
            )
        if unknown:
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Cannot compare container settings: {', '.join(unknown)}.",
                    code="33",
                )
            )
        # A critical setting must be both verifiable and equal before reuse.
        blocked = critical.intersection({row[0] for row in mismatches}.union(unknown))
        if blocked:
            raise RuntimeError(
                "Cannot reuse container: critical settings differ from config or "
                f"could not be verified: {', '.join(sorted(blocked))}."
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
            if critical:
                raise RuntimeError(
                    f"Cannot verify critical container settings for {container_name}: "
                    f"{exc}. Reuse is blocked."
                ) from exc
            dependencies.print(
                dependencies.terminal_style(
                    f"WARNING: Cannot compare model settings for {container_name}: {exc}.",
                    code="33",
                )
            )
            return

        mismatches, unknown = self._collect_reused_model_differences(
            model, critical, docker_config, docker_host, command
        )
        self._report_reused_model_settings(model, critical, mismatches, unknown)

    def _collect_reused_model_differences(
        self, model: ModelDeployment, critical: set[str],
        docker_config: dict[str, Any], docker_host: dict[str, Any], command: list[str],
    ) -> tuple[list[tuple[str, str, str]], list[str]]:
        """Compare supported fields, keeping unverifiable fields separate."""
        mismatches: list[tuple[str, str, str]] = []
        unknown: list[str] = []
        settings = dict(model.model_info)
        for setting in critical & dependencies.MODEL_SECURITY_WARNINGS.keys():
            settings.setdefault(setting, False)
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
                        _display_model_setting(
                            key,
                            (
                                configured
                                if key not in MODEL_JSON_FIELDS
                                else (
                                    json.loads(configured)
                                    if isinstance(configured, str)
                                    else configured
                                )
                            ),
                        ),
                        _display_model_setting(key, actual),
                    )
                )

        return mismatches, unknown

    def _docker_port_in_use(self, port: int) -> bool:
        """Return True if a Docker container already publishes the port."""
        result = dependencies.run_command(["docker", "ps", "--format", "{{.Ports}}"], capture=True)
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
                result.stdout, name, dependencies.LITELLM_CONTAINER_LABEL,
                dependencies.litellm_container_identity(),
            )
        except (ValueError, KeyError, TypeError) as exc:
            dependencies.print(f"ERROR: Cannot safely manage LiteLLM container {name}: {exc}")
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
        return self._is_safe_log_path(Path(log_path), allowed_root=dependencies.DOCKER_LOG_ROOT)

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
            dependencies.print(f"WARNING: Cannot determine latest start for {container}")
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
            dependencies.print(f"WARNING: Cannot read startup logs for {container}: {exc}")
            return "unknown"
        if returncode != 0:
            dependencies.print(
                f"WARNING: Cannot read startup logs for {container} (exit {returncode})"
            )
            return "unknown"
        current = dependencies.run_command(inspect_command, capture=True)
        if current.returncode != 0 or current.stdout.strip().split() != state:
            dependencies.print(f"WARNING: Container state changed while checking {container}")
            return "unknown"
        return "ready" if ready else "starting"

    def _litellm_readiness(self, pids: list[str]) -> str:
        """Match timestamped Uvicorn startup messages to current proxy processes."""
        starts: dict[str, float] = {}
        for pid in pids:
            result = dependencies.run_command(["ps", "-o", "etimes=", "-p", pid], capture=True)
            elapsed = result.stdout.strip()
            if result.returncode != 0 or not elapsed.isascii() or not elapsed.isdigit():
                dependencies.print(f"WARNING: Cannot determine start time for LiteLLM PID {pid}")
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
