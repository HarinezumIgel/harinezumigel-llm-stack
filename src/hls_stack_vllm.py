"""StackVllm methods for the launcher runtime."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import hls_stack_support as dependencies
from hls_container_security import require_non_root_invocation
from hls_stack_base import StackBase
from hls_stack_docker import (
    MODEL_CHUNKED_PREFILL_FLAGS,
    MODEL_SWITCH_FLAGS,
    MODEL_VALUE_FLAGS,
    VLLM_RUNTIME_SETTINGS_LABEL,
    model_runtime_settings_label,
)
from hls_stack_support import ModelDeployment, StartOptions


# Options that _print_vllm_start_summary shows as True or False.
BOOLEAN_OPTIONS = {*MODEL_SWITCH_FLAGS, "enable_chunked_prefill"}


def _json_argument(value: Any) -> str:
    """Return compact JSON; strings are already JSON and stay unchanged."""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))


def _value_option(key: str, value: Any) -> list[str]:
    """Return the vLLM flag for a model_info key, followed by its value."""
    return [MODEL_VALUE_FLAGS[key], str(value)]


def _switch_option(model_info: dict[str, Any], key: str) -> list[str]:
    """Return the vLLM flag for a model_info switch, or nothing if it is off."""
    if dependencies.as_bool(model_info.get(key, False)):
        return [MODEL_SWITCH_FLAGS[key]]
    return []


def _reasoning_settings(model_info: dict[str, Any]) -> tuple[str, Any]:
    """Validate the reasoning options; exit if they are invalid.

    Returns:
        The JSON for --reasoning-config ("" if it is not needed) and the parser.
        A parser nested in reasoning_config is returned as the parser, because
        vLLM expects it in its own flag.
    """
    reasoning_config = model_info.get("reasoning_config")
    reasoning_parser = model_info.get("reasoning_parser")
    if isinstance(reasoning_config, str):
        try:
            reasoning_config = json.loads(reasoning_config)
        except json.JSONDecodeError:
            dependencies.print("ERROR: model_info.reasoning_config must be valid JSON.")
            sys.exit(1)

    if reasoning_config is None:
        # Also reached for the JSON string "null".
        return "", reasoning_parser
    if not isinstance(reasoning_config, dict):
        dependencies.print(
            "ERROR: model_info.reasoning_config must be an object or JSON string, "
            "containing an object."
        )
        sys.exit(1)

    # Copy it, so removing the parser does not change the loaded configuration.
    vllm_config = dict(cast(dict[str, Any], reasoning_config))
    if "enable_reasoning" in vllm_config or "enable_thinking" in vllm_config:
        dependencies.print(
            "ERROR: model_info.reasoning_config no longer accepts "
            "enable_reasoning/enable_thinking. "
            "Use reasoning_parser, reasoning_start_str, and/or reasoning_end_str."
        )
        sys.exit(1)
    nested_parser = vllm_config.pop("reasoning_parser", None)
    if reasoning_parser and nested_parser and reasoning_parser != nested_parser:
        dependencies.print(
            "ERROR: model_info.reasoning_parser conflicts with "
            "model_info.reasoning_config.reasoning_parser."
        )
        sys.exit(1)
    config_argument = _json_argument(vllm_config) if vllm_config else ""
    return config_argument, reasoning_parser or nested_parser


def _summary_option(model_info: dict[str, Any], key: str, command: list[str]) -> str:
    """Describe a vLLM option and whether its flag is part of the command."""
    value = model_info.get(key)
    if value is None:
        if key == "trust_remote_code":
            return "False (vLLM default; --trust-remote-code not passed)"
        return "not set (vLLM default)"
    if key in BOOLEAN_OPTIONS:
        value = dependencies.as_bool(value)
    if key == "enable_chunked_prefill":
        flags = list(MODEL_CHUNKED_PREFILL_FLAGS.values())
    elif key in MODEL_SWITCH_FLAGS:
        flags = [MODEL_SWITCH_FLAGS[key]]
    else:
        flags = [MODEL_VALUE_FLAGS[key]]
    if not any(flag in command for flag in flags):
        return f"{value} (configured; flag not passed, vLLM default applies)"
    return f"{value} (configured)"


def _launcher_option(model_info: dict[str, Any], key: str, value: object) -> str:
    """Describe a setting for which the launcher always passes a value."""
    source = "configured" if model_info.get(key) is not None else "launcher default"
    return f"{value} ({source})"


def _print_setting(label: str, value: object, *, warning: bool = False) -> None:
    """Print one aligned line of the startup summary."""
    text = f'{label + ":":<29} {value}'
    if warning:
        dependencies.print_styled(text, dependencies.STYLE_WARNING)
    else:
        dependencies.print(text)


def _print_options(
    model_info: dict[str, Any], command: list[str], options: tuple[tuple[str, str], ...]
) -> None:
    """Print a (label, model_info key) list of vLLM options."""
    for label, key in options:
        _print_setting(label, _summary_option(model_info, key, command))


class StackVllm(StackBase):
    """vLLM container lifecycle."""

    def _model_preflight_checks(
        self, model: ModelDeployment
    ) -> dependencies.PreflightChecks:
        """Return checks for the model's own image, or the shared ones."""
        image = model.model_info.get("docker_image")
        return (
            dependencies.PreflightChecks(image, dependencies.run_command)
            if image is not None
            else self.preflight_checks
        )

    def _build_vllm_command(
        self,
        model: ModelDeployment,
        model_dir: Path,
        port: int | None,
        runtime: dict[str, int | float | str | None],
    ) -> list[str]:
        """Build the Docker command for a vLLM backend."""
        model_info = model.model_info
        dependencies.validate_model_info(model.name, model_info)
        dependencies.validate_socket_isolation(model.name, model_info)
        dependencies.validate_socket_root(dependencies.INSTALLED_BASE / "sockets")

        command = self._docker_run_arguments(model)
        # Checkpoints are mounted at /models, see VLLM_MODEL_VOLUME.
        if dependencies.as_bool(model_info.get("use_rust_frontend", False)):
            command.extend(["vllm-rs", "serve", f"/models/{model_dir.name}"])
        else:
            command.extend(
                [
                    "python3",
                    "-u",
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    f"/models/{model_dir.name}",
                ]
            )
        command.extend(self._vllm_server_arguments(model, runtime))

        api_key = model.api_key or os.environ.get("LOCAL_VLLM_API_KEY", "")
        if api_key:
            command.extend(["--api-key", api_key])
        return command

    def _docker_run_arguments(self, model: ModelDeployment) -> list[str]:
        """Return the command up to the image and its environment cleanup."""
        model_info = model.model_info
        socket_path = dependencies.vllm_socket_path(model.name)
        cache_parts = self.config.vllm_cache_volume.split(":")
        if len(cache_parts) not in (2, 3) or not all(cache_parts):
            raise ValueError("VLLM_CACHE_VOLUME must be SOURCE:DESTINATION[:OPTIONS]")
        # The container runs as a non-root user, who may be unable to reach the
        # configured destination. Mount the same cache again where HF_HOME points.
        non_root_cache_volume = ":".join(
            [cache_parts[0], "/tmp/hls-hf-cache", *cache_parts[2:]]
        )

        command = [
            "docker",
            "run",
            "-d",
            "--pull=never",
            "--name",
            dependencies.vllm_container_name(model.name),
            "--label",
            f"{VLLM_RUNTIME_SETTINGS_LABEL}={model_runtime_settings_label(model, self.config)}",
            "--runtime=nvidia",
            "--gpus=all",
            "--network=none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ]

        ipc_arg = dependencies.docker_ipc_arg(model_info.get("ipc"))
        command.append(ipc_arg or "--ipc=private")

        engine_ready_timeout = model_info.get("engine_ready_timeout_s")
        if engine_ready_timeout is not None:
            command.extend(
                ["-e", f"VLLM_ENGINE_READY_TIMEOUT_S={engine_ready_timeout}"]
            )

        image = model_info.get("docker_image", self.config.vllm_docker_image)
        command.extend(
            [
                "--mount",
                f"type=bind,src={socket_path.parent},dst=/run/hls-socket",
                "-v",
                self.config.vllm_model_volume,
                "-v",
                self.config.vllm_cache_volume,
                "-v",
                non_root_cache_volume,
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
                "--entrypoint",
                "env",
                image,
                # Some NVIDIA images export internal VLLM_* vars that newer vLLM
                # versions don't recognize. Remove them for a clean startup.
                "-u",
                "VLLM_VERSION",
                "-u",
                "VLLM_FLASH_ATTN_SRC_DIR",
                "-u",
                "VLLM_LOG_LEVEL",
            ]
        )
        return command

    @staticmethod
    def _vllm_server_arguments(
        model: ModelDeployment, runtime: dict[str, int | float | str | None]
    ) -> list[str]:
        """Return the vLLM options for a model's settings.

        Settings that are not configured are left out, so vLLM's defaults apply.
        """
        model_info = model.model_info
        arguments = [
            "--served-model-name",
            model.name,
            *_value_option("dtype", runtime.get("dtype", "auto")),
            *_value_option(
                "max_model_len",
                model_info.get("max_model_len") or runtime["context_length"],
            ),
            *_value_option("gpu_memory_utilization", runtime["gpu_memory_utilization"]),
            "--uds",
            "/run/hls-socket/model.sock",
        ]

        if model_info.get("tensor_parallel_size") is not None:
            arguments += _value_option(
                "tensor_parallel_size", model_info["tensor_parallel_size"]
            )
        arguments += _switch_option(model_info, "disable_flashinfer_autotune")
        if model_info.get("max_num_batched_tokens") is not None:
            arguments += _value_option(
                "max_num_batched_tokens", model_info["max_num_batched_tokens"]
            )
        if runtime.get("max_num_seqs") is not None:
            arguments += _value_option("max_num_seqs", runtime["max_num_seqs"])
        arguments += _switch_option(model_info, "enforce_eager")
        arguments += _switch_option(model_info, "trust_remote_code")
        arguments += _switch_option(model_info, "enable_prefix_caching")
        if model_info.get("enable_chunked_prefill") is not None:
            # Unlike the other switches, this one also has a flag for "off".
            enabled = dependencies.as_bool(model_info["enable_chunked_prefill"])
            arguments.append(MODEL_CHUNKED_PREFILL_FLAGS[enabled])
        if model_info.get("attention_backend"):
            arguments += _value_option(
                "attention_backend", model_info["attention_backend"]
            )
        for key in (
            "attention_config",
            "compilation_config",
            "structured_outputs_config",
        ):
            if model_info.get(key):
                arguments += _value_option(key, _json_argument(model_info[key]))

        generation_config, generation_overrides = model.generation_settings()
        arguments += _value_option("generation_config", generation_config)
        if generation_overrides is not None:
            arguments += _value_option(
                "override_generation_config", generation_overrides
            )
        for key in ("quantization", "load_format", "kv_cache_dtype"):
            if model_info.get(key):
                arguments += _value_option(key, model_info[key])
        arguments += _switch_option(model_info, "enable_auto_tool_choice")

        reasoning_config, reasoning_parser = _reasoning_settings(model_info)
        if reasoning_config:
            arguments += _value_option("reasoning_config", reasoning_config)
        if model_info.get("tool_call_parser"):
            arguments += _value_option(
                "tool_call_parser", model_info["tool_call_parser"]
            )
        if reasoning_parser:
            arguments += _value_option("reasoning_parser", reasoning_parser)
        if model_info.get("speculative_config"):
            arguments += _value_option(
                "speculative_config", _json_argument(model_info["speculative_config"])
            )
        return arguments

    def _print_vllm_start_summary(
        self,
        model: ModelDeployment,
        model_dir: Path,
        port: int | None,
        runtime: dict[str, int | float | str | None],
        command: list[str],
    ) -> None:
        """Print a readable vLLM startup summary."""
        dependencies.print(f"=== Starting vLLM model: {model.name} ===")
        dependencies.print_styled(
            "WARNING: Existing containers retain their original settings; "
            "configuration changes require --start --recreate.",
            dependencies.STYLE_WARNING,
        )

        self._print_container_summary(model)
        _print_setting("Model directory", model_dir)
        _print_setting("Directory basename", model_dir.name)
        _print_setting("Served model name", model.name)
        _print_setting("License", model.license)
        _print_setting("Upstream", model.upstream)
        _print_setting("Socket", dependencies.vllm_socket_path(model.name))
        _print_setting("Context length", runtime["context_length"])
        _print_setting(
            "vLLM max model length",
            _launcher_option(
                model.model_info,
                "max_model_len",
                model.model_info.get("max_model_len") or runtime["context_length"],
            ),
        )
        _print_setting("Max input tokens", runtime["max_input_tokens"])
        _print_setting("Max output tokens", runtime["max_output_tokens"])
        _print_setting("GPU memory utilization", runtime["gpu_memory_utilization"])
        self._print_vllm_option_summary(model, runtime, command)
        dependencies.print()
        dependencies.print("Docker run command:")
        dependencies.print("  " + shlex.join(dependencies.redact_command(command)))

    def _print_container_summary(self, model: ModelDeployment) -> None:
        """Print the image, container name and isolation settings."""
        model_info = model.model_info
        ipc_arg = dependencies.docker_ipc_arg(model_info.get("ipc"))
        ipc_mode = (
            f"{ipc_arg.split('=', 1)[1]} (configured)"
            if ipc_arg
            else "private (launcher default)"
        )

        privileged = model_info.get("privileged")
        if privileged is None:
            privileged_display = "False (Docker default; --privileged not passed)"
        elif dependencies.as_bool(privileged):
            privileged_display = "True (configured)"
        else:
            privileged_display = "False (configured; --privileged not passed)"
        image_source = (
            "model override"
            if model_info.get("docker_image") is not None
            else "shared setting"
        )
        _print_setting(
            "Docker image",
            f"{model_info.get('docker_image', self.config.vllm_docker_image)} ({image_source})",
        )
        _print_setting("Container", dependencies.vllm_container_name(model.name))
        _print_setting("Docker IPC mode", ipc_mode)
        _print_setting(
            "Docker privileged",
            privileged_display,
            warning=dependencies.as_bool(privileged),
        )
        _print_setting(
            "Rust frontend",
            _launcher_option(
                model_info,
                "use_rust_frontend",
                dependencies.as_bool(model_info.get("use_rust_frontend", False)),
            ),
        )

    @staticmethod
    def _print_vllm_option_summary(
        model: ModelDeployment,
        runtime: dict[str, int | float | str | None],
        command: list[str],
    ) -> None:
        """Print each vLLM option with its value and where the value comes from."""
        model_info = model.model_info
        timeout = model_info.get("engine_ready_timeout_s")
        _print_setting(
            "Engine ready timeout",
            (
                f"{timeout} seconds (configured)"
                if timeout is not None
                else "not set (vLLM default)"
            ),
        )
        _print_options(
            model_info,
            command,
            (
                ("Tensor parallel size", "tensor_parallel_size"),
                ("Max num batched tokens", "max_num_batched_tokens"),
                ("Max num seqs", "max_num_seqs"),
            ),
        )
        _print_setting(
            "Data type", _launcher_option(model_info, "dtype", runtime["dtype"])
        )
        _print_options(
            model_info, command, (("Enforce eager", "enforce_eager"),)
        )
        _print_setting(
            "Trust remote code",
            _summary_option(model_info, "trust_remote_code", command),
            warning=dependencies.as_bool(model_info.get("trust_remote_code", False)),
        )
        _print_options(
            model_info,
            command,
            (
                ("Enable prefix caching", "enable_prefix_caching"),
                ("Disable FlashInfer autotune", "disable_flashinfer_autotune"),
                ("Chunked prefill", "enable_chunked_prefill"),
                ("Attention backend", "attention_backend"),
                ("Attention config", "attention_config"),
                ("Compilation config", "compilation_config"),
                ("Structured outputs config", "structured_outputs_config"),
            ),
        )
        generation_config, _ = model.generation_settings()
        _print_setting(
            "Generation config",
            _launcher_option(model_info, "generation_config", generation_config),
        )

        sampling_info = dependencies.format_sampling_parameters(
            cast(dict[str, Any], model_info.get("override_generation_config") or {}),
            model.litellm_params or {},
        )
        if sampling_info:
            _print_setting("Sampling parameters", ", ".join(sampling_info))

        _print_options(
            model_info,
            command,
            (
                ("Auto tool choice", "enable_auto_tool_choice"),
                ("Reasoning config", "reasoning_config"),
                ("Tool call parser", "tool_call_parser"),
            ),
        )
        reasoning_parser = model_info.get("reasoning_parser")
        if reasoning_parser is None and "--reasoning-parser" in command:
            parser = command[command.index("--reasoning-parser") + 1]
            reasoning_display = f"{parser} (configured in reasoning_config)"
        else:
            reasoning_display = _summary_option(model_info, "reasoning_parser", command)
        _print_setting("Reasoning parser", reasoning_display)
        _print_options(
            model_info,
            command,
            (
                ("Speculative config", "speculative_config"),
                ("Quantization", "quantization"),
                ("Load format", "load_format"),
                ("KV cache dtype", "kv_cache_dtype"),
            ),
        )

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
        try:
            require_non_root_invocation()
        except ValueError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)
        dependencies.validate_model_info(model.name, model.model_info)
        self._require_recreate_allowed(model, options)

        try:
            model_dir = self._find_model_dir(model, dry_run=options.dry_run)
        except RuntimeError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)
        container_name = dependencies.vllm_container_name(model.name)
        existing_state = self._docker_container_state(container_name)
        self._warn_model_security_settings(
            model,
            container_name,
            reuse=existing_state is not None and not options.recreate,
        )
        if existing_state is not None and not options.recreate:
            self._require_reusable_container(model, container_name)

        try:
            command = self._build_vllm_command(
                model,
                model_dir,
                options.port,
                options.runtime,
            )
        except ValueError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)

        dependencies.validate_model_requirements(model.name, model.model_info)

        image_checks = self._model_preflight_checks(model)
        if existing_state != "running" or options.recreate:
            try:
                image_checks.check_image_available()
            except RuntimeError as exc:
                dependencies.print(f"ERROR: {exc}")
                sys.exit(1)
            self._report_available_image_updates(image_checks)

        if existing_state is not None:
            already_running = self._handle_existing_container(
                model, options, container_name, existing_state
            )
            if already_running:
                return

        self._check_start_memory(model, options)
        image_checks.check_nvidia_driver(dry_run=options.dry_run)
        if not options.dry_run:
            try:
                dependencies.prepare_model_socket(
                    dependencies.vllm_socket_path(model.name)
                )
            except (OSError, ValueError) as exc:
                dependencies.print(
                    f"ERROR: Cannot prepare socket for {model.name}: {exc}"
                )
                sys.exit(1)
        # A stopped container that may not be reused has already caused an exit.
        if existing_state is not None and not options.recreate:
            self._docker_start_container(container_name, dry_run=options.dry_run)
            self._print_container_reuse_notice(container_name, model.name, options.port)
            return

        self._print_vllm_start_summary(
            model, model_dir, options.port, options.runtime, command
        )

        if not options.dry_run:
            # docker run -d is bounded: wait for container creation, not model loading.
            result = dependencies.run_command(command)
            dependencies.exit_if_command_failed(
                result, f"Docker launch failed for {container_name}"
            )
            dependencies.print(result.stdout.strip())

    @staticmethod
    def _require_recreate_allowed(
        model: ModelDeployment, options: StartOptions
    ) -> None:
        """Exit if --recreate is used without rebuild: true on the model entry."""
        if not options.recreate or model.allow_rebuild:
            return
        if not model.rebuild_key_present:
            dependencies.print(
                f"ERROR: --recreate is blocked for model '{model.name}': "
                "rebuild: true must be specified at the model entry level in config.yaml"
            )
        else:
            dependencies.print(
                f"ERROR: --recreate is blocked for model '{model.name}' "
                "(set top-level rebuild: true in config.yaml to allow recreate)"
            )
        sys.exit(1)

    def _require_reusable_container(
        self, model: ModelDeployment, container_name: str
    ) -> None:
        """Exit unless the container matches the configuration and is isolated."""
        try:
            self._compare_reused_model_settings(model, container_name)
            self._validate_socket_container(model, container_name)
        except RuntimeError as exc:
            dependencies.print(f"ERROR: {exc}")
            dependencies.print_styled(
                "Review the configuration.", dependencies.STYLE_RISK
            )
            dependencies.print_styled(
                dependencies.RISK_RECREATE_WARNING, dependencies.STYLE_RISK
            )
            sys.exit(1)

    def _report_available_image_updates(
        self, image_checks: dependencies.PreflightChecks
    ) -> None:
        """Print a short update notice, at most once per image and command."""
        if image_checks.image in self._startup_image_updates_checked:
            return
        image_warning = image_checks.check_image_update()
        tag_warning = image_checks.check_newer_image_tags()
        self._startup_image_updates_checked.add(image_checks.image)

        # Each check returns None, a found update, or the reason why it failed.
        newer_image_found = False
        check_incomplete = False
        for warning, update_text in (
            (image_warning, "differs from the local image"),
            (tag_warning, "Newer tags for "),
        ):
            if warning is None:
                continue
            if update_text in warning:
                newer_image_found = True
            else:
                check_incomplete = True
        if not newer_image_found and not check_incomplete:
            return
        message = (
            "Newer images are available; compatibility is not verified."
            if newer_image_found
            else "The image update check could not be completed."
        )
        if newer_image_found and check_incomplete:
            message += " Some update checks could not be completed."
        dependencies.print(
            f"update: {message} "
            f"Run {dependencies.program_name()} --check-config for details."
        )

    def _handle_existing_container(
        self,
        model: ModelDeployment,
        options: StartOptions,
        container_name: str,
        existing_state: str,
    ) -> bool:
        """Remove, keep or prepare to reuse the model's existing container.

        Returns:
            True if the container is already running and nothing must be started.
        """
        dependencies.print()
        dependencies.print("=== Existing container found ===")
        dependencies.print(f"Container: {container_name}")
        dependencies.print(f"State:     {existing_state}")
        dependencies.print()

        if options.recreate:
            dependencies.print("--recreate was supplied.")
            if existing_state == "running":
                self._docker_stop_container(container_name, dry_run=options.dry_run)
            self._docker_remove_container(container_name, dry_run=options.dry_run)
            return False

        if existing_state == "running":
            dependencies.print(f"Container already running: {container_name}")
            dependencies.print("No duplicate vLLM instance will be started.")
            self._print_container_reuse_notice(container_name, model.name, options.port)
            return True

        if options.reuse_existing:
            dependencies.print(f"Container exists but is not running: {container_name}")
            dependencies.print("Reusing it by starting the existing container.")
            return False

        dependencies.print(
            f"ERROR: Container already exists but is not running: {container_name}"
        )
        dependencies.print(f"Use --recreate or docker start {container_name}")
        sys.exit(1)

    def _check_start_memory(
        self, model: ModelDeployment, options: StartOptions
    ) -> None:
        """Exit if the model's configured GPU memory share is not available."""
        gpu_memory_utilization = options.runtime.get("gpu_memory_utilization")
        if not isinstance(gpu_memory_utilization, (int, float)):
            dependencies.print(
                "ERROR: Missing valid GPU memory utilization for preflight."
            )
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

    def _stop_vllm_containers(
        self,
        containers: list[str],
        label: str,
        remaining: Callable[[], list[str]],
        *,
        dry_run: bool,
    ) -> None:
        """Stop the containers together and wait until ``remaining`` is empty."""
        for container in containers:
            dependencies.print(f"  {container}")
        if dry_run:
            dependencies.print("\nDry run only. No containers stopped.")
            return
        result = dependencies.run_command(["docker", "stop"] + containers, capture=True)
        dependencies.exit_if_command_failed(
            result, "Failed to stop container(s)", exit_code=1
        )
        dependencies.print("\nStopped:")
        dependencies.print(result.stdout.strip())
        self._wait_for_stop(label, remaining)

    def stop_vllm(self, model_name: str, *, dry_run: bool = False) -> None:
        """Stop running vLLM containers for one model.

        Safety:
        - Only stops the configured model's socket container
        - Does not remove containers (can be restarted)
        - Respects dry_run flag
        """
        containers = self._find_running_vllm_containers(model_name)

        if not containers:
            dependencies.print(
                f"No running vLLM containers found for model: {model_name}"
            )
            return

        dependencies.print(f"\n=== Stopping vLLM model: {model_name} ===")

        self._stop_vllm_containers(
            containers,
            f"vLLM model {model_name}",
            partial(self._find_running_vllm_containers, model_name),
            dry_run=dry_run,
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

        running_containers = sorted(set(containers))

        if not running_containers:
            dependencies.print(
                "No running vLLM containers found for configured models."
            )
            return

        dependencies.print("\n=== Stopping all configured vLLM containers ===")

        self._stop_vllm_containers(
            running_containers,
            "all configured vLLM models",
            lambda: [
                container
                for model_name in self.models
                for container in self._find_running_vllm_containers(model_name)
            ],
            dry_run=dry_run,
        )
