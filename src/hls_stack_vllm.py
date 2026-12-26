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


class StackVllm(StackBase):
    """vLLM container lifecycle."""

    def _model_preflight_checks(
        self, model: ModelDeployment
    ) -> dependencies.PreflightChecks:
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
        raw_info = model.model_info
        dependencies.validate_model_info(model.name, raw_info)
        dependencies.validate_socket_isolation(model.name, raw_info)
        ipc_arg = dependencies.docker_ipc_arg(raw_info.get("ipc"))
        dependencies.validate_socket_root(dependencies.INSTALLED_BASE / "sockets")
        socket_path = dependencies.vllm_socket_path(model.name)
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
        if dependencies.as_bool(raw_info.get("use_rust_frontend", False)):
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
        command.extend(
            [
                "--served-model-name",
                model.name,
                MODEL_VALUE_FLAGS["dtype"],
                str(runtime.get("dtype", "auto")),
                MODEL_VALUE_FLAGS["max_model_len"],
                str(raw_info.get("max_model_len") or runtime["context_length"]),
                MODEL_VALUE_FLAGS["gpu_memory_utilization"],
                str(runtime["gpu_memory_utilization"]),
                "--uds",
                "/run/hls-socket/model.sock",
            ]
        )

        if raw_info.get("tensor_parallel_size") is not None:
            command.extend(
                [
                    MODEL_VALUE_FLAGS["tensor_parallel_size"],
                    str(raw_info["tensor_parallel_size"]),
                ]
            )

        if dependencies.as_bool(raw_info.get("disable_flashinfer_autotune", False)):
            command.append(MODEL_SWITCH_FLAGS["disable_flashinfer_autotune"])

        max_num_batched_tokens = raw_info.get("max_num_batched_tokens")

        if max_num_batched_tokens is not None:
            command.extend(
                [
                    MODEL_VALUE_FLAGS["max_num_batched_tokens"],
                    str(max_num_batched_tokens),
                ]
            )

        max_num_seqs = runtime.get("max_num_seqs")

        if max_num_seqs is not None:
            command.extend([MODEL_VALUE_FLAGS["max_num_seqs"], str(max_num_seqs)])

        if dependencies.as_bool(raw_info.get("enforce_eager", False)):
            command.append(MODEL_SWITCH_FLAGS["enforce_eager"])

        if dependencies.as_bool(raw_info.get("trust_remote_code", False)):
            command.append(MODEL_SWITCH_FLAGS["trust_remote_code"])

        if dependencies.as_bool(raw_info.get("enable_prefix_caching", False)):
            command.append(MODEL_SWITCH_FLAGS["enable_prefix_caching"])

        if raw_info.get("enable_chunked_prefill") is not None:
            command.append(
                MODEL_CHUNKED_PREFILL_FLAGS[
                    dependencies.as_bool(raw_info["enable_chunked_prefill"])
                ]
            )

        if raw_info.get("attention_backend"):
            command.extend(
                [
                    MODEL_VALUE_FLAGS["attention_backend"],
                    str(raw_info["attention_backend"]),
                ]
            )

        attention_config = raw_info.get("attention_config")

        if attention_config:
            if not isinstance(attention_config, str):
                attention_config = json.dumps(attention_config, separators=(",", ":"))
            command.extend([MODEL_VALUE_FLAGS["attention_config"], attention_config])

        for config_key in ("compilation_config", "structured_outputs_config"):
            config_value = raw_info.get(config_key)
            if config_value:
                if not isinstance(config_value, str):
                    config_value = json.dumps(config_value, separators=(",", ":"))
                command.extend([MODEL_VALUE_FLAGS[config_key], config_value])

        generation_config, generation_overrides_arg = model.generation_settings()
        command.extend([MODEL_VALUE_FLAGS["generation_config"], generation_config])
        if generation_overrides_arg is not None:
            command.extend(
                [
                    MODEL_VALUE_FLAGS["override_generation_config"],
                    generation_overrides_arg,
                ]
            )
        if raw_info.get("quantization"):
            command.extend(
                [MODEL_VALUE_FLAGS["quantization"], str(raw_info["quantization"])]
            )

        if raw_info.get("load_format"):
            command.extend(
                [MODEL_VALUE_FLAGS["load_format"], str(raw_info["load_format"])]
            )

        if raw_info.get("kv_cache_dtype"):
            command.extend(
                [MODEL_VALUE_FLAGS["kv_cache_dtype"], str(raw_info["kv_cache_dtype"])]
            )

        if dependencies.as_bool(raw_info.get("enable_auto_tool_choice", False)):
            command.append(MODEL_SWITCH_FLAGS["enable_auto_tool_choice"])

        reasoning_config_value = raw_info.get("reasoning_config")
        reasoning_parser = raw_info.get("reasoning_parser")
        reasoning_config_arg = ""

        if isinstance(reasoning_config_value, str):
            try:
                reasoning_config_value = json.loads(reasoning_config_value)
            except json.JSONDecodeError:
                dependencies.print(
                    "ERROR: model_info.reasoning_config must be valid JSON."
                )
                sys.exit(1)

        if isinstance(reasoning_config_value, dict):
            normalized_reasoning_config: dict[str, Any] = dict(
                cast(dict[str, Any], reasoning_config_value)
            )

            if (
                "enable_reasoning" in normalized_reasoning_config
                or "enable_thinking" in normalized_reasoning_config
            ):
                dependencies.print(
                    "ERROR: model_info.reasoning_config no longer accepts "
                    "enable_reasoning/enable_thinking. "
                    "Use reasoning_parser, reasoning_start_str, and/or reasoning_end_str."
                )
                sys.exit(1)

            nested_parser = normalized_reasoning_config.pop("reasoning_parser", None)
            if reasoning_parser and nested_parser and reasoning_parser != nested_parser:
                dependencies.print(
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
            dependencies.print(
                "ERROR: model_info.reasoning_config must be an object or JSON string, "
                "containing an object."
            )
            sys.exit(1)

        if reasoning_config_arg:
            command.extend(
                [MODEL_VALUE_FLAGS["reasoning_config"], reasoning_config_arg]
            )

        if raw_info.get("tool_call_parser"):
            command.extend(
                [
                    MODEL_VALUE_FLAGS["tool_call_parser"],
                    str(raw_info["tool_call_parser"]),
                ]
            )

        if reasoning_parser:
            command.extend(
                [MODEL_VALUE_FLAGS["reasoning_parser"], str(reasoning_parser)]
            )

        speculative_config = raw_info.get("speculative_config")

        if speculative_config:
            if not isinstance(speculative_config, str):
                speculative_config = json.dumps(
                    speculative_config, separators=(",", ":")
                )
            command.extend(
                [MODEL_VALUE_FLAGS["speculative_config"], speculative_config]
            )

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
        ipc_arg = dependencies.docker_ipc_arg(raw_info.get("ipc"))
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
                value = dependencies.as_bool(value)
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
        elif dependencies.as_bool(privileged):
            privileged_display = "True (configured)"
        else:
            privileged_display = "False (configured; --privileged not passed)"

        dependencies.print(f"=== Starting vLLM model: {model.name} ===")
        dependencies.print(
            dependencies.terminal_style(
                "WARNING: Existing containers retain their original settings; "
                "configuration changes require --start --recreate.",
                code="33",
            )
        )

        def line(label: str, value: object, *, warning: bool = False) -> None:
            text = f'{label + ":":<29} {value}'
            dependencies.print(
                dependencies.terminal_style(text, code="33") if warning else text
            )

        image_source = (
            "model override"
            if raw_info.get("docker_image") is not None
            else "shared setting"
        )
        line(
            "Docker image",
            f"{raw_info.get('docker_image', self.config.vllm_docker_image)} ({image_source})",
        )
        line("Container", dependencies.vllm_container_name(model.name))
        line("Docker IPC mode", ipc_mode)
        line(
            "Docker privileged",
            privileged_display,
            warning=dependencies.as_bool(privileged),
        )
        line(
            "Rust frontend",
            _launcher_option(
                "use_rust_frontend",
                dependencies.as_bool(raw_info.get("use_rust_frontend", False)),
            ),
        )
        line("Model directory", model_dir)
        line("Directory basename", model_dir.name)
        line("Served model name", model.name)
        line("License", model.license)
        line("Upstream", model.upstream)
        line("Socket", dependencies.vllm_socket_path(model.name))
        line("Context length", runtime["context_length"])
        line(
            "vLLM max model length",
            _launcher_option(
                "max_model_len",
                raw_info.get("max_model_len") or runtime["context_length"],
            ),
        )
        line("Max input tokens", runtime["max_input_tokens"])
        line("Max output tokens", runtime["max_output_tokens"])
        line("GPU memory utilization", runtime["gpu_memory_utilization"])
        timeout = raw_info.get("engine_ready_timeout_s")
        line(
            "Engine ready timeout",
            (
                f"{timeout} seconds (configured)"
                if timeout is not None
                else "not set (vLLM default)"
            ),
        )
        line(
            "Tensor parallel size",
            _option("tensor_parallel_size", "--tensor-parallel-size"),
        )
        line(
            "Max num batched tokens",
            _option("max_num_batched_tokens", "--max-num-batched-tokens"),
        )
        line("Max num seqs", _option("max_num_seqs", "--max-num-seqs"))
        line("Data type", _launcher_option("dtype", runtime["dtype"]))
        line("Enforce eager", _option("enforce_eager", "--enforce-eager"))
        line(
            "Trust remote code",
            _option("trust_remote_code", "--trust-remote-code"),
            warning=dependencies.as_bool(raw_info.get("trust_remote_code", False)),
        )
        line(
            "Enable prefix caching",
            _option("enable_prefix_caching", "--enable-prefix-caching"),
        )
        line(
            "Disable FlashInfer autotune",
            _option("disable_flashinfer_autotune", "--disable-flashinfer-autotune"),
        )
        line(
            "Chunked prefill",
            _option(
                "enable_chunked_prefill",
                "--enable-chunked-prefill",
                "--no-enable-chunked-prefill",
            ),
        )
        line("Attention backend", _option("attention_backend", "--attention-backend"))
        line("Attention config", _option("attention_config", "--attention-config"))
        line(
            "Compilation config", _option("compilation_config", "--compilation-config")
        )
        line(
            "Structured outputs config",
            _option("structured_outputs_config", "--structured-outputs-config"),
        )
        generation_config, _ = model.generation_settings()
        line(
            "Generation config",
            _launcher_option("generation_config", generation_config),
        )

        # Show sampling parameters
        override_gen_config = cast(
            dict[str, Any], raw_info.get("override_generation_config") or {}
        )
        litellm_params = model.litellm_params or {}
        sampling_info = dependencies.format_sampling_parameters(
            override_gen_config, litellm_params
        )

        if sampling_info:
            line("Sampling parameters", ", ".join(sampling_info))

        line(
            "Auto tool choice",
            _option("enable_auto_tool_choice", "--enable-auto-tool-choice"),
        )
        line("Reasoning config", _option("reasoning_config", "--reasoning-config"))
        line("Tool call parser", _option("tool_call_parser", "--tool-call-parser"))
        reasoning_parser = raw_info.get("reasoning_parser")
        if reasoning_parser is None and "--reasoning-parser" in command:
            parser = command[command.index("--reasoning-parser") + 1]
            reasoning_display = f"{parser} (configured in reasoning_config)"
        else:
            reasoning_display = _option("reasoning_parser", "--reasoning-parser")
        line("Reasoning parser", reasoning_display)
        line(
            "Speculative config", _option("speculative_config", "--speculative-config")
        )
        line("Quantization", _option("quantization", "--quantization"))
        line("Load format", _option("load_format", "--load-format"))
        line("KV cache dtype", _option("kv_cache_dtype", "--kv-cache-dtype"))
        dependencies.print()
        dependencies.print("Docker run command:")
        dependencies.print("  " + shlex.join(dependencies.redact_command(command)))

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
        if options.recreate and not model.allow_rebuild:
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

        try:
            model_dir = self._find_model_dir(model, dry_run=options.dry_run)
        except RuntimeError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)
        container_name = dependencies.vllm_container_name(model.name)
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
                self._compare_reused_model_settings(model, container_name)
                self._validate_socket_container(model, container_name)
            except RuntimeError as exc:
                dependencies.print(f"ERROR: {exc}")
                dependencies.print(
                    dependencies.terminal_style(
                        "Review the configuration.", code="0;91"
                    )
                )
                dependencies.print(
                    dependencies.terminal_style(
                        dependencies.RISK_RECREATE_WARNING, code="0;91"
                    )
                )
                sys.exit(1)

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

        checks = self._model_preflight_checks(model)
        if existing_state != "running" or options.recreate:
            try:
                checks.check_image_available()
            except RuntimeError as exc:
                dependencies.print(f"ERROR: {exc}")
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
                    dependencies.print(
                        f"update: {message} "
                        f"Run {dependencies.program_name()} --check-config for details."
                    )

        if existing_state is not None:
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

            elif existing_state == "running":
                dependencies.print(f"Container already running: {container_name}")
                dependencies.print("No duplicate vLLM instance will be started.")
                self._print_container_reuse_notice(
                    container_name, model.name, options.port
                )
                return

            elif options.reuse_existing:
                dependencies.print(
                    f"Container exists but is not running: {container_name}"
                )
                dependencies.print("Reusing it by starting the existing container.")

            else:
                dependencies.print(
                    f"ERROR: Container already exists but is not running: {container_name}"
                )
                dependencies.print(f"Use --recreate or docker start {container_name}")
                sys.exit(1)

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
        checks.check_nvidia_driver(dry_run=options.dry_run)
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
        if reuse_stopped_container:
            self._docker_start_container(container_name, dry_run=options.dry_run)
            self._print_container_reuse_notice(container_name, model.name, options.port)
            return

        self._print_vllm_start_summary(
            model, model_dir, options.port, options.runtime, command
        )

        if not options.dry_run:
            # docker run -d is bounded: wait for container creation, not model loading.
            result = dependencies.run_command(command)
            if result.returncode != 0:
                dependencies.print(f"ERROR: Docker launch failed for {container_name}")
                dependencies.print(result.stderr.strip())
                sys.exit(result.returncode)
            dependencies.print(result.stdout.strip())

    def _stop_vllm_containers(
        self,
        containers: list[str],
        label: str,
        remaining: Callable[[], list[str]],
        *,
        dry_run: bool,
    ) -> None:
        for container in containers:
            dependencies.print(f"  {container}")
        if dry_run:
            dependencies.print("\nDry run only. No containers stopped.")
            return
        result = dependencies.run_command(["docker", "stop"] + containers, capture=True)
        if result.returncode != 0:
            dependencies.print("ERROR: Failed to stop container(s)")
            dependencies.print(result.stderr.strip())
            sys.exit(1)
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

        unique = sorted(set(containers))

        if not unique:
            dependencies.print(
                "No running vLLM containers found for configured models."
            )
            return

        dependencies.print("\n=== Stopping all configured vLLM containers ===")

        self._stop_vllm_containers(
            unique,
            "all configured vLLM models",
            lambda: [
                container
                for model_name in self.models
                for container in self._find_running_vllm_containers(model_name)
            ],
            dry_run=dry_run,
        )
