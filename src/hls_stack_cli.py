"""StackCLI methods for the launcher runtime."""

from __future__ import annotations

import argparse
import copy
import datetime
import os
import shlex
import sys
import textwrap
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import hls_stack_support as dependencies
from hls_image_checks import IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX
from hls_stack_base import StackBase
from hls_stack_support import ModelDeployment


def _wrap_image_diagnostic(message: str) -> str:
    return "\n".join(
        (
            line
            if line.startswith((" ", "\t")) or "docker pull " in line
            else textwrap.fill(
                line,
                width=80,
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
        for line in message.split("\n")
    )


class StackCLI(StackBase):
    """Command dispatch for the stack."""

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
            dependencies.print("ERROR: context_length must be >= 1")
            sys.exit(1)

        if max_input_tokens < 1:
            dependencies.print("ERROR: max_input_tokens must be >= 1")
            sys.exit(1)

        if max_output_tokens < 1:
            dependencies.print("ERROR: max_output_tokens must be >= 1")
            sys.exit(1)

        if max_input_tokens + max_output_tokens > context_length:
            dependencies.print(
                "ERROR: max_input_tokens + max_output_tokens exceeds context_length"
            )
            dependencies.print(f"  max_input_tokens:  {max_input_tokens}")
            dependencies.print(f"  max_output_tokens: {max_output_tokens}")
            dependencies.print(f"  context_length:    {context_length}")
            sys.exit(1)

        if gpu_memory_utilization <= 0 or gpu_memory_utilization > 1:
            dependencies.print("ERROR: gpu_memory_utilization must be > 0 and <= 1")
            sys.exit(1)

        if max_num_seqs is not None and max_num_seqs < 1:
            dependencies.print("ERROR: max_num_seqs must be >= 1")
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
            dependencies.print(
                "ERROR: --show-log/--show-log-path/--clean-log requires MODEL_NAME or all"
            )
            sys.exit(1)

        target = args.model.lower()

        if target == "caddy":
            if args.clean_log:
                self.clean_caddy_logs(dry_run=args.dry_run)
            elif args.show_log_path:
                self.show_caddy_log_path()
            else:
                self.show_caddy_logs(
                    tail=args.tail, follow=args.follow, show_log_path=False
                )
            return True

        if target in dependencies.LITELLM_TARGETS:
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
            dependencies.print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        if not self._find_all_vllm_containers(resolved):
            dependencies.print(f"No container found for model '{target}'.")
            dependencies.print()
            dependencies.print("Start the model first:")
            dependencies.print(f"  {dependencies.program_name()} {target} --start")
            dependencies.print()
            dependencies.print("Or start and show logs:")
            dependencies.print(
                f"  {dependencies.program_name()} {target} --start --show-log"
            )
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
            dependencies.print("ERROR: --ps requires MODEL_NAME or all")
            sys.exit(1)

        target = args.model.lower()

        if target == "all":
            self.show_all_container_status()
            return True
        if target == "caddy":
            caddy = self._managed_caddy_container()
            dependencies.print(f"\nCaddy: {caddy[1] if caddy else 'not created'}")
            return True
        if target in dependencies.LITELLM_TARGETS:
            proxy = self._managed_litellm_container()
            dependencies.print("\n=== LiteLLM Status ===\n")
            dependencies.print(f"LiteLLM: {proxy[1] if proxy else 'not created'}")
            if proxy:
                dependencies.print(
                    f"  Container: {dependencies.litellm_container_name()} ({proxy[0][:12]})"
                )
            return True

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            dependencies.print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        self.show_container_status(resolved)
        return True

    def handle_stop(self, args: argparse.Namespace) -> bool:
        """Handle stop commands. Return True if handled."""
        if not args.stop:
            return False

        if not args.model:
            dependencies.print("ERROR: --stop requires MODEL_NAME, all, litellm")
            sys.exit(1)

        target = args.model.lower()

        if target == "all":
            self.stop_caddy(dry_run=args.dry_run)
            self.stop_litellm(dry_run=args.dry_run)
            self.stop_all_vllm(dry_run=args.dry_run)
            return True

        if target == "caddy":
            self.stop_caddy(dry_run=args.dry_run)
            return True

        if target in dependencies.LITELLM_TARGETS:
            self.stop_litellm(dry_run=args.dry_run)
            return True

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            dependencies.print(f"ERROR: Unknown model '{args.model}'")
            sys.exit(1)

        self.stop_vllm(resolved, dry_run=args.dry_run)
        return True

    def _select_models(self, args: argparse.Namespace) -> list[str]:
        """Resolve the entire selection before any lifecycle or log operation."""
        names = getattr(args, "models", None) or ([args.model] if args.model else [])

        def _resolve_target(name: str) -> str | None:
            if name.lower() == "caddy":
                return "caddy"
            if name.lower() in dependencies.LITELLM_TARGETS:
                return "litellm"
            return self._resolve_model_name(name)

        selected = dependencies.select_models(
            names,
            getattr(args, "group", None),
            self.model_groups,
            _resolve_target,
            ("all",),
        )
        return selected

    def _batch_start_plan(
        self,
        args: argparse.Namespace,
        selected: list[ModelDeployment],
    ) -> list[
        tuple[ModelDeployment, dependencies.StartOptions, dependencies.BackendHandle]
    ]:
        """Validate every model before starting or recreating any containers."""
        if not selected:
            return []
        plan: list[
            tuple[
                ModelDeployment, dependencies.StartOptions, dependencies.BackendHandle
            ]
        ] = []
        models_to_start: list[ModelDeployment] = []
        recreating_running_model = False
        sockets: set[Path] = set()
        for model in selected:
            runtime = self._resolve_runtime_settings(model)
            port = None
            socket_path = dependencies.vllm_socket_path(model.name)
            if socket_path in sockets:
                raise ValueError(f"Duplicate backend socket for {model.name}")
            sockets.add(socket_path)
            if args.recreate and not model.allow_rebuild:
                raise ValueError(
                    f"--recreate requires top-level rebuild: true for {model.name}"
                )
            model_dir = self._find_model_dir(model, dry_run=args.dry_run)
            container = dependencies.vllm_container_name(model.name)
            state = self._docker_container_state(container)
            if state is not None and not args.recreate:
                self._compare_reused_model_settings(model, container)
                self._validate_socket_container(model, container)
            self._build_vllm_command(
                model,
                model_dir,
                port,
                runtime,
            )
            if state != "running" or args.recreate:
                self._model_preflight_checks(model).check_image_available()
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
            options = dependencies.StartOptions(
                port=port,
                runtime=runtime,
                dry_run=args.dry_run,
                reuse_existing=not args.no_reuse_existing,
                recreate=args.recreate,
            )
            plan.append(
                (
                    model,
                    options,
                    dependencies.BackendHandle(container, socket_path=str(socket_path)),
                )
            )
        total = sum(model.gpu_memory_utilization for model in selected)
        dependencies.print(
            f"Selected GPU memory fractions: {total:.2f} (not a guarantee of fit)."
        )
        if total > 1:
            dependencies.print(
                "WARNING: Combined configured GPU memory fractions exceed 1.0."
            )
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
                self.models[name]
                for name in selected
                if name not in ("litellm", "caddy")
            ]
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
                    errors = dependencies.required_setting_errors(
                        model.name, model.model_info
                    )
                    if errors:
                        for selected_model in selected_models:
                            container = dependencies.vllm_container_name(
                                selected_model.name
                            )
                            self._warn_model_security_settings(
                                selected_model, container, reuse=False
                            )
                        raise ValueError(errors[0])
            if args.start and "litellm" in selected:
                self._plan_litellm_start(recreate=args.recreate)
            if args.start and "caddy" in selected:
                self._plan_caddy_start(recreate=args.recreate)
            plan = self._batch_start_plan(args, selected_models) if args.start else []
        except (ValueError, RuntimeError, OSError) as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)
        if not args.start:
            for target in selected:
                if target == "litellm":
                    label = "LiteLLM"
                elif target == "caddy":
                    label = "Caddy"
                else:
                    model = self.models[target]
                    label = f"{model.alias or model.name} ({model.name})"
                dependencies.print(f"\n=== {label} ===")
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
            dependencies.print("\n=== Stopping selected backends before recreation ===")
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
        jobs: list[dependencies.StartupJob] = []
        for target in selected:
            if target == "caddy":
                jobs.append(
                    dependencies.StartupJob(
                        name="caddy",
                        label="Caddy",
                        port=None,
                        backend=None,
                        launch=partial(
                            self.start_caddy,
                            dry_run=args.dry_run,
                            recreate=args.recreate,
                            timeout=args.startup_timeout,
                        ),
                        reused=False,
                        secrets=(),
                        monitor=False,
                        mode="proxy",
                        readiness_in_launch=True,
                    )
                )
                continue
            if target == "litellm":
                jobs.append(
                    dependencies.StartupJob(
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
                        readiness_in_launch=True,
                    )
                )
                continue
            model, options, backend = model_jobs[target]
            jobs.append(
                dependencies.StartupJob(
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
        exit_code = dependencies.run_startup(
            jobs,
            timeout=args.startup_timeout,
            quiet=args.quiet,
            dry_run=args.dry_run,
            program=dependencies.program_name(),
            format_line=dependencies._format_log_line,  # pyright: ignore[reportPrivateUsage]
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
                dependencies.print(
                    "\nTo keep following logs after group/batch startup, "
                    "run a separate command for the model you want:"
                )
            else:
                dependencies.print("\nTo keep following this model's logs, run:")
            for category, members in dependencies.group_startup_jobs(jobs).items():
                dependencies.print(
                    "\n" + dependencies.terminal_style(category, accent=True)
                )
                for job in members:
                    label = job.name if job.name in ("litellm", "caddy") else job.label
                    dependencies.print(
                        f"  {dependencies.program_name()} {shlex.quote(label)} --stream-log"
                    )

    def _show_startup_failure_logs(self, job: dependencies.StartupJob) -> None:
        """Show diagnostics only if Docker created a container for this launch."""
        if job.backend is None:
            if job.name == "caddy":
                self.show_caddy_logs(tail="100", follow=False, show_log_path=False)
            else:
                self.show_litellm_logs(tail="100", follow=False, show_log_path=False)
            return
        if self._docker_container_state(job.backend.container) is not None:
            self.show_container_logs(
                job.backend.container,
                tail="100",
                since=dependencies.container_started_at(job.backend.container),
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
            if report.errors or any(
                not item.startswith(IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX)
                for warning in report.warnings
                for item in warning.split("\nWARNING: ")
            ):
                dependencies.print(
                    dependencies.terminal_style(
                        f"WARNING: Configuration issues detected; run {dependencies.program_name()} --check-config for details.",
                        code="33",
                    )
                )
            self.show_status(report.model_names, model_display=report.model_display)
            return

        if getattr(args, "check_config", False):
            report = self.check_config(include_image_details=True)
            image_error_indexes: set[int] = set()
            image_warning_indexes: set[int] = set()
            if report.image_groups:
                dependencies.print("Configured Docker images:\n")
                for index, group in enumerate(report.image_groups):
                    if index:
                        dependencies.print("\n__________________\n")
                    if group.models:
                        widths = [
                            max(
                                (len(name) for name in group.models[column::3]),
                                default=0,
                            )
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
                            dependencies.print(f"{prefix}{' '.join(cells)}{suffix}")
                    if group.services:
                        dependencies.print(f"Services: {', '.join(group.services)}")
                    dependencies.print(f"Image:  {group.image}")
                    if group.image_id is not None:
                        dependencies.print(f"ID:     {group.image_id}")
                    for error_index in group.errors:
                        dependencies.print(
                            _wrap_image_diagnostic(
                                f"ERROR: {report.errors[error_index]}"
                            )
                        )
                        image_error_indexes.add(error_index)
                    for warning_index in group.warnings:
                        dependencies.print(
                            _wrap_image_diagnostic(
                                f"WARNING: {report.warnings[warning_index]}"
                            )
                        )
                        image_warning_indexes.add(warning_index)
                    if group.note:
                        dependencies.print(_wrap_image_diagnostic(group.note))
                dependencies.print()
            for index, error in enumerate(report.errors):
                if index not in image_error_indexes:
                    dependencies.print(f"ERROR: {error}")
            for index, warning in enumerate(report.warnings):
                if index not in image_warning_indexes:
                    dependencies.print(f"WARNING: {warning}")
            if report.errors:
                dependencies.print(
                    dependencies.terminal_style(
                        "Configuration check failed.", code="1;31"
                    )
                )
                sys.exit(1)
            dependencies.print(
                dependencies.terminal_style("Configuration check passed.", code="32")
            )
            if any(
                not warning.startswith("Image update:") for warning in report.warnings
            ):
                dependencies.print(
                    dependencies.terminal_style(
                        "Configuration check passed with warnings.", code="33"
                    )
                )
            if any(
                "Image update: Newer tags for " in warning
                or "differs from the local image" in warning
                for warning in report.warnings
            ):
                dependencies.print(
                    dependencies.terminal_style(
                        "Newer images available. Verify model, GPU, and driver "
                        "compatibility before use.",
                        code="33",
                    )
                )
            elif any(
                warning.startswith("Image update:") for warning in report.warnings
            ):
                dependencies.print(
                    dependencies.terminal_style(
                        "Image update check incomplete; review warnings above.",
                        code="33",
                    )
                )
            unresolved_tags = sum(
                any(
                    line.removeprefix("WARNING: ").startswith(
                        IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX
                    )
                    for warning_index in group.warnings
                    for line in report.warnings[warning_index].splitlines()
                )
                for group in report.image_groups
            )
            if unresolved_tags:
                scope = (
                    "all configured images"
                    if unresolved_tags == len(report.image_groups)
                    else "some configured images"
                )
                dependencies.print(
                    dependencies.terminal_style(
                        f"Tag discovery was unavailable for {scope}; "
                        "no newer-tag suggestions are shown for those images.",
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
                dependencies.print(self.generate_help())
                return
            self._run_batch(args)
            return

        if args.model and args.model.lower() == "caddy":
            if args.recreate and not args.start:
                dependencies.print("ERROR: --recreate requires --start")
                sys.exit(1)
            if args.start:
                self.start_caddy(
                    dry_run=args.dry_run,
                    follow_log=args.show_log,
                    recreate=args.recreate,
                    timeout=args.startup_timeout,
                )
            elif args.stop:
                if args.show_log or args.follow:
                    dependencies.print(
                        "ERROR: Log following is not allowed with --stop"
                    )
                    sys.exit(1)
                self.stop_caddy(dry_run=args.dry_run)
            elif args.ps:
                self.handle_ps(args)
            elif args.clean_log:
                self.clean_caddy_logs(dry_run=args.dry_run)
            elif args.show_log_path:
                self.show_caddy_log_path()
            elif args.show_log:
                self.show_caddy_logs(
                    tail=args.tail, follow=args.follow, show_log_path=False
                )
            else:
                dependencies.print("ERROR: Specify an action for caddy")
                sys.exit(1)
            return

        # Handle litellm target
        if args.model and args.model.lower() in dependencies.LITELLM_TARGETS:
            if args.recreate and not args.start:
                dependencies.print("ERROR: --recreate requires --start")
                sys.exit(1)

            if args.start:
                # Load models to display their sampling parameters
                self.load_models()
                self.start_litellm(
                    dry_run=args.dry_run,
                    follow_log=args.show_log,
                    recreate=args.recreate,
                )
                return

            if args.stop:
                if args.show_log or args.follow:
                    dependencies.print(
                        "ERROR: --show-log, --follow, and --stream-log are not allowed with --stop"
                    )
                    sys.exit(1)
                self.stop_litellm(dry_run=args.dry_run)
                return

            if args.ps:
                self.handle_ps(args)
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

            dependencies.print(
                "ERROR: Specify an action for litellm "
                "(--start, --stop, --show-log, --stream-log, --show-log-path, "
                "or --clean-log)"
            )
            sys.exit(1)

        self.load_models()

        if args.help:
            dependencies.print(self.generate_help())
            return

        if args.list:
            self.list_aliases_and_groups()
            return

        if args.stop and (args.show_log or args.follow):
            dependencies.print(
                "ERROR: --show-log, --follow, and --stream-log are not allowed with --stop"
            )
            sys.exit(1)

        if args.recreate and (not args.start or not args.model):
            dependencies.print(
                "ERROR: --recreate requires --start and a model or alias"
            )
            sys.exit(1)

        if args.recreate and args.stop:
            dependencies.print("ERROR: --recreate is not allowed when --stop is given")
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
            dependencies.print(f"ERROR: Specify an action for model '{args.model}'")
            sys.exit(1)

        resolved = self._resolve_model_name(args.model)

        if resolved is None:
            dependencies.print(f"ERROR: Unknown model '{args.model}'")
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
            self.start_vllm(
                model,
                dependencies.StartOptions(
                    port=port,
                    runtime=runtime,
                    dry_run=args.dry_run,
                    reuse_existing=not args.no_reuse_existing,
                    recreate=args.recreate,
                ),
            )

            if not args.show_log and not args.dry_run:
                dependencies.print(
                    "\nTo see loading progress and keep following logs, "
                    "add --stream-log to this single-model start command."
                )
                dependencies.print(
                    f"Or follow logs now: {dependencies.program_name()} "
                    f"{shlex.quote(args.model)} --stream-log"
                )

            if args.show_log and not args.dry_run:
                container_name = dependencies.vllm_container_name(model.name)

                dependencies.print()
                dependencies.print("Waiting for container to be ready...")

                for _ in range(10):
                    if self._docker_container_state(container_name) == "running":
                        break
                    time.sleep(1)

                dependencies.print()
                self.show_container_logs(
                    container_name,
                    follow=True,
                    show_log_path=False,
                    since=log_since,
                )
