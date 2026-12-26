"""StackStatus methods for the launcher runtime."""

from __future__ import annotations

import builtins
import datetime
import json
import os
import sys
from typing import Any, cast

import hls_stack_support as dependencies
from hls_caddy import CaddyIngressConfig, caddy_container_name
from hls_stack_base import StackBase
from hls_stack_parser import build_argument_parser


class StackStatus(StackBase):
    """Stack status, model listing and help output."""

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
            result = dependencies.run_command(
                ["docker", "ps", "--format", "{{json .}}"], capture=True
            )
            if result.returncode != 0:
                dependencies.print("ERROR: Failed to query running Docker containers")
                dependencies.print(result.stderr.strip())
                sys.exit(1)
            containers = []
            for line in result.stdout.splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    dependencies.print(
                        f"ERROR: Invalid Docker connection response: {exc}"
                    )
                    sys.exit(1)
                if not isinstance(item, dict) or not all(
                    isinstance(cast("dict[str, object]", item).get(field), str)
                    for field in ("Names", "State", "ID")
                ):
                    dependencies.print(
                        "ERROR: Docker connection response is missing text fields"
                    )
                    sys.exit(1)
                containers.append(cast("dict[str, Any]", item))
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
                    category = dependencies.startup_category(mode)
                    groups.setdefault(category, []).append((name, label, container))

        dependencies.print("\n=== Running model connections ===")
        if not groups:
            dependencies.print("No configured models are running.")
            return
        host = self.config.caddy_bind_host
        if ":" in host:
            host = f"[{host}]"
        caddy = self._managed_caddy_container()
        if (
            proxy is not None
            and proxy[1] == "running"
            and caddy
            and caddy[1] == "running"
        ):
            ingress = CaddyIngressConfig.from_environment(
                self.config.caddy_bind_host, self.config.caddy_http_port, os.environ
            )
            urls: list[str] = []
            if ingress.mode in ("http", "both"):
                urls.append(f"http://{host}:{ingress.http_port}/v1")
            if ingress.mode in ("https", "both"):
                urls.append(f"https://{host}:{ingress.https_port}/v1")
            published = ", ".join(urls)
        else:
            published = "(not published: Caddy or LiteLLM is not running)"
        for category, members in groups.items():
            dependencies.print(
                "\n" + dependencies.terminal_style(category, accent=True)
            )
            for name, label, container in members:
                dependencies.print(label)
                dependencies.print(f"  Model: {name}")
                dependencies.print(f"  Published endpoint: {published}")
                log_path = self._docker_container_log_path(container["ID"])
                dependencies.print(f"  Log file: {log_path or '(not available)'}")
                dependencies.print(f"  Socket: {dependencies.vllm_socket_path(name)}")

    def show_status(
        self,
        model_names: list[str] | None = None,
        *,
        model_display: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """Show container and proxy state and current-run startup readiness."""
        result = dependencies.run_command(
            ["docker", "ps", "-a", "--format", "{{json .}}"], capture=True
        )
        if result.returncode != 0:
            dependencies.print("ERROR: Failed to query Docker containers")
            dependencies.print(result.stderr.strip())
            sys.exit(1)

        fields = ("Names", "State", "ID", "Image", "Status", "CreatedAt", "Ports")
        containers: list[dict[str, str]] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            try:
                container = cast(object, json.loads(line))
            except json.JSONDecodeError as exc:
                dependencies.print(f"ERROR: Invalid Docker status response: {exc}")
                sys.exit(1)
            if not isinstance(container, dict):
                dependencies.print(
                    "ERROR: Docker status response is missing expected text fields"
                )
                sys.exit(1)
            container_fields = cast(dict[str, object], container)
            if not all(
                isinstance(container_fields.get(field), str) for field in fields
            ):
                dependencies.print(
                    "ERROR: Docker status response is missing expected text fields"
                )
                sys.exit(1)
            containers.append(cast(dict[str, str], container_fields))

        proxy = self._managed_litellm_container()
        dependencies.print("\n=== Configured Model Status ===\n")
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
                    dependencies.print(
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
                line = dependencies.terminal_style(
                    line, code="32" if row[1] == "running/ready" else "36"
                )
            elif row[1] == "restarting":
                line = dependencies.terminal_style(line, code="36")
            # Table data may contain colons; do not restyle it as a label.
            builtins.print(line)

        dependencies.print("\nReadiness reflects startup logs, not current API health.")
        dependencies.print("\n=== Caddy Status ===\n")
        caddy = self._managed_caddy_container()
        dependencies.print(f"Caddy: {caddy[1] if caddy else 'not created'}")
        if caddy:
            name = caddy_container_name(dependencies.litellm_container_identity())
            dependencies.print(f"  Container: {name} ({caddy[0][:12]})")
        mode = os.environ.get("CADDY_INGRESS_MODE", "https").strip().lower()
        dependencies.print(f"  Ingress mode: {mode or '(not configured)'}")
        bind_host = self.config.caddy_bind_host or "(not configured)"
        if ":" in bind_host:
            bind_host = f"[{bind_host}]"
        if mode in ("http", "both"):
            port = (
                str(self.config.caddy_http_port)
                if self.config.caddy_http_port
                else "(not configured)"
            )
            dependencies.print(f"  HTTP bind: {bind_host}:{port}")
        if mode in ("https", "both"):
            port = os.environ.get("CADDY_HTTPS_PORT", "4443") or "(not configured)"
            dependencies.print(f"  HTTPS bind: {bind_host}:{port}")

        dependencies.print("\n=== LiteLLM Status ===\n")
        dependencies.print(f"LiteLLM: {proxy[1] if proxy else 'not created'}")
        if proxy:
            dependencies.print(
                f"  Container: {dependencies.litellm_container_name()} ({proxy[0][:12]})"
            )
            dependencies.print("  Readiness: unknown")
        dependencies.print(f"  Config: {self.config.litellm_config}")
        self.show_running_model_connections(
            model_names, containers=containers, proxy=proxy, model_display=model_display
        )

    def _print_container_reuse_notice(
        self, container_name: str, model_name: str, port: int | None
    ) -> None:
        """Print a notice for reused containers."""
        dependencies.print()
        dependencies.print("=== Reusing existing vLLM container ===")
        dependencies.print(f"Container: {container_name}")
        dependencies.print(f"Model:     {model_name}")
        dependencies.print(f"Endpoint:  {dependencies.vllm_socket_path(model_name)}")
        dependencies.print()
        dependencies.print("Important:")
        dependencies.print("  Existing containers keep original Docker run settings.")
        dependencies.print(
            "  Use --recreate to rebuild the container with current settings."
        )
        dependencies.print()

    def show_container_status(self, model_name: str) -> None:
        """Show container status for a specific model."""
        containers = self._find_all_vllm_containers(model_name)

        if not containers:
            dependencies.print(f"\nModel: {model_name}")
            dependencies.print("Status: No container found")
            dependencies.print(
                f"\nStart with: {dependencies.program_name()} {model_name} --start"
            )
            return

        dependencies.print(f"\nModel: {model_name}")
        dependencies.print("Containers:")

        for container in containers:
            state = self._docker_container_state(container)
            symbol = "✓" if state == "running" else "✗"

            dependencies.print(f"  {symbol} {container}")
            dependencies.print(f"    State: {state or 'unknown'}")

            dependencies.print()

    def show_all_container_status(self) -> None:
        """Show status for all configured models."""
        dependencies.print("\n=== Container Status ===\n")

        running_count = 0
        stopped_count = 0
        total = 0

        for model_name in sorted(self.models.keys()):
            for container in self._find_all_vllm_containers(model_name):
                state = self._docker_container_state(container)
                total += 1

                if state == "running":
                    running_count += 1
                    dependencies.print(f"✓ {model_name:<30} running")
                else:
                    stopped_count += 1
                    dependencies.print(
                        f"✗ {model_name:<30} {state or 'unknown':<10} {container}"
                    )

        dependencies.print()
        dependencies.print(
            f"Total: {total} containers ({running_count} running, {stopped_count} stopped)"
        )
        caddy = self._managed_caddy_container()
        proxy = self._managed_litellm_container()
        dependencies.print(f"Caddy: {caddy[1] if caddy else 'not created'}")
        dependencies.print(f"LiteLLM: {proxy[1] if proxy else 'not created'}")
        dependencies.print()

    def list_models(self) -> None:
        """Print configured model deployments."""
        dependencies.print("\nModels from LiteLLM config:")
        dependencies.print("---------------------------")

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
            backend_served = dependencies.backend_model_without_provider(
                model.backend_model
            )

            dependencies.print(f"{model.name}")
            if model.alias:
                dependencies.print(f"  alias:                    {model.alias}")
            if model.description:
                dependencies.print(f"  description:              {model.description}")
            if model.detail:
                dependencies.print(f"  detail:                   {model.detail}")
            dependencies.print(f"  api_base:                 {model.api_base}")
            dependencies.print(f"  api_base_host:            {model.api_base_host}")
            dependencies.print(f"  api_base_port:            {model.api_base_port}")
            dependencies.print(f"  vllm_host:                {self.config.vllm_host}")
            dependencies.print(
                f"  vllm_bind_host:           {self.config.vllm_bind_host}"
            )
            dependencies.print(f"  backend_model:            {model.backend_model}")
            dependencies.print(f"  backend_served_model:     {backend_served}")
            dependencies.print(f"  context_length:           {model.context_length}")
            dependencies.print(f"  max_input_tokens:         {model.max_input_tokens}")
            dependencies.print(f"  max_output_tokens:        {model.max_output_tokens}")
            dependencies.print(
                f"  gpu_memory_utilization:   {model.gpu_memory_utilization}"
            )
            dependencies.print(
                f"  max_num_seqs:             {model.max_num_seqs or '(vLLM default)'}"
            )
            dependencies.print(f"  generation_config:        {generation_config}")
            sampling_info = dependencies.format_sampling_parameters(
                cast(dict[str, Any], raw_info.get("override_generation_config") or {}),
                model.litellm_params,
            )
            if sampling_info:
                dependencies.print(
                    f"  sampling_defaults:        {', '.join(sampling_info)}"
                )

            for key in interesting_keys:
                if key in raw_info:
                    dependencies.print(f"  {key:<25} {raw_info.get(key)}")

            if model.license:
                dependencies.print(f"  license:                  {model.license}")
            if model.upstream:
                dependencies.print(f"  upstream:                 {model.upstream}")

            if model.backend_model and backend_served != model.name:
                dependencies.print(
                    "  WARNING: backend served model does not match model_name"
                )
                dependencies.print(f"  Recommended: model: openai/{model.name}")

            dependencies.print()

        self.list_aliases_and_groups()

    def list_aliases_and_groups(self) -> None:
        """Print compact alias and ordered model-group tables."""
        aliases = [
            (m.alias, m.name, m.description) for m in self.models.values() if m.alias
        ]
        dependencies.print(dependencies.terminal_style("Aliases"))
        dependencies.print("-------")
        if aliases:
            col_alias = max(len(a) for a, _, _ in aliases)
            col_name = max(len(n) for _, n, _ in aliases)
            for alias, model_name, description in aliases:
                desc_display = description or "(no description)"
                alias_display = dependencies.terminal_style(
                    f"{alias:<{col_alias}}", accent=True
                )
                dependencies.print(
                    f"  {alias_display}  →  {model_name:<{col_name}}  {desc_display}"
                )
            dependencies.print()
        else:
            dependencies.print("  (none configured)\n")

        dependencies.print(dependencies.terminal_style("Model groups"))
        dependencies.print("------------")
        if self.model_groups:
            width = max(len(name) for name in self.model_groups)
            for name, members in self.model_groups.items():
                name_display = dependencies.terminal_style(
                    f"{name:<{width}}", accent=True
                )
                dependencies.print(f"  {name_display}  {', '.join(members)}")
            dependencies.print()
        else:
            dependencies.print("  (none configured)\n")

    def generate_help(self) -> str:
        """Generate command help without dumping model runtime configuration."""
        prog = dependencies.program_name()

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
    {prog} {"mistral_7b --start --recreate":<42} # recreate a model container
    {prog} {"mistral --start --startup-logs":<42} # bounded startup logs for one model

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
    {prog} {"caddy --show-log-path":<42} # show Caddy Docker log path
    {prog} {"litellm --show-log-path":<42} # show LiteLLM Docker log path
    {prog} {"all --show-log-path":<42} # show vLLM + LiteLLM log paths
    {prog} {"all --show-log":<42} # shows paths for all logs

  Clean logs:
  -----------

    {prog} {"mistral_7b --clean-log":<42} # truncate log file for one model
    {prog} {"--group rag --clean-log":<42} # clean logs for selected group members
    {prog} {"litellm --clean-log":<42} # clean LiteLLM Docker logs
    {prog} {"caddy --clean-log":<42} # clean Caddy Docker logs
    {prog} {"all --clean-log":<42} # clean vLLM, Caddy and LiteLLM Docker logs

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

  Caddy ingress:
  --------------

    {prog} caddy --start
    {prog} caddy --start --recreate
    {prog} caddy --stream-log
    {prog} caddy --ps
    {prog} caddy --stop

"""
        text += "\nCLI options:\n" + build_argument_parser().format_help()
        return dependencies.style_help(text, prog)
