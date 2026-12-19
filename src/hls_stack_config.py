"""StackConfiguration methods for the launcher runtime."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, cast
from urllib.parse import ParseResult, urlparse

import yaml

import hls_stack_support as dependencies
from hls_caddy import CaddyIngressConfig, validate_caddy_image
from hls_caddy_tls import CaddyTLS
from hls_env import AppConfigData
from hls_stack_base import StackBase
from hls_stack_support import ConfigCheck


class StackConfiguration(StackBase):
    """Configuration loading and validation for the stack."""

    def __init__(self, config: AppConfigData) -> None:
        self.config = config
        self.preflight_checks = dependencies.PreflightChecks(
            config.vllm_docker_image, dependencies.run_command
        )
        self._startup_image_updates_checked: set[str] = set()
        self.models: dict[str, dependencies.ModelDeployment] = {}
        self.model_groups: dict[str, list[str]] = {}
        self.litellm_keep_alive: float | None = None
        self.litellm_debug: bool = False
        self.litellm_detailed_debug: bool = False

    def _check_config_image(self, image: str, report: ConfigCheck) -> None:
        checks = dependencies.PreflightChecks(image, dependencies.run_command)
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
    ) -> dependencies.ConfigCheck:
        """Inspect the configured YAML and environment without starting services."""
        report = dependencies.ConfigCheck(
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
                    assignment = dependencies.parse_env_assignment(raw_line)
                    if assignment is None:
                        continue
                    key, value = assignment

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
            "CADDY_BIND_HOST",
            "CADDY_HTTP_PORT",
            "CADDY_HTTPS_PORT",
            "CADDY_DOCKER_IMAGE",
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
            elif name == "CADDY_HTTP_PORT":
                try:
                    valid_port = 1 <= int(value) <= 65535
                except ValueError:
                    valid_port = False
                if not valid_port:
                    report.errors.append(
                        f"Environment variable {name} must be a valid port."
                    )

        if environment.get("CADDY_BIND_HOST") and environment.get("CADDY_HTTP_PORT"):
            try:
                CaddyIngressConfig.from_environment(
                    environment["CADDY_BIND_HOST"],
                    int(environment["CADDY_HTTP_PORT"]),
                    environment,
                )
                validate_caddy_image(environment.get("CADDY_DOCKER_IMAGE", ""))
            except ValueError as exc:
                report.errors.append(f"Caddy configuration: {exc}")

        try:
            CaddyTLS.validate_directory(
                CaddyTLS.resolve_directory(dependencies.INSTALLED_BASE, environment)
            )
        except (OSError, ValueError) as exc:
            report.errors.append(f"Caddy configuration: {exc}")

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
                    seconds = dependencies.as_float(keep_alive)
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
            if name.lower() == "caddy":
                report.errors.append(
                    "Model name 'caddy' is reserved for the ingress service."
                )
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
                report.errors.extend(
                    dependencies.model_info_errors(name, info, require_fields=True)
                )
                try:
                    dependencies.validate_socket_isolation(name, info)
                except ValueError as exc:
                    report.errors.append(str(exc))
                if not dependencies._is_nonempty_string(  # pyright: ignore[reportPrivateUsage]
                    info.get("model_dir")
                ):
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
                if all(
                    dependencies._is_positive_integer(
                        count
                    )  # pyright: ignore[reportPrivateUsage]
                    for count in counts
                ):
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
                if alias.lower() == "caddy":
                    report.errors.append(
                        f"Model '{name}': alias 'caddy' is reserved for the ingress service."
                    )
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
            if isinstance(
                reasoning, str
            ) and dependencies._is_json_object(  # pyright: ignore[reportPrivateUsage]
                reasoning
            ):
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
        checked_images: dict[str, dependencies.ConfigImageGroup] = {}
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
            group = dependencies.ConfigImageGroup(
                image=image,
                image_id=(
                    report.image_ids.get(image)
                    if report.image_ids is not None
                    else None
                ),
                models=[name for name, _ in names],
                errors=range(previous_errors, len(report.errors)),
                warnings=range(previous_warnings, len(report.warnings)),
                note=(
                    report.image_notes.get(image)
                    if report.image_notes is not None
                    else None
                ),
            )
            checked_images[image] = group
            if report.image_ids is not None and report.image_notes is not None:
                report.image_groups.append(group)

        for service, image in (
            ("LiteLLM", proxy_image),
            ("Caddy", environment.get("CADDY_DOCKER_IMAGE", "")),
        ):
            if not image:
                continue
            existing_group = checked_images.get(image)
            if existing_group is not None:
                if service not in existing_group.services:
                    existing_group.services.append(service)
                continue
            previous_errors = len(report.errors)
            previous_warnings = len(report.warnings)
            self._check_config_image(image, report)
            for index in range(previous_errors, len(report.errors)):
                report.errors[index] = f"{service} image: {report.errors[index]}"
            group = dependencies.ConfigImageGroup(
                image=image,
                image_id=(
                    report.image_ids.get(image)
                    if report.image_ids is not None
                    else None
                ),
                models=[],
                errors=range(previous_errors, len(report.errors)),
                warnings=range(previous_warnings, len(report.warnings)),
                note=(
                    report.image_notes.get(image)
                    if report.image_notes is not None
                    else None
                ),
                services=[service],
            )
            checked_images[image] = group
            if report.image_ids is not None and report.image_notes is not None:
                report.image_groups.append(group)

        try:
            dependencies.load_groups(
                config.get("model_groups", {}),
                aliases,
                (*dependencies.LITELLM_TARGETS, "caddy", "all"),
                (*dependencies.LITELLM_TARGETS, "caddy"),
            )
        except ValueError as exc:
            report.errors.append(str(exc))
        for name, value in definitions.items():
            if not name.endswith("_PORT") or name in (
                "CADDY_HTTP_PORT",
                "CADDY_HTTPS_PORT",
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
        resolved = dependencies.resolve_env_value(api_base)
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
            dependencies.print("ERROR: litellm_settings must be a key/value mapping")
            sys.exit(1)

        settings = cast(dict[str, Any], raw_settings)
        raw_keep_alive = settings.get("keep_alive")
        keep_alive = dependencies.as_float(raw_keep_alive, None)

        if raw_keep_alive is not None and keep_alive is None:
            dependencies.print(
                "ERROR: litellm_settings.keep_alive must be numeric (seconds)"
            )
            sys.exit(1)

        if keep_alive is not None and keep_alive <= 0:
            dependencies.print(
                "ERROR: litellm_settings.keep_alive must be greater than 0"
            )
            sys.exit(1)

        self.litellm_keep_alive = keep_alive
        self.litellm_detailed_debug = dependencies.as_bool(
            settings.get("detailed_debug"), False
        )
        self.litellm_debug = dependencies.as_bool(
            settings.get("debug"),
            dependencies.as_bool(settings.get("set_verbose"), False),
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
        self.litellm_detailed_debug = dependencies.as_bool(
            settings.get("detailed_debug"), False
        )
        self.litellm_debug = dependencies.as_bool(
            settings.get("debug"),
            dependencies.as_bool(settings.get("set_verbose"), False),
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
            dependencies.print(
                f"ERROR: LiteLLM config not found: {self.config.litellm_config}"
            )
            sys.exit(1)

        with config_path.open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh) or {}

        self._load_litellm_runtime_settings(cfg)

        deployments: dict[str, dependencies.ModelDeployment] = {}

        for entry in cfg.get("model_list", []):
            model_name = entry.get("model_name")
            params = entry.get("litellm_params", {})
            raw_model_info = entry.get("model_info", {})

            if not model_name:
                continue

            if not isinstance(raw_model_info, dict):
                dependencies.print(
                    f"ERROR: Model '{model_name}': model_info must be a mapping."
                )
                sys.exit(1)
            model_info = cast(dict[str, Any], raw_model_info)
            dependencies.validate_model_info(
                model_name, model_info, require_fields=True
            )

            api_base = dependencies.resolve_env_value(params.get("api_base", ""))
            api_key = dependencies.resolve_env_value(params.get("api_key", ""))
            backend_model = dependencies.resolve_env_value(params.get("model", ""))
            license_info = model_info.get("license")
            upstream = model_info.get("upstream")
            alias = model_info.get("alias") or None
            description = model_info.get("description")
            detail = model_info.get("detail")
            rebuild_key_present = "rebuild" in entry
            rebuild_flag = entry.get("rebuild")
            allow_rebuild = dependencies.as_bool(rebuild_flag, False)

            if api_base:
                api_base_host, api_base_port = self._parse_api_base(api_base)
            else:
                api_base_host, api_base_port = self.config.vllm_host, None

            deployments[model_name] = dependencies.ModelDeployment(
                name=model_name,
                backend_model=backend_model,
                api_base=api_base,
                api_key=api_key,
                api_base_host=api_base_host,
                api_base_port=api_base_port,
                litellm_params=params,
                model_info=model_info,
                context_length=dependencies.require_model_int(
                    model_name, model_info, "context_length"
                ),
                max_input_tokens=dependencies.require_model_int(
                    model_name, model_info, "max_input_tokens"
                ),
                max_output_tokens=dependencies.require_model_int(
                    model_name, model_info, "max_output_tokens"
                ),
                gpu_memory_utilization=dependencies.require_model_float(
                    model_name, model_info, "gpu_memory_utilization"
                ),
                max_num_seqs=dependencies.as_int(model_info.get("max_num_seqs"), None),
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
            if model_name.lower() == "caddy" or (
                deployment.alias and deployment.alias.lower() == "caddy"
            ):
                dependencies.print(
                    "ERROR: 'caddy' is reserved for the ingress service."
                )
                sys.exit(1)
            if deployment.alias:
                if deployment.alias in seen_aliases:
                    dependencies.print(
                        f"ERROR: Duplicate alias '{deployment.alias}' on models "
                        f"'{seen_aliases[deployment.alias]}' and '{model_name}'."
                    )
                    sys.exit(1)
                seen_aliases[deployment.alias] = model_name

        self.models = deployments
        try:
            self.model_groups = dependencies.load_groups(
                cfg.get("model_groups", {}),
                {name: model.alias for name, model in deployments.items()},
                (*dependencies.LITELLM_TARGETS, "caddy", "all"),
                (*dependencies.LITELLM_TARGETS, "caddy"),
            )
        except ValueError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)

    def _resolve_model_name(self, user_input: str) -> str | None:
        """Resolve user input to a configured model name (exact match only).

        Checks both model_name and model_info.alias.
        """
        for model_name, model in self.models.items():
            if model_name == user_input:
                return model_name
            if model.alias and model.alias == user_input:
                dependencies.print(
                    f"Resolved alias '{user_input}' to model '{model_name}'"
                )
                return model_name

        return None
