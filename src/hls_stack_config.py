"""StackConfiguration methods for the launcher runtime."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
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


# Matches ${NAME} (group 1) and $NAME (group 2). Unlike hls_env.ENV_REFERENCE it
# accepts only valid variable names, so --check-config can report missing ones.
STRICT_ENV_REFERENCE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)"
)
REQUIRED_ENVIRONMENT = (
    "MODEL_ROOT",
    "CADDY_BIND_HOST",
    "CADDY_HTTP_PORT",
    "CADDY_HTTPS_PORT",
    "CADDY_DOCKER_IMAGE",
    "LITELLM_DOCKER_IMAGE",
    "VLLM_DOCKER_IMAGE",
    "VLLM_MODEL_VOLUME",
    "VLLM_CACHE_VOLUME",
)
CUSTOM_IMAGE = "custom image override"
SHARED_IMAGE = "shared VLLM_DOCKER_IMAGE"


@dataclass
class _ModelCheckState:
    """Facts collected while checking model_list, used by the later checks."""

    model_by_port: dict[int, str] = field(default_factory=dict[int, str])
    aliases: dict[str, str | None] = field(default_factory=dict[str, str | None])
    seen_aliases: set[str] = field(default_factory=set[str])
    # Image name -> (model name, CUSTOM_IMAGE or SHARED_IMAGE) for each user.
    image_users: dict[str, list[tuple[str, str]]] = field(
        default_factory=dict[str, list[tuple[str, str]]]
    )


def _valid_port(value: str) -> int | None:
    """Return the port number, or None if it is not between 1 and 65535."""
    try:
        port = int(value)
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def _expand_checked(
    value: str, key: str, environment: Mapping[str, str], report: ConfigCheck
) -> str:
    """Expand references in an env value and report each missing variable."""

    def _replacement(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if not environment.get(name):
            report.errors.append(
                f"Environment variable {name} referenced by {key} is missing or empty."
            )
        return environment.get(name, "")

    return STRICT_ENV_REFERENCE.sub(_replacement, value)


def _check_references(
    value: Any, environment: Mapping[str, str], report: ConfigCheck, seen: set[int]
) -> None:
    """Report missing environment variables anywhere inside the YAML data.

    YAML anchors can make a container appear more than once or contain itself.
    ``seen`` holds the ids of visited containers, so each is checked only once.
    """
    if isinstance(value, str):
        names = [
            match.group(1) or match.group(2)
            for match in STRICT_ENV_REFERENCE.finditer(value)
        ]
        if value.startswith("os.environ/"):
            names.append(value[len("os.environ/") :])
        for name in names:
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
            _check_references(item, environment, report, seen)


def _affected_models_text(
    users: list[tuple[str, str]], aliases: Mapping[str, str | None], model_width: int
) -> str:
    """List the models that use an image, grouped by where it was configured."""
    lines = ["Affected models:"]
    for source, heading in (
        (CUSTOM_IMAGE, "  Custom model image override:"),
        (SHARED_IMAGE, "  Shared VLLM_DOCKER_IMAGE:"),
    ):
        model_names = [name for name, image_source in users if image_source == source]
        if not model_names:
            continue
        lines.append(heading)
        lines.append(f"    {'Model':<{model_width}}  Alias")
        for name in model_names:
            alias = aliases.get(name) or "(none)"
            lines.append(f"    {name:<{model_width}}  {alias}")
    return "\n".join(lines)


class StackConfiguration(StackBase):
    """Configuration loading and validation for the stack."""

    def __init__(self, config: AppConfigData) -> None:
        """Set safe defaults; load_models() replaces the empty collections."""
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
        """Check one image; add at most one error and one combined warning."""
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
        """Inspect the configured YAML and environment without starting services.

        Problems are collected in the returned report instead of stopping at the
        first one. Their order is the order in which they are displayed.
        """
        report = dependencies.ConfigCheck(
            [],
            [],
            [],
            image_ids={} if include_image_details else None,
            image_notes={} if include_image_details else None,
        )
        environment = dict(os.environ)
        env_file_values = self._read_env_file_for_check(report, environment)
        self._check_required_environment(report, environment)
        config = self._read_litellm_config_for_check(report)
        if config is None:
            return report
        self._check_keep_alive(report, config)
        _check_references(config, environment, report, set())

        raw_models = config.get("model_list")
        if not isinstance(raw_models, list):
            report.errors.append("model_list must be a list.")
            return report
        state = _ModelCheckState()
        for index, raw_entry in enumerate(cast(list[Any], raw_models), 1):
            self._check_model_entry(
                report, environment, state, index, raw_entry, image_models
            )

        checked_images = self._check_model_images(report, state)
        self._check_service_images(report, environment, checked_images)
        try:
            dependencies.load_groups(
                config.get("model_groups", {}),
                state.aliases,
                dependencies.RESERVED_TARGETS,
                dependencies.SERVICE_TARGETS,
            )
        except ValueError as exc:
            report.errors.append(str(exc))
        self._check_port_variables(report, env_file_values, state)
        return report

    def _read_env_file_for_check(
        self, report: ConfigCheck, environment: dict[str, str]
    ) -> dict[str, str]:
        """Return the env file's values and also add them to ``environment``."""
        env_file_values: dict[str, str] = {}
        try:
            with Path(self.config.env_file).open("r", encoding="utf-8") as env_file:
                for raw_line in env_file:
                    assignment = dependencies.parse_env_assignment(raw_line)
                    if assignment is None:
                        continue
                    key, value = assignment
                    value = _expand_checked(value, key, environment, report)
                    env_file_values[key] = value
                    environment[key] = value
        except OSError as exc:
            report.errors.append(
                f"Cannot read environment file: {exc.strerror or exc}."
            )
        except UnicodeError:
            report.errors.append("Environment file is not valid UTF-8.")
        return env_file_values

    @staticmethod
    def _check_required_environment(
        report: ConfigCheck, environment: Mapping[str, str]
    ) -> None:
        """Check required variables, ingress settings and the Caddy CA directory."""
        for name in REQUIRED_ENVIRONMENT:
            value = environment.get(name, "")
            if not value:
                report.errors.append(
                    f"Required environment variable {name} is missing or empty."
                )
            elif name == "CADDY_HTTP_PORT" and _valid_port(value) is None:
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

    def _read_litellm_config_for_check(
        self, report: ConfigCheck
    ) -> dict[str, Any] | None:
        """Return the parsed config.yaml, or None after reporting an error."""
        try:
            with Path(self.config.litellm_config).open("r", encoding="utf-8") as file:
                raw_config: Any = yaml.safe_load(file)
        except OSError as exc:
            report.errors.append(f"Cannot read LiteLLM config: {exc.strerror or exc}.")
            return None
        except UnicodeError:
            report.errors.append("LiteLLM config is not valid UTF-8.")
            return None
        except yaml.YAMLError as exc:
            # Do not print the exception: it can quote secrets from the file.
            mark = getattr(exc, "problem_mark", None)
            location = f" at line {mark.line + 1}" if mark is not None else ""
            report.errors.append(f"Invalid LiteLLM YAML{location}.")
            return None
        if not isinstance(raw_config, dict):
            report.errors.append("LiteLLM config must be a mapping.")
            return None
        return cast(dict[str, Any], raw_config)

    @staticmethod
    def _check_keep_alive(report: ConfigCheck, config: dict[str, Any]) -> None:
        """Check litellm_settings.keep_alive if it is set."""
        settings = config.get("litellm_settings")
        if settings is None:
            return
        if not isinstance(settings, dict):
            report.errors.append("litellm_settings must be a mapping.")
            return
        keep_alive = cast(dict[str, Any], settings).get("keep_alive")
        if keep_alive is None:
            return
        seconds = dependencies.as_float(keep_alive)
        if seconds is None or not math.isfinite(seconds) or seconds <= 0:
            report.errors.append(
                "litellm_settings.keep_alive must be a finite positive number."
            )

    def _check_model_entry(
        self,
        report: ConfigCheck,
        environment: Mapping[str, str],
        state: _ModelCheckState,
        index: int,
        raw_entry: Any,
        image_models: set[str] | None,
    ) -> None:
        """Check one model_list entry and remember facts for the later checks."""
        if not isinstance(raw_entry, dict):
            report.errors.append(f"model_list entry {index} must be a mapping.")
            return
        entry = cast(dict[str, Any], raw_entry)
        name = entry.get("model_name")
        if not isinstance(name, str) or not name.strip():
            report.errors.append(f"model_list entry {index} requires a model_name.")
            return
        if name.lower() == "caddy":
            report.errors.append(
                "Model name 'caddy' is reserved for the ingress service."
            )
        raw_info = entry.get("model_info")
        model_info: dict[str, Any] = {}
        if isinstance(raw_info, dict):
            model_info = cast(dict[str, Any], raw_info)
            self._record_model_image(environment, state, name, model_info, image_models)
        if name in state.aliases:
            report.errors.append(f"Duplicate model name '{name}'.")
        else:
            report.model_names.append(name)
        if isinstance(raw_info, dict):
            self._check_model_info(report, name, model_info)
        else:
            report.errors.append(f"Model '{name}': model_info must be a mapping.")
        self._record_model_display(report, name, model_info)
        self._check_model_alias(report, state, name, model_info.get("alias"))

        raw_params = entry.get("litellm_params")
        if not isinstance(raw_params, dict):
            report.errors.append(f"Model '{name}': litellm_params must be a mapping.")
            return
        litellm_params = cast(dict[str, Any], raw_params)
        backend_model = litellm_params.get("model")
        if not isinstance(backend_model, str) or not backend_model.strip():
            report.errors.append(f"Model '{name}': litellm_params.model is required.")
        self._check_generation_overrides(report, name, model_info, litellm_params)
        self._check_reasoning_config(report, name, model_info)
        self._check_api_base(
            report, environment, state, name, litellm_params.get("api_base")
        )

    @staticmethod
    def _record_model_image(
        environment: Mapping[str, str],
        state: _ModelCheckState,
        name: str,
        model_info: dict[str, Any],
        image_models: set[str] | None,
    ) -> None:
        """Remember which image the model uses, unless it was not selected."""
        alias = model_info.get("alias")
        is_selected = (
            image_models is None
            or name in image_models
            or (isinstance(alias, str) and alias in image_models)
        )
        if not is_selected:
            return
        image = model_info.get("docker_image", environment.get("VLLM_DOCKER_IMAGE"))
        if isinstance(image, str) and image.strip():
            image_source = (
                CUSTOM_IMAGE if "docker_image" in model_info else SHARED_IMAGE
            )
            state.image_users.setdefault(image, []).append((name, image_source))

    @staticmethod
    def _check_model_info(
        report: ConfigCheck, name: str, model_info: dict[str, Any]
    ) -> None:
        """Check field types, socket isolation, model directory and token limits."""
        report.errors.extend(
            dependencies.model_info_errors(name, model_info, require_fields=True)
        )
        try:
            dependencies.validate_socket_isolation(name, model_info)
        except ValueError as exc:
            report.errors.append(str(exc))
        if not dependencies._is_nonempty_string(  # pyright: ignore[reportPrivateUsage]
            model_info.get("model_dir")
        ):
            report.errors.append(f"Model '{name}': model_info.model_dir is required.")
        limits_are_valid = all(
            dependencies._is_positive_integer(  # pyright: ignore[reportPrivateUsage]
                model_info.get(field)
            )
            for field in ("context_length", "max_input_tokens", "max_output_tokens")
        )
        if limits_are_valid and (
            model_info["max_input_tokens"] + model_info["max_output_tokens"]
            > model_info["context_length"]
        ):
            report.errors.append(
                f"Model '{name}': input and output tokens exceed context_length."
            )

    @staticmethod
    def _record_model_display(
        report: ConfigCheck, name: str, model_info: dict[str, Any]
    ) -> None:
        """Remember the label and category that --status shows for the model."""
        if name in report.model_display:
            return
        alias = model_info.get("alias")
        label = alias if isinstance(alias, str) and alias.strip() else name
        mode = model_info.get("mode", "inference")
        if not isinstance(mode, str) or not mode.strip():
            mode = "Unknown"
        else:
            mode = mode.strip().lower()
            if mode == "chat":
                mode = "inference"
        report.model_display[name] = (label, mode)

    @staticmethod
    def _check_model_alias(
        report: ConfigCheck, state: _ModelCheckState, name: str, alias: Any
    ) -> None:
        """Reject reserved and duplicate aliases, and remember the alias."""
        if not isinstance(alias, str) or not alias.strip():
            state.aliases[name] = None
            return
        if alias.lower() == "caddy":
            report.errors.append(
                f"Model '{name}': alias 'caddy' is reserved for the ingress service."
            )
        if alias in state.seen_aliases:
            report.errors.append(f"Duplicate alias '{alias}'.")
        state.seen_aliases.add(alias)
        state.aliases[name] = alias

    @staticmethod
    def _check_generation_overrides(
        report: ConfigCheck,
        name: str,
        model_info: dict[str, Any],
        litellm_params: dict[str, Any],
    ) -> None:
        """Reject generation defaults that are set for vLLM and for LiteLLM."""
        overrides = model_info.get("override_generation_config")
        if not isinstance(overrides, dict):
            return
        duplicates = set(cast(dict[str, Any], overrides)).intersection(litellm_params)
        if duplicates:
            report.errors.append(
                f"Model '{name}': generation defaults duplicate litellm_params: "
                f"{', '.join(sorted(duplicates))}."
            )

    @staticmethod
    def _check_reasoning_config(
        report: ConfigCheck, name: str, model_info: dict[str, Any]
    ) -> None:
        """Reject legacy reasoning flags and two different reasoning parsers."""
        reasoning = model_info.get("reasoning_config")
        if isinstance(
            reasoning, str
        ) and dependencies._is_json_object(  # pyright: ignore[reportPrivateUsage]
            reasoning
        ):
            reasoning = json.loads(reasoning)
        if not isinstance(reasoning, dict):
            return
        reasoning_config = cast(dict[str, Any], reasoning)
        if (
            "enable_reasoning" in reasoning_config
            or "enable_thinking" in reasoning_config
        ):
            report.errors.append(
                f"Model '{name}': model_info.reasoning_config contains legacy "
                "reasoning flags."
            )
        nested_parser = reasoning_config.get("reasoning_parser")
        parser = model_info.get("reasoning_parser")
        if nested_parser and parser and nested_parser != parser:
            report.errors.append(f"Model '{name}': conflicting reasoning parsers.")

    @staticmethod
    def _check_api_base(
        report: ConfigCheck,
        environment: Mapping[str, str],
        state: _ModelCheckState,
        name: str,
        api_base: Any,
    ) -> None:
        """Check an optional backend URL and warn if two models share its port."""
        if not isinstance(api_base, str) or not api_base.strip():
            return
        resolved_url: str
        if api_base.startswith("os.environ/"):
            resolved_url = environment.get(api_base[len("os.environ/") :], "")
        else:
            # _check_references() has already reported missing variables.
            resolved_url = STRICT_ENV_REFERENCE.sub(
                lambda match: environment.get(match.group(1) or match.group(2), ""),
                api_base,
            )
        try:
            parsed = urlparse(resolved_url)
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
            return
        if port in state.model_by_port:
            report.warnings.append(
                f"Models '{state.model_by_port[port]}' and '{name}' use port {port}."
            )
        else:
            state.model_by_port[port] = name

    @staticmethod
    def _image_group(
        report: ConfigCheck,
        image: str,
        *,
        models: list[str],
        services: list[str],
        first_error: int,
        first_warning: int,
    ) -> dependencies.ConfigImageGroup:
        """Group an image with the errors and warnings added since the given indexes."""
        group = dependencies.ConfigImageGroup(
            image=image,
            image_id=(
                report.image_ids.get(image) if report.image_ids is not None else None
            ),
            models=models,
            errors=range(first_error, len(report.errors)),
            warnings=range(first_warning, len(report.warnings)),
            note=(
                report.image_notes.get(image)
                if report.image_notes is not None
                else None
            ),
            services=services,
        )
        if report.image_ids is not None and report.image_notes is not None:
            report.image_groups.append(group)
        return group

    def _check_model_images(
        self, report: ConfigCheck, state: _ModelCheckState
    ) -> dict[str, dependencies.ConfigImageGroup]:
        """Check each model image once and return its diagnostics by image name."""
        model_width = max(
            (len(name) for users in state.image_users.values() for name, _ in users),
            default=0,
        )
        model_width = max(model_width, len("Model"))
        checked_images: dict[str, dependencies.ConfigImageGroup] = {}
        for image, users in state.image_users.items():
            model_names = [name for name, _ in users]
            first_error = len(report.errors)
            first_warning = len(report.warnings)
            self._check_config_image(image, report)
            if len(report.errors) > first_error:
                report.errors[-1] += "\nConfigured for model(s): " + ", ".join(
                    model_names
                )
            if len(report.warnings) > first_warning:
                report.warnings[-1] += "\n" + _affected_models_text(
                    users, state.aliases, model_width
                )
            checked_images[image] = self._image_group(
                report,
                image,
                models=model_names,
                services=[],
                first_error=first_error,
                first_warning=first_warning,
            )
        return checked_images

    def _check_service_images(
        self,
        report: ConfigCheck,
        environment: Mapping[str, str],
        checked_images: dict[str, dependencies.ConfigImageGroup],
    ) -> None:
        """Check the LiteLLM and Caddy images, reusing results for shared images."""
        for service, image in (
            ("LiteLLM", environment.get("LITELLM_DOCKER_IMAGE", "")),
            ("Caddy", environment.get("CADDY_DOCKER_IMAGE", "")),
        ):
            if not image:
                continue
            existing_group = checked_images.get(image)
            if existing_group is not None:
                if service not in existing_group.services:
                    existing_group.services.append(service)
                continue
            first_error = len(report.errors)
            first_warning = len(report.warnings)
            self._check_config_image(image, report)
            for index in range(first_error, len(report.errors)):
                report.errors[index] = f"{service} image: {report.errors[index]}"
            checked_images[image] = self._image_group(
                report,
                image,
                models=[],
                services=[service],
                first_error=first_error,
                first_warning=first_warning,
            )

    @staticmethod
    def _check_port_variables(
        report: ConfigCheck, env_file_values: Mapping[str, str], state: _ModelCheckState
    ) -> None:
        """Check *_PORT variables and warn about ports that no model uses."""
        for name, value in env_file_values.items():
            if not name.endswith("_PORT") or name in (
                "CADDY_HTTP_PORT",
                "CADDY_HTTPS_PORT",
                "VLLM_CONTAINER_PORT",
            ):
                continue
            port = _valid_port(value)
            if port is None:
                report.errors.append(
                    f"Environment variable {name} must be a valid port."
                )
            elif port not in state.model_by_port:
                report.warnings.append(
                    f"Environment variable {name} defines port {port} "
                    "with no configured model."
                )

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

    def _load_litellm_runtime_settings(self, config: dict[str, Any]) -> None:
        """Load LiteLLM startup settings from top-level litellm_settings."""
        raw_settings: Any = config.get("litellm_settings")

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

        if keep_alive is not None and (
            not math.isfinite(keep_alive) or keep_alive <= 0
        ):
            dependencies.print(
                "ERROR: litellm_settings.keep_alive must be a finite positive number"
            )
            sys.exit(1)

        self.litellm_keep_alive = keep_alive
        self._apply_debug_settings(settings)

    def _apply_debug_settings(self, settings: dict[str, Any]) -> None:
        """Store the debug flags; set_verbose is LiteLLM's older name for debug."""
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
            with config_path.open("r", encoding="utf-8") as config_file:
                raw_config: Any = yaml.safe_load(config_file) or {}
        except (OSError, yaml.YAMLError):
            return

        if not isinstance(raw_config, dict):
            return

        config = cast(dict[str, Any], raw_config)
        raw_settings = config.get("litellm_settings")
        if not isinstance(raw_settings, dict):
            return

        settings = cast(dict[str, Any], raw_settings)
        self._apply_debug_settings(settings)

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

        with config_path.open("r", encoding="utf-8") as config_file:
            config: dict[str, Any] = yaml.safe_load(config_file) or {}

        self._load_litellm_runtime_settings(config)

        deployments: dict[str, dependencies.ModelDeployment] = {}
        for entry in config.get("model_list", []):
            model_name = entry.get("model_name")
            if not model_name:
                continue
            deployment = self._deployment_from_entry(entry, model_name)
            deployment.generation_settings()
            deployments[model_name] = deployment
        self._require_unique_aliases(deployments)

        self.models = deployments
        try:
            self.model_groups = dependencies.load_groups(
                config.get("model_groups", {}),
                {name: model.alias for name, model in deployments.items()},
                dependencies.RESERVED_TARGETS,
                dependencies.SERVICE_TARGETS,
            )
        except ValueError as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)

    def _deployment_from_entry(
        self, entry: dict[str, Any], model_name: str
    ) -> dependencies.ModelDeployment:
        """Validate one model_list entry and convert it; exit if it is invalid."""
        litellm_params = entry.get("litellm_params", {})
        raw_model_info = entry.get("model_info", {})
        if not isinstance(raw_model_info, dict):
            dependencies.print(
                f"ERROR: Model '{model_name}': model_info must be a mapping."
            )
            sys.exit(1)
        model_info = cast(dict[str, Any], raw_model_info)
        dependencies.validate_model_info(model_name, model_info, require_fields=True)

        api_base = dependencies.resolve_env_value(litellm_params.get("api_base", ""))
        api_base_port: int | None
        if api_base:
            api_base_host, api_base_port = self._parse_api_base(api_base)
        else:
            api_base_host, api_base_port = self.config.vllm_host, None

        return dependencies.ModelDeployment(
            name=model_name,
            backend_model=dependencies.resolve_env_value(
                litellm_params.get("model", "")
            ),
            api_base=api_base,
            api_key=dependencies.resolve_env_value(litellm_params.get("api_key", "")),
            api_base_host=api_base_host,
            api_base_port=api_base_port,
            litellm_params=litellm_params,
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
            license=model_info.get("license"),
            upstream=model_info.get("upstream"),
            alias=model_info.get("alias") or None,
            description=model_info.get("description"),
            detail=model_info.get("detail"),
            # rebuild is set on the model entry itself, not inside model_info.
            allow_rebuild=dependencies.as_bool(entry.get("rebuild"), False),
            rebuild_key_present="rebuild" in entry,
        )

    @staticmethod
    def _require_unique_aliases(
        deployments: dict[str, dependencies.ModelDeployment],
    ) -> None:
        """Exit if an alias is used twice or a name is reserved for Caddy."""
        model_by_alias: dict[str, str] = {}
        for model_name, deployment in deployments.items():
            alias = deployment.alias
            if model_name.lower() == "caddy" or (alias and alias.lower() == "caddy"):
                dependencies.print(
                    "ERROR: 'caddy' is reserved for the ingress service."
                )
                sys.exit(1)
            if alias:
                if alias in model_by_alias:
                    dependencies.print(
                        f"ERROR: Duplicate alias '{alias}' on models "
                        f"'{model_by_alias[alias]}' and '{model_name}'."
                    )
                    sys.exit(1)
                model_by_alias[alias] = model_name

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
