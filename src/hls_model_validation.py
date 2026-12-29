"""Validation helpers for launcher model metadata and startup requirements."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, cast


def is_positive_integer(value: Any) -> bool:
    """Return whether value is an integer greater than zero."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_nonempty_string(value: Any) -> bool:
    """Return whether value is a nonempty string."""
    return isinstance(value, str) and bool(value.strip())


def _is_config_bool(value: Any) -> bool:
    """Return whether _config_bool() can convert the value."""
    return (
        isinstance(value, bool)
        or (type(value) is int and value in (0, 1))
        or (
            isinstance(value, str)
            and value.lower() in ("true", "false", "1", "0", "yes", "no", "on", "off")
        )
    )


def _config_bool(value: Any) -> bool:
    """Convert the boolean spellings accepted in config.yaml."""
    if isinstance(value, bool):
        return value
    if type(value) is int:
        return value == 1
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes", "on")
    raise ValueError("value is not a supported boolean")


def _is_json_value(value: Any, open_container_ids: set[int] | None = None) -> bool:
    """Return whether a value can be written as JSON.

    ``open_container_ids`` holds the containers that are currently being checked.
    Meeting one of them again means that the value contains itself.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if not isinstance(value, (list, dict)):
        return False
    if open_container_ids is None:
        open_container_ids = set()
    identity = id(cast(object, value))
    if identity in open_container_ids:
        return False
    open_container_ids.add(identity)
    try:
        if isinstance(value, list):
            return all(
                _is_json_value(item, open_container_ids)
                for item in cast(list[Any], value)
            )
        return all(
            isinstance(key, str) and _is_json_value(item, open_container_ids)
            for key, item in cast(dict[object, Any], value).items()
        )
    finally:
        open_container_ids.remove(identity)


def is_json_object(value: Any) -> bool:
    """Return whether value is a JSON-compatible mapping or its JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    return isinstance(value, dict) and _is_json_value(value)


def _is_nonnegative_number(value: Any) -> bool:
    """Return whether value is a finite number, but not a boolean, >= 0."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (not isinstance(value, float) or math.isfinite(value))
        and value >= 0
    )


_REQUIRED_SETTING_FIELDS: dict[str, tuple[Callable[[Any], bool], Any]] = {
    "trust_remote_code": (_is_config_bool, False),
}


def _is_required_settings(value: Any) -> bool:
    """Return whether every requirement is supported and well-formed."""
    if not isinstance(value, dict):
        return False
    for key, requirement in cast(dict[object, Any], value).items():
        if (
            not isinstance(key, str)
            or key not in _REQUIRED_SETTING_FIELDS
            or not isinstance(requirement, dict)
            or set(cast(dict[str, Any], requirement))
            not in (
                {"value"},
                {"value", "message"},
            )
        ):
            return False
        validator, _ = _REQUIRED_SETTING_FIELDS[key]
        if not validator(requirement["value"]):
            return False
    return True


def required_setting_warning(setting: str) -> str:
    """Explain a supported requirement without relying on configuration text."""
    if setting == "trust_remote_code":
        return (
            "Review the model code and dependencies before enabling trust_remote_code; "
            "enabling it permits checkpoint-provided code to execute in the vLLM "
            "container."
        )
    raise ValueError(f"Unsupported required setting: {setting}")


# Known launcher and LiteLLM metadata fields; unknown JSON metadata remains allowed.
MODEL_INFO_RULES: dict[str, tuple[Callable[[Any], bool], str]] = {
    **dict.fromkeys(
        (
            "context_length",
            "max_input_tokens",
            "max_output_tokens",
            "max_tokens",
            "max_num_seqs",
            "max_num_batched_tokens",
            "tensor_parallel_size",
            "engine_ready_timeout_s",
        ),
        (is_positive_integer, "a positive integer"),
    ),
    **dict.fromkeys(
        (
            "model_dir",
            "docker_image",
            "mode",
            "alias",
            "description",
            "detail",
            "license",
            "upstream",
            "dtype",
            "quantization",
            "kv_cache_dtype",
            "ipc",
            "generation_config",
            "attention_backend",
            "load_format",
            "tool_call_parser",
            "reasoning_parser",
        ),
        (is_nonempty_string, "a nonempty string"),
    ),
    **dict.fromkeys(
        (
            "privileged",
            "use_rust_frontend",
            "disable_flashinfer_autotune",
            "enforce_eager",
            "trust_remote_code",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "enable_auto_tool_choice",
        ),
        (_is_config_bool, "a boolean"),
    ),
    **dict.fromkeys(
        (
            "attention_config",
            "compilation_config",
            "structured_outputs_config",
            "speculative_config",
            "reasoning_config",
        ),
        (is_json_object, "a JSON object or JSON object string"),
    ),
    **dict.fromkeys(
        (
            "input_cost_per_token",
            "output_cost_per_token",
            "cache_creation_input_token_cost",
            "cache_read_input_token_cost",
        ),
        (_is_nonnegative_number, "a finite nonnegative number"),
    ),
    "gpu_memory_utilization": (
        lambda value: _is_nonnegative_number(value) and 0 < value <= 1,
        "a finite number greater than 0 and at most 1",
    ),
    "max_model_len": (
        lambda value: value == "auto" or is_positive_integer(value),
        "'auto' or a positive integer",
    ),
    "override_generation_config": (
        lambda value: isinstance(value, dict) and _is_json_value(value),
        "a JSON-compatible mapping",
    ),
    "required_settings": (
        _is_required_settings,
        "a mapping of supported required settings",
    ),
}

REQUIRED_MODEL_INFO = (
    "context_length",
    "max_input_tokens",
    "max_output_tokens",
    "gpu_memory_utilization",
)
NULLABLE_MODEL_INFO = {
    "quantization",
    "max_num_seqs",
    "max_num_batched_tokens",
    "tensor_parallel_size",
    "engine_ready_timeout_s",
    "max_model_len",
    "enable_chunked_prefill",
    "attention_config",
    "compilation_config",
    "structured_outputs_config",
    "speculative_config",
    "reasoning_config",
    "reasoning_parser",
    "override_generation_config",
}


def model_info_errors(
    model_name: str, model_info: dict[str, Any], *, require_fields: bool = False
) -> list[str]:
    """Return errors for known fields and additional metadata."""
    errors: list[str] = []
    if require_fields:
        for key in REQUIRED_MODEL_INFO:
            if key not in model_info:
                errors.append(f"Model '{model_name}': model_info.{key} is required.")

    for key, value in cast(dict[object, Any], model_info).items():
        if not isinstance(key, str):
            errors.append(f"Model '{model_name}': model_info keys must be strings.")
            continue
        if value is None and key in NULLABLE_MODEL_INFO:
            continue
        rule = MODEL_INFO_RULES.get(key)
        if rule is not None:
            validator, expected = rule
            if not validator(value):
                errors.append(
                    f"Model '{model_name}': model_info.{key} must be {expected}."
                )
        elif not _is_json_value(value):
            errors.append(
                f"Model '{model_name}': model_info.{key} must be JSON-compatible."
            )
    return errors


def required_setting_errors(model_name: str, model_info: dict[str, Any]) -> list[str]:
    """Return errors when a selected model's required settings are not met."""
    requirements = model_info.get("required_settings")
    if requirements is None:
        return []
    if not _is_required_settings(requirements):
        return [
            f"Model '{model_name}': model_info.required_settings must be a mapping "
            "of supported required settings."
        ]

    errors: list[str] = []
    for key, requirement in cast(dict[str, dict[str, Any]], requirements).items():
        validator, default = _REQUIRED_SETTING_FIELDS[key]
        expected = requirement["value"]
        configured = model_info.get(key, default)
        if not validator(configured):
            errors.append(f"Model '{model_name}': model_info.{key} must be a boolean.")
            continue
        if _config_bool(configured) == _config_bool(expected):
            continue
        errors.append(
            f"Model '{model_name}': model_info.{key} must be "
            f"{str(_config_bool(expected)).lower()}; current value is "
            f"{str(_config_bool(configured)).lower()}. {required_setting_warning(key)}"
        )
    return errors
