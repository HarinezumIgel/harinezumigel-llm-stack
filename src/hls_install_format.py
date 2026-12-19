"""Fail-closed checks for socket-based installations."""

from pathlib import Path
import re
from typing import Any

INSTALL_FORMAT_VERSION = "2"
INSTALL_FORMAT_FILE = ".hls-install-format"


def validate_installation_format(root: Path, *, allow_empty: bool) -> None:
    """Reject old, unmarked or TCP-configured installations without modifying them."""
    if not root.exists():
        if allow_empty:
            return
        raise ValueError(f"Installation does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Installation is not a directory: {root}")
    marker = root / INSTALL_FORMAT_FILE
    if marker.is_symlink():
        raise ValueError(f"Installation format marker must not be a symlink: {marker}")
    if not marker.exists():
        if allow_empty and not any(root.iterdir()):
            return
        raise ValueError(f"Unmarked installation is unsupported: {root}")
    version = marker.read_text(encoding="ascii").strip()
    if version != INSTALL_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported installation format {version!r}; "
            f"expected {INSTALL_FORMAT_VERSION}. No migration was performed."
        )

    env = root / "config" / "env"
    if env.is_file():
        text = env.read_text(encoding="utf-8")
        if re.search(
            r"(?m)^[ \t]*(?:export[ \t]+)?(?:VLLM_HOST|VLLM_BIND_HOST|"
            r"VLLM_CONTAINER_PORT|LITELLM_BIN|LITELLM_VENV_ACTIVATE|"
            r"[A-Za-z0-9_]+_API_BASE)[ \t]*=",
            text,
        ):
            raise ValueError(
                "Native LiteLLM or TCP backend configuration is unsupported."
            )

    config = root / "config" / "config.yaml"
    if config.is_file():
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ValueError("PyYAML is required to verify the installation.") from exc
        try:
            data: Any = yaml.safe_load(config.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid model configuration: {config}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("model_list"), list):
            raise ValueError(f"Invalid model configuration: {config}")
        for model in data["model_list"]:
            if not isinstance(model, dict):
                raise ValueError(f"Invalid model configuration: {config}")
            params = model.get("litellm_params", {})
            if not isinstance(params, dict):
                raise ValueError(f"Invalid model configuration: {config}")
            if "api_base" in params:
                raise ValueError("TCP backend API bases are unsupported.")
