"""Parsing and loading the launcher's environment file."""

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfigData:
    """Deployment settings shared by the launcher and its mixins."""

    env_file: str
    litellm_config: str
    model_root: str
    caddy_bind_host: str
    caddy_http_port: int
    vllm_host: str
    vllm_bind_host: str
    vllm_container_port: int
    vllm_docker_image: str
    vllm_model_volume: str
    vllm_cache_volume: str
    litellm_docker_image: str = ""


def _strip_env_comment(value: str) -> str:
    """Remove whitespace-separated comments outside quoted env values."""
    quote: str | None = None
    escaped = False

    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()

    return value


def parse_env_assignment(line: str) -> tuple[str, str] | None:
    """Parse an env assignment without expanding variable references."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export ") :].strip()
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    value = _strip_env_comment(value.strip()).strip()
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        value = value[1:-1]
    return key.strip(), value


def load_env_file(path: str) -> None:
    """Load shell-style assignments, overriding process environment values.

    Values can contain shell-style variable references and inline comments.
    This function only reads files and sets environment variables.
    """
    env_path = Path(path)
    if not env_path.exists():
        return

    loaded: dict[str, str] = {}
    with env_path.open("r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            assignment = parse_env_assignment(raw_line)
            if assignment is None:
                continue
            key, value = assignment

            expansion_env = dict(os.environ)
            expansion_env.update(loaded)

            def replace_var(match: re.Match[str]) -> str:
                var_name = match.group(1) or match.group(2)
                return expansion_env.get(var_name, "")

            loaded[key] = re.sub(
                r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
                replace_var,
                value,
            )

    os.environ.update(loaded)
