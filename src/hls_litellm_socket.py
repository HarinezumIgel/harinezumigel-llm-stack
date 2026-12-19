"""LiteLLM proxy callback for isolated per-model Unix sockets."""

import os
from pathlib import Path

import httpx
import openai
import yaml
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

from hls_unix_sockets import model_socket_path

UNSUPPORTED_ROUTING = (
    "fallbacks",
    "default_fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "silent_model",
)


class SocketCallback(CustomLogger):
    """Inject a provider-specific HTTP client for each configured model."""

    def __init__(self) -> None:
        super().__init__()
        self._models: dict[str, tuple[str, str, str, str]] | None = None
        self._clients: dict[str, object] = {}

    def _load_models(self) -> dict[str, tuple[str, str, str, str]]:
        config_path = Path(os.environ["HLS_PROXY_CONFIG"])
        socket_root = Path(os.environ["HLS_PROXY_SOCKET_ROOT"])
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("model_list"), list):
            raise ValueError("Proxy configuration must contain a model_list")

        router = data.get("router_settings", {})
        if not isinstance(router, dict):
            raise ValueError("Proxy router_settings must be a mapping")
        settings = data.get("litellm_settings", {})
        if not isinstance(settings, dict):
            raise ValueError("Proxy litellm_settings must be a mapping")
        for section in (router, settings):
            for key in UNSUPPORTED_ROUTING:
                if section.get(key):
                    raise ValueError(f"Proxy socket routing does not support {key}")

        models: dict[str, tuple[str, str, str, str]] = {}
        socket_names: set[Path] = set()
        for model in data["model_list"]:
            if not isinstance(model, dict) or not isinstance(
                model.get("model_name"), str
            ):
                raise ValueError("Every proxy model must have a model_name")
            name = model["model_name"]
            params = model.get("litellm_params")
            if not isinstance(params, dict) or not isinstance(params.get("model"), str):
                raise ValueError(f"Model {name!r} must have a provider model")
            provider, separator, served_name = params["model"].partition("/")
            if (
                provider not in ("openai", "hosted_vllm")
                or not separator
                or not served_name
            ):
                raise ValueError(
                    f"Model {name!r} has unsupported provider {provider!r}"
                )
            for setting in UNSUPPORTED_ROUTING:
                if params.get(setting):
                    raise ValueError(f"Model {name!r} does not support {setting}")
            info = model.get("model_info", {})
            if not isinstance(info, dict):
                raise ValueError(f"Model {name!r} must have a model_info mapping")
            mode = info.get("mode", "inference")
            if mode not in ("inference", "chat", "embedding", "rerank"):
                raise ValueError(f"Model {name!r} has unsupported mode {mode!r}")
            if provider == "openai" and mode == "rerank":
                raise ValueError(f"Model {name!r} cannot use openai for reranking")
            key = params.get("api_key")
            if not isinstance(key, str) or not key:
                raise ValueError(f"Model {name!r} must specify an API key")
            if key.startswith("os.environ/"):
                env_name = key.removeprefix("os.environ/")
                key = os.environ.get(env_name, "")
                if not key:
                    raise ValueError(
                        f"Missing API key environment variable {env_name!r}"
                    )
            socket_path = model_socket_path(socket_root, name)
            if name in models or socket_path in socket_names:
                raise ValueError(f"Duplicate model name or socket for {name!r}")
            socket_names.add(socket_path)
            models[name] = (provider, str(socket_path), key, mode)

        aliases = router.get("model_group_alias", {})
        if not isinstance(aliases, dict):
            raise ValueError("Proxy model_group_alias must be a mapping")
        for alias, target in aliases.items():
            if not isinstance(alias, str) or not isinstance(target, str):
                raise ValueError("Proxy model aliases must be strings")
            if alias in models or target not in models:
                raise ValueError(f"Invalid proxy model alias {alias!r}")
            models[alias] = models[target]
        return models

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if self._models is None:
            self._models = self._load_models()
        model = data.get("model")
        if not isinstance(model, str) or model not in self._models:
            raise ValueError("Request does not identify a configured socket model")
        if any(data.get(key) for key in UNSUPPORTED_ROUTING):
            raise ValueError("Request fallbacks are unsupported for socket routing")
        provider, socket_path, key, mode = self._models[model]
        data["api_base"] = "http://vllm.invalid" + ("" if mode == "rerank" else "/v1")
        client = self._clients.get(socket_path)
        if client is None:
            http_client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=socket_path),
                trust_env=False,
                timeout=600,
            )
            if provider == "openai":
                client = openai.AsyncOpenAI(
                    base_url="http://vllm.invalid/v1",
                    api_key=key,
                    http_client=http_client,
                    max_retries=0,
                )
            else:
                client = AsyncHTTPHandler(client=http_client)
            self._clients[socket_path] = client
        data["client"] = client
        return data


socket_handler = SocketCallback()
socket_handler._models = socket_handler._load_models()
