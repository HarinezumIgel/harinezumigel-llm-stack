"""Tests for LiteLLM's socket-routing callback without external dependencies."""

import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


class FakeTransport:
    def __init__(self, *, uds):
        self.uds = uds


class FakeHTTPClient:
    def __init__(self, **kwargs):
        self.options = kwargs


class FakeClient:
    def __init__(self, **kwargs):
        self.options = kwargs


def load_callback():
    modules = {
        "httpx": types.SimpleNamespace(
            AsyncClient=FakeHTTPClient, AsyncHTTPTransport=FakeTransport
        ),
        "openai": types.SimpleNamespace(AsyncOpenAI=FakeClient),
        "litellm.integrations.custom_logger": types.SimpleNamespace(
            CustomLogger=object
        ),
        "litellm.llms.custom_httpx.http_handler": types.SimpleNamespace(
            AsyncHTTPHandler=FakeClient
        ),
    }
    spec = importlib.util.spec_from_file_location(
        "socket_callback_test", ROOT / "src" / "hls_litellm_socket.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module.SocketCallback


class TestSocketCallback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "config.yaml"
        self.data = {
            "model_list": [
                {
                    "model_name": "chat",
                    "litellm_params": {
                        "model": "openai/chat",
                        "api_key": "os.environ/HLS_TEST_BACKEND_KEY",
                    },
                },
                {
                    "model_name": "rerank",
                    "litellm_params": {
                        "model": "hosted_vllm/rerank",
                        "api_key": "os.environ/HLS_TEST_BACKEND_KEY",
                    },
                    "model_info": {"mode": "rerank"},
                },
            ],
            "router_settings": {"model_group_alias": {"alias": "chat"}},
        }
        self.environment = patch.dict(os.environ, {
            "HLS_PROXY_CONFIG": str(self.config),
            "HLS_PROXY_SOCKET_ROOT": "/sockets",
            "HLS_TEST_BACKEND_KEY": "test-key",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.write_config()
        self.callback = load_callback()()

    def write_config(self):
        self.config.write_text(yaml.safe_dump(self.data), encoding="utf-8")

    def call(self, data):
        return asyncio.run(self.callback.async_pre_call_hook(None, None, data, "completion"))

    def test_routes_aliases_to_the_same_client_and_models_to_distinct_sockets(self):
        chat = self.call({"model": "chat", "client": "untrusted"})["client"]
        alias = self.call({"model": "alias"})["client"]
        rerank = self.call({"model": "rerank"})["client"]
        self.assertIs(chat, alias)
        self.assertIsNot(chat, rerank)
        chat_transport = chat.options["http_client"].options["transport"]
        rerank_transport = rerank.options["client"].options["transport"]
        self.assertNotEqual(chat_transport.uds, rerank_transport.uds)
        self.assertTrue(chat_transport.uds.endswith("/model.sock"))
        self.assertEqual(self.call({"model": "alias"})["api_base"], "http://vllm.invalid/v1")
        self.assertEqual(self.call({"model": "rerank"})["api_base"], "http://vllm.invalid")

    def test_rejects_unknown_model_and_request_fallbacks(self):
        with self.assertRaisesRegex(ValueError, "configured socket model"):
            self.call({"model": "unknown"})
        with self.assertRaisesRegex(ValueError, "fallbacks"):
            self.call({"model": "chat", "fallbacks": [{"chat": ["rerank"]}]})

    def test_rejects_config_fallbacks_duplicate_models_and_unknown_aliases(self):
        for mutation, message in (
            (lambda: self.data["router_settings"].update({"fallbacks": [{"chat": ["rerank"]}]}), "fallbacks"),
            (lambda: self.data["model_list"].append(self.data["model_list"][0]), "Duplicate"),
            (lambda: self.data["router_settings"]["model_group_alias"].update({"broken": "unknown"}), "alias"),
        ):
            with self.subTest(message=message):
                original = yaml.safe_dump(self.data)
                mutation()
                self.write_config()
                with self.assertRaisesRegex(ValueError, message):
                    self.call({"model": "chat"})
                self.data = yaml.safe_load(original)

    def test_missing_backend_key_is_rejected(self):
        os.environ.pop("HLS_TEST_BACKEND_KEY")
        with self.assertRaisesRegex(ValueError, "Missing API key environment variable"):
            self.call({"model": "chat"})

    def test_invalid_routing_is_rejected_when_callback_is_loaded(self):
        self.data["router_settings"]["fallbacks"] = [{"chat": ["rerank"]}]
        self.write_config()
        with self.assertRaisesRegex(ValueError, "fallbacks"):
            load_callback()

    def test_checked_in_model_configuration_loads_without_backend_urls(self):
        self.config.write_text(
            (ROOT / "config" / "config.yaml.example").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"LOCAL_VLLM_API_KEY": "test-key"}):
            self.call({"model": "bge-m3-embedder"})


if __name__ == "__main__":
    unittest.main()
