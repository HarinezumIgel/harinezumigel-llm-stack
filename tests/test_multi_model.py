#!/usr/bin/env python3
"""Multi-model selection, startup orchestration, and follower lifecycle tests."""

import io
import argparse
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch
from types import SimpleNamespace
from typing import Any, cast

import yaml

from test_harinezumigel_llm_stack import harinezumigel_llm_stack as app
import hls_stack_support as runtime_deps
import hls_stack_docker
import hls_startup
import hls_terminal
from hls_unix_sockets import model_socket_path, prepare_model_socket, secure_model_socket
import fix_settings
import test_configured_models as model_checker


class TestModelSocketPath(unittest.TestCase):
    def test_is_stable_and_distinguishes_similar_model_names(self):
        root = Path("/run/hls")
        first = model_socket_path(root, "org/model")
        self.assertEqual(first, model_socket_path(root, "org/model"))
        self.assertNotEqual(first, model_socket_path(root, "org-model"))
        self.assertEqual(first.parent.parent, root)
        self.assertEqual(first.name, "model.sock")

    def test_rejects_invalid_name_and_socket_root(self):
        for root, name in (
            (Path("relative"), "model"),
            (Path("/run/../other"), "model"),
            (Path("/run/hls"), ""),
            (Path("/run/hls"), " \t"),
            (Path("/run/hls"), "model\0name"),
        ):
            with self.subTest(root=root, name=name):
                with self.assertRaises(ValueError):
                    model_socket_path(root, name)

    def test_enforces_linux_socket_path_byte_limit(self):
        longest = model_socket_path(Path("/" + "a" * 60), "model")
        self.assertEqual(len(os.fsencode(longest)), 107)
        with self.assertRaisesRegex(ValueError, "107 bytes"):
            model_socket_path(Path("/" + "a" * 61), "model")

    def test_prepare_rejects_live_and_non_socket_files_and_cleans_stale_socket(self):
        with tempfile.TemporaryDirectory() as directory:
            path = model_socket_path(Path(directory) / "sockets", "model")
            prepare_model_socket(path)
            self.assertEqual(path.parent.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(str(path))
                server.listen()
                with self.assertRaisesRegex(ValueError, "already in use"):
                    prepare_model_socket(path)
            prepare_model_socket(path)
            self.assertFalse(path.exists())
            path.write_text("do not remove")
            with self.assertRaisesRegex(ValueError, "non-socket"):
                prepare_model_socket(path)
            self.assertEqual(path.read_text(), "do not remove")

    def test_secure_tightens_socket_and_rejects_unsafe_nodes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = model_socket_path(Path(directory) / "sockets", "model")
            prepare_model_socket(path)
            self.assertFalse(secure_model_socket(path))
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(str(path))
                path.chmod(0o777)
                self.assertTrue(secure_model_socket(path))
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            path.unlink()
            path.write_text("not a socket")
            with self.assertRaisesRegex(ValueError, "must be a socket"):
                secure_model_socket(path)
            path.unlink()
            path.parent.parent.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "mode 0700"):
                secure_model_socket(path)

    def test_prepare_rejects_untrusted_socket_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = model_socket_path(Path(directory) / "sockets", "model")
            prepare_model_socket(path)
            path.parent.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "mode 0700"):
                prepare_model_socket(path)

    def test_tightens_existing_socket_directory_without_disrupting_listener(self):
        for action in (prepare_model_socket, secure_model_socket):
            with self.subTest(action=action.__name__), tempfile.TemporaryDirectory() as directory:
                path = model_socket_path(Path(directory) / "sockets", "model")
                prepare_model_socket(path)
                with socket.socket(socket.AF_UNIX) as server:
                    server.bind(str(path))
                    server.listen()
                    path.parent.chmod(0o777)
                    if action is prepare_model_socket:
                        with self.assertRaisesRegex(ValueError, "already in use"):
                            action(path)
                    else:
                        self.assertTrue(action(path))
                    self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
                    with socket.socket(socket.AF_UNIX) as client:
                        client.connect(str(path))
                    connection, _ = server.accept()
                    connection.close()

    def test_prepare_rejects_writable_or_symlinked_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "install"
            parent.mkdir(mode=0o777)
            parent.chmod(0o777)
            path = model_socket_path(parent / "sockets", "model")
            with self.assertRaisesRegex(ValueError, "Untrusted directory path"):
                prepare_model_socket(path)
            parent.chmod(0o700)
            link = root / "link"
            link.symlink_to(parent, target_is_directory=True)
            with self.assertRaises(OSError):
                prepare_model_socket(model_socket_path(link / "sockets", "model"))


class TestUnixHealthReadiness(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(hls_startup, "secure_model_socket", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unix_health_rejects_unsafe_socket(self):
        with patch.object(
            hls_startup, "secure_model_socket", side_effect=ValueError("bad mode")
        ):
            with self.assertRaisesRegex(hls_startup.StartupError, "bad mode"):
                hls_startup.unix_health_ready("/run/hls/model.sock")

    def test_unix_health_endpoint_and_missing_socket(self):
        class HealthHandler(BaseHTTPRequestHandler):
            status = 200

            def do_GET(self):
                self.send_response(self.status if self.path == "/health" else 404)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.sock")
            self.assertFalse(hls_startup.unix_health_ready(path))
            with socketserver.UnixStreamServer(path, HealthHandler) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    self.assertTrue(hls_startup.unix_health_ready(path))
                    HealthHandler.status = 503
                    self.assertFalse(hls_startup.unix_health_ready(path))
                finally:
                    server.shutdown()
                    thread.join()
            self.assertFalse(hls_startup.unix_health_ready(path))

    def test_unix_health_reports_permission_errors(self):
        sock = Mock()
        sock.connect.side_effect = PermissionError("denied")
        with patch.object(hls_startup.socket, "socket", return_value=sock):
            with self.assertRaisesRegex(hls_startup.StartupError, "denied"):
                hls_startup.unix_health_ready("/run/hls/model.sock")
        sock.close.assert_called_once()

    def test_monitor_uses_the_unix_health_endpoint(self):
        backend = hls_startup.BackendHandle(
            "vllm-model", socket_path="/run/hls/model.sock"
        )
        with (
            patch.object(hls_startup, "container_state", return_value=("running", 0)),
            patch.object(hls_startup, "unix_health_ready", return_value=True) as probe,
            patch.object(hls_startup, "health_ready") as http_probe,
        ):
            hls_startup.StartupMonitor(str).wait(backend, timeout=1, show_logs=False)
        self.assertEqual(probe.call_args.args[0], "/run/hls/model.sock")
        http_probe.assert_not_called()

    def test_startup_accepts_socket_without_a_port(self):
        backend = hls_startup.BackendHandle(
            "vllm-model", socket_path="/run/hls/model.sock"
        )
        job = hls_startup.StartupJob(
            name="model",
            label="model",
            port=None,
            backend=backend,
            launch=Mock(),
            reused=False,
            secrets=(),
        )
        output = io.StringIO()
        with (
            patch.object(
                hls_startup,
                "container_started_at",
                return_value="2026-01-01T00:00:00+00:00",
            ),
            patch.object(hls_startup.StartupMonitor, "wait") as wait,
            redirect_stdout(output),
        ):
            result = hls_startup.run_startup(
                [job],
                timeout=1,
                quiet=True,
                dry_run=False,
                program="hls",
                format_line=str,
                diagnose=Mock(),
                show_connections=lambda: print("Running connections"),
            )
        self.assertEqual(result, 0)
        wait.assert_called_once()
        text = output.getvalue()
        message = "READY: model"
        border = "=" * (len(message) + 4)
        self.assertIn(f"\n{border}\n| {message} |\n{border}\n", text)
        self.assertNotIn("READY: model - socket", text)
        self.assertIn("Socket: /run/hls/model.sock", text)
        self.assertIn("socket=/run/hls/model.sock", text)
        self.assertLess(
            text.index("Running connections"), text.index("=== Startup summary ===")
        )

    def test_interrupted_startup_warning_and_summary_alignment(self):
        long_label = "model-with-a-name-longer-than-24-characters"
        jobs = [
            hls_startup.StartupJob(
                name=name,
                label=label,
                port=None,
                backend=hls_startup.BackendHandle(name, socket_path=f"/run/{name}.sock"),
                launch=launch,
                reused=False,
                secrets=(),
                monitor=False,
            )
            for name, label, launch in (
                ("long", long_label, Mock()),
                ("short", "short", Mock(side_effect=KeyboardInterrupt)),
                ("later", "later", Mock()),
            )
        ]
        warning = "Startup interrupted; started containers are left running."
        for no_color in (False, True):
            output = io.StringIO()
            env = {"TERM": "xterm"}
            if no_color:
                env["NO_COLOR"] = "1"
            with (
                self.subTest(no_color=no_color),
                patch.dict(os.environ, env, clear=True),
                patch.object(output, "isatty", return_value=True),
                redirect_stdout(output),
            ):
                result = hls_startup.run_startup(
                    jobs, timeout=1, quiet=True, dry_run=False, program="hls",
                    format_line=str, diagnose=Mock(),
                )
            self.assertEqual(result, 130)
            text = output.getvalue()
            self.assertIn(warning if no_color else f"\033[33m{warning}\033[0m", text)
            if no_color:
                summary = text.split("=== Startup summary ===", 1)[1]
                rows = [line for line in summary.splitlines() if line.startswith((long_label, "short", "later"))]
                self.assertEqual(len(rows), 3)
                self.assertEqual(
                    [line.index(status) for line, status in zip(rows, ("started", "interrupted", "not loaded"))],
                    [len(long_label) + 1] * 3,
                )
                self.assertEqual(len({line.index("socket=") for line in rows}), 1)


class TestMultiModel(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config_path = self.root / "config.yaml"
        self.data: dict[str, Any] = {
            "model_groups": {"rag": ["first", "second", "model_a"]},
            "model_list": [
                {
                    "model_name": name,
                    "rebuild": True,
                    "litellm_params": {
                        "model": f"openai/{name}",
                        "api_base": f"http://localhost:{port}/v1",
                        "api_key": "sk-test-secret",
                    },
                    "model_info": {
                        "alias": alias,
                        "model_dir": name,
                        "context_length": 1024,
                        "max_input_tokens": 768,
                        "max_output_tokens": 128,
                        "gpu_memory_utilization": 0.3,
                        "max_num_seqs": 1,
                    },
                }
                for name, alias, port in [
                    ("model_a", "first", 8101),
                    ("model_b", "second", 8102),
                ]
            ],
        }
        for name in ("model_a", "model_b"):
            (self.root / name).mkdir()
        self.write_config()
        self.stack = app.LLMStack(
            replace(
                app.APP,
                env_file=str(self.root / "env"),
                litellm_config=str(self.config_path),
                model_root=str(self.root),
                vllm_bind_host="0.0.0.0",
            )
        )
        self.stack.load_models()
        self.output = io.StringIO()
        self.addCleanup(patch.stopall)
        patch.object(self.stack, "_docker_container_state", return_value=None).start()
        patch.object(
            self.stack, "_find_running_vllm_containers", return_value=[]
        ).start()
        patch.object(self.stack, "_docker_port_in_use", return_value=False).start()
        patch.object(
            self.stack, "_docker_security_settings", return_value=(False, False)
        ).start()
        patch.object(self.stack, "_validate_socket_container").start()
        patch.object(self.stack, "_compare_reused_model_settings").start()
        patch.object(runtime_deps, "prepare_model_socket").start()
        patch.object(runtime_deps, "port_in_use", return_value=False).start()
        patch.object(self.stack, "_build_vllm_command", return_value=[]).start()
        self.vram_check = patch.object(
            self.stack.preflight_checks, "check_gpu_memory"
        ).start()
        check_image_available = app.PreflightChecks.check_image_available

        def check_test_images(checks: Any, *args: Any, **kwargs: Any) -> Any:
            if checks.image == "litellm/test":
                return None
            return check_image_available(checks, *args, **kwargs)

        patch.object(
            app.PreflightChecks, "check_image_available",
            autospec=True, side_effect=check_test_images,
        ).start()
        self.image_check = patch.object(
            self.stack.preflight_checks, "check_image_available"
        ).start()
        patch.object(
            app.PreflightChecks, "check_newer_image_tags", return_value=None
        ).start()
        self.config_image_check = patch.object(
            self.stack, "_check_config_image"
        ).start()
        self.start = patch.object(self.stack, "start_vllm").start()
        self.start_litellm = patch.object(self.stack, "start_litellm").start()
        self.start_caddy = patch.object(self.stack, "start_caddy").start()
        patch.object(self.stack, "_plan_caddy_start").start()
        patch.object(
            self.stack, "_plan_litellm_start", return_value=([], "", None)
        ).start()
        self.connections = patch.object(
            self.stack, "show_running_model_connections"
        ).start()
        self.stop_litellm = patch.object(self.stack, "stop_litellm").start()
        self.stop_caddy = patch.object(self.stack, "stop_caddy").start()
        patch.object(self.stack, "_find_litellm_pids", return_value=[]).start()
        self.monitor = patch.object(hls_startup.StartupMonitor, "wait").start()
        self.started_at = patch.object(
            hls_startup,
            "container_started_at",
            return_value="2026-10-26T15:06:24.359526098Z",
        ).start()
        patch.object(runtime_deps, "container_started_at", self.started_at).start()

    def write_config(self):
        self.config_path.write_text(yaml.safe_dump(self.data), encoding="utf-8")

    def test_socket_vllm_command_is_network_isolated(self):
        model = self.stack.models["model_a"]
        command = app.LLMStack._build_vllm_command(
            self.stack,
            model,
            self.root / "model_a",
            None,
            self.stack._resolve_runtime_settings(model),
        )
        self.assertIn("--network=none", command)
        self.assertIn("--cap-drop=ALL", command)
        self.assertEqual(command[command.index("HF_HUB_OFFLINE=1") - 1], "-e")
        self.assertEqual(command[command.index("--user") + 1], f"{os.getuid()}:{os.getgid()}")
        self.assertEqual(command[command.index("--entrypoint") + 1], "env")
        self.assertNotIn("-c", command)
        self.assertNotIn("--enable-log-requests", command)
        self.assertFalse(any("request-logging" in arg for arg in command))
        entry = command.index("--entrypoint")
        self.assertEqual(
            command[entry + 3:entry + 9],
            ["-u", "VLLM_VERSION", "-u", "VLLM_FLASH_ATTN_SRC_DIR", "-u", "VLLM_LOG_LEVEL"],
        )
        self.assertNotIn("-p", command)
        self.assertEqual(
            command[command.index("--uds") + 1], "/run/hls-socket/model.sock"
        )
        self.assertIn(
            str(app.vllm_socket_path(model.name).parent),
            command[command.index("--mount") + 1],
        )

    def test_rust_frontend_uses_socket_without_publishing_ports(self):
        model = self.stack.models["model_a"]
        model = replace(model, model_info={**model.model_info, "use_rust_frontend": True})
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / "model_a", None,
            self.stack._resolve_runtime_settings(model),
        )
        index = command.index("vllm-rs")
        self.assertEqual(command[index:index + 3], ["vllm-rs", "serve", "/models/model_a"])
        self.assertEqual(command[command.index("--uds") + 1], "/run/hls-socket/model.sock")
        self.assertIn("--network=none", command)
        self.assertNotIn("-p", command)
        self.assertIn("HF_HOME=/tmp/hls-hf-cache", command)
        self.assertEqual(command[command.index("HF_HUB_OFFLINE=1") - 1], "-e")

    def test_single_start_reports_socket_readiness_failure(self):
        for entry in self.data["model_list"]:
            del entry["litellm_params"]["api_base"]
        self.data["model_list"][0]["model_info"]["use_rust_frontend"] = True
        self.write_config()
        self.monitor.side_effect = hls_startup.StartupError("Unix socket unavailable")
        with self.assertRaises(SystemExit) as error:
            self.run_command("first", "--start")
        self.assertEqual(error.exception.code, 1)
        self.start.assert_called_once()
        self.monitor.assert_called_once()
        self.assertIn("Unix socket unavailable", self.output.getvalue())

    def test_backend_ports_are_not_required_in_environment(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_ROOT": "/models",
                "CADDY_BIND_HOST": "127.0.0.1",
                "CADDY_HTTP_PORT": "4000",
                "LITELLM_DOCKER_IMAGE": "litellm/test",
                "VLLM_DOCKER_IMAGE": "image",
                "VLLM_MODEL_VOLUME": "/models:/models",
                "VLLM_CACHE_VOLUME": "/cache:/cache",
            },
            clear=True,
        ):
            app.AppConfig.from_env()

    def test_socket_vllm_command_rejects_privilege_and_shared_ipc(self):
        model = self.stack.models["model_a"]
        for key, value in (
            ("privileged", True), ("ipc", "host")
        ):
            with self.subTest(key=key):
                candidate = replace(model, model_info={**model.model_info, key: value})
                with self.assertRaises(ValueError):
                    app.LLMStack._build_vllm_command(
                        self.stack,
                        candidate,
                        self.root / "model_a",
                        None,
                        self.stack._resolve_runtime_settings(candidate),
                    )

    def test_batch_plan_uses_distinct_socket_endpoints_without_ports(self):
        for entry in self.data["model_list"]:
            del entry["litellm_params"]["api_base"]
        self.write_config()
        self.stack.load_models()
        args = self.args("first", "second", "--start", "--dry-run")
        selected = [self.stack.models["model_a"], self.stack.models["model_b"]]
        plan = self.stack._batch_start_plan(args, selected)
        self.assertEqual([options.port for _, options, _ in plan], [None, None])
        self.assertEqual(
            [backend.socket_path for _, _, backend in plan],
            [str(app.vllm_socket_path(model.name)) for model in selected],
        )
        self.assertNotEqual(plan[0][2].socket_path, plan[1][2].socket_path)

    def test_batch_with_proxy_fails_before_starting_any_models(self):
        self.data["model_groups"]["proxy-test"] = ["model_a", "litellm"]
        for entry in self.data["model_list"]:
            del entry["litellm_params"]["api_base"]
        self.write_config()
        with patch.object(
            self.stack, "_plan_litellm_start", side_effect=RuntimeError("proxy preflight failed")
        ) as preflight, self.assertRaises(SystemExit):
            self.run_command("--group", "proxy-test", "--start")
        preflight.assert_called_once_with(recreate=False)
        self.assertIn("proxy preflight failed", self.output.getvalue())
        self.start.assert_not_called()
        self.start_litellm.assert_not_called()

    def test_batch_rejects_socket_collisions_before_launch(self):
        args = self.args("first", "second", "--start", "--dry-run")
        selected = [self.stack.models["model_a"], self.stack.models["model_b"]]
        with patch.object(runtime_deps, "vllm_socket_path", return_value=Path("/run/hls/model.sock")
        ):
            with self.assertRaisesRegex(ValueError, "Duplicate backend socket"):
                self.stack._batch_start_plan(args, selected)
        self.start.assert_not_called()

    def test_start_prepares_socket_before_launching_isolated_container(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=None,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        self.stack._build_vllm_command.side_effect = (
            lambda *args, **kwargs: app.LLMStack._build_vllm_command(
                self.stack, *args, **kwargs
            )
        )
        with (
            patch.object(runtime_deps, "prepare_model_socket") as prepare,
            patch.object(runtime_deps, "run_command",
                return_value=SimpleNamespace(returncode=0, stdout="container-id", stderr=""),
            ) as run,
            patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
            patch.object(
                self.stack.preflight_checks, "check_image_update", return_value=None
            ),
            redirect_stdout(self.output),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        prepare.assert_called_once_with(app.vllm_socket_path(model.name))
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertIn("--network=none", command)
        self.assertIn("--uds", command)
        self.assertNotIn("-p", command)

    def test_start_vllm_rejects_root_before_inspecting_containers(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=None,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        output = io.StringIO()
        with (
            patch("hls_container_security.os.getuid", return_value=0),
            patch("hls_container_security.os.geteuid", return_value=0),
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(output),
            self.assertRaises(SystemExit) as error,
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertEqual(error.exception.code, 1)
        self.assertIn("non-root user", output.getvalue())
        self.stack._docker_container_state.assert_not_called()
        run.assert_not_called()

    def test_reuse_requires_verified_socket_isolation(self):
        model = self.stack.models["model_a"]
        details = {
            "HostConfig": {
                "NetworkMode": "none",
                "Privileged": False,
                "IpcMode": "private",
                "CapDrop": ["ALL"],
                "CapAdd": None,
                "PortBindings": None,
                "SecurityOpt": ["no-new-privileges"],
            },
            "Config": {"Entrypoint": ["env"], "Cmd": ["--uds", "/run/hls-socket/model.sock"]},
            "Mounts": [
                {
                    "Type": "bind",
                    "Source": str(app.vllm_socket_path(model.name).parent),
                    "Destination": "/run/hls-socket",
                    "RW": True,
                }
            ],
            "NetworkSettings": {"Networks": {"none": {}}},
        }
        result = SimpleNamespace(returncode=0, stdout=json.dumps(details), stderr="")
        with patch.object(runtime_deps, "run_command", return_value=result):
            app.LLMStack._validate_socket_container(self.stack, model, "container")
            for key, value in (
                ("NetworkMode", "bridge"),
                ("Privileged", True),
                ("IpcMode", "host"),
                ("CapAdd", ["SYS_ADMIN"]),
                ("PortBindings", {"8000/tcp": []}),
            ):
                with self.subTest(key=key):
                    modified = {
                        **details,
                        "HostConfig": {**details["HostConfig"], key: value},
                    }
                    result.stdout = json.dumps(modified)
                    with self.assertRaisesRegex(RuntimeError, "Cannot safely reuse"):
                        app.LLMStack._validate_socket_container(self.stack, model, "container")

    def test_legacy_entrypoint_is_not_started_or_recreated(self):
        model = self.stack.models["model_a"]
        details = {"HostConfig": {}, "Config": {"Entrypoint": ["sh"], "Cmd": []}}
        result = SimpleNamespace(returncode=0, stdout=json.dumps(details), stderr="")
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        for state in ("exited", "running"):
            with (
                self.subTest(state=state),
                patch.object(self.stack, "_docker_container_state", return_value=state),
                patch.object(
                    self.stack, "_validate_socket_container",
                    side_effect=partial(app.LLMStack._validate_socket_container, self.stack),
                ),
                patch.object(runtime_deps, "run_command", return_value=result),
                patch.object(self.stack, "_docker_start_container") as start,
                patch.object(self.stack, "_docker_stop_container") as stop,
                patch.object(self.stack, "_docker_remove_container") as remove,
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit),
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
            self.assertIn(
                f"{app.program_name()} {model.name} --start --recreate",
                output.getvalue(),
            )
            if not model.allow_rebuild:
                self.assertIn("first set rebuild: true", output.getvalue())
            start.assert_not_called()
            stop.assert_not_called()
            remove.assert_not_called()

    def test_batch_refuses_container_with_invalid_socket_isolation(self):
        with (
            patch.object(self.stack, "_docker_container_state", return_value="running"),
            patch.object(
                self.stack, "_validate_socket_container",
                side_effect=RuntimeError("socket isolation settings do not match"),
            ),
            self.assertRaises(SystemExit),
        ):
            self.run_command("--group", "rag", "--start")
        self.assertIn("socket isolation settings do not match", self.output.getvalue())
        self.start.assert_not_called()
        self.monitor.assert_not_called()

    def test_batch_refuses_legacy_entrypoint_before_launching_anything(self):
        details = {"HostConfig": {}, "Config": {"Entrypoint": ["sh"], "Cmd": []}}
        result = SimpleNamespace(returncode=0, stdout=json.dumps(details), stderr="")
        with (
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(
                self.stack, "_validate_socket_container",
                side_effect=partial(app.LLMStack._validate_socket_container, self.stack),
            ),
            patch.object(runtime_deps, "run_command", return_value=result),
            self.assertRaises(SystemExit),
        ):
            self.run_command("--group", "rag", "--start")
        self.assertIn("--start --recreate", self.output.getvalue())
        self.start.assert_not_called()
        self.start_litellm.assert_not_called()
        self.monitor.assert_not_called()

    def test_removed_request_logging_options_are_rejected(self):
        for flag in ("--request-logging", "--enable-log-requests", "--disable-log-requests"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args("first", "--start", flag)

    def args(self, *args: str) -> argparse.Namespace:
        with patch.object(sys, "argv", ["llm", *args]):
            return app.parse_args()

    def run_command(self, *args: str) -> None:
        with redirect_stdout(self.output):
            self.stack.run(self.args(*args))

    def check_env(self, extra: str = "") -> Path:
        env_file = self.root / "env"
        ca_dir = self.root / "caddy-ca"
        ca_dir.mkdir(mode=0o700, exist_ok=True)
        env_file.write_text(
            "MODEL_ROOT=/models\nLITELLM_VENV_ACTIVATE=/venv/bin/activate\n"
            "LITELLM_BIN=/venv/bin/litellm\nCADDY_BIND_HOST=127.0.0.1\n"
            "CADDY_HTTP_PORT=4000\nCADDY_HTTPS_PORT=4443\nCADDY_INGRESS_MODE=http\n"
            f"CADDY_DOCKER_IMAGE=caddy@sha256:{'a' * 64}\n"
            f"CADDY_CA_DIR={ca_dir}\n"
            "LITELLM_DOCKER_IMAGE=litellm/test\nVLLM_HOST=localhost\nVLLM_BIND_HOST=localhost\n"
            "VLLM_CONTAINER_PORT=8000\nVLLM_DOCKER_IMAGE=vllm/test\n"
            "VLLM_MODEL_VOLUME=/models:/models\nVLLM_CACHE_VOLUME=/cache:/cache\n"
            + extra,
            encoding="utf-8",
        )
        self.stack.config = replace(self.stack.config, env_file=str(env_file))
        return env_file

    def test_check_config_reports_missing_caddy_ca_directory(self):
        self.check_env()
        (self.root / "caddy-ca").rmdir()
        with self.assertRaises(SystemExit) as error:
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Caddy CA directory does not exist", self.output.getvalue())
        self.assertIn("Configuration check failed.", self.output.getvalue())

    def test_check_config_reports_insecure_caddy_ca_directory(self):
        self.check_env()
        (self.root / "caddy-ca").chmod(0o755)
        with self.assertRaises(SystemExit) as error:
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Caddy CA directory must be user-owned and mode 0700", self.output.getvalue())

    def test_check_config_reports_errors_and_unassigned_ports_without_secrets(self):
        self.check_env(
            "FIRST_PORT=8101\nUNUSED_PORT=9000\n"
            "FIRST_API_BASE=http://localhost:${FIRST_PORT}/v1\n"
            "PRIVATE_KEY=secret-value\n"
        )
        first = self.data["model_list"][0]
        first["litellm_params"]["api_base"] = "os.environ/FIRST_API_BASE"
        first["litellm_params"]["api_key"] = "os.environ/MISSING_PRIVATE_KEY"
        first["model_info"]["max_num_seqs"] = 0
        self.data["model_list"][1]["litellm_params"][
            "api_base"
        ] = "http://localhost:8101/v1"
        self.write_config()
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaises(SystemExit) as error,
        ):
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        text = self.output.getvalue()
        self.assertIn("MISSING_PRIVATE_KEY", text)
        self.assertIn("model_info.max_num_seqs", text)
        self.assertIn("UNUSED_PORT", text)
        self.assertIn("use port 8101", text)
        self.assertNotIn("secret-value", text)
        self.start.assert_not_called()
        self.start_litellm.assert_not_called()

    def test_check_config_reports_unavailable_litellm_image(self):
        self.check_env("LITELLM_DOCKER_IMAGE=litellm/test\n")
        checked: list[str] = []

        def _check_image(image: str, report: Any) -> None:
            checked.append(image)
            if image == "litellm/test":
                report.errors.append("image not found")

        self.config_image_check.side_effect = _check_image
        with patch.dict(os.environ, {}, clear=True):
            report = self.stack.check_config()
        self.assertIn("litellm/test", checked)
        self.assertIn("LiteLLM image: image not found", report.errors)

    def test_check_config_includes_litellm_and_caddy_image_groups(self):
        self.check_env()
        report = self.stack.check_config(include_image_details=True)
        services = {
            service
            for group in report.image_groups
            for service in group.services
        }
        self.assertEqual(services, {"LiteLLM", "Caddy"})
        self.assertIn(
            "litellm/test",
            [group.image for group in report.image_groups if "LiteLLM" in group.services],
        )
        self.assertTrue(
            any(group.image.startswith("caddy@sha256:") for group in report.image_groups
                if "Caddy" in group.services)
        )

    def test_check_config_accepts_resolved_environment_and_warns_without_failure(self):
        self.check_env(
            "FIRST_PORT=8101\nUNUSED_PORT=9000\n"
            "FIRST_API_BASE=http://localhost:${FIRST_PORT}/v1\n"
        )
        self.data["model_list"][0]["litellm_params"][
            "api_base"
        ] = "os.environ/FIRST_API_BASE"
        self.write_config()
        with patch.dict(os.environ, {}, clear=True):
            self.run_command("--check-config")
        self.assertIn(
            "WARNING: Environment variable UNUSED_PORT", self.output.getvalue()
        )
        self.assertNotIn("ERROR:", self.output.getvalue())

    def test_check_config_summary_colors(self):
        self.check_env()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
        ):
            self.run_command("--check-config")
            self.assertIn(
                "\033[32mConfiguration check passed.\033[0m", self.output.getvalue()
            )
            self.output.seek(0)
            self.output.truncate()
            self.check_env("UNUSED_PORT=9000\n")
            self.run_command("--check-config")
            self.assertIn(
                "\033[33mConfiguration check passed with warnings.\033[0m",
                self.output.getvalue(),
            )
            self.output.seek(0)
            self.output.truncate()
            self.data["model_list"][0]["model_info"].pop("model_dir")
            self.write_config()
            with self.assertRaises(SystemExit):
                self.run_command("--check-config")
            self.assertIn(
                "\033[1;31mConfiguration check failed.\033[0m", self.output.getvalue()
            )

    def test_check_config_new_image_summary_and_latest_tag_colors(self):
        self.check_env()

        def _add_warning(image: str, report: Any) -> None:
            report.warnings.append(
                "Image update: Newer tags for 'example' "
                "(model and driver compatibility not checked):\n"
                "  LATEST  new-tag  2026-12-01T00:00:00+00:00  docker pull example:new-tag"
            )

        self.config_image_check.side_effect = _add_warning
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
        ):
            self.run_command("--check-config")
        text = self.output.getvalue()
        self.assertIn("\033[36m  LATEST  new-tag", text)
        self.assertIn("\033[32mConfiguration check passed.\033[0m", text)
        self.assertIn("\033[33mNewer images available.", text)
        self.assertIn("Verify model, GPU, and driver compatibility before use.", text)
        self.assertNotIn("Tag discovery was unavailable", text)
        self.assertLess(
            text.index("Configuration check passed."),
            text.index("Newer images available."),
        )

    def test_check_config_reports_missing_shared_and_override_images_once(self):
        self.check_env()
        self.data["model_list"][1]["model_info"]["docker_image"] = "vllm/qwen4"
        self.write_config()

        def _check_image(image: str, report: Any) -> None:
            app.LLMStack._check_config_image(self.stack, image, report)

        def _missing_image(
            command: list[str], **kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                command, 1, "", f"Error: No such image: {command[-1]}"
            )

        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
            patch.object(self.stack, "_check_config_image", side_effect=_check_image),
            patch.object(runtime_deps, "run_command") as run,
            self.assertRaises(SystemExit) as error,
        ):
            run.side_effect = _missing_image
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(
            [call.args[0] for call in run.call_args_list],
            [
                ["docker", "image", "inspect", "--format={{.Id}}", "vllm/test"],
                ["docker", "image", "inspect", "--format={{.Id}}", "vllm/qwen4"],
                ["docker", "image", "inspect", "--format={{json .RepoDigests}}", "litellm/test"],
                ["docker", "image", "inspect", "--format={{.Id}}", "caddy@sha256:" + "a" * 64],
            ],
        )
        text = self.output.getvalue()
        self.assertEqual(text.count("\033[1;31mERROR: Docker image"), 2)
        self.assertIn("docker pull vllm/test", text)
        self.assertIn("docker pull vllm/qwen4", text)
        self.assertIn("LiteLLM", text)
        self.assertIn("Caddy", text)
        self.assertIn("Caddy image:", text)
        self.assertIn("docker pull caddy@sha256:", text)
        self.assertIn("Configured for model(s):\033[0m model_a", text)
        self.assertIn("Configured for model(s):\033[0m model_b", text)

    def test_check_config_lists_newer_downloads_when_local_image_is_missing(self):
        self.check_env()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        digest = f"sha256:{'a' * 64}"
        download = f"docker pull docker.io/vllm/test:new@{digest}"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 1, "", "Error: No such image: vllm/test"
                ),
            ),
            patch.object(
                app.PreflightChecks, "check_image_update", return_value=None
            ) as image_update,
            patch.object(
                app.PreflightChecks,
                "check_newer_image_tags",
                return_value=f"Image update: Newer tags for 'vllm/test':\n  {download}",
            ) as newer_tags,
            self.assertRaises(SystemExit) as error,
        ):
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("ERROR: Docker image", self.output.getvalue())
        self.assertIn(download, self.output.getvalue())
        self.assertIn("Affected models:", self.output.getvalue())
        self.assertIn("Configuration check failed.", self.output.getvalue())
        self.assertNotIn("No newer matching tags found", self.output.getvalue())
        image_update.assert_called_once()
        self.assertEqual(newer_tags.call_count, 3)
        self.assertTrue(
            all(call.kwargs == {"include_digests": True} for call in newer_tags.call_args_list)
        )

    def test_check_config_reports_unknown_tag_family_instead_of_no_updates(self):
        self.check_env()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        image_id = f"sha256:{'a' * 64}"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, image_id, ""),
            ),
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
            patch.object(
                app.PreflightChecks,
                "check_newer_image_tags",
                return_value=(
                    "Image tag check: Could not resolve tags: "
                    "cannot safely determine the tag family"
                ),
            ),
        ):
            self.run_command("--check-config")
        text = self.output.getvalue()
        self.assertIn("cannot safely determine the tag family", " ".join(text.split()))
        self.assertNotIn("No newer matching tags found", text)
        self.assertIn(
            "Tag discovery was unavailable for all configured images; "
            "no newer-tag suggestions are shown for those images.",
            text,
        )

    def test_check_config_reports_partial_tag_discovery_with_image_updates(self):
        self.check_env()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        image_id = f"sha256:{'a' * 64}"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, image_id, ""),
            ),
            patch.object(
                app.PreflightChecks,
                "check_image_update",
                side_effect=[
                    "Image update: remote digest differs from the local image",
                    "Image update: Could not check the local digest",
                    None,
                ],
            ),
            patch.object(
                app.PreflightChecks,
                "check_newer_image_tags",
                side_effect=[
                    None,
                    "Image tag check: Could not resolve tags for LiteLLM.",
                    None,
                ],
            ),
        ):
            self.run_command("--check-config")
        text = self.output.getvalue()
        self.assertIn("Newer images available.", text)
        self.assertIn(
            "Tag discovery was unavailable for some configured images; "
            "no newer-tag suggestions are shown for those images.",
            text,
        )
        self.assertNotIn("Tag discovery was unavailable for all", text)

    def test_check_config_lists_present_image_ids_and_models_even_with_errors(self):
        self.check_env()
        self.data["model_list"][1]["model_info"]["docker_image"] = "vllm/missing"
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        image_id = f"sha256:{'a' * 64}"

        def _run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if command[-1] == "vllm/test":
                return subprocess.CompletedProcess(command, 0, image_id + "\n", "")
            return subprocess.CompletedProcess(command, 1, "", "No such image")

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", side_effect=_run) as run,
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
            self.assertRaises(SystemExit) as error,
        ):
            self.run_command("--check-config")
        self.assertEqual(error.exception.code, 1)
        text = self.output.getvalue()
        self.assertIn("Configured Docker images:", text)
        self.assertIn("Image:  vllm/test", text)
        self.assertIn(f"ID:     {image_id}", text)
        self.assertIn("Models: model_a", text)
        self.assertIn("No newer matching tags found for 'vllm/test'.", text)
        self.assertIn("No newer matching tags found for 'vllm/missing'.", text)
        self.assertIn("Docker image 'vllm/missing' is not available locally", text)
        self.assertEqual(run.call_count, 3)

    def test_check_config_groups_tag_results_with_their_models(self):
        self.check_env()
        self.data["model_list"][1]["model_info"]["docker_image"] = "vllm/new"
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        image_id = f"sha256:{'a' * 64}"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, image_id, ""),
            ),
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
            patch.object(
                app.PreflightChecks,
                "check_newer_image_tags",
                side_effect=[
                    None,
                    "Image update: Newer tags for 'vllm/new':\n"
                    "  LATEST  new-tag  docker pull vllm/new:new-tag",
                    None,
                    None,
                ],
            ),
        ):
            self.run_command("--check-config")
        text = self.output.getvalue()
        first, second, litellm, caddy = text.split("\n__________________\n")
        self.assertIn("Models: model_a", first)
        self.assertIn("No newer matching tags found for 'vllm/test'.", first)
        self.assertNotIn("Newer tags for", first)
        self.assertIn("Models: model_b", second)
        self.assertIn("Newer tags for 'vllm/new'", second)
        self.assertNotIn("No newer matching tags found", second)
        self.assertIn("Services: LiteLLM", litellm)
        self.assertIn("Services: Caddy", caddy)
        self.assertEqual(text.count("WARNING: Image update:"), 1)

    def test_check_config_aligns_image_models_in_rows_of_three(self):
        report = app.ConfigCheck(
            errors=[],
            warnings=[],
            model_names=[],
            image_groups=[
                app.ConfigImageGroup(
                    image="vllm/test",
                    image_id="sha256:test",
                    models=["a", "longer", "third", "long-name", "b", "sixth", "last"],
                    errors=range(0),
                    warnings=range(0),
                    note="Image checked.",
                ),
                app.ConfigImageGroup(
                    image="vllm/other",
                    image_id=None,
                    models=["only"],
                    errors=range(0),
                    warnings=range(0),
                    note=None,
                ),
            ],
        )
        with patch.object(self.stack, "check_config", return_value=report):
            self.run_command("--check-config")
        text = self.output.getvalue()
        self.assertIn(
            "Models: a,         longer, third,\n"
            "        long-name, b,      sixth,\n"
            "        last\n"
            "Image:  vllm/test\n"
            "ID:     sha256:test\n"
            "Image checked.",
            text,
        )
        self.assertIn("Models: only\nImage:  vllm/other", text)

    def test_check_config_wraps_image_diagnostics_without_breaking_references(self):
        image = "ghcr.io/berriai/litellm:v1.108.28@sha256:" + "a" * 64
        note = (
            f"No newer matching tags found for {image!r} "
            "(filters applied: stable semantic versions newer than the current tag, "
            "same major version, published after the current tag)."
        )
        warning = (
            f"Image tag check: Could not resolve tags for {image!r}: "
            "the registry returned too many tags to check safely.\n"
            "No newer-tag suggestions are available.\n"
            "  LATEST  tag  docker pull " + image
        )
        report = app.ConfigCheck(
            errors=[],
            warnings=[warning],
            model_names=[],
            image_groups=[
                app.ConfigImageGroup(
                    image=image,
                    image_id=None,
                    models=[],
                    services=["LiteLLM"],
                    errors=range(0),
                    warnings=range(1),
                    note=note,
                )
            ],
        )
        with patch.object(self.stack, "check_config", return_value=report):
            self.run_command("--check-config")
        section = self.output.getvalue().split("Configured Docker images:\n\n", 1)[1]
        section = section.split("\n\nConfiguration check", 1)[0]
        self.assertIn(f"Image:  {image}", section)
        self.assertEqual(section.count(image), 4)
        self.assertIn(f"  LATEST  tag  docker pull {image}", section)
        for line in section.splitlines():
            if len(line) > 80:
                self.assertIn(image, line)
        self.assertIn(
            " ".join(note.split()),
            " ".join(section.split()),
        )
        self.assertIn(
            " ".join(warning.split()),
            " ".join(section.split()),
        )
        self.output.seek(0)
        self.output.truncate()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
            patch.object(self.stack, "check_config", return_value=report),
        ):
            self.run_command("--check-config")
        self.assertEqual(self.output.getvalue().count(image), 4)

    def test_check_config_checks_available_shared_image_once_and_skips_invalid_override(
        self,
    ):
        self.check_env()
        self.data["model_list"][0]["model_info"]["docker_image"] = "vllm/test"
        self.data["model_list"][1]["model_info"]["docker_image"] = 123
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", return_value=subprocess.CompletedProcess([], 0, "")
            ) as run,
            patch.object(
                app.PreflightChecks,
                "check_image_update",
                return_value="Image update: registry tag changed",
            ),
        ):
            report = self.stack.check_config()
        self.assertEqual(
            [call.args[0] for call in run.call_args_list],
            [
                ["docker", "image", "inspect", "vllm/test"],
                ["docker", "image", "inspect", "caddy@sha256:" + "a" * 64],
            ],
        )
        self.assertTrue(any("docker_image" in error for error in report.errors))
        self.assertFalse(any("Docker image" in error for error in report.errors))
        warning = next(
            warning
            for warning in report.warnings
            if "Image update: registry tag changed" in warning
        )
        self.assertIn(
            "Affected models:\n"
            "  Custom model image override:\n"
            "    Model    Alias\n"
            "    model_a  first",
            warning,
        )
        self.assertNotIn("model_a,", warning)

    def test_check_config_update_warning_groups_shared_and_custom_aliases(self):
        self.check_env()
        self.data["model_list"][0]["model_info"]["docker_image"] = "vllm/test"
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", return_value=subprocess.CompletedProcess([], 0, "")
            ),
            patch.object(
                app.PreflightChecks,
                "check_image_update",
                return_value="Image update: registry digest differs",
            ) as update_check,
        ):
            report = self.stack.check_config()
        self.assertEqual(update_check.call_count, 3)
        warning = next(
            warning
            for warning in report.warnings
            if "Image update: registry digest differs" in warning
        )
        self.assertIn(
            "Affected models:\n"
            "  Custom model image override:\n"
            "    Model    Alias\n"
            "    model_a  first\n"
            "  Shared VLLM_DOCKER_IMAGE:\n"
            "    Model    Alias\n"
            "    model_b  second",
            warning,
        )

    def test_check_config_aligns_image_warnings_across_distinct_images(self):
        self.check_env()
        self.data["model_list"][0]["model_name"] = "a-long-custom-model"
        self.data["model_list"][0]["model_info"]["docker_image"] = "vllm/custom"
        self.data["model_list"][1]["model_info"].pop("alias")
        self.data["model_groups"] = {}
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", return_value=subprocess.CompletedProcess([], 0, "")
            ),
            patch.object(
                app.PreflightChecks,
                "check_image_update",
                return_value="Image update: registry digest differs",
            ) as update_check,
        ):
            report = self.stack.check_config()
        self.assertEqual(update_check.call_count, 4)
        self.assertFalse(report.errors)
        warnings = [w for w in report.warnings if w.startswith("Image update:")]
        self.assertEqual(len(warnings), 4)
        self.assertIn("    a-long-custom-model  first", warnings[0])
        self.assertIn("    model_b              (none)", warnings[1])
        for warning in warnings[:2]:
            self.assertIn("    Model                Alias", warning)

    def test_check_config_does_not_inspect_images_when_yaml_is_invalid(self):
        self.check_env()
        self.config_path.write_text("model_list: [", encoding="utf-8")
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command") as run,
        ):
            report = self.stack.check_config()
        run.assert_not_called()
        self.assertTrue(any("Invalid LiteLLM YAML" in error for error in report.errors))

    def test_check_config_uses_overrides_and_filters_selected_images(self):
        self.check_env()
        for entry in self.data["model_list"]:
            entry["model_info"]["docker_image"] = "vllm/qwen4"
        self.write_config()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", return_value=subprocess.CompletedProcess([], 0, "")
            ) as run,
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
        ):
            report = self.stack.check_config()
            self.assertFalse(report.errors)
            self.assertEqual(
                [call.args[0] for call in run.call_args_list],
                [
                    ["docker", "image", "inspect", "vllm/qwen4"],
                    ["docker", "image", "inspect", "caddy@sha256:" + "a" * 64],
                ],
            )
            run.reset_mock()
            self.data["model_list"][0]["model_info"].pop("docker_image")
            self.write_config()
            report = self.stack.check_config(image_models={"second"})
            self.assertFalse(report.errors)
            self.assertEqual(
                [call.args[0] for call in run.call_args_list],
                [
                    ["docker", "image", "inspect", "vllm/qwen4"],
                    ["docker", "image", "inspect", "caddy@sha256:" + "a" * 64],
                ],
            )

    def test_check_config_reports_image_inspection_error(self):
        self.check_env()
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(runtime_deps, "run_command", side_effect=FileNotFoundError("docker missing")
            ),
        ):
            report = self.stack.check_config()
        self.assertTrue(any("docker missing" in error for error in report.errors))

    def test_model_checker_uses_alias_for_image_selection_before_service_changes(self):
        launcher = SimpleNamespace(APP=None, LLMStack=Mock(return_value=self.stack))
        report = app.ConfigCheck([], [], ["model_a", "model_b"])
        for error in ("", "Docker image missing"):
            report.errors = [error] if error else []
            with (
                self.subTest(error=error),
                patch.object(model_checker, "_load_launcher", return_value=launcher),
                patch.object(self.stack, "check_config", return_value=report) as check,
                patch.object(self.stack, "load_models"),
                patch.object(model_checker, "_missing_files", return_value=None),
                patch.object(model_checker, "_run_launcher") as run,
                patch.object(sys, "argv", ["check", "--models", "second", "--preview"]),
                redirect_stdout(io.StringIO()) as stdout,
                redirect_stderr(io.StringIO()) as stderr,
            ):
                self.assertEqual(getattr(model_checker, "_main")(), int(bool(error)))
                check.assert_called_once_with(image_models={"second"})
                run.assert_not_called()
                if error:
                    self.assertIn(error, stderr.getvalue())
                else:
                    self.assertIn("PLAN model_b:", stdout.getvalue())
                    self.assertNotIn("PLAN model_a:", stdout.getvalue())

    def test_model_check_summary_colors_names_and_outcomes(self):
        models = {
            **self.stack.models,
            "Snowflake/model": replace(
                self.stack.models["model_b"],
                name="Snowflake/model",
                model_info={"model_dir": "missing"},
            ),
        }
        launcher = SimpleNamespace(APP=None, LLMStack=Mock(return_value=self.stack))
        for interactive, no_color in ((True, False), (False, False), (True, True)):
            output = io.StringIO()
            environment = {
                "TERM": "xterm", "LITELLM_MASTER_KEY": "test-key",
                "CADDY_INGRESS_MODE": "http",
            }
            if no_color:
                environment["NO_COLOR"] = "1"
            with (
                self.subTest(interactive=interactive, no_color=no_color),
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["test_configured_models.py"]),
                patch.object(model_checker, "_load_launcher", return_value=launcher),
                patch.object(
                    self.stack, "check_config", return_value=app.ConfigCheck([], [], [])
                ),
                patch.object(self.stack, "load_models"),
                patch.object(self.stack, "models", models),
                patch.object(
                    model_checker,
                    "_missing_files",
                    side_effect=[None, None, "model directory missing"],
                ),
                patch.object(model_checker, "_running_backends", return_value=[]),
                patch.object(model_checker, "_run_launcher"),
                patch.object(model_checker, "_wait_for_proxy"),
                patch.object(
                    model_checker,
                    "_test_model",
                    side_effect=["CHECK_OK", ValueError("check failed")],
                ),
                patch.object(output, "isatty", return_value=interactive),
                redirect_stdout(output),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(getattr(model_checker, "_main")(), 1)
            summary = output.getvalue().split("=== Model check summary ===", 1)[1]
            expected = (
                ("LiteLLM", "PASS", "32"),
                ("model_a", "PASS", "32"),
                ("model_b", "FAIL", "31"),
                ("Snowflake/model", "SKIP: model directory missing", "33"),
            )
            for name, status, code in expected:
                if interactive and not no_color:
                    self.assertIn(
                        f"\033[35m{name}\033[0m: \033[{code}m{status}\033[0m", summary
                    )
                else:
                    self.assertIn(f"{name}: {status}", summary)
                    self.assertNotIn("\033[", summary)

    def test_model_checker_validates_install_root_before_loading_launcher(self):
        with patch.dict(os.environ, {"INSTALL_ROOT": "/opt/harinezumi"}):
            with self.assertRaisesRegex(
                app.InstallationPathError, "must end with 'hls_llm_stack'"
            ):
                model_checker._load_launcher()

    def test_status_continues_if_image_is_missing(self):
        self.check_env()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
            patch.object(
                self.stack,
                "_check_config_image",
                side_effect=partial(app.LLMStack._check_config_image, self.stack),
            ),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 1, "", "No such image"),
            ),
            patch.object(self.stack, "show_status") as show,
        ):
            self.run_command("--status")
        show.assert_called_once_with(
            ["model_a", "model_b"],
            model_display={
                "model_a": ("first", "inference"),
                "model_b": ("second", "inference"),
            },
        )
        self.assertIn("\033[33mWARNING: Configuration issues", self.output.getvalue())

    def test_check_config_detects_reasoning_configuration_errors(self):
        self.check_env()
        self.data["model_list"][0]["model_info"].update(
            {"reasoning_parser": "a", "reasoning_config": {"reasoning_parser": "b"}}
        )
        self.data["model_list"][1]["model_info"][
            "reasoning_config"
        ] = '{"enable_thinking":true}'
        self.write_config()
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            self.run_command("--check-config")
        self.assertIn("conflicting reasoning parsers", self.output.getvalue())
        self.assertIn("legacy reasoning flags", self.output.getvalue())

    def test_check_config_reports_invalid_litellm_settings(self):
        self.check_env()
        self.data["litellm_settings"] = {"keep_alive": "not-a-number"}
        self.write_config()
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            self.run_command("--check-config")
        self.assertIn("litellm_settings.keep_alive", self.output.getvalue())

    def test_diagnostic_app_config_accepts_missing_env_for_reporting(self):
        with patch.dict(os.environ, {}, clear=True):
            config = app.AppConfig.from_env(diagnostic=True)
            self.assertEqual(config.caddy_http_port, 0)
            self.assertEqual(config.model_root, "")
            report = app.LLMStack(
                replace(
                    config,
                    env_file=str(self.root / "missing"),
                    litellm_config=str(self.config_path),
                )
            ).check_config()
        self.assertTrue(any("MODEL_ROOT" in error for error in report.errors))
        self.assertTrue(
            any("Cannot read environment file" in error for error in report.errors)
        )

    def test_check_config_accepts_rust_socket_frontend(self):
        project = Path(__file__).resolve().parent.parent
        self.check_env()
        env_file = self.root / "example-env"
        env_file.write_text(
            (project / "config" / "env.example").read_text().replace(
                "CADDY_CA_DIR=${HOME}/.local/share/hls-caddy-ca${INSTALL_ROOT}",
                f"CADDY_CA_DIR={self.root / 'caddy-ca'}",
            )
        )
        self.stack.config = replace(
            self.stack.config,
            env_file=str(env_file),
            litellm_config=str(project / "config" / "config.yaml.example"),
        )
        with patch.dict(os.environ, {}, clear=True):
            report = self.stack.check_config()
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_status_warns_in_yellow_and_continues_with_invalid_model(self):
        self.check_env()
        self.data["model_list"][0]["model_info"].pop("context_length")
        self.write_config()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
            patch.object(self.stack, "show_status") as show,
        ):
            self.run_command("--status")
        show.assert_called_once_with(
            ["model_a", "model_b"],
            model_display={
                "model_a": ("first", "inference"),
                "model_b": ("second", "inference"),
            },
        )
        text = self.output.getvalue()
        self.assertIn("\033[33mWARNING: Configuration issues detected", text)
        self.assertIn("--check-config", text)
        self.assertNotIn("model_info.context_length", text)

    def test_status_ignores_only_unavailable_tag_discovery(self):
        self.config_image_check.side_effect = partial(
            app.LLMStack._check_config_image, self.stack
        )
        tag_notice = (
            "Image tag check: Could not resolve tags for 'vllm/test': unavailable.\n"
            "No newer-tag suggestions are available."
        )
        cases = (
            ("tag-only", "", None, False),
            ("partial-tags", "", None, False),
            ("config-warning", "UNUSED_PORT=9000\n", None, True),
            ("image-warning", "", "Image update: remote digest differs from the local image", True),
            ("config-error", "UNUSED_PORT=invalid\n", None, True),
        )
        for name, env_extra, image_warning, expected in cases:
            with self.subTest(case=name):
                self.check_env(env_extra)
                self.output.seek(0)
                self.output.truncate()
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch.object(
                        runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess([], 0, "sha256:image", ""),
                    ),
                    patch.object(app.PreflightChecks, "check_image_update", return_value=image_warning),
                    patch.object(
                        app.PreflightChecks, "check_newer_image_tags",
                        return_value=tag_notice,
                        side_effect=[None, tag_notice, None] if name == "partial-tags" else None,
                    ),
                    patch.object(self.stack, "show_status") as show,
                ):
                    self.run_command("--status")
                show.assert_called_once()
                self.assertEqual(
                    "WARNING: Configuration issues detected" in self.output.getvalue(),
                    expected,
                )

    def test_status_shows_connections_without_loading_full_models(self):
        self.check_env()
        self.data["model_list"][0]["model_info"]["mode"] = "embedding"
        self.data["model_list"][1]["model_info"]["mode"] = "chat"
        self.stack.models = {}
        containers = [
            {
                "Names": app.vllm_container_name(name),
                "State": "running",
                "ID": name,
                "Image": "test:image",
                "Status": "Up",
                "CreatedAt": "2026-11-29 14:39:35 +0000 UTC",
                "Ports": "",
            }
            for name in ("model_a", "model_b")
        ]
        with (
            patch.object(app.PreflightChecks, "check_image_available"),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 0, "\n".join(json.dumps(item) for item in containers), ""
                ),
            ),
            patch.object(self.stack, "_managed_litellm_container", return_value=None),
            patch.object(self.stack, "_vllm_readiness", return_value="ready"),
            patch.object(self.stack, "_docker_container_log_path", return_value="/log"),
            patch.object(
                self.stack, "show_running_model_connections",
                side_effect=partial(app.LLMStack.show_running_model_connections, self.stack),
            ),
            patch.object(self.stack, "load_models") as load,
        ):
            for invalid in (False, True):
                with self.subTest(invalid=invalid):
                    if invalid:
                        self.data["model_list"][1]["model_info"].pop("context_length")
                    self.write_config()
                    self.output.seek(0)
                    self.output.truncate()
                    self.run_command("--status")
                    text = self.output.getvalue()
                    if invalid:
                        self.assertIn("WARNING: Configuration issues", text)
                    self.assertIn("\nEmbeddings\nfirst\n", text)
                    self.assertIn("\nInference\nsecond\n", text)
                    self.assertIn(f"Socket: {app.vllm_socket_path('model_a')}", text)
        load.assert_not_called()

    def test_check_config_rejects_malformed_yaml_and_other_options(self):
        self.check_env()
        self.config_path.write_text("model_list: [", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            self.run_command("--check-config")
        self.assertIn("Invalid LiteLLM YAML", self.output.getvalue())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--check-config", "--start")

    def test_multiple_positionals_and_intermixed_options(self):
        args = self.args("first", "--start", "second")
        self.assertEqual(args.models, ["first", "second"])
        self.assertEqual(args.model, "first")

    def test_list_shows_only_aliases_and_groups(self):
        self.run_command("--list")
        text = self.output.getvalue()
        self.assertIn("Aliases\n-------", text)
        self.assertIn("first", text)
        self.assertIn("model_a", text)
        self.assertIn("Model groups\n------------", text)
        self.assertIn("first, second, model_a", text)
        self.assertNotIn("context_length", text)
        self.assertNotIn("api_base", text)
        self.start.assert_not_called()

    def test_empty_aliases_and_groups_are_explicit(self):
        self.stack.models = {}
        self.stack.model_groups = {}
        with redirect_stdout(self.output):
            self.stack.list_aliases_and_groups()
        self.assertEqual(self.output.getvalue().count("(none configured)"), 2)

    def test_group_and_positionals_are_exclusive(self):
        with self.assertRaises(SystemExit) as error:
            self.args("first", "--group", "rag", "--start")
        self.assertEqual(error.exception.code, 2)

    def test_group_start_only_selects_declared_members(self):
        selected = self.stack._select_models(self.args("--group", "rag", "--start"))
        self.assertEqual(selected, ["model_a", "model_b"])
        self.assertEqual(self.stack._select_models(self.args("first", "--start")), ["model_a"])
        self.assertNotIn(
            "litellm", self.stack._select_models(self.args("--group", "rag", "--stop"))
        )
        self.stack.model_groups["proxy"] = ["first", "litellm"]
        selected = self.stack._select_models(self.args("--group", "proxy", "--start"))
        self.assertEqual(selected, ["model_a", "litellm"])

    def test_explicit_caddy_and_litellm_group_starts_in_order(self):
        self.data["model_groups"]["caddy_litellm"] = ["caddy", "litellm"]
        self.write_config()
        events = []
        self.start_caddy.side_effect = lambda **_: events.append("caddy")
        self.start_litellm.side_effect = lambda **_: events.append("litellm")
        self.run_command("--group", "caddy_litellm", "--start")
        self.assertEqual(events, ["caddy", "litellm"])
        self.start.assert_not_called()
        self.assertEqual(self.output.getvalue().count("launch checks passed"), 2)

    def test_proxy_dry_run_does_not_claim_launch_checks_passed(self):
        self.data["model_groups"]["caddy_litellm"] = ["caddy", "litellm"]
        self.write_config()
        self.run_command("--group", "caddy_litellm", "--start", "--dry-run")
        self.assertNotIn("launch checks passed", self.output.getvalue())

    def test_caddy_and_litellm_are_independent_targets(self):
        self.run_command("caddy", "--start", "--recreate")
        self.start_caddy.assert_called_once_with(
            dry_run=False, follow_log=False, recreate=True, timeout=900
        )
        self.start_litellm.assert_not_called()
        self.start.assert_not_called()
        self.run_command("caddy", "--stop")
        self.stop_caddy.assert_called_once_with(dry_run=False)
        self.stop_litellm.assert_not_called()
        self.start_caddy.reset_mock()
        self.run_command("litellm", "--start", "--recreate")
        self.start_litellm.assert_called_once_with(
            dry_run=False, follow_log=False, recreate=True
        )
        self.start_caddy.assert_not_called()

    def test_caddy_stream_log_selects_only_caddy(self):
        with patch.object(self.stack, "show_caddy_logs") as logs:
            self.run_command("caddy", "--stream-log")
        logs.assert_called_once_with(tail="all", follow=True, show_log_path=False)
        self.start_caddy.assert_not_called()
        self.start_litellm.assert_not_called()

    def test_caddy_is_reserved_for_the_service(self):
        self.data["model_list"][0]["model_info"]["alias"] = "CaDdY"
        self.write_config()
        with redirect_stdout(self.output), self.assertRaises(SystemExit):
            self.stack.load_models()
        self.assertIn("reserved for the ingress service", self.output.getvalue())

    def test_check_config_rejects_conflicting_caddy_ports(self):
        self.check_env("CADDY_INGRESS_MODE=both\nCADDY_HTTPS_PORT=4000\n")
        report = self.stack.check_config()
        self.assertTrue(any("HTTP and HTTPS ingress ports must be different" in error for error in report.errors))

    def test_group_starts_in_order_and_deduplicates(self):
        self.run_command("--group", "rag", "--start")
        self.assertEqual(
            [call.args[0].name for call in self.start.call_args_list],
            ["model_a", "model_b"],
        )
        self.assertEqual(self.monitor.call_count, 2)
        self.assertEqual(
            self.monitor.call_args_list[0].args[0].socket_path,
            str(app.vllm_socket_path("model_a")),
        )
        self.start_litellm.assert_not_called()
        self.assertIn("ready", self.output.getvalue())

    def test_group_can_start_litellm_in_order(self):
        self.data["model_groups"]["stack"] = ["litellm", "first", "second"]
        self.write_config()
        events: list[tuple[str, str]] = []

        def _start_litellm(**_: Any) -> None:
            events.append(("start", "litellm"))

        def _start(model: Any, _: Any) -> None:
            events.append(("start", model.name))

        def _ready(backend: hls_startup.BackendHandle, **_: Any) -> None:
            events.append(("ready", backend.container))

        self.start_litellm.side_effect = _start_litellm
        self.start.side_effect = _start
        self.monitor.side_effect = _ready

        self.run_command("--group", "stack", "--start")

        self.assertEqual(
            events,
            [
                ("start", "litellm"),
                ("start", "model_a"),
                ("ready", app.vllm_container_name("model_a")),
                ("start", "model_b"),
                ("ready", app.vllm_container_name("model_b")),
            ],
        )

    def test_recreate_applies_to_vllm_and_restarts_litellm(self):
        self.data["model_groups"]["stack"] = ["litellm", "first"]
        self.write_config()
        events: list[str] = []

        def _start(**_: Any) -> None:
            events.append("start")

        self.start_litellm.side_effect = _start
        self.run_command("--group", "stack", "--start", "--recreate")

        self.assertEqual(events, ["start"])
        self.assertTrue(self.start.call_args.args[1].recreate)
        self.stop_litellm.assert_not_called()
        self.start_litellm.assert_called_once_with(dry_run=False, recreate=True, timeout=900)

    def test_litellm_recreate_dry_run_reports_stop_and_start_without_actions(self):
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()

        self.run_command("--group", "proxy", "--start", "--recreate", "--dry-run")

        self.stop_litellm.assert_not_called()
        self.start_litellm.assert_called_once_with(dry_run=True, recreate=True, timeout=900)

    def test_litellm_only_group_starts_without_readiness_monitor(self):
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()

        self.run_command("--group", "proxy", "--start")

        self.start_litellm.assert_called_once_with(dry_run=False, recreate=False, timeout=900)
        self.start.assert_not_called()
        self.monitor.assert_not_called()
        self.assertIn("started", self.output.getvalue())
        self.assertIn("launch checks passed", self.output.getvalue())

    def test_start_reuses_verified_running_litellm(self):
        proxy = ("a" * 64, "running")
        with (
            patch.object(self.stack, "_plan_litellm_start", return_value=([], "", proxy)) as plan,
            patch.object(self.stack, "_stop_litellm_ingress"),
            patch.object(self.stack, "_wait_for_litellm_socket") as wait,
            patch.object(self.stack, "_docker_container_log_path", return_value=None),
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(self.output),
        ):
            app.LLMStack.start_litellm(self.stack)
        plan.assert_called_once_with(recreate=False)
        wait.assert_called_once_with(proxy[0], app.litellm_socket_path(), timeout=900)
        run.assert_not_called()
        self.assertIn("already running", self.output.getvalue())

    def test_litellm_dry_run_does_not_change_container(self):
        with (
            patch.object(self.stack, "_plan_litellm_start", return_value=([], "", ("a" * 64, "running"))),
            patch.object(self.stack, "_stop_litellm_ingress") as legacy,
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(self.output),
        ):
            app.LLMStack.start_litellm(self.stack, dry_run=True, recreate=True)
        legacy.assert_not_called()
        run.assert_not_called()
        self.assertIn("Dry run only", self.output.getvalue())
        self.assertIn(
            f"{runtime_deps.INSTALLED_BASE / 'sockets' / 'proxy'} -> /s/proxy (read-write)",
            self.output.getvalue(),
        )

    def test_group_start_forwards_litellm_timeout(self):
        self.stack._start_litellm_for_batch(dry_run=False, recreate=False, timeout=12)
        self.start_litellm.assert_called_once_with(dry_run=False, recreate=False, timeout=12)

    def test_group_start_blocks_litellm_preflight_failure(self):
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()
        with patch.object(self.stack, "_plan_litellm_start", side_effect=RuntimeError("unsafe proxy")):
            with self.assertRaises(SystemExit) as error:
                self.run_command("--group", "proxy", "--start")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("unsafe proxy", self.output.getvalue())
        self.start_litellm.assert_not_called()
        self.stop_litellm.assert_not_called()

    def test_litellm_reuse_timeout_does_not_start_another_container(self):
        with (
            patch.object(self.stack, "_plan_litellm_start", return_value=([], "", ("a" * 64, "running"))),
            patch.object(self.stack, "_stop_litellm_ingress"),
            patch.object(self.stack, "_wait_for_litellm_socket", side_effect=RuntimeError("socket timeout")),
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            app.LLMStack.start_litellm(self.stack, timeout=12)
        run.assert_not_called()
        self.assertIn("socket timeout", self.output.getvalue())

    def test_starts_wait_sequentially(self):
        events: list[tuple[str, str]] = []

        def _start(model: Any, _: Any) -> None:
            events.append(("start", model.name))

        def _wait(backend: hls_startup.BackendHandle, **_: Any) -> None:
            events.append(("wait", backend.container))

        self.start.side_effect = _start
        self.monitor.side_effect = _wait
        self.run_command("first", "second", "--start")
        self.assertEqual(
            [kind for kind, _ in events], ["start", "wait", "start", "wait"]
        )

    def test_all_stop_includes_litellm_before_backends(self):
        events: list[str] = []

        def _stop_litellm(**_: Any) -> None:
            events.append("litellm")

        def _stop_backends(**_: Any) -> None:
            events.append("vllm")

        self.stop_litellm.side_effect = _stop_litellm
        with patch.object(self.stack, "stop_all_vllm") as stop_backends:
            stop_backends.side_effect = _stop_backends
            self.run_command("all", "--stop")
        self.assertEqual(events, ["litellm", "vllm"])
        self.stop_litellm.assert_called_once_with(dry_run=False)
        stop_backends.assert_called_once_with(dry_run=False)

    def test_all_stop_dry_run_previews_both_services(self):
        with patch.object(self.stack, "stop_all_vllm") as stop_backends:
            self.run_command("all", "--stop", "--dry-run")
        self.stop_litellm.assert_called_once_with(dry_run=True)
        stop_backends.assert_called_once_with(dry_run=True)

    def test_single_model_stop_does_not_stop_litellm(self):
        with patch.object(self.stack, "stop_vllm") as stop_backend:
            self.run_command("first", "--stop")
        stop_backend.assert_called_once_with("model_a", dry_run=False)
        self.stop_litellm.assert_not_called()

    def test_ready_banner_shows_model_only_and_socket_outside_without_color(self):
        with patch.dict("os.environ", {"NO_COLOR": "1"}):
            self.run_command("--group", "rag", "--start")
        text = self.output.getvalue()
        for label in ("first", "second"):
            message = f"READY: {label}"
            border = "=" * (len(message) + 4)
            self.assertRegex(
                text,
                rf"\n{border}\n\| {message} \|\n{border}\nSocket: [^\n]+\n",
            )
            self.assertNotIn(f"{message} - socket", text)

    def test_unknown_last_target_has_no_side_effects(self):
        with self.assertRaises(SystemExit):
            self.run_command("first", "missing", "--start")
        self.start.assert_not_called()

    def test_missing_last_directory_has_no_side_effects(self):
        (self.root / "model_b").rmdir()
        with self.assertRaises(SystemExit):
            self.run_command("--group", "rag", "--start")
        self.start.assert_not_called()

    def test_recreate_permissions_validated_before_first_start(self):
        self.data["model_list"][1]["rebuild"] = False
        self.write_config()
        with patch.object(self.stack, "_docker_stop_container") as stop:
            with self.assertRaises(SystemExit):
                self.run_command("--group", "rag", "--start", "--recreate")
        stop.assert_not_called()
        self.start.assert_not_called()

    def test_missing_image_prevents_group_recreation_before_stopping(self):
        self.image_check.side_effect = [None, RuntimeError("missing image")]
        with (
            patch.object(self.stack, "_docker_stop_container") as stop,
            self.assertRaises(SystemExit),
        ):
            self.run_command("--group", "rag", "--start", "--recreate")
        stop.assert_not_called()
        self.start.assert_not_called()
        self.assertIn("missing image", self.output.getvalue())

    def test_missing_image_prevents_single_recreation_before_stopping(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=True,
        )
        self.image_check.side_effect = RuntimeError("missing image")
        with (
            patch.object(self.stack, "_docker_container_state", return_value="running"),
            patch.object(self.stack, "_docker_stop_container") as stop,
            patch.object(self.stack, "_docker_remove_container") as remove,
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        stop.assert_not_called()
        remove.assert_not_called()
        self.assertIn("ERROR: missing image", self.output.getvalue())

    def test_missing_model_image_override_reports_pull_without_launching(self):
        model = self.stack.models["model_a"]
        model.model_info["docker_image"] = "registry/example:tag"
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(self.output, "isatty", return_value=True),
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            run.return_value = subprocess.CompletedProcess(
                [], 1, "", "Error: No such image: registry/example:tag"
            )
            app.LLMStack.start_vllm(self.stack, model, options)
        run.assert_called_once_with(
            ["docker", "image", "inspect", "registry/example:tag"], capture=True
        )
        self.vram_check.assert_not_called()
        self.assertIn("\033[1;31mERROR: Docker image", self.output.getvalue())
        self.assertIn("docker pull registry/example:tag", self.output.getvalue())

    def test_recreate_stop_failure_prevents_memory_check_and_launch(self):
        with (
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                return_value=["vllm-model_a-8101"],
            ),
            patch.object(
                self.stack, "_docker_stop_container", side_effect=SystemExit(1)
            ),
        ):
            with self.assertRaises(SystemExit):
                self.run_command("--group", "rag", "--start", "--recreate")
        self.vram_check.assert_not_called()
        self.start.assert_not_called()

    def test_recreation_dry_run_individual_check_uses_capacity_and_checks_driver(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=True,
            memory_capacity_only=True,
        )
        with (
            patch.object(self.stack.preflight_checks, "check_nvidia_driver") as driver,
            patch.object(runtime_deps, "run_command") as run,
            redirect_stdout(self.output),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.vram_check.assert_called_once_with(
            ["model_a"], 0.3, dry_run=True, capacity_only=True
        )
        driver.assert_called_once_with(dry_run=True)
        run.assert_not_called()

    def test_group_recreate_stops_all_selected_containers_before_memory_and_launch(
        self,
    ):
        events: list[tuple[str, Any]] = []

        def _containers(name: str) -> list[str]:
            return [f"vllm-{name}-8101", f"vllm-{name}-8999"]

        def _stop(name: str, **_: Any) -> None:
            events.append(("stop", name))

        def _memory(*args: Any, **_: Any) -> None:
            events.append(("memory", args))

        def _start(model: Any, _: Any) -> None:
            events.append(("start", model.name))

        with (
            patch.object(
                self.stack, "_find_running_vllm_containers", side_effect=_containers
            ),
            patch.object(
                self.stack,
                "_docker_stop_container",
                side_effect=_stop,
            ),
        ):
            self.vram_check.side_effect = _memory
            self.start.side_effect = _start
            self.run_command("--group", "rag", "--start", "--recreate")
        self.assertEqual(
            [event[0] for event in events],
            ["stop", "stop", "stop", "stop", "memory", "start", "start"],
        )
        self.vram_check.assert_called_once_with(
            ["model_a", "model_b"], 0.6, dry_run=False
        )
        self.stop_litellm.assert_not_called()

    def test_recreate_failed_combined_memory_leaves_selected_backends_stopped(self):
        with (
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                return_value=["vllm-model_a-8101"],
            ),
            patch.object(self.stack, "_docker_stop_container") as stop,
        ):
            self.vram_check.side_effect = SystemExit(1)
            with self.assertRaises(SystemExit):
                self.run_command("--group", "rag", "--start", "--recreate")
        self.assertTrue(stop.called)
        self.start.assert_not_called()

    def test_recreate_dry_run_uses_capacity_only_without_stopping_containers(self):
        with (
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                side_effect=[["vllm-model_a-8101"], []],
            ),
            patch.object(runtime_deps, "run_command") as run,
        ):
            self.run_command("--group", "rag", "--start", "--recreate", "--dry-run")
        run.assert_not_called()
        self.vram_check.assert_called_once_with(
            ["model_a", "model_b"], 0.6, dry_run=True, capacity_only=True
        )
        self.assertTrue(
            all(call.args[1].memory_capacity_only for call in self.start.call_args_list)
        )
        self.assertIn("Container was not stopped", self.output.getvalue())

    def test_matching_legacy_ports_do_not_conflict_for_socket_backends(self):
        self.data["model_list"][1]["litellm_params"][
            "api_base"
        ] = "http://localhost:8101/v1"
        self.write_config()
        self.run_command("--group", "rag", "--start")
        self.assertEqual(self.start.call_count, 2)

    def test_backend_start_does_not_probe_tcp_ports(self):
        with patch.object(runtime_deps, "port_in_use") as port_probe:
            self.run_command("--group", "rag", "--start")
        port_probe.assert_not_called()
        self.assertEqual(self.start.call_count, 2)

    def test_removed_deployment_overrides_are_not_cli_options(self):
        for option in [
            ["--port", "8105"],
            ["--auto-port"],
            ["--context-length", "4096"],
            ["--max-input-tokens", "3072"],
            ["--max-output-tokens", "1024"],
            ["--gpu-memory-utilization", "0.5"],
            ["--max-num-seqs", "1"],
            ["--dtype", "float16"],
        ]:
            with self.subTest(option=option), self.assertRaises(SystemExit) as error:
                self.args("first", "--start", *option)
            self.assertEqual(error.exception.code, 2)

    def test_operational_batch_flags_remain_supported(self):
        for options in [
            ["--start", "--stream-log"],
            ["--show-log", "--follow"],
            ["--start", "--stop"],
            ["--stop", "--recreate"],
            ["--ps", "--quiet"],
        ]:
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.run_command("first", "second", *options)
        self.start.assert_not_called()

    def test_reserved_targets_are_rejected(self):
        with self.assertRaises(SystemExit):
            self.run_command("first", "all", "--stop")
        self.start.assert_not_called()

    def test_group_ps_reports_litellm_status(self):
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()
        with patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")):
            self.run_command("--group", "proxy", "--ps")
        self.assertIn("LiteLLM: running", self.output.getvalue())
        self.assertIn("Container:", self.output.getvalue())
        self.assertIn("aaaaaaaaaaaa", self.output.getvalue())
        self.assertNotIn("Socket:", self.output.getvalue())
        self.assertNotIn("Log file:", self.output.getvalue())

    def test_dry_run_does_not_monitor(self):
        self.run_command("--group", "rag", "--start", "--dry-run")
        self.assertTrue(all(call.args[1].dry_run for call in self.start.call_args_list))
        self.monitor.assert_not_called()
        self.connections.assert_not_called()

    def test_running_connections_are_shown_before_startup_summary(self):
        self.connections.side_effect = lambda _: print("Connection details")
        self.run_command("--group", "rag", "--start")
        self.connections.assert_called_once_with(["model_a", "model_b"])
        text = self.output.getvalue()
        self.assertLess(
            text.index("Connection details"), text.index("=== Startup summary ===")
        )

    def test_multi_model_start_checks_combined_vram_before_launch(self):
        self.run_command("--group", "rag", "--start", "--dry-run")
        self.vram_check.assert_called_once_with(
            ["model_a", "model_b"],
            0.6,
            dry_run=True,
        )
        self.assertEqual(self.start.call_count, 2)

    def test_multi_model_vram_failure_prevents_launch(self):
        self.vram_check.side_effect = SystemExit(1)
        with self.assertRaises(SystemExit):
            self.run_command("--group", "rag", "--start", "--dry-run")
        self.start.assert_not_called()

    def test_failure_stops_remaining_and_reports_logs_even_when_quiet(self):
        self.monitor.side_effect = hls_startup.StartupError("readiness timeout")
        with patch.object(
            self.stack, "_docker_container_state", return_value="running"
        ):
            with patch.object(self.stack, "show_container_logs") as logs:
                with self.assertRaises(SystemExit) as error:
                    self.run_command("--group", "rag", "--start", "--quiet")
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(self.start.call_count, 1)
        self.assertEqual(logs.call_args.args[0], app.vllm_container_name("model_a"))
        self.assertEqual(logs.call_args.kwargs["tail"], "100")
        self.assertIn("sk-test-secret", logs.call_args.kwargs["redact_values"])
        self.assertIn("has not been loaded.", self.output.getvalue())
        self.assertIn("not loaded", self.output.getvalue())
        self.assertIn("--stream-log", self.output.getvalue())

    def test_failure_logs_exclude_previous_container_runs(self):
        self.monitor.side_effect = hls_startup.StartupError("readiness timeout")
        with (
            patch.object(self.stack, "_docker_container_state", return_value="running"),
            patch.object(runtime_deps, "container_started_at",
                return_value="2026-10-26T15:06:24.359526098Z",
            ),
            patch.object(self.stack, "show_container_logs") as logs,
        ):
            with self.assertRaises(SystemExit):
                self.run_command("--group", "rag", "--start")
        self.assertEqual(
            logs.call_args.kwargs["since"], "2026-10-26T15:06:24.359526098Z"
        )

    def test_launch_failure_reports_summary(self):
        self.start.side_effect = SystemExit(1)
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag", "--start")
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(self.start.call_count, 1)
        self.assertIn("failed", self.output.getvalue())

    def test_batch_launch_errors_stop_later_targets_and_report_summary(self):
        self.data["model_groups"]["stack"] = ["first", "second", "litellm"]
        self.write_config()
        for failure in (RuntimeError("launch failed"), ValueError("invalid setting")):
            with self.subTest(failure=failure):
                self.output.seek(0)
                self.output.truncate()
                self.start.reset_mock()
                self.monitor.reset_mock()
                self.start_litellm.reset_mock()
                self.start.side_effect = [None, failure]
                with patch.object(
                    self.stack,
                    "_show_startup_failure_logs",
                    side_effect=RuntimeError("logs unavailable"),
                ):
                    with self.assertRaises(SystemExit) as error:
                        self.run_command("--group", "stack", "--start")
                self.assertEqual(error.exception.code, 1)
                self.assertEqual(
                    [call.args[0].name for call in self.start.call_args_list],
                    ["model_a", "model_b"],
                )
                self.assertEqual(self.monitor.call_count, 1)
                self.start_litellm.assert_not_called()
                text = self.output.getvalue()
                self.assertIn(f"ERROR: Startup failed for model_b: {failure}", text)
                self.assertIn(
                    "ERROR: Cannot display failure logs: logs unavailable", text
                )
                self.assertLess(
                    text.index("ERROR: Startup failed"),
                    text.index("=== Startup summary ==="),
                )
                summary = text.split("=== Startup summary ===", 1)[1]
                self.assertIn(f"first                    ready            socket={app.vllm_socket_path('model_a')}", summary)
                self.assertIn(f"second                   failed           socket={app.vllm_socket_path('model_b')}", summary)
                self.assertRegex(summary, r"LiteLLM\s+not loaded")
                self.assertNotIn("launch checks passed", summary)

    def test_interrupt_leaves_containers_and_returns_130(self):
        self.monitor.side_effect = KeyboardInterrupt
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag", "--start")
        self.assertEqual(error.exception.code, 130)
        self.assertEqual(self.start.call_count, 1)
        self.assertIn("left running", self.output.getvalue())

    def test_reused_backend_filters_logs_since_group_start(self):
        with patch.object(
            self.stack, "_docker_container_state", return_value="running"
        ):
            self.run_command("--group", "rag", "--start")
        self.started_at.assert_not_called()
        for call in self.monitor.call_args_list:
            self.assertRegex(
                call.kwargs["since"],
                r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$",
            )

    def test_restarted_backend_filters_logs_since_docker_start(self):
        with patch.object(self.stack, "_docker_container_state", return_value="exited"):
            self.run_command("--group", "rag", "--start")
        self.assertEqual(self.started_at.call_count, 2)
        self.assertTrue(
            all(
                call.kwargs["since"] == "2026-10-26T15:06:24.359526098Z"
                for call in self.monitor.call_args_list
            )
        )

    def test_single_monitored_restart_filters_historical_logs(self):
        with patch.object(self.stack, "_docker_container_state", return_value="exited"):
            self.run_command("first", "--start", "--startup-logs")
        self.assertIsNotNone(self.monitor.call_args.kwargs["since"])

    def test_startup_formatter_redacts_secret(self):
        with patch.object(hls_startup, "StartupMonitor") as monitor:
            self.run_command("--group", "rag", "--start")
        formatter = monitor.call_args.args[0]
        self.assertEqual(formatter("key=sk-test-secret"), "key=***REDACTED***")

    def test_nonstart_actions_operate_on_every_selected_model(self):
        for flag, method in [
            ("--stop", "handle_stop"),
            ("--ps", "handle_ps"),
            ("--show-log", "handle_logs"),
            ("--show-log-path", "handle_logs"),
        ]:
            with self.subTest(flag=flag), patch.object(self.stack, method) as handler:
                self.run_command("--group", "rag", flag)
                self.assertEqual(
                    [c.args[0].model for c in handler.call_args_list],
                    ["model_a", "model_b"],
                )

    def test_all_log_cleanup_identifies_proxy_containers(self):
        caddy_id, litellm_id = "a" * 64, "b" * 64
        with (
            patch.object(self.stack, "_vllm_log_containers", return_value=["vllm-test"]),
            patch.object(self.stack, "_managed_caddy_container", return_value=(caddy_id, "running")),
            patch.object(self.stack, "_managed_litellm_container", return_value=(litellm_id, "running")),
            patch.object(self.stack, "_docker_container_log_path",
                         side_effect=lambda name: f"/var/lib/docker/{name}-json.log"),
            patch.object(self.stack, "_is_safe_docker_log_path", return_value=True),
            patch.object(self.stack, "_sudo_prefix", return_value=["sudo", "-A"]),
            patch.object(runtime_deps, "run_command",
                         return_value=subprocess.CompletedProcess([], 0, "preview", "")),
        ):
            self.run_command("all", "--clean-log", "--dry-run")
        text = self.output.getvalue()
        self.assertIn("=== Cleaning Docker logs ===\nvllm-test", text)
        self.assertIn(f"=== Cleaning Caddy Docker logs ===\n{caddy_id}", text)
        self.assertIn(f"=== Cleaning LiteLLM Docker logs ===\n{litellm_id}", text)

    def test_single_model_default_waits_for_socket_without_starting_services(self):
        self.run_command("first", "--start")
        self.monitor.assert_called_once()
        self.start.assert_called_once()
        self.start_litellm.assert_not_called()
        self.start_caddy.assert_not_called()

    def test_single_litellm_start_forwards_explicit_timeout(self):
        self.run_command("litellm", "--start", "--startup-timeout", "12")
        self.start_litellm.assert_called_once_with(
            dry_run=False, recreate=False, timeout=12
        )

    def test_missing_action_reports_error_without_help(self):
        for target in ("first", "litellm"):
            with self.subTest(target=target):
                self.output.seek(0)
                self.output.truncate()
                with self.assertRaises(SystemExit) as error:
                    self.run_command(target)
                self.assertEqual(error.exception.code, 1)
                text = self.output.getvalue()
                self.assertTrue(text.startswith("ERROR: Specify an action"))
                self.assertEqual(len(text.splitlines()), 1)

    def test_unknown_model_reports_error_without_help(self):
        for action in (
            ("--start", "--stream-log"),
            ("--ps",),
            ("--stop",),
            ("--show-log",),
            ("--show-log-path",),
            ("--clean-log",),
        ):
            with self.subTest(action=action):
                self.output.seek(0)
                self.output.truncate()
                with self.assertRaises(SystemExit) as error:
                    self.run_command("Qwen2.5-7B-Instruct", *action)
                self.assertEqual(error.exception.code, 1)
                self.assertEqual(
                    self.output.getvalue().lower(),
                    "error: unknown model 'qwen2.5-7b-instruct'\n",
                )
        self.start.assert_not_called()
        self.start_litellm.assert_not_called()

    def test_explicit_help_lists_all_cli_options(self):
        options = (
            "--start",
            "--stop",
            "--ps",
            "--show-log",
            "--stream-log",
            "--show-log-path",
            "--clean-log",
            "--follow",
            "--tail",
            "--recreate",
            "--no-reuse-existing",
            "--startup-logs",
            "--startup-timeout",
            "--quiet",
            "--dry-run",
            "--group",
            "--list",
            "--help",
        )
        self.run_command("--help")
        help_text = self.output.getvalue()
        for option in options:
            self.assertIn(option, help_text)

    def test_log_view_defaults_to_full_history(self):
        self.assertEqual(self.args("first", "--show-log").tail, "all")
        self.assertEqual(self.args("first", "--show-log", "--tail", "50").tail, "50")

    def test_stream_filters_at_latest_container_start(self):
        with (
            patch.object(runtime_deps, "run_command") as inspect,
            patch.object(runtime_deps, "_stream_formatted_logs", return_value=0) as stream,
            redirect_stdout(self.output),
        ):
            inspect.return_value = subprocess.CompletedProcess(
                [], 0, "2026-10-26T15:00:00.123456789Z\n", ""
            )
            self.stack.show_container_logs("vllm-test-8001", tail="all", follow=True)
        self.assertEqual(
            stream.call_args.args[0],
            [
                "docker",
                "logs",
                "--tail",
                "all",
                "--since",
                "2026-10-26T15:00:00.123456789Z",
                "-f",
                "vllm-test-8001",
            ],
        )

    def test_container_lookup_excludes_longer_model_names(self):
        current = app.vllm_container_name("qwen3.5")
        names = [
            current,
            "vllm-qwen3.5-8009",
            "vllm-qwen3.5-8010",
            "vllm-qwen3.5-122b-a10b-fp8-8011",
            "vllm-qwen3.5-",
        ]
        with patch.object(
            self.stack, "_docker_list_container_names", return_value=names
        ):
            for find in (
                app.LLMStack._find_all_vllm_containers,
                app.LLMStack._find_running_vllm_containers,
            ):
                self.assertEqual(find(self.stack, "qwen3.5"), [current])

    def test_stream_log_ignores_port_based_containers_for_alias_and_model(self):
        current = app.vllm_container_name("model_a")
        legacy = "vllm-model_a-8101"
        for target in ("first", "model_a"):
            with (
                self.subTest(target=target),
                patch.object(
                    self.stack, "_docker_list_container_names", return_value=[current, legacy]
                ),
                patch.object(self.stack, "show_container_logs") as show,
            ):
                self.run_command(target, "--stream-log")
                show.assert_called_once_with(
                    current, tail="all", follow=True, show_log_path=False
                )

    def test_log_commands_ignore_port_based_containers(self):
        current = app.vllm_container_name("model_a")
        names = [current, "vllm-model_a-8101"]
        with (
            patch.object(self.stack, "_docker_list_container_names", return_value=names),
            patch.object(self.stack, "show_container_logs") as show,
            patch.object(self.stack, "_clean_docker_logs") as clean,
        ):
            self.run_command("first", "--show-log")
            self.run_command("first", "--clean-log", "--dry-run")
        show.assert_called_once_with(current, tail="all", follow=False, show_log_path=False)
        clean.assert_called_once_with([current], dry_run=True)

    def test_stream_log_does_not_follow_port_based_container_on_its_own(self):
        with (
            patch.object(
                self.stack, "_docker_list_container_names",
                return_value=["vllm-model_a-8101"],
            ),
            patch.object(self.stack, "show_container_logs") as show,
            self.assertRaises(SystemExit) as error,
        ):
            self.run_command("first", "--stream-log")
        self.assertEqual(error.exception.code, 1)
        show.assert_not_called()
        self.assertIn("No container found", self.output.getvalue())

    def test_stop_ignores_port_based_containers(self):
        current = app.vllm_container_name("model_a")
        with (
            patch.object(
                self.stack, "_docker_list_container_names",
                return_value=[current, "vllm-model_a-8101"],
            ),
            patch.object(
                self.stack, "_find_running_vllm_containers",
                side_effect=lambda name: app.LLMStack._find_running_vllm_containers(
                    self.stack, name
                ),
            ),
        ):
            self.run_command("first", "--stop", "--dry-run")
        self.assertIn(current, self.output.getvalue())
        self.assertNotIn("vllm-model_a-8101", self.output.getvalue())

    def test_stop_waits_for_litellm_container_exit(self):
        with (
            patch.object(self.stack, "_stop_litellm_ingress"),
            patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
            patch.object(runtime_deps, "run_command") as command,
            patch.object(app.time, "sleep") as sleep,
            redirect_stdout(self.output),
        ):
            command.side_effect = [
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 0, "running", ""),
                subprocess.CompletedProcess([], 0, "exited", ""),
            ]
            app.LLMStack.stop_litellm(self.stack)
        self.assertEqual(command.call_args_list[0].args[0], ["docker", "stop", "a" * 64])
        self.assertEqual(command.call_count, 3)
        sleep.assert_called_once_with(0.1)
        self.assertIn("Verified stopped: LiteLLM", self.output.getvalue())

    def test_stop_verification_timeout_is_an_error(self):
        with (
            patch.object(app.time, "monotonic", side_effect=[0, 11]),
            redirect_stdout(self.output),
            self.assertRaises(SystemExit) as error,
        ):
            self.stack._wait_for_stop("test backend", lambda: ["vllm-stuck"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("still running: vllm-stuck", self.output.getvalue())

    def test_stop_model_verifies_all_matching_containers(self):
        with (
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                side_effect=[["vllm-model_a-8101"], []],
            ) as find,
            patch.object(runtime_deps, "run_command") as command,
            redirect_stdout(self.output),
        ):
            command.return_value.returncode = 0
            self.stack.stop_vllm("model_a")
        self.assertEqual(find.call_count, 2)
        self.assertIn("Verified stopped: vLLM model model_a", self.output.getvalue())

    def test_stop_dry_run_does_not_wait_or_signal(self):
        with (
            patch.object(self.stack, "_stop_litellm_ingress") as legacy,
            patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                return_value=["vllm-model_a-8101"],
            ),
            patch.object(self.stack, "_wait_for_stop") as wait,
            patch.object(runtime_deps, "run_command") as command,
            redirect_stdout(self.output),
        ):
            app.LLMStack.stop_litellm(self.stack, dry_run=True)
            self.stack.stop_vllm("model_a", dry_run=True)
        wait.assert_not_called()
        command.assert_not_called()
        legacy.assert_called_once_with(dry_run=True)

    def test_stop_all_verifies_each_configured_model(self):
        with (
            patch.object(
                self.stack,
                "_find_running_vllm_containers",
                side_effect=[["vllm-model_a-8101"], ["vllm-model_b-8102"], [], []],
            ) as find,
            patch.object(runtime_deps, "run_command") as command,
            redirect_stdout(self.output),
        ):
            command.return_value.returncode = 0
            self.stack.stop_all_vllm()
        self.assertEqual(find.call_count, 4)
        self.assertIn("Verified stopped: all configured", self.output.getvalue())

    def test_container_stop_verification_query_failure_is_not_success(self):
        with (
            patch.object(runtime_deps, "run_command") as command,
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            command.side_effect = [
                subprocess.CompletedProcess([], 0, "vllm-test", ""),
                subprocess.CompletedProcess([], 1, "", "Docker unavailable"),
            ]
            self.stack._docker_stop_container("vllm-test")
        self.assertIn("Failed to query Docker", self.output.getvalue())
        self.assertNotIn("Verified stopped", self.output.getvalue())

    def test_group_start_log_hint_uses_separate_model_commands(self):
        self.run_command("--group", "rag", "--start")
        text = self.output.getvalue()
        self.assertIn("after group/batch startup", text)
        self.assertIn(f"{app.program_name()} first --stream-log", text)
        self.assertIn(f"{app.program_name()} second --stream-log", text)
        self.assertNotIn(f"{app.program_name()} litellm --stream-log", text)
        self.assertNotIn("add --stream-log", text)

    def test_start_log_hints_include_selected_litellm_in_order(self):
        self.data["model_groups"]["stack"] = ["first", "lite-llm", "second"]
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()
        selections: list[tuple[tuple[str, ...], list[str]]] = [
            (("--group", "stack"), ["first", "second", "litellm"]),
            (("first", "llm-lite", "second"), ["first", "second", "litellm"]),
            (("--group", "proxy"), ["litellm"]),
        ]
        for selection, targets in selections:
            for pids in ([], ["123"]):
                with (
                    self.subTest(selection=selection, pids=pids),
                    patch.object(self.stack, "_find_litellm_pids", return_value=pids),
                ):
                    self.output.seek(0)
                    self.output.truncate()
                    self.run_command(*selection, "--start")
                    commands = [
                        line.strip()
                        for line in self.output.getvalue().splitlines()
                        if line.endswith(" --stream-log")
                    ]
                    self.assertEqual(
                        commands,
                        [
                            f"{app.program_name()} {target} --stream-log"
                            for target in targets
                        ],
                    )

    def test_startup_display_groups_modes_without_reordering_launches(self):
        self.data["model_groups"]["stack"] = ["first", "litellm", "second", "first"]
        self.data["model_list"][0]["model_info"]["mode"] = "embedding"
        self.data["model_list"][1]["model_info"]["mode"] = "rerank"
        self.write_config()
        self.run_command("--group", "stack", "--start")
        self.assertEqual(
            [call.args[0].name for call in self.start.call_args_list],
            ["model_a", "model_b"],
        )
        text = self.output.getvalue()
        summary = text.split("=== Startup summary ===", 1)[1]
        for category, target in (
            ("Embeddings", "first"),
            ("Proxy", "LiteLLM"),
            ("Reranking", "second"),
        ):
            self.assertIn(f"\n{category}\n{target}", summary)
        self.assertIn(f"\nEmbeddings\n  {app.program_name()} first --stream-log", text)
        self.assertIn(f"\nProxy\n  {app.program_name()} litellm --stream-log", text)
        self.assertIn(f"\nReranking\n  {app.program_name()} second --stream-log", text)

    def test_startup_display_mode_defaults_and_unknown_modes(self):
        model = self.stack.models["model_a"]
        self.assertEqual(model.display_mode(), "inference")
        for mode, expected in (
            ("inference", "inference"),
            ("chat", "inference"),
            (" embedding ", "embedding"),
            ("audio", "audio"),
        ):
            with self.subTest(mode=mode):
                model.model_info["mode"] = mode
                self.assertEqual(model.display_mode(), expected)

    def test_startup_category_headings_use_configured_accent(self):
        for color, code in (("cyan", "36"), ("blue", "34")):
            with (
                self.subTest(color=color),
                patch.dict(
                    os.environ,
                    {"TERM": "xterm", "HLS_ACCENT_COLOR": color},
                    clear=True,
                ),
                patch.object(self.output, "isatty", return_value=True),
            ):
                self.output.seek(0)
                self.output.truncate()
                self.run_command("--group", "rag", "--start")
                self.assertEqual(
                    self.output.getvalue().count(f"\033[{code}mInference\033[0m"),
                    2,
                )

    def test_invalid_display_mode_fails_before_launch(self):
        modes: tuple[object, ...] = (None, "", 42, [])
        for mode in modes:
            with self.subTest(mode=mode):
                self.data["model_list"][0]["model_info"]["mode"] = mode
                self.write_config()
                with self.assertRaises(SystemExit):
                    self.run_command("--group", "rag", "--start")
                self.start.assert_not_called()
                self.start_litellm.assert_not_called()
                self.assertIn("model_info.mode", self.output.getvalue())

    def test_start_log_hints_are_suppressed_for_dry_runs(self):
        self.data["model_groups"]["stack"] = ["first", "litellm"]
        self.data["model_groups"]["proxy"] = ["litellm"]
        self.write_config()
        selections: list[tuple[str, ...]] = [
            ("first",),
            ("--group", "rag"),
            ("--group", "stack"),
            ("--group", "proxy"),
            ("first", "litellm"),
        ]
        for selection in selections:
            with self.subTest(selection=selection):
                self.output.seek(0)
                self.output.truncate()
                self.run_command(*selection, "--start", "--dry-run")
                self.assertNotIn("--stream-log", self.output.getvalue())

    def test_single_model_streaming_has_no_additional_log_hint(self):
        with patch.object(
            self.stack, "_docker_container_state", return_value="running"
        ):
            with patch.object(self.stack, "show_container_logs") as logs:
                self.run_command("first", "--start", "--stream-log")
        logs.assert_called_once()
        self.assertNotIn("add --stream-log", self.output.getvalue())

    def test_single_model_startup_logs_opt_in(self):
        self.run_command("first", "--start", "--startup-logs")
        self.monitor.assert_called_once()



















    def test_single_model_explicit_timeout_enables_monitoring(self):
        self.run_command("first", "--start", "--startup-timeout", "12")
        self.assertEqual(self.monitor.call_args.kwargs["timeout"], 12)

    def test_unknown_group_has_no_side_effects(self):
        for name in ("missing", ""):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.run_command("--group", name, "--start")
        self.start.assert_not_called()

    def test_recreate_without_start_explains_requirement(self):
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag", "--recreate")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("--recreate requires --start", self.output.getvalue())
        self.assertIn("--start --recreate", self.output.getvalue())
        self.start.assert_not_called()
        self.monitor.assert_not_called()

    def test_group_without_action_explains_recreation(self):
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Select exactly one batch action", self.output.getvalue())
        self.assertIn("--start --recreate", self.output.getvalue())
        self.start.assert_not_called()

    def test_litellm_dry_run_shows_required_container_settings(self):
        with redirect_stdout(self.output):
            app.LLMStack.start_litellm(self.stack, dry_run=True)
        text = self.output.getvalue()
        self.assertIn("LiteLLM required container settings:", text)
        self.assertIn("network: none", text)
        self.assertIn("all capabilities dropped", text)
        self.assertIn("Dry run only", text)

    def test_docker_launch_is_synchronous_and_reports_failure(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        with patch.object(
            self.stack.preflight_checks, "check_gpu_memory"
        ) as vram_check:
            with patch.object(self.stack.preflight_checks, "check_nvidia_driver"):
                with patch.object(runtime_deps, "run_command") as run:
                    run.return_value = subprocess.CompletedProcess(
                        ["docker"],
                        125,
                        "",
                        "Docker launch rejected",
                    )
                    with (
                        redirect_stdout(self.output),
                        self.assertRaises(SystemExit) as error,
                    ):
                        # Call the real method, bypassing the fixture's launch mock.
                        app.LLMStack.start_vllm(self.stack, model, options)
        self.assertEqual(error.exception.code, 125)
        self.assertIn("Docker launch rejected", self.output.getvalue())
        vram_check.assert_called_once_with(["model_a"], 0.3, dry_run=False)

    def test_dry_run_performs_vram_preflight(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        with patch.object(
            self.stack.preflight_checks, "check_gpu_memory"
        ) as vram_check:
            with (
                patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
                redirect_stdout(self.output),
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
        vram_check.assert_called_once_with(["model_a"], 0.3, dry_run=True)

    def test_security_warnings_follow_new_and_reused_container_settings(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        for state, configured, actual, expected, inactive in (
            (None, (True, True), (False, False), (True, True), None),
            (None, (False, False), (True, True), (False, False), None),
            ("exited", (False, False), (True, True), (True, True), None),
            ("running", (True, True), (True, True), (True, True), None),
            (
                "running",
                (True, True),
                (False, False),
                (True, True),
                "privileged, trust_remote_code",
            ),
            ("exited", (True, False), (False, False), (True, False), "privileged"),
            (
                "exited",
                (False, True),
                (True, False),
                (True, True),
                "trust_remote_code",
            ),
        ):
            with self.subTest(state=state, configured=configured, actual=actual):
                model.model_info.update(
                    privileged=configured[0], trust_remote_code=configured[1]
                )
                output = io.StringIO()
                with (
                    patch.object(
                        self.stack, "_docker_container_state", return_value=state
                    ),
                    patch.object(
                        self.stack, "_docker_security_settings", return_value=actual
                    ),
                    patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
                    redirect_stdout(output),
                ):
                    app.LLMStack.start_vllm(self.stack, model, options)
                self.assertEqual(
                    "uses Docker --privileged" in output.getvalue(), expected[0]
                )
                self.assertEqual(
                    "enables trust_remote_code" in output.getvalue(), expected[1]
                )
                if inactive is None:
                    self.assertNotIn("NOTE: Existing container", output.getvalue())
                else:
                    text = output.getvalue()
                    self.assertIn(f"still disabled in it: {inactive}.", text)
                    if "privileged" in inactive:
                        self.assertIn("Privileged mode is prohibited by socket isolation", text)
                    if "trust_remote_code" in inactive:
                        self.assertIn("Recreating with trust_remote_code enabled introduces", text)
                    self.assertLess(
                        text.index("*** Assess the risks ***"),
                        text.index("NOTE: Existing container"),
                    )
                    self.assertIn("(configuration)", text)

    def test_security_recommends_recreation_for_retained_enabled_flags(self):
        model = self.stack.models["model_a"]
        for configured, actual, retained in (
            ((False, False), (True, False), "privileged"),
            ((False, False), (False, True), "trust_remote_code"),
            ((False, False), (True, True), "privileged, trust_remote_code"),
            ((True, False), (True, True), "trust_remote_code"),
            ((False, True), (True, False), "privileged"),
            ((True, True), (True, True), None),
            ((False, False), (False, False), None),
        ):
            model.model_info.update(
                privileged=configured[0], trust_remote_code=configured[1]
            )
            with (
                self.subTest(configured=configured, actual=actual),
                patch.object(
                    self.stack, "_docker_security_settings", return_value=actual
                ),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.stack._warn_model_security_settings(
                    model, "vllm-model_a-8101", reuse=True
                )
            text = output.getvalue()
            if retained is None:
                self.assertNotIn("RECOMMENDATION:", text)
            else:
                self.assertIn(f"disabled in configuration: {retained}.", text)
                self.assertIn(
                    "Recreate it with the current configuration to disable "
                    "these capabilities.",
                    text,
                )
                self.assertIn(
                    "Recreation removes container-local data; "
                    "mounted model files are retained.",
                    text,
                )
                self.assertLess(
                    text.index("*** Assess the risks ***"),
                    text.index("RECOMMENDATION:"),
                )
                if configured == (False, True) and actual == (True, False):
                    self.assertIn("still disabled in it: trust_remote_code.", text)

    def test_required_setting_blocks_untrusted_start_and_allows_explicit_opt_in(self):
        model = self.stack.models["model_a"]
        model.model_info.update(
            trust_remote_code=False,
            required_settings={
                "trust_remote_code": {
                    "value": True,
                }
            },
        )
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        with (
            redirect_stdout(self.output),
            self.assertRaises(SystemExit) as error,
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertEqual(error.exception.code, 1)
        self.assertIn(
            "model_info.trust_remote_code must be true", self.output.getvalue()
        )
        self.assertIn("Review the model code", self.output.getvalue())
        self.stack._build_vllm_command.assert_called_once()

        model.model_info["trust_remote_code"] = True
        self.output.seek(0)
        self.output.truncate(0)
        with (
            patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
            redirect_stdout(self.output),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertIn("enables trust_remote_code", self.output.getvalue())
        self.assertNotIn("ERROR:", self.output.getvalue())

    def test_batch_checks_requirements_only_for_selected_models(self):
        self.data["model_groups"]["only_second"] = ["model_b"]
        self.data["model_list"][0]["model_info"]["required_settings"] = {
            "trust_remote_code": {
                "value": True,
                "message": "Review the model code before enabling remote code.",
            }
        }
        self.write_config()

        self.run_command("--group", "only_second", "--start", "--dry-run")
        self.start.assert_called_once()

        self.start.reset_mock()
        self.output.seek(0)
        self.output.truncate(0)
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag", "--start", "--dry-run")
        self.assertEqual(error.exception.code, 1)
        self.assertIn(
            "model_info.trust_remote_code must be true", self.output.getvalue()
        )
        self.start.assert_not_called()

    def test_reuse_blocks_critical_setting_mismatches(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        for state, configured, actual, required in (
            ("exited", False, True, None),
            ("running", False, True, None),
            ("exited", False, True, True),
            ("running", True, False, None),
            ("exited", True, False, True),
            ("exited", None, True, False),
        ):
            with self.subTest(
                state=state, configured=configured, actual=actual, required=required
            ):
                model.model_info.pop("trust_remote_code", None)
                model.model_info.pop("required_settings", None)
                if configured is not None:
                    model.model_info["trust_remote_code"] = configured
                if required is not None:
                    model.model_info["required_settings"] = {
                        "trust_remote_code": {
                            "value": required,
                            "message": "Review remote code.",
                        }
                    }
                command = ["python3", "-m", "vllm.entrypoints.openai.api_server"]
                if actual:
                    command.append("--trust-remote-code")
                docker_data: dict[str, Any] = {
                    "HostConfig": {},
                    "Config": {"Cmd": command},
                }
                output = io.StringIO()
                with (
                    patch.object(
                        self.stack, "_docker_container_state", return_value=state
                    ),
                    patch.object(
                        self.stack,
                        "_docker_security_settings",
                        return_value=(False, actual),
                    ),
                    patch.object(
                        self.stack,
                        "_compare_reused_model_settings",
                        side_effect=partial(
                            app.LLMStack._compare_reused_model_settings, self.stack
                        ),
                    ),
                    patch.object(runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess(
                            [], 0, json.dumps(docker_data), ""
                        ),
                    ),
                    patch.object(self.stack, "_docker_start_container") as start,
                    patch.object(self.stack, "_docker_stop_container") as stop,
                    redirect_stdout(output),
                    self.assertRaises(SystemExit) as error,
                ):
                    app.LLMStack.start_vllm(self.stack, model, options)
                self.assertEqual(error.exception.code, 1)
                self.assertRegex(
                    output.getvalue(),
                    rf"trust_remote_code\s+{configured if configured is not None else 'not configured'}\s+{actual}",
                )
                self.assertIn("ERROR: Cannot reuse container", output.getvalue())
                if actual and not configured:
                    text = output.getvalue()
                    self.assertIn("disabled in configuration: trust_remote_code.", text)
                    self.assertLess(
                        text.index("RECOMMENDATION:"),
                        text.index("Model settings differ"),
                    )
                if configured is True and not actual:
                    text = output.getvalue()
                    self.assertIn("enables trust_remote_code", text)
                    self.assertIn("still disabled in it: trust_remote_code.", text)
                    self.assertLess(
                        text.index("*** Assess the risks ***"),
                        text.index("NOTE: Existing container"),
                    )
                    self.assertLess(
                        text.index("NOTE: Existing container"),
                        text.index("Model settings differ"),
                    )
                self.assertIn(
                    "\nReview the configuration.\n"
                    "*** Assess the risks and recreate the container if appropriate. ***\n",
                    output.getvalue(),
                )
                start.assert_not_called()
                stop.assert_not_called()

    def _model_docker_inspection(self, model: runtime_deps.ModelDeployment) -> dict[str, Any]:
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / model.model_info["model_dir"], None,
            self.stack._resolve_runtime_settings(model),
        )
        labels = [
            command[index + 1]
            for index, value in enumerate(command[:-1])
            if value == "--label"
        ]
        label_name = "org.harinezumigel.llm-stack.vllm-runtime-settings"
        self.assertTrue(any(label.startswith(label_name + "=") for label in labels))
        image_index = command.index("--entrypoint") + 2
        environment = [
            command[index + 1]
            for index, value in enumerate(command[:image_index - 1])
            if value == "-e"
        ]
        ipc = next(item.split("=", 1)[1] for item in command if item.startswith("--ipc="))
        return {
            "HostConfig": {"Privileged": False, "IpcMode": ipc},
            "Config": {
                "Image": command[image_index],
                "Env": environment,
                "Cmd": command[image_index + 1:],
                "Labels": dict(label.split("=", 1) for label in labels),
            },
        }

    def _runtime_labels(self, model: runtime_deps.ModelDeployment) -> dict[str, str]:
        return {
            hls_stack_docker.VLLM_RUNTIME_SETTINGS_LABEL:
                hls_stack_docker.model_runtime_settings_label(model, self.stack.config)
        }

    def test_vllm_settings_changes_and_recreation(self):
        original = self.stack.models["model_a"]
        cases = {
            "model_dir": ("model_a", "model_b"),
            "context_length": (1024, 2048),
            "gpu_memory_utilization": (0.3, 0.6),
            "max_num_seqs": (1, 2),
            "dtype": ("auto", "float16"),
            "docker_image": ("vllm/first", "vllm/second"),
            "ipc": ("private", "none"),
            "engine_ready_timeout_s": (100, 200),
            "use_rust_frontend": (False, True),
            "tensor_parallel_size": (1, 2),
            "max_model_len": (1024, 2048),
            "max_num_batched_tokens": (1024, 2048),
            "attention_backend": ("flashinfer", "xformers"),
            "attention_config": ({"option": 1}, {"option": 2}),
            "compilation_config": ({"option": 1}, {"option": 2}),
            "structured_outputs_config": ({"option": 1}, {"option": 2}),
            "generation_config": ("vllm", "auto"),
            "override_generation_config": ({"temperature": 0.2}, {"temperature": 0.3}),
            "quantization": ("awq", "gptq"),
            "load_format": ("auto", "safetensors"),
            "kv_cache_dtype": ("auto", "fp8"),
            "tool_call_parser": ("first", "second"),
            "reasoning_parser": ("first", "second"),
            "reasoning_config": ({"reasoning_start_str": "a"}, {"reasoning_start_str": "b"}),
            "speculative_config": ({"method": "ngram", "num_speculative_tokens": 2},
                                   {"method": "ngram", "num_speculative_tokens": 3}),
            "disable_flashinfer_autotune": (False, True),
            "enforce_eager": (False, True),
            "trust_remote_code": (False, True),
            "enable_prefix_caching": (False, True),
            "enable_auto_tool_choice": (False, True),
            "enable_chunked_prefill": (False, True),
        }
        required = {"model_dir", "context_length", "gpu_memory_utilization"}
        self.assertEqual(
            set(cases), (hls_stack_docker.MODEL_RUNTIME_FIELDS - {"privileged"}) | {"docker_image"}
        )

        def model_with(key: str, value: Any) -> runtime_deps.ModelDeployment:
            info = dict(original.model_info)
            if value is None:
                info.pop(key, None)
            else:
                info[key] = value
            return replace(
                original, model_info=info,
                context_length=info["context_length"],
                gpu_memory_utilization=info["gpu_memory_utilization"],
                max_num_seqs=info.get("max_num_seqs"),
                dtype=info.get("dtype", "auto"),
            )

        def compare(model: runtime_deps.ModelDeployment, data: dict[str, Any]) -> str:
            with (
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                redirect_stdout(io.StringIO()) as output,
            ):
                app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
            return output.getvalue()

        for key, (first, second) in cases.items():
            transitions = [(first, second)]
            if key not in required:
                transitions.extend([(None, first), (first, None)])
            for old, new in transitions:
                with self.subTest(key=key, old=old, new=new):
                    old_model = model_with(key, old)
                    new_model = model_with(key, new)
                    old_data = self._model_docker_inspection(old_model)
                    new_data = self._model_docker_inspection(new_model)
                    with self.assertRaisesRegex(RuntimeError, key):
                        compare(new_model, old_data)
                    self.assertIn("No differences detected", compare(new_model, new_data))

            with self.subTest(key=key, altered_docker_config=True):
                old_model = model_with(key, first)
                old_data = self._model_docker_inspection(old_model)
                altered = self._model_docker_inspection(model_with(key, second))
                altered["Config"]["Labels"] = old_data["Config"]["Labels"]
                with self.assertRaisesRegex(RuntimeError, key):
                    compare(old_model, altered)

    def test_reuse_rejects_runtime_changes(self):
        original = self.stack.models["model_a"]
        cases = (
            ("gpu_memory_utilization", 0.3, 0.6, "0.6", "0.3"),
            ("privileged", None, False, "False", "not configured"),
            ("privileged", None, True, "True", "not configured"),
            ("privileged", False, None, "not configured", "False"),
            ("privileged", False, True, "True", "False"),
            ("trust_remote_code", False, True, "True", "False"),
            ("dtype", None, "auto", "auto", "not configured"),
            ("quantization", None, "awq", "awq", "not configured"),
            ("quantization", "awq", None, "not configured", "awq"),
        )
        for key, old, new, expected_config, expected_container in cases:
            for state in ("exited", "running"):
                with self.subTest(key=key, old=old, new=new, state=state):
                    old_info = dict(original.model_info)
                    if old is None:
                        old_info.pop(key, None)
                    else:
                        old_info[key] = old
                    old_model = replace(original, model_info=old_info)
                    data = self._model_docker_inspection(old_model)
                    new_info = dict(old_info)
                    if new is None:
                        new_info.pop(key, None)
                    else:
                        new_info[key] = new
                    model = replace(
                        original,
                        model_info=new_info,
                        gpu_memory_utilization=(
                            new if key == "gpu_memory_utilization"
                            else original.gpu_memory_utilization
                        ),
                    )
                    options = app.StartOptions(
                        port=None, runtime=self.stack._resolve_runtime_settings(model),
                        dry_run=True, reuse_existing=True, recreate=False,
                    )
                    output = io.StringIO()
                    with (
                        patch.object(self.stack, "_docker_container_state", return_value=state),
                        patch.object(
                            self.stack, "_compare_reused_model_settings",
                            side_effect=partial(app.LLMStack._compare_reused_model_settings, self.stack),
                        ),
                        patch.object(
                            self.stack, "_build_vllm_command",
                            side_effect=partial(app.LLMStack._build_vllm_command, self.stack),
                        ),
                        patch.object(
                            runtime_deps, "run_command",
                            return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                        ),
                        patch.object(self.stack, "_docker_start_container") as start,
                        patch.object(self.stack, "_docker_stop_container") as stop,
                        redirect_stdout(output),
                        self.assertRaises(SystemExit),
                    ):
                        app.LLMStack.start_vllm(self.stack, model, options)
                    self.assertRegex(
                        output.getvalue(),
                        rf"{key}\s+{expected_config}\s+{expected_container}",
                    )
                    self.assertIn("--start --recreate", output.getvalue())
                    if key == "privileged" and old is None:
                        self.assertIn("not configured (Docker: False)", output.getvalue())
                    start.assert_not_called()
                    stop.assert_not_called()

    def test_recreated_runtime_configuration_can_be_reused(self):
        original = self.stack.models["model_a"]
        model = replace(
            original,
            model_info={**original.model_info, "gpu_memory_utilization": 0.6, "privileged": False},
            gpu_memory_utilization=0.6,
        )
        data = self._model_docker_inspection(model)
        self.assertNotIn("sk-test-secret", json.dumps(data["Config"]["Labels"]))
        model.model_info["description"] = "Changed descriptive metadata"
        options = app.StartOptions(
            port=None, runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True, reuse_existing=True, recreate=False,
        )
        for state in ("exited", "running"):
            with (
                self.subTest(state=state),
                patch.object(self.stack, "_docker_container_state", return_value=state),
                patch.object(
                    self.stack, "_compare_reused_model_settings",
                    side_effect=partial(app.LLMStack._compare_reused_model_settings, self.stack),
                ),
                patch.object(
                    self.stack, "_build_vllm_command",
                    side_effect=partial(app.LLMStack._build_vllm_command, self.stack),
                ),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                patch.object(self.stack, "_docker_start_container") as start,
                patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
                redirect_stdout(io.StringIO()) as output,
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
            self.assertIn("No differences detected", output.getvalue())
            self.assertEqual(start.call_count, state == "exited")

    def test_reuse_blocks_missing_or_invalid_runtime_record(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=None, runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True, reuse_existing=True, recreate=False,
        )
        for label in (None, "not-json", "{}"):
            data = self._model_docker_inspection(model)
            label_name = "org.harinezumigel.llm-stack.vllm-runtime-settings"
            if label is None:
                del data["Config"]["Labels"][label_name]
            else:
                data["Config"]["Labels"][label_name] = label
            with (
                self.subTest(label=label),
                patch.object(self.stack, "_docker_container_state", return_value="exited"),
                patch.object(
                    self.stack, "_compare_reused_model_settings",
                    side_effect=partial(app.LLMStack._compare_reused_model_settings, self.stack),
                ),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                patch.object(self.stack, "_docker_start_container") as start,
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit),
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
            self.assertIn("runtime settings record (missing or invalid)", output.getvalue())
            self.assertIn("--start --recreate", output.getvalue())
            start.assert_not_called()

    def test_all_example_models_match_their_recreated_runtime_configuration(self):
        self.config_path.write_text(
            (Path(__file__).resolve().parent.parent / "config/config.yaml.example").read_text()
        )
        self.stack.load_models()
        for model in self.stack.models.values():
            with self.subTest(model=model.name):
                data = self._model_docker_inspection(model)
                with (
                    patch.object(
                        runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                    ),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
                self.assertIn("No differences detected", output.getvalue())

    def test_recreated_optional_runtime_settings_do_not_loop(self):
        original = self.stack.models["model_a"]
        cases: tuple[tuple[str, Any], ...] = (
            ("ipc", "none"),
            ("engine_ready_timeout_s", 300),
            ("use_rust_frontend", True),
            ("enable_chunked_prefill", False),
            ("enable_prefix_caching", True),
            ("enforce_eager", True),
            ("trust_remote_code", True),
            ("max_model_len", "auto"),
            ("attention_config", {}),
            ("attention_config", "{}"),
            ("compilation_config", "{}"),
            ("structured_outputs_config", "{}"),
            ("speculative_config", "{}"),
            ("reasoning_config", "{}"),
            ("reasoning_config", '{"reasoning_parser":"qwen4"}'),
            ("override_generation_config", {}),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                model = replace(original, model_info={**original.model_info, key: value})
                data = self._model_docker_inspection(model)
                with (
                    patch.object(
                        runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                    ),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
                self.assertIn("No differences detected", output.getvalue())

    def test_privileged_configuration_cannot_recreate_container(self):
        original = self.stack.models["model_a"]
        model = replace(original, model_info={**original.model_info, "privileged": True})
        options = app.StartOptions(
            port=None, runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False, reuse_existing=True, recreate=True,
        )
        with (
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(
                self.stack, "_build_vllm_command",
                side_effect=partial(app.LLMStack._build_vllm_command, self.stack),
            ),
            patch.object(self.stack, "_docker_remove_container") as remove,
            patch.object(self.stack, "_docker_start_container") as start,
            redirect_stdout(io.StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertIn("privileged containers cannot use socket isolation", output.getvalue())
        remove.assert_not_called()
        start.assert_not_called()

    def test_batch_checks_all_reused_models_before_starting_any(self):
        old_model = self.stack.models["model_a"]
        data = self._model_docker_inspection(old_model)
        changed = replace(
            old_model,
            model_info={**old_model.model_info, "gpu_memory_utilization": 0.6},
            gpu_memory_utilization=0.6,
        )
        args = self.args("first", "second", "--start", "--dry-run")
        with (
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(
                self.stack, "_compare_reused_model_settings",
                side_effect=partial(app.LLMStack._compare_reused_model_settings, self.stack),
            ),
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
            ),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(RuntimeError, "gpu_memory_utilization"),
        ):
            self.stack._batch_start_plan(args, [changed, self.stack.models["model_b"]])
        self.assertIn("--start --recreate", output.getvalue())
        self.start.assert_not_called()

    def test_security_differences_are_red_and_listed_with_other_changes(self):
        original = self.stack.models["model_a"]
        old = replace(
            original, model_info={**original.model_info, "privileged": False, "trust_remote_code": False}
        )
        data = self._model_docker_inspection(old)
        changed = replace(
            original,
            model_info={
                **old.model_info, "privileged": True, "trust_remote_code": True,
                "gpu_memory_utilization": 0.6,
            },
            gpu_memory_utilization=0.6,
        )
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(output, "isatty", return_value=True),
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
            ),
            redirect_stdout(output),
            self.assertRaises(RuntimeError),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, changed, "example")
        text = output.getvalue()
        self.assertIn("\033[31m  privileged", text)
        self.assertIn("\033[31m  trust_remote_code", text)
        self.assertRegex(text, r"gpu_memory_utilization\s+0\.6\s+0\.3")
        self.assertIn("Review the configuration", text)
        self.assertIn("disable it before recreating", text)
        self.assertIn("--start --recreate", text)
        self.assertNotIn("sk-test-secret", text)

    def test_reuse_rejects_unconfigured_container_runtime_flags(self):
        model = self.stack.models["model_a"]
        for flag, value, setting in (
            ("--trust-remote-code", None, "trust_remote_code"),
            ("--quantization", "awq", "quantization"),
        ):
            data = self._model_docker_inspection(model)
            data["Config"]["Cmd"].append(flag)
            if value is not None:
                data["Config"]["Cmd"].append(value)
            with (
                self.subTest(flag=flag),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                redirect_stdout(io.StringIO()) as output,
                self.assertRaisesRegex(RuntimeError, setting),
            ):
                app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
            self.assertRegex(output.getvalue(), rf"{setting}\s+not configured\s+")

    def test_reuse_rejects_changed_container_model_path_or_served_name(self):
        model = self.stack.models["model_a"]
        for flag, replacement, setting in (
            ("--model", "/unexpected/model_a", "model_dir"),
            ("--served-model-name", "different-name", "served_model_name"),
        ):
            data = self._model_docker_inspection(model)
            command = data["Config"]["Cmd"]
            command[command.index(flag) + 1] = replacement
            with (
                self.subTest(flag=flag),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                redirect_stdout(io.StringIO()) as output,
                self.assertRaisesRegex(RuntimeError, setting),
            ):
                app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
            self.assertIn(replacement, output.getvalue())

    def test_structured_runtime_differences_show_values_and_hide_keys(self):
        original = self.stack.models["model_a"]
        old = replace(
            original,
            model_info={
                **original.model_info,
                "override_generation_config": {
                    "temperature": 0.2,
                    "top_p": 0.7,
                    "nested": {"api_key": "old-private-key"},
                    "note": "sk-test-secret",
                },
            },
        )
        data = self._model_docker_inspection(old)
        changed = replace(
            original,
            model_info={
                **original.model_info,
                "override_generation_config": {
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "nested": {"api_key": "new-private-key"},
                    "note": "sk-test-secret",
                },
            },
        )
        with (
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
            ),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(RuntimeError, "override_generation_config"),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, changed, "example")
        text = output.getvalue()
        self.assertIn('"temperature":0.8', text)
        self.assertIn('"temperature":0.2', text)
        self.assertIn('"top_p":0.9', text)
        self.assertIn('"top_p":0.7', text)
        self.assertNotIn("old-private-key", text)
        self.assertNotIn("new-private-key", text)
        self.assertNotIn("sk-test-secret", text)
        self.assertIn("<not displayed>", text)

    def test_backend_api_key_difference_is_listed_without_key_values(self):
        original = self.stack.models["model_a"]
        old = replace(original, api_key="old-private-key")
        changed = replace(original, api_key="new-private-key")
        data = self._model_docker_inspection(old)
        with (
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
            ),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(RuntimeError, "backend_api_key"),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, changed, "example")
        text = output.getvalue()
        self.assertRegex(text, r"backend_api_key\s+<not displayed>\s+<not displayed>")
        self.assertNotIn("old-private-key", text)
        self.assertNotIn("new-private-key", text)

    def test_nested_api_key_difference_is_listed_without_key_values(self):
        original = self.stack.models["model_a"]
        old = replace(
            original,
            model_info={
                **original.model_info,
                "override_generation_config": {
                    "nested": {"api_key": "old-private-key"},
                    "plugins": [{"service_api_key": "old-service-key"}],
                },
            },
        )
        changed = replace(
            original,
            model_info={
                **original.model_info,
                "override_generation_config": {
                    "nested": {"api_key": "new-private-key"},
                    "plugins": [{"service_api_key": "new-service-key"}],
                },
            },
        )
        data = self._model_docker_inspection(old)
        with (
            patch.object(
                runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
            ),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(RuntimeError, "override_generation_config"),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, changed, "example")
        text = output.getvalue()
        self.assertRegex(
            text,
            r"override_generation_config\.nested\.api_key\s+<not displayed>\s+<not displayed>",
        )
        self.assertRegex(
            text,
            r"override_generation_config\.plugins\[0\]\.service_api_key\s+"
            r"<not displayed>\s+<not displayed>",
        )
        self.assertNotIn("old-private-key", text)
        self.assertNotIn("new-private-key", text)
        self.assertNotIn("old-service-key", text)
        self.assertNotIn("new-service-key", text)

    def test_added_and_removed_structured_settings_show_inspected_values(self):
        original = self.stack.models["model_a"]
        base_info = dict(original.model_info)
        base_info.pop("override_generation_config", None)
        plain = replace(original, model_info=base_info)
        structured = replace(
            original,
            model_info={
                **base_info,
                "override_generation_config": {
                    "temperature": 0.3,
                    "provider": {"api_key": "private-key"},
                },
            },
        )
        for old, changed in ((plain, structured), (structured, plain)):
            with self.subTest(added=changed is structured):
                data = self._model_docker_inspection(old)
                self.assertNotIn("private-key", json.dumps(data["Config"]["Labels"]))
                with (
                    patch.object(
                        runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                    ),
                    redirect_stdout(io.StringIO()) as output,
                    self.assertRaisesRegex(RuntimeError, "override_generation_config"),
                ):
                    app.LLMStack._compare_reused_model_settings(self.stack, changed, "example")
                text = output.getvalue()
                self.assertIn('"temperature":0.3', text)
                self.assertIn('"api_key":"<not displayed>"', text)
                self.assertIn("not configured", text)
                self.assertNotIn("private-key", text)

    def test_privileged_mismatch_blocks_reuse(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        for state, configured, actual in (
            ("exited", True, False),
            ("running", True, False),
            ("exited", False, True),
            ("running", False, True),
        ):
            model.model_info["privileged"] = configured
            docker_data = {
                "HostConfig": {"Privileged": actual},
                "Config": {"Cmd": ["python3", "-m", "vllm.entrypoints.openai.api_server"]},
            }
            with (
                self.subTest(state=state, configured=configured, actual=actual),
                patch.object(self.stack, "_docker_container_state", return_value=state),
                patch.object(
                    self.stack,
                    "_docker_security_settings",
                    return_value=(actual, False),
                ),
                patch.object(
                    self.stack,
                    "_compare_reused_model_settings",
                    side_effect=partial(
                        app.LLMStack._compare_reused_model_settings, self.stack
                    ),
                ),
                patch.object(runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess(
                        [], 0, json.dumps(docker_data), ""
                    ),
                ),
                patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
                patch.object(
                    self.stack.preflight_checks, "check_image_update", return_value=None
                ),
                patch.object(self.stack, "_docker_start_container") as start,
                patch.object(self.stack, "_docker_stop_container") as stop,
                patch.object(self.stack, "_docker_remove_container") as remove,
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit) as error,
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
            self.assertEqual(error.exception.code, 1)
            text = output.getvalue()
            self.assertRegex(text, rf"privileged\s+{configured}\s+{actual}")
            self.assertIn("ERROR: Cannot reuse container", text)
            self.assertIn("uses Docker --privileged", text)
            start.assert_not_called()
            stop.assert_not_called()
            remove.assert_not_called()

    def test_privileged_reuse_requires_verifiable_settings(self):
        model = self.stack.models["model_a"]
        model.model_info["privileged"] = False
        for result in (
            subprocess.CompletedProcess([], 1, "", "inspection failed"),
            subprocess.CompletedProcess(
                [],
                0,
                json.dumps(
                    {
                        "HostConfig": {},
                        "Config": {"Cmd": ["python3", "-m", "vllm.entrypoints.openai.api_server"]},
                    }
                ),
                "",
            ),
        ):
            with (
                self.subTest(result=result),
                patch.object(runtime_deps, "run_command", return_value=result),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(
                    RuntimeError, "privileged|Reuse is blocked"
                ),
            ):
                app.LLMStack._compare_reused_model_settings(
                    self.stack, model, "vllm-model_a-8101"
                )

    def test_batch_warns_about_enabled_settings_before_unmet_requirements(self):
        info = self.data["model_list"][0]["model_info"]
        info.update(
            privileged=True,
            trust_remote_code=True,
            required_settings={"trust_remote_code": {"value": False}},
        )
        self.write_config()
        with self.assertRaises(SystemExit) as error:
            self.run_command("--group", "rag", "--start", "--dry-run")
        self.assertEqual(error.exception.code, 1)
        text = self.output.getvalue()
        self.assertIn("uses Docker --privileged", text)
        self.assertIn("enables trust_remote_code", text)
        self.assertLess(text.index("*** Assess the risks ***"), text.index("ERROR:"))
        self.start.assert_not_called()

    def test_reuse_failure_risk_advice_is_bright_red(self):
        model = self.stack.models["model_a"]
        model.model_info["trust_remote_code"] = False
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        output = io.StringIO()
        with (
            patch.dict(
                os.environ,
                {"TERM": "xterm", "HLS_FAILURE_COLOR": "magenta"},
                clear=True,
            ),
            patch.object(output, "isatty", return_value=True),
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(
                self.stack,
                "_compare_reused_model_settings",
                side_effect=partial(
                    app.LLMStack._compare_reused_model_settings, self.stack
                ),
            ),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [],
                    0,
                    json.dumps(
                        {
                            "HostConfig": {},
                            "Config": {
                                "Cmd": ["python3", "-m", "vllm.entrypoints.openai.api_server", "--trust-remote-code"]
                            },
                        }
                    ),
                    "",
                ),
            ),
            redirect_stdout(output),
            self.assertRaises(SystemExit),
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertRegex(output.getvalue(), r"trust_remote_code\s+False\s+True")
        self.assertIn(
            "\n\033[0;91mReview the configuration.\033[0m\n\033[0;91m"
            "*** Assess the risks and recreate the container if appropriate. ***\033[0m\n",
            output.getvalue(),
        )

    def test_reuse_requires_verifiable_critical_settings(self):
        model = self.stack.models["model_a"]
        model.model_info["trust_remote_code"] = False
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        for result in (
            subprocess.CompletedProcess([], 1, "", "inspection failed"),
            subprocess.CompletedProcess(
                [],
                0,
                json.dumps(
                    {
                        "HostConfig": {},
                        "Config": {
                            "Cmd": [
                                "python3", "-m", "vllm.entrypoints.openai.api_server",
                                "--trust-remote-code",
                                "--trust-remote-code",
                            ]
                        },
                    }
                ),
                "",
            ),
        ):
            with (
                self.subTest(result=result),
                patch.object(
                    self.stack, "_docker_container_state", return_value="exited"
                ),
                patch.object(
                    self.stack,
                    "_compare_reused_model_settings",
                    side_effect=partial(
                        app.LLMStack._compare_reused_model_settings, self.stack
                    ),
                ),
                patch.object(runtime_deps, "run_command", return_value=result),
                patch.object(self.stack, "_docker_start_container") as start,
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit),
            ):
                app.LLMStack.start_vllm(self.stack, model, options)
            self.assertIn("ERROR:", output.getvalue())
            start.assert_not_called()

    def test_reuse_allows_matching_required_setting(self):
        model = self.stack.models["model_a"]
        model.model_info.update(
            privileged=False,
            trust_remote_code=True,
            required_settings={
                "trust_remote_code": {
                    "value": True,
                    "message": "Review remote code.",
                }
            },
        )
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=False,
        )
        docker_data = self._model_docker_inspection(model)
        with (
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(
                self.stack,
                "_compare_reused_model_settings",
                side_effect=partial(
                    app.LLMStack._compare_reused_model_settings, self.stack
                ),
            ),
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(docker_data), ""
                ),
            ),
            patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
            patch.object(self.stack, "_docker_start_container") as start,
            redirect_stdout(io.StringIO()) as output,
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.assertNotIn("ERROR:", output.getvalue())
        start.assert_called_once()

    def test_explicit_recreation_does_not_reuse_critical_settings(self):
        model = self.stack.models["model_a"]
        model.model_info.update(
            privileged=True,
            trust_remote_code=True,
            required_settings={
                "trust_remote_code": {
                    "value": True,
                    "message": "Review remote code.",
                }
            },
        )
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=True,
            reuse_existing=True,
            recreate=True,
        )
        with (
            patch.object(self.stack, "_docker_container_state", return_value="exited"),
            patch.object(self.stack, "_docker_security_settings") as inspect_security,
            patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
            patch.object(self.stack, "_docker_remove_container") as remove,
            redirect_stdout(io.StringIO()) as output,
        ):
            app.LLMStack.start_vllm(self.stack, model, options)
        self.stack._compare_reused_model_settings.assert_not_called()
        inspect_security.assert_not_called()
        self.assertIn("enables trust_remote_code", output.getvalue())
        self.assertIn("uses Docker --privileged", output.getvalue())
        self.assertNotIn("NOTE: Existing container", output.getvalue())
        self.assertNotIn("RECOMMENDATION:", output.getvalue())
        remove.assert_called_once()

    def test_reused_container_security_inspection_and_failure(self):
        for output, expected in (
            ('true ["python3","-m","vllm.entrypoints.openai.api_server","--trust-remote-code"]', (True, True)),
            ('false ["python3","-u","-m","vllm.entrypoints.openai.api_server"]', (False, False)),
            ('true ["/usr/local/bin/vllm-rs","serve","/models/test","--trust-remote-code"]', (True, True)),
        ):
            with (
                self.subTest(output=output),
                patch.object(runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, output, ""),
                ),
            ):
                self.assertEqual(
                    app.LLMStack._docker_security_settings(self.stack, "example"),
                    expected,
                )
        for command in (
            ["echo", "vllm.entrypoints.openai.api_server"],
            ["echo", "vllm-rs", "not-serve"],
        ):
            with (
                self.subTest(command=command),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess(
                        [], 0, f"false {json.dumps(command)}", ""
                    ),
                ),
                self.assertRaisesRegex(RuntimeError, "Cannot determine security settings"),
            ):
                app.LLMStack._docker_security_settings(self.stack, "example")
        model = self.stack.models["model_a"]
        model.model_info.update(privileged=True, trust_remote_code=True)
        with (
            patch.object(
                self.stack,
                "_docker_security_settings",
                side_effect=RuntimeError("inspection failed"),
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.stack._warn_model_security_settings(model, "example", reuse=True)
        self.assertIn("Cannot determine security settings", output.getvalue())
        self.assertIn("uses Docker --privileged", output.getvalue())
        self.assertIn("enables trust_remote_code", output.getvalue())
        self.assertNotIn("NOTE: Existing container", output.getvalue())
        self.assertNotIn("RECOMMENDATION:", output.getvalue())

    def test_reused_model_settings_compare_docker_configuration(self):
        model = self.stack.models["model_a"]
        model.api_key = "private-api-key"
        model.model_info = {
            "privileged": False,
            "trust_remote_code": False,
            "model_dir": "model_a",
            "context_length": 1024,
            "gpu_memory_utilization": 0.3,
            "max_num_seqs": 2,
            "ipc": "host",
            "engine_ready_timeout_s": 300,
            "compilation_config": {"mode": 1},
            "alias": "first",
            "custom_metadata": "private-value",
        }
        docker_data: dict[str, Any] = {
            "HostConfig": {"Privileged": False, "IpcMode": "host"},
            "Config": {
                "Image": self.stack.config.vllm_docker_image,
                "Labels": self._runtime_labels(model),
                "Env": ["VLLM_ENGINE_READY_TIMEOUT_S=300"],
                "Cmd": [
                    "python3",
                    "-u",
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    "/models/model_a",
                    "--max-model-len",
                    "1024",
                    "--gpu-memory-utilization",
                    "0.30",
                    "--max-num-seqs",
                    "2",
                    "--compilation-config",
                    '{"mode": 1}',
                    "--api-key",
                    "private-api-key",
                    "--dtype",
                    "auto",
                    "--generation-config",
                    "vllm",
                    "--served-model-name",
                    model.name,
                ],
            },
        }
        for different in (False, True):
            docker_data["HostConfig"]["Privileged"] = different
            docker_data["Config"]["Cmd"][11] = "3" if different else "2"
            for no_color in (False, True):
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = ""
                output = io.StringIO()
                with (
                    self.subTest(different=different, no_color=no_color),
                    patch.dict(os.environ, environment, clear=True),
                    patch.object(output, "isatty", return_value=True),
                    patch.object(runtime_deps, "run_command",
                        return_value=subprocess.CompletedProcess(
                            [], 0, json.dumps(docker_data), ""
                        ),
                    ),
                    redirect_stdout(output),
                ):
                    if different:
                        with self.assertRaisesRegex(RuntimeError, "privileged"):
                            app.LLMStack._compare_reused_model_settings(
                                self.stack, model, "example"
                            )
                    else:
                        app.LLMStack._compare_reused_model_settings(
                            self.stack, model, "example"
                        )
                text = output.getvalue()
                warning = (
                    "WARNING: Container settings differ from config: "
                    "privileged, max_num_seqs"
                )
                self.assertEqual(warning in text, different)
                if different:
                    self.assertEqual("\033[33m" + warning in text, not no_color)
                self.assertNotIn("alias", text)
                self.assertNotIn("custom_metadata", text)
                self.assertNotIn("context_length", text)
                self.assertNotIn("compilation_config", text)
                if different:
                    self.assertIn("Setting", text)
                    self.assertIn("Config", text)
                    self.assertIn("Container", text)
                    self.assertRegex(text, r"privileged\s+False\s+True")
                    self.assertRegex(text, r"max_num_seqs\s+2\s+3")
                    self.assertNotIn("No differences detected", text)
                    self.assertIn(
                        "model_a --start --recreate", text
                    )
                    self.assertEqual("\033[31m  privileged" in text, not no_color)
                    self.assertNotIn("First set rebuild: true", text)
                else:
                    message = (
                        "No differences detected between configured settings and "
                        "Docker container configuration."
                    )
                    self.assertIn(message, text)
                    self.assertEqual("\033[32m" + message in text, not no_color)
                    self.assertNotIn("--start --recreate", text)
                self.assertNotIn("private-api-key", text)
                self.assertNotIn("private-value", text)

    def test_reused_model_settings_show_speculation_and_load_format_differences(self):
        model = self.stack.models["model_a"]
        model.name = "model with spaces"
        model.allow_rebuild = False
        model.model_info = {
            "load_format": "instanttensor",
            "speculative_config": {
                "method": "ngram",
                "num_speculative_tokens": 5,
            },
            "attention_config": {"secret": "private-config"},
        }
        docker_data: dict[str, Any] = {
            "HostConfig": {"Privileged": False},
            "Config": {
                "Image": self.stack.config.vllm_docker_image,
                "Labels": self._runtime_labels(model),
                "Cmd": [
                    "python3", "-m", "vllm.entrypoints.openai.api_server",
                    "--api-key", model.api_key,
                    "--dtype", "auto", "--generation-config", "vllm",
                    "--served-model-name", model.name,
                    "--speculative-config",
                    '{"method":"ngram","num_speculative_tokens":3}',
                    "--attention-config",
                    '{"secret":"private-container"}',
                ]
            },
        }
        output = io.StringIO()
        with (
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(docker_data), ""
                ),
            ),
            redirect_stdout(output),
            self.assertRaisesRegex(RuntimeError, "load_format"),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
        text = output.getvalue()
        self.assertRegex(text, r"load_format\s+instanttensor\s+not passed")
        self.assertRegex(
            text,
            r'speculative_config\s+{"method":"ngram","num_speculative_tokens":5}'
            r'\s+{"method":"ngram","num_speculative_tokens":3}',
        )
        self.assertRegex(
            text,
            r'attention_config\s+{"secret":"<not displayed>"}\s+'
            r'{"secret":"<not displayed>"}',
        )
        self.assertNotIn("private-config", text)
        self.assertNotIn("private-container", text)
        self.assertIn("First set rebuild: true at the model entry level", text)
        self.assertIn("'model with spaces' --start --recreate", text)

    def test_reused_model_settings_warn_when_a_comparison_is_unknown(self):
        model = self.stack.models["model_a"]
        model.model_info = {"load_format": "instanttensor", "alias": "first"}
        docker_data: dict[str, Any] = {
            "HostConfig": {"Privileged": False},
            "Config": {
                "Image": self.stack.config.vllm_docker_image,
                "Labels": self._runtime_labels(model),
                "Cmd": [
                    "python3", "-m", "vllm.entrypoints.openai.api_server",
                    "--api-key", model.api_key, "--dtype", "auto",
                    "--generation-config", "vllm",
                    "--served-model-name", model.name, "--load-format",
                ],
            },
        }
        output = io.StringIO()
        with (
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(docker_data), ""
                ),
            ),
            redirect_stdout(output),
            self.assertRaisesRegex(RuntimeError, "load_format"),
        ):
            app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
        self.assertIn(
            "WARNING: Cannot compare container settings: load_format", output.getvalue()
        )
        self.assertNotIn("alias", output.getvalue())
        self.assertNotIn("Setting", output.getvalue())
        self.assertNotIn("No differences detected", output.getvalue())

    def test_reused_reasoning_settings_include_separate_parser_without_exposing_json(self):
        model = self.stack.models["model_a"]
        model.model_info = {
            "reasoning_config": {"reasoning_parser": "qwen4", "private": "secret-value"}
        }
        command: list[str] = [
            "python3", "-m", "vllm.entrypoints.openai.api_server", "--reasoning-config", '{"private":"secret-value"}',
            "--reasoning-parser", "qwen4", "--api-key", model.api_key,
            "--dtype", "auto", "--generation-config", "vllm",
            "--served-model-name", model.name,
        ]
        for parser in ("qwen4", "other"):
            command[command.index("--reasoning-parser") + 1] = parser
            data: dict[str, Any] = {
                "HostConfig": {"Privileged": False},
                "Config": {
                    "Cmd": command,
                    "Image": self.stack.config.vllm_docker_image,
                    "Labels": self._runtime_labels(model),
                },
            }
            output = io.StringIO()
            with (
                self.subTest(parser=parser),
                patch.object(
                    runtime_deps, "run_command",
                    return_value=subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                ),
                redirect_stdout(output),
            ):
                if parser == "other":
                    with self.assertRaisesRegex(RuntimeError, "reasoning_config"):
                        app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
                else:
                    app.LLMStack._compare_reused_model_settings(self.stack, model, "example")
            text = output.getvalue()
            self.assertEqual("No differences detected" in text, parser == "qwen4")
            self.assertEqual("reasoning_config" in text, parser == "other")
            self.assertNotIn("secret-value", text)

    def test_model_comparison_inspection_failure_is_explicit(self):
        output = io.StringIO()
        with (
            patch.object(runtime_deps, "run_command",
                return_value=subprocess.CompletedProcess(
                    [], 1, "", "inspection failed"
                ),
            ),
            redirect_stdout(output),
            self.assertRaisesRegex(RuntimeError, "Cannot compare model settings.*inspection failed") as error,
        ):
            app.LLMStack._compare_reused_model_settings(
                self.stack, self.stack.models["model_a"], "example"
            )
        self.assertIn("--start --recreate", str(error.exception))
        self.assertNotIn("model_dir", output.getvalue())
        self.assertNotIn("No differences detected", output.getvalue())

    def test_security_warnings_are_yellow_on_terminal_and_plain_without_color(self):
        model = self.stack.models["model_a"]
        model.model_info.update(privileged=True, trust_remote_code=True)
        for color, no_color, expected in (
            ("yellow", False, "\033[33m"),
            ("bright-yellow", False, "\033[93m"),
            ("yellow", True, ""),
        ):
            output = io.StringIO()
            environment = {
                "TERM": "xterm",
                "HLS_WARNING_COLOR": color,
                "HLS_FAILURE_COLOR": "magenta",
            }
            if no_color:
                environment["NO_COLOR"] = ""
            with (
                self.subTest(color=color, no_color=no_color),
                patch.dict(os.environ, environment, clear=True),
                patch.object(output, "isatty", return_value=True),
                redirect_stdout(output),
            ):
                self.stack._warn_model_security_settings(model, "example", reuse=False)
            if no_color:
                self.assertNotIn("\033[", output.getvalue())
                self.assertIn(
                    "granting broad host access.\n*** Assess the risks ***",
                    output.getvalue(),
                )
                self.assertIn(
                    "allowing model-provided code to execute.\n"
                    "*** Assess the risks ***",
                    output.getvalue(),
                )
            else:
                self.assertEqual(output.getvalue().count(expected), 2)
                self.assertIn(
                    "granting broad host access.\033[0m\n"
                    "\033[0;91m*** Assess the risks ***\033[0m",
                    output.getvalue(),
                )
                self.assertIn(
                    "allowing model-provided code to execute.\033[0m\n"
                    "\033[0;91m*** Assess the risks ***\033[0m",
                    output.getvalue(),
                )

    def test_local_settings_script_displays_risk_warning_in_bright_red(self):
        config = self.root / "config" / "config.yaml"
        config.parent.mkdir()
        config.write_text(
            "model_list:\n"
            "  - model_name: qwen4-35b-a3b-fp8\n"
            "    model_info:\n"
            "      trust_remote_code: false\n",
            encoding="utf-8",
        )
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(output, "isatty", return_value=True),
            redirect_stdout(output),
        ):
            fix_settings.enable_qwen4_remote_code(config)
        self.assertIn(
            "WARNING: Qwen4 runs checkpoint-provided code.\n"
            "\033[0;91m*** Assess the risks ***\033[0m\n",
            output.getvalue(),
        )

    def test_batch_start_checks_shared_image_update_once(self):
        with (
            patch.object(
                self.stack.preflight_checks,
                "check_image_update",
                return_value="Image update: registry digest differs from the local image",
            ) as update_check,
            patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
            redirect_stdout(self.output),
        ):
            for model in self.stack.models.values():
                options = app.StartOptions(
                    port=model.api_base_port,
                    runtime=self.stack._resolve_runtime_settings(model),
                    dry_run=True,
                    reuse_existing=True,
                    recreate=False,
                )
                app.LLMStack.start_vllm(self.stack, model, options)
        update_check.assert_called_once_with()
        app.PreflightChecks.check_newer_image_tags.assert_called_once_with()
        self.assertEqual(
            self.output.getvalue().count("update: Newer images are available"), 1
        )

    def test_start_image_update_warning_is_brief_with_or_without_recreate(self):
        model = self.stack.models["model_a"]
        for recreate in (False, True):
            with self.subTest(recreate=recreate):
                self.stack._startup_image_updates_checked.clear()
                self.output.seek(0)
                self.output.truncate()
                options = app.StartOptions(
                    port=8101,
                    runtime=self.stack._resolve_runtime_settings(model),
                    dry_run=True,
                    reuse_existing=True,
                    recreate=recreate,
                )
                with (
                    patch.object(
                        self.stack.preflight_checks,
                        "check_image_update",
                        return_value=None,
                    ),
                    patch.object(
                        self.stack.preflight_checks,
                        "check_newer_image_tags",
                        return_value="Image update: Newer tags for example:\n"
                        "  LATEST  test  docker pull example:test",
                    ),
                    patch.object(self.stack.preflight_checks, "check_nvidia_driver"),
                    redirect_stdout(self.output),
                ):
                    app.LLMStack.start_vllm(self.stack, model, options)
                text = self.output.getvalue()
                self.assertIn("Newer images are available", text)
                self.assertIn("--check-config for details", text)
                self.assertIn("compatibility is not verified", text)
                self.assertNotIn("docker pull example:test", text)

    def test_new_and_stopped_backends_share_preflight_before_launch(self):
        model = self.stack.models["model_a"]
        for state in (None, "exited"):
            for dry_run in (False, True):
                with self.subTest(state=state, dry_run=dry_run):
                    options = app.StartOptions(
                        port=8101,
                        runtime=self.stack._resolve_runtime_settings(model),
                        dry_run=dry_run,
                        reuse_existing=True,
                        recreate=False,
                    )
                    events: list[str] = []

                    def _memory(*_: Any, **__: Any) -> None:
                        events.append("memory")

                    def _driver(**_: Any) -> None:
                        events.append("driver")

                    with (
                        patch.object(
                            self.stack, "_docker_container_state", return_value=state
                        ),
                        patch.object(
                            self.stack.preflight_checks,
                            "check_gpu_memory",
                            side_effect=_memory,
                        ),
                        patch.object(
                            self.stack.preflight_checks,
                            "check_nvidia_driver",
                            side_effect=_driver,
                        ),
                        patch.object(
                            self.stack, "_docker_start_container"
                        ) as start_existing,
                        patch.object(runtime_deps, "run_command") as launch,
                        redirect_stdout(self.output),
                    ):
                        launch.return_value = subprocess.CompletedProcess(
                            ["docker"], 0, "container-id", ""
                        )
                        app.LLMStack.start_vllm(self.stack, model, options)
                        self.assertEqual(events, ["memory", "driver"])
                        if state is None:
                            start_existing.assert_not_called()
                            self.assertEqual(launch.call_count, int(not dry_run))
                        else:
                            start_existing.assert_called_once_with(
                                app.vllm_container_name("model_a"), dry_run=dry_run
                            )
                            launch.assert_not_called()

    def test_failed_preflight_blocks_new_and_stopped_backends(self):
        model = self.stack.models["model_a"]
        options = app.StartOptions(
            port=8101,
            runtime=self.stack._resolve_runtime_settings(model),
            dry_run=False,
            reuse_existing=True,
            recreate=False,
        )
        for state in (None, "exited"):
            with (
                self.subTest(state=state),
                patch.object(self.stack, "_docker_container_state", return_value=state),
                patch.object(
                    self.stack.preflight_checks,
                    "check_gpu_memory",
                    side_effect=SystemExit(1),
                ),
                patch.object(self.stack, "_docker_start_container") as start_existing,
                patch.object(runtime_deps, "run_command") as launch,
                redirect_stdout(self.output),
            ):
                with self.assertRaises(SystemExit):
                    app.LLMStack.start_vllm(self.stack, model, options)
                start_existing.assert_not_called()
                launch.assert_not_called()

    def test_timeout_validation(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.args("--group", "rag", "--start", "--startup-timeout", value)

    def test_generation_overrides_are_forwarded_as_json(self):
        model = self.stack.models["model_a"]
        runtime = self.stack._resolve_runtime_settings(model)
        for generation_config in ("auto", "vllm"):
            with self.subTest(generation_config=generation_config):
                model.model_info["generation_config"] = generation_config
                overrides = {"temperature": 0.0, "top_p": 0.9, "presence_penalty": 0.0}
                model.model_info["override_generation_config"] = overrides
                command = app.LLMStack._build_vllm_command(
                    self.stack, model, self.root / model.name, 8101, runtime
                )
                self.assertEqual(
                    json.loads(
                        command[command.index("--override-generation-config") + 1]
                    ),
                    overrides,
                )
                self.assertEqual(
                    command[command.index("--generation-config") + 1], generation_config
                )

    def test_generation_overrides_are_optional_and_validated(self):
        model = self.stack.models["model_a"]
        runtime = self.stack._resolve_runtime_settings(model)
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / model.name, 8101, runtime
        )
        self.assertNotIn("--override-generation-config", command)
        self.assertEqual(command[command.index("--generation-config") + 1], "vllm")
        invalid_values: list[Any] = [
            "not a mapping",
            [],
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": {1, 2}},
        ]
        for invalid in invalid_values:
            with self.subTest(invalid=invalid):
                model.model_info["override_generation_config"] = invalid
                with redirect_stdout(self.output), self.assertRaises(SystemExit):
                    app.LLMStack._build_vllm_command(
                        self.stack, model, self.root / model.name, 8101, runtime
                    )

    def test_explicit_generation_config_path_is_preserved(self):
        model = self.stack.models["model_a"]
        model.model_info["generation_config"] = "/model/generation-defaults"
        runtime = self.stack._resolve_runtime_settings(model)
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / model.name, 8101, runtime
        )
        self.assertEqual(
            command[command.index("--generation-config") + 1],
            "/model/generation-defaults",
        )

    def test_invalid_generation_settings_rejected_while_loading(self):
        invalid_settings: list[dict[str, Any]] = [
            {"generation_config": None},
            {"generation_config": ""},
            {"generation_config": 123},
            {"override_generation_config": []},
            {"override_generation_config": {"temperature": float("nan")}},
        ]
        for settings in invalid_settings:
            with self.subTest(settings=settings):
                self.data["model_list"][0]["model_info"].update(settings)
                self.write_config()
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaises(SystemExit) as error:
                    self.stack.load_models()
                self.assertEqual(error.exception.code, 1)
                self.assertIn("model_a", output.getvalue())
                self.data["model_list"][0]["model_info"].pop("generation_config", None)
                self.data["model_list"][0]["model_info"].pop(
                    "override_generation_config", None
                )

    def test_model_info_validation_rejects_invalid_values_during_load(self):
        invalid_fields: list[tuple[str, Any]] = [
            ("context_length", True),
            ("max_input_tokens", "768"),
            ("gpu_memory_utilization", float("nan")),
            ("max_num_seqs", "bad"),
            ("max_num_batched_tokens", 0),
            ("max_tokens", -1),
            ("input_cost_per_token", -0.1),
            ("privileged", "perhaps"),
            ("trust_remote_code", []),
            ("docker_image", None),
            ("model_dir", 42),
            ("alias", []),
            ("attention_config", "[]"),
            ("speculative_config", {"value": float("inf")}),
            ("custom_metadata", {"invalid": float("nan")}),
        ]
        info = self.data["model_list"][0]["model_info"]
        original = dict(info)
        for field, value in invalid_fields:
            with self.subTest(field=field, value=value):
                info.clear()
                info.update(original)
                info[field] = value
                self.write_config()
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaises(SystemExit):
                    self.stack.load_models()
                self.assertIn("model_a", output.getvalue())
                self.assertIn(f"model_info.{field}", output.getvalue())

    def test_model_info_validation_accepts_custom_metadata_and_boolean_strings(self):
        info = self.data["model_list"][0]["model_info"]
        info.update(
            {
                "custom_metadata": {"enabled": True, "values": [1, None]},
                "privileged": "false",
                "attention_config": '{"backend":"AUTO"}',
                "quantization": None,
                "max_model_len": None,
            }
        )
        self.write_config()
        self.stack.load_models()
        model = self.stack.models["model_a"]
        command = app.LLMStack._build_vllm_command(
            self.stack,
            model,
            self.root / model.name,
            8101,
            self.stack._resolve_runtime_settings(model),
        )
        self.assertNotIn("--privileged", command)
        self.assertEqual(command[command.index("--max-model-len") + 1], "1024")
        self.assertEqual(
            command[command.index("--attention-config") + 1], '{"backend":"AUTO"}'
        )
        self.assertEqual(model.model_info["custom_metadata"]["values"], [1, None])

    def test_model_info_validation_rejects_recursive_yaml_metadata(self):
        recursive: dict[str, Any] = {}
        recursive["self"] = recursive
        self.data["model_list"][0]["model_info"]["custom_metadata"] = recursive
        self.write_config()
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit):
            self.stack.load_models()
        self.assertIn("model_info.custom_metadata", output.getvalue())

    def test_duplicate_defaults_rejected_before_start_and_dry_run(self):
        for proxy_value in (0.0, 0.7, None):
            for dry_run in (False, True):
                with self.subTest(proxy_value=proxy_value, dry_run=dry_run):
                    entry = self.data["model_list"][0]
                    entry["litellm_params"]["temperature"] = proxy_value
                    entry["model_info"]["override_generation_config"] = {
                        "temperature": 0.0
                    }
                    self.write_config()
                    args = ["first", "--start"]
                    if dry_run:
                        args.append("--dry-run")
                    with self.assertRaises(SystemExit) as error:
                        self.run_command(*args)
                    self.assertEqual(error.exception.code, 1)
                    self.assertIn("model_a", self.output.getvalue())
                    self.assertIn("temperature", self.output.getvalue())
                    self.assertIn("litellm_params", self.output.getvalue())
                    self.assertIn(
                        "model_info.override_generation_config", self.output.getvalue()
                    )
                    self.start.assert_not_called()
                    self.start_litellm.assert_not_called()
                    self.vram_check.assert_not_called()

    def test_proxy_only_defaults_remain_supported(self):
        self.data["model_list"][0]["litellm_params"]["temperature"] = 0.2
        self.write_config()
        self.stack.load_models()
        model = self.stack.models["model_a"]
        self.assertEqual(model.litellm_params["temperature"], 0.2)
        self.assertEqual(model.generation_settings(), ("vllm", None))

    def test_runtime_settings_come_only_from_yaml(self):
        self.data["model_list"][0]["model_info"].update(
            context_length=2048,
            max_input_tokens=1536,
            max_output_tokens=512,
            gpu_memory_utilization=0.42,
            max_num_seqs=3,
            dtype="float16",
        )
        self.write_config()
        self.stack.load_models()
        model = self.stack.models["model_a"]
        runtime = self.stack._resolve_runtime_settings(model)
        self.assertEqual(
            runtime,
            {
                "context_length": 2048,
                "max_input_tokens": 1536,
                "max_output_tokens": 512,
                "gpu_memory_utilization": 0.42,
                "max_num_seqs": 3,
                "dtype": "float16",
            },
        )

    def test_generation_defaults_shown_in_listing_and_startup_summary(self):
        model = self.stack.models["model_a"]
        model.model_info["override_generation_config"] = {"temperature": 0.0}
        model.litellm_params["top_p"] = 0.9
        runtime = self.stack._resolve_runtime_settings(model)
        for generation_config in ("vllm", "auto"):
            if generation_config == "auto":
                model.model_info["generation_config"] = "auto"
            for render, source_label in (
                (self.stack.list_models, "generation_config:        "),
                (
                    lambda: self.stack._print_vllm_start_summary(
                        model, self.root / model.name, 8101, runtime, []
                    ),
                    f'{"Generation config:":<29} ',
                ),
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    render()
                text = output.getvalue()
                self.assertIn(f"{source_label}{generation_config}", text)
                self.assertIn("temperature=0.0(backend default)", text)
                self.assertIn("top_p=0.9(proxy default)", text)
                self.assertNotIn("(model default)", text)
                self.assertNotIn("(model-spec)", text)

    def test_startup_summary_distinguishes_configured_and_omitted_options(self):
        model = self.stack.models["model_a"]
        model.model_info.update(
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            reasoning_config={"reasoning_parser": "qwen4"},
        )
        runtime = self.stack._resolve_runtime_settings(model)
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / model.name, 8101, runtime
        )
        with redirect_stdout(io.StringIO()) as output:
            self.stack._print_vllm_start_summary(
                model, self.root / model.name, 8101, runtime, command
            )
        summary = output.getvalue()
        for label, value in (
            ("Trust remote code", "False (vLLM default; --trust-remote-code not passed)"),
            ("Docker privileged", "False (Docker default; --privileged not passed)"),
            ("Enable prefix caching", "False (configured; flag not passed, vLLM default applies)"),
            ("Chunked prefill", "False (configured)"),
            ("Data type", "auto (launcher default)"),
            ("Generation config", "vllm (launcher default)"),
            ("Reasoning parser", "qwen4 (configured in reasoning_config)"),
        ):
            self.assertIn(f'{label + ":":<29} {value}', summary)

    def test_security_lines_and_recreation_notice_are_yellow(self):
        model = self.stack.models["model_a"]
        runtime = self.stack._resolve_runtime_settings(model)
        for privileged, remote_code in ((False, False), (False, True)):
            model.model_info.update(
                privileged=privileged, trust_remote_code=remote_code
            )
            command = app.LLMStack._build_vllm_command(
                self.stack, model, self.root / model.name, 8101, runtime
            )
            for no_color in (False, True):
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = ""
                output = io.StringIO()
                with (
                    self.subTest(
                        privileged=privileged,
                        remote_code=remote_code,
                        no_color=no_color,
                    ),
                    patch.dict(os.environ, environment, clear=True),
                    patch.object(output, "isatty", return_value=True),
                    redirect_stdout(output),
                ):
                    self.stack._print_vllm_start_summary(
                        model, self.root / model.name, 8101, runtime, command
                    )
                text = output.getvalue()
                yellow = "\033[33m"
                for label, enabled in (
                    ("Docker privileged:", privileged),
                    ("Trust remote code:", remote_code),
                ):
                    line = f"{label:<29} True (configured)"
                    self.assertEqual(
                        yellow + line + "\033[0m" in text, enabled and not no_color
                    )
                    self.assertEqual(yellow + label in text, enabled and not no_color)
                warning = "WARNING: Existing containers retain their original settings"
                self.assertIn(warning, text)
                self.assertEqual(yellow + warning in text, not no_color)
                self.assertLess(text.index(warning), text.index("Docker privileged:"))
                self.assertLess(text.index(warning), text.index("Trust remote code:"))

    def test_empty_generation_overrides_are_forwarded(self):
        model = self.stack.models["model_a"]
        model.model_info["override_generation_config"] = {}
        runtime = self.stack._resolve_runtime_settings(model)
        command = app.LLMStack._build_vllm_command(
            self.stack, model, self.root / model.name, 8101, runtime
        )
        self.assertEqual(
            command[command.index("--override-generation-config") + 1], "{}"
        )

    def test_example_and_readme_use_consistent_backend_defaults(self):
        root = Path(__file__).resolve().parents[1]
        example = cast(
            dict[str, Any],
            yaml.safe_load(
                (root / "config/config.yaml.example").read_text(encoding="utf-8")
            ),
        )
        expected: dict[str, dict[str, float | int]] = {
            "bge-m3": {},
            "bge-reranker-v2-m3": {},
            "Snowflake/snowflake-arctic-embed-l-v2.0": {},
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": {},
            "llama_guard3_8b": {"temperature": 0.0, "top_p": 1.0},
            "llama_3_1_8b": {"temperature": 0.7, "top_p": 0.9},
            "mistral_7b": {"temperature": 0.7, "top_p": 0.9},
            "qwen2_5_32b_awq": {"temperature": 0.3, "top_p": 0.9, "top_k": 20},
            "Qwen3-Coder-Next-AWQ": {"temperature": 0.2, "top_p": 0.9, "top_k": 20},
            "qwen3.6-27b": {"temperature": 0.3, "top_p": 0.9, "top_k": 20},
            "deepseek-coder-6.7b-instruct": {
                "temperature": 0.2,
                "top_p": 0.9,
                "top_k": 20,
            },
            "qwen2_5_1_5b_instruct": {"temperature": 0.0, "top_p": 1.0},
            "qwen2_5_7b_instruct": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
            },
            "qwen2_5_14b_instruct": {"temperature": 0.0, "top_p": 1.0},
            "qwen3.5": {
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": -1,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
            },
            "qwen3.8-27B": {"temperature": 0.2, "top_p": 0.95},
            "qwen3-coder-30b-a3b-instruct": {"temperature": 0.2, "top_p": 0.95},
            "qwen4-35b-a3b-fp8": {},
        }
        sampling_keys = {
            "temperature",
            "top_p",
            "top_k",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
        }
        for entry in example["model_list"]:
            with self.subTest(model=entry["model_name"]):
                self.assertEqual(entry["litellm_params"]["num_retries"], 0)
                info = entry["model_info"]
                if entry["model_name"] == "qwen4-35b-a3b-fp8":
                    self.assertEqual(info["generation_config"], "auto")
                    self.assertNotIn("override_generation_config", info)
                    self.assertFalse(
                        sampling_keys.intersection(entry["litellm_params"])
                    )
                    continue
                if info.get("mode") in ("embedding", "rerank"):
                    self.assertEqual(expected[entry["model_name"]], {})
                    self.assertNotIn("override_generation_config", info)
                    self.assertFalse(
                        sampling_keys.intersection(entry["litellm_params"])
                    )
                    continue
                self.assertEqual(info["generation_config"], "vllm")
                self.assertEqual(
                    info["override_generation_config"], expected[entry["model_name"]]
                )
                self.assertFalse(sampling_keys.intersection(entry["litellm_params"]))
                if "top_k" in info["override_generation_config"]:
                    self.assertIsInstance(
                        info["override_generation_config"]["top_k"], int
                    )

        example_stack = app.LLMStack(
            replace(app.APP, litellm_config=str(root / "config/config.yaml.example"))
        )
        example_stack.load_models()
        self.assertEqual(len(example_stack.models), len(expected))

        readme = (root / "README.md").read_text(encoding="utf-8")
        for block in readme.split("```yaml\n")[1:]:
            sample = cast(dict[str, Any], yaml.safe_load(block.split("```", 1)[0]))
            if "model_list" in sample:
                qwen4 = sample["model_list"][0]
                self.assertEqual(qwen4["model_name"], "qwen4-35b-a3b-fp8")
                self.assertEqual(
                    qwen4,
                    next(
                        entry
                        for entry in example["model_list"]
                        if entry["model_name"] == qwen4["model_name"]
                    ),
                )
                break
        else:
            self.fail("README Qwen4 YAML sample not found")

    def test_example_rag_groups_route_pooling_models(self):
        root = Path(__file__).resolve().parents[1]
        profiles = {
            "bge-m3": ("embedding", "bge-m3", 8014, 8192),
            "bge-reranker-v2-m3": ("rerank", "bge-reranker-v2-m3", 8015, 8192),
            "Snowflake/snowflake-arctic-embed-l-v2.0": (
                "embedding",
                "snowflake-arctic-embed-l-v2.0",
                8016,
                8192,
            ),
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": (
                "rerank",
                "mmarco-mMiniLMv2-L12-H384-v1",
                8017,
                512,
            ),
        }
        with patch.dict(os.environ, clear=True):
            app.load_env_file(str(root / "config/env.example"))
            stack = app.LLMStack(
                replace(
                    app.APP, litellm_config=str(root / "config/config.yaml.example")
                )
            )
            stack.load_models()
            for group, common, pair, expected_budget in (
                (
                    "rag",
                    [
                        "qwen2_5_14b_instruct",
                        "llama_guard3_8b",
                        "qwen2_5_7b_instruct",
                    ],
                    ["bge-m3", "bge-reranker-v2-m3"],
                    0.77,
                ),
                (
                    "rag_old",
                    ["mistral_7b", "llama_guard3_8b", "qwen2_5_7b_instruct"],
                    [
                        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        "Snowflake/snowflake-arctic-embed-l-v2.0",
                    ],
                    0.675,
                ),
            ):
                with self.subTest(group=group):
                    selected = stack._select_models(self.args("--group", group))
                    self.assertEqual(selected, common + pair + ["caddy", "litellm"])
                    self.assertAlmostEqual(
                        sum(
                            stack.models[name].gpu_memory_utilization
                            for name in selected if name in stack.models
                        ),
                        expected_budget,
                    )

            for name, (mode, directory, port, context) in profiles.items():
                with self.subTest(model=name):
                    model = stack.models[name]
                    self.assertEqual(model.model_info["mode"], mode)
                    self.assertEqual(model.model_info["model_dir"], directory)
                    self.assertEqual(model.api_base, "")
                    self.assertEqual(model.backend_model, f"hosted_vllm/{name}")
                    self.assertEqual(model.context_length, context)
                    runtime = stack._resolve_runtime_settings(model)
                    command = stack._build_vllm_command(
                        model, Path("/opt/models") / directory, port, runtime
                    )
                    self.assertEqual(
                        command[command.index("--served-model-name") + 1], name
                    )
                    self.assertEqual(
                        command[command.index("--model") + 1], f"/models/{directory}"
                    )
                    self.assertNotIn("-p", command)
                    self.assertEqual(command[command.index("--uds") + 1], "/run/hls-socket/model.sock")
                    self.assertTrue(model.allow_rebuild)

    def test_invalid_groups_rejected(self):
        invalid_groups: list[Any] = [
            None,
            [],
            {"bad": []},
            {"bad": ["unknown"]},
            {"bad": ["all"]},
            {"bad": [123]},
            {"bad": "first"},
        ]
        for groups in invalid_groups:
            with self.subTest(groups=groups):
                self.data["model_groups"] = groups
                self.write_config()
                with self.assertRaises(SystemExit):
                    self.stack.load_models()

    def test_litellm_is_valid_group_member(self):
        self.data["model_groups"] = {"proxy": ["litellm"]}
        self.write_config()

        self.stack.load_models()

        self.assertEqual(self.stack.model_groups, {"proxy": ["litellm"]})


class TestStartupMonitor(unittest.TestCase):
    def setUp(self):
        self.backend = hls_startup.BackendHandle(
            "test-container", "http://localhost/health"
        )
        self.output = io.StringIO()
        self.addCleanup(patch.stopall)
        self.state = patch.object(
            hls_startup, "container_state", return_value=("running", 0)
        ).start()
        self.health = patch.object(
            hls_startup, "health_ready", return_value=False
        ).start()
        self.monitor = hls_startup.StartupMonitor(lambda line: line)

    def test_container_started_at_uses_docker_inspect_timestamp(self):
        timestamp = "2026-10-26T15:06:24.359526098Z"
        with patch.object(hls_startup.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, timestamp + "\n", "")
            self.assertEqual(
                hls_startup.container_started_at("test-container"), timestamp
            )
        run.assert_called_once_with(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.StartedAt}}",
                "test-container",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_log_follower_filters_since_current_container_start(self):
        timestamp = "2026-10-26T15:06:24.359526098Z"
        popen = subprocess.Popen
        command: list[str] = []

        def _spawn(
            args: list[str], *, stdout: int, stderr: int
        ) -> subprocess.Popen[bytes]:
            command.extend(args)
            return popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=stdout,
                stderr=stderr,
            )

        self.health.side_effect = [False, True]
        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            self.monitor.wait(
                self.backend,
                timeout=3,
                show_logs=True,
                since=timestamp,
            )

        self.assertEqual(
            command,
            [
                "docker",
                "logs",
                "--timestamps",
                "--tail",
                "200",
                "--follow",
                "--since",
                timestamp,
                "test-container",
            ],
        )

    def test_replayed_history_is_filtered_from_displayed_output(self):
        popen = subprocess.Popen

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            return popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    "import sys; "
                    "print('2026-10-26T14:00:00.000000000Z PREVIOUS_BOOT'); "
                    "print('2026-10-26T15:06:24.359526098Z CURRENT_BOOT'); "
                    "print('2026-10-26T15:06:25.000000000Z CURRENT_STDERR', "
                    "file=sys.stderr); sys.stdin.read()",
                ],
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
            )

        self.health.side_effect = [False, False, True]
        with (
            patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn),
            redirect_stdout(self.output),
        ):
            self.monitor.wait(
                self.backend,
                timeout=3,
                show_logs=True,
                since="2026-10-26T15:06:24.359526098Z",
            )
        text = self.output.getvalue()
        self.assertNotIn("PREVIOUS_BOOT", text)
        self.assertIn("CURRENT_BOOT", text)
        self.assertIn("CURRENT_STDERR", text)
        self.assertNotIn("2026-10-26T", text)

    def test_already_healthy_never_opens_log_follower(self):
        self.health.return_value = True
        with patch.object(hls_startup.subprocess, "Popen") as popen:
            self.monitor.wait(self.backend, timeout=1, show_logs=True)
        popen.assert_not_called()

    def test_exited_container_reports_exit_code(self):
        self.state.return_value = ("exited", 137)
        with self.assertRaisesRegex(hls_startup.StartupError, "exit code 137"):
            self.monitor.wait(self.backend, timeout=1, show_logs=False)

    def test_timeout_reports_container_still_running(self):
        with self.assertRaisesRegex(hls_startup.StartupError, "still running"):
            self.monitor.wait(self.backend, timeout=0.01, show_logs=False)

    def test_silent_follower_cannot_block_health_and_is_reaped(self):
        popen = subprocess.Popen
        child: subprocess.Popen[bytes] | None = None

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            nonlocal child
            child = popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=stdout,
                stderr=stderr,
            )
            return child

        self.health.side_effect = [False, True]
        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            self.monitor.wait(self.backend, timeout=3, show_logs=True)
        assert child is not None
        assert child.stdout is not None
        self.assertIsNotNone(child.poll())
        self.assertTrue(child.stdout.closed)

    def test_partial_utf8_line_is_flushed_and_follower_reaped(self):
        popen = subprocess.Popen
        child: subprocess.Popen[bytes] | None = None

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            nonlocal child
            child = popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    "import os,time; os.write(1,b'loading \\xe2'); "
                    "time.sleep(0.05); os.write(1,b'\\x82\\xac'); "
                    "time.sleep(30)",
                ],
                stdout=stdout,
                stderr=stderr,
            )
            return child

        self.health.side_effect = [False, False, True]
        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            with redirect_stdout(self.output):
                self.monitor.wait(self.backend, timeout=3, show_logs=True)
        self.assertIn("loading \u20ac", self.output.getvalue())
        assert child is not None
        self.assertIsNotNone(child.poll())

    def test_interrupt_reaps_follower(self):
        popen = subprocess.Popen
        child: subprocess.Popen[bytes] | None = None

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            nonlocal child
            child = popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=stdout,
                stderr=stderr,
            )
            return child

        self.health.side_effect = [False, KeyboardInterrupt]
        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            with self.assertRaises(KeyboardInterrupt):
                self.monitor.wait(self.backend, timeout=3, show_logs=True)
        assert child is not None
        assert child.stdout is not None
        self.assertIsNotNone(child.poll())
        self.assertTrue(child.stdout.closed)

    def test_timeout_reaps_follower(self):
        popen = subprocess.Popen
        child: subprocess.Popen[bytes] | None = None

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            nonlocal child
            child = popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=stdout,
                stderr=stderr,
            )
            return child

        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            with self.assertRaisesRegex(hls_startup.StartupError, "Readiness timeout"):
                self.monitor.wait(self.backend, timeout=0.05, show_logs=True)
        assert child is not None
        assert child.stdout is not None
        self.assertIsNotNone(child.poll())
        self.assertTrue(child.stdout.closed)

    def test_follower_failure_is_reported(self):
        popen = subprocess.Popen

        def _spawn(*_: object, stdout: int, stderr: int) -> subprocess.Popen[bytes]:
            return popen(
                [
                    sys.executable,
                    "-c",
                    "print('cannot read logs'); raise SystemExit(7)",
                ],
                stdout=stdout,
                stderr=stderr,
            )

        with patch.object(hls_startup.subprocess, "Popen", side_effect=_spawn):
            with redirect_stdout(self.output):
                with self.assertRaisesRegex(hls_startup.StartupError, "exit code 7"):
                    self.monitor.wait(self.backend, timeout=3, show_logs=True)
        self.assertIn("cannot read logs", self.output.getvalue())

    def test_inspect_errors_are_not_treated_as_missing_containers(self):
        with patch.object(hls_startup.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess(
                [], 1, "", "daemon unavailable"
            )
            with self.assertRaisesRegex(hls_startup.StartupError, "daemon unavailable"):
                self.original_container_state("test")

    original_container_state = staticmethod(hls_startup.container_state)


class TestHealthProbe(unittest.TestCase):
    def test_real_health_endpoint_ignores_proxy_and_handles_unready(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 503)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with patch.dict(
                    "os.environ",
                    {
                        "http_proxy": "http://127.0.0.1:1",
                        "no_proxy": "",
                    },
                ):
                    self.assertTrue(hls_startup.health_ready(base + "/health"))
                    self.assertFalse(hls_startup.health_ready(base + "/unready"))
            finally:
                server.shutdown()
                thread.join()


class TestTerminalOutput(unittest.TestCase):
    def test_configured_model_alias_is_styled(self):
        line = "  - bge-m3 (alias: bge-m3) [temperature=0.7]"
        with patch.dict(
            "os.environ",
            {"TERM": "xterm", "HLS_HEADING_COLOR": "magenta"},
            clear=True,
        ):
            with patch.object(sys.stdout, "isatty", return_value=True):
                styled = hls_terminal.style_status_line(line)

        self.assertEqual(
            styled,
            "\033[1;35m  - bge-m3 (alias:\033[0m "
            "\033[1;35mbge-m3)\033[0m [temperature=0.7]",
        )

    def test_lifecycle_colors_preserve_plain_text(self):
        import re

        lines = [
            ("=== [1/3] Starting mistral ===", "\033[1m"),
            ("READY: mistral - port 8001", "\033[32m"),
            ("ERROR: startup failed", "\033[1;31m"),
            ("WARNING: memory pressure", "\033[33m"),
            ("Affected models:", "\033[36m"),
            ("New image creation date unavailable: no metadata", "\033[36m"),
            ("GPU VRAM preflight passed for model 'a'.", "\033[32m"),
            ("Shared system memory preflight (dry-run) passed.", "\033[32m"),
            ("ERROR: Insufficient Shared system memory for model 'a'.", "\033[1;31m"),
            ("NVIDIA pre-run compatibility check (dry-run) passed.", "\033[32m"),
            ("NVIDIA pre-run compatibility check failed.", "\033[1;31m"),
            ("Docker image: example/model:latest", "\033[36m"),
            ("mistral                  ready            port=8001", "\033[32m"),
            (
                "litellm                  started          no readiness check",
                "\033[32m",
            ),
            (
                "litellm                  failed           no readiness check",
                "\033[1;31m",
            ),
            ("Model directory: /models/mistral", "\033[1m"),
        ]
        with patch.dict("os.environ", {"TERM": "tmux-256color"}, clear=True):
            with patch.object(sys.stdout, "isatty", return_value=True):
                for text, color in lines:
                    with self.subTest(text=text):
                        styled = hls_terminal.style_status_line(text)
                        self.assertIn(color, styled)
                        self.assertEqual(re.sub(r"\033\[[0-9;]*m", "", styled), text)

    def test_nonterminal_and_no_color_are_plain(self):
        with patch.dict("os.environ", {"TERM": "tmux-256color", "NO_COLOR": ""}):
            with patch.object(sys.stdout, "isatty", return_value=True):
                self.assertEqual(
                    hls_terminal.style_status_line("READY: model"), "READY: model"
                )
                self.assertEqual(
                    hls_terminal.style_status_line("Affected models:"),
                    "Affected models:",
                )

    def test_outcome_colors_are_configurable_without_changing_accents(self):
        with (
            patch.dict(
                os.environ,
                {
                    "TERM": "xterm",
                    "HLS_SUCCESS_COLOR": "bright-green",
                    "HLS_FAILURE_COLOR": "magenta",
                },
                clear=True,
            ),
            patch.object(sys.stdout, "isatty", return_value=True),
        ):
            self.assertIn("\033[92m", hls_terminal.style_status_line("READY: model"))
            self.assertIn("\033[1;35m", hls_terminal.style_status_line("ERROR: failed"))
            self.assertIn(
                "\033[1;92m", hls_terminal.terminal_style("ready", code="1;32")
            )
            self.assertIn(
                "\033[36m", hls_terminal.terminal_style("command", accent=True)
            )
            self.assertIn(
                "\033[33m", hls_terminal.style_status_line("WARNING: caution")
            )

    def test_invalid_outcome_color_is_reported(self):
        with (
            patch.dict(
                os.environ,
                {"TERM": "xterm", "HLS_SUCCESS_COLOR": "invalid"},
                clear=True,
            ),
            patch.object(sys.stdout, "isatty", return_value=True),
            self.assertRaisesRegex(ValueError, "HLS_SUCCESS_COLOR must be one of"),
        ):
            hls_terminal.style_status_line("READY: model")

    def test_orange_is_available_for_configured_colors(self):
        output = io.StringIO()
        with (
            patch.dict(
                os.environ,
                {
                    "TERM": "xterm",
                    "HLS_SUCCESS_COLOR": "orange",
                    "HLS_FAILURE_COLOR": "orange",
                    "HLS_WARNING_COLOR": "orange",
                    "HLS_ACCENT_COLOR": "orange",
                    "HLS_HEADING_COLOR": "orange",
                },
                clear=True,
            ),
            patch.object(output, "isatty", return_value=True),
            redirect_stdout(output),
        ):
            hls_terminal.terminal_print("WARNING: caution")
            for code in ("31", "32", "33", "36"):
                with self.subTest(code=code):
                    self.assertEqual(
                        hls_terminal.terminal_style("text", code=code),
                        "\033[38;5;208mtext\033[0m",
                    )
            self.assertEqual(
                hls_terminal.terminal_style("text", code="1"),
                "\033[1;38;5;208mtext\033[0m",
            )
        self.assertEqual(output.getvalue(), "\033[38;5;208mWARNING: caution\033[0m\n")

    def test_warning_accent_and_heading_colors_are_configurable(self):
        with (
            patch.dict(
                os.environ,
                {
                    "TERM": "xterm",
                    "HLS_WARNING_COLOR": "bright-yellow",
                    "HLS_ACCENT_COLOR": "blue",
                    "HLS_HEADING_COLOR": "white",
                },
                clear=True,
            ),
            patch.object(sys.stdout, "isatty", return_value=True),
        ):
            self.assertIn(
                "\033[93m", hls_terminal.style_status_line("WARNING: caution")
            )
            self.assertIn(
                "\033[93m",
                hls_terminal.style_status_line("WARNING: Image update: caution"),
            )
            self.assertIn(
                "\033[34m", hls_terminal.terminal_style("command", accent=True)
            )
            self.assertIn(
                "\033[34m", hls_terminal.style_status_line("Follow logs: llm model")
            )
            self.assertIn(
                "\033[1;37m", hls_terminal.style_status_line("=== Startup summary ===")
            )
            self.assertIn(
                "\033[1;37m", hls_terminal.style_status_line("Model directory: /models")
            )
            self.assertIn(
                "\033[1;37m",
                hls_terminal.style_status_line("vLLM max model length: auto"),
            )

    def test_print_to_explicit_file_is_plain(self):
        stream = io.StringIO()
        with patch.dict("os.environ", {"TERM": "tmux-256color"}, clear=True):
            with patch.object(sys.stdout, "isatty", return_value=True):
                hls_terminal.terminal_print("ERROR: failed", file=stream)
        self.assertEqual(stream.getvalue(), "ERROR: failed\n")

    def test_stderr_errors_use_stderr_terminal_capability(self):
        for tty, no_color, colored in (
            (True, False, True),
            (False, False, False),
            (True, True, False),
        ):
            with self.subTest(tty=tty, no_color=no_color):
                stream = io.StringIO()
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = ""
                with (
                    patch.dict(os.environ, environment, clear=True),
                    redirect_stderr(stream),
                    patch.object(stream, "isatty", return_value=tty),
                    patch.object(sys.stdout, "isatty", return_value=False),
                ):
                    hls_terminal.terminal_print("ERROR: invalid path", file=sys.stderr)
                    hls_terminal.terminal_print(
                        "FAIL model: unavailable", file=sys.stderr
                    )
                expected = (
                    "\033[1;31mERROR: invalid path\033[0m\n"
                    "\033[1;31mFAIL model: unavailable\033[0m\n"
                    if colored
                    else "ERROR: invalid path\nFAIL model: unavailable\n"
                )
                self.assertEqual(stream.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
