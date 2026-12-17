"""Tests for rendering the Caddy ingress configuration."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hls_caddy import (
    CONFIG_LABEL, INGRESS_LABEL, CaddyContainer, CaddyIngressConfig,
    prepare_ingress_files, validate_ingress_files,
)
from hls_stack_caddy import StackCaddy


class CaddyConfigTests(unittest.TestCase):
    def test_https_defaults_to_private_ca_and_blocks_ui(self):
        config = CaddyIngressConfig("192.0.2.5", 4000).render()
        self.assertIn("https://192.0.2.5:4443 {", config)
        self.assertIn("tls internal", config)
        self.assertIn("respond @admin", config)
        self.assertIn("admin off", config)
        self.assertIn("skip_install_trust", config)
        self.assertIn("unix//s/proxy/model.sock", config)
        self.assertNotIn("http://", config)

    def test_both_uses_distinct_sites_without_redirects(self):
        config = CaddyIngressConfig("::1", 4000, 4443, "both", True).render()
        self.assertIn("http://[::1]:4000 {", config)
        self.assertIn("https://[::1]:4443 {", config)
        self.assertIn("auto_https disable_redirects", config)
        self.assertNotIn("respond @admin", config)

    def test_http_wildcard_has_no_host_matcher(self):
        config = CaddyIngressConfig("0.0.0.0", 4000, mode="http").render()
        self.assertIn("http://:4000 {", config)
        self.assertIn("bind 0.0.0.0", config)

    def test_request_size_limit_can_be_increased(self):
        config = CaddyIngressConfig("127.0.0.1", 4000, max_body_mb=512).render()
        self.assertIn("max_size 512MB", config)

    def test_environment_is_validated(self):
        config = CaddyIngressConfig.from_environment(
            "127.0.0.1", 4000,
            {"CADDY_INGRESS_MODE": "both", "CADDY_MAX_REQUEST_MB": "512"},
        )
        self.assertEqual(config.mode, "both")
        self.assertEqual(config.max_body_mb, 512)
        for values in (
            {"CADDY_ALLOW_UI": "maybe"},
            {"CADDY_HTTPS_PORT": "not-a-port"},
            {"CADDY_MAX_REQUEST_MB": "0"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CaddyIngressConfig.from_environment("127.0.0.1", 4000, values)

    def test_invalid_settings_are_rejected(self):
        for config in (
            CaddyIngressConfig("localhost", 4000),
            CaddyIngressConfig("0.0.0.0", 4000),
            CaddyIngressConfig("127.0.0.1", 80, mode="http"),
            CaddyIngressConfig("127.0.0.1", 4000, 4000, "both"),
            CaddyIngressConfig("127.0.0.1", 4000, mode="invalid"),
            CaddyIngressConfig("127.0.0.1", 4000, max_body_mb=0),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.render()


class CaddyContainerTests(unittest.TestCase):
    def test_command_does_not_publish_ports_or_pull_and_limits_mounts(self):
        spec = CaddyContainer(
            "a" * 64, "caddy:2@sha256:" + "b" * 64,
            Path("/opt/hls/sockets/proxy"), Path("/opt/hls/ingress/Caddyfile"),
            Path("/opt/hls/ingress/data"), "c" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000):
            command = spec.command()
        self.assertIn("--network=host", command)
        self.assertIn("--pull=never", command)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop=ALL", command)
        self.assertIn("--security-opt=no-new-privileges", command)
        self.assertNotIn("-p", command)
        self.assertNotIn("--rm", command)
        mounts = [command[i + 1] for i, value in enumerate(command) if value == "--mount"]
        self.assertEqual(len(mounts), 3)
        self.assertIn("dst=/s/proxy,readonly", mounts[0])

    def test_rejects_unpinned_image_and_mount_injection(self):
        spec = CaddyContainer(
            "a" * 64, "caddy:latest", Path("/sockets"), Path("/config"),
            Path("/data"), "b" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000), self.assertRaisesRegex(ValueError, "sha256"):
            spec.command()
        spec = CaddyContainer(
            "a" * 64, "caddy@sha256:" + "b" * 64,
            Path("/sockets,bad"), Path("/config"), Path("/data"), "c" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000), self.assertRaisesRegex(ValueError, "mount path"):
            spec.command()

    def test_state_is_private_and_existing_ca_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, data = prepare_ingress_files(root, "first")
            self.assertEqual(config.read_text(), "first")
            self.assertEqual(data.stat().st_mode & 0o777, 0o700)
            (data / "key").write_text("private")
            prepare_ingress_files(root, "second")
            self.assertEqual(config.read_text(), "second")
            self.assertEqual((data / "key").read_text(), "private")
            data.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "0700"):
                prepare_ingress_files(root, "third")
            self.assertEqual(config.read_text(), "second")

    def test_state_refuses_symlinked_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ingress").symlink_to(root)
            with self.assertRaises(OSError):
                prepare_ingress_files(root, "configuration")

    def test_existing_state_must_match_and_remain_private(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, data = prepare_ingress_files(root, "configuration")
            validate_ingress_files(root, "configuration")
            with self.assertRaisesRegex(ValueError, "Caddyfile"):
                validate_ingress_files(root, "different")
            config.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "Caddyfile"):
                validate_ingress_files(root, "configuration")
            config.chmod(0o600)
            data.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "0700"):
                validate_ingress_files(root, "configuration")

    def test_reuse_rejects_weakened_container_sandbox(self):
        spec = CaddyContainer(
            "a" * 64, "caddy@sha256:" + "b" * 64, Path("/sockets"),
            Path("/config"), Path("/data"), "c" * 64,
        )
        inspect = {
            "Name": "/" + spec.name,
            "Image": "sha256:" + "d" * 64,
            "Config": {
                "Labels": {INGRESS_LABEL: spec.identity, CONFIG_LABEL: spec.fingerprint},
                "Image": spec.image,
                "User": f"{os.getuid()}:{os.getgid()}",
                "Entrypoint": None,
                "Cmd": ["caddy", "run", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile"],
                "Env": [
                    "HOME=/tmp", "XDG_DATA_HOME=/data", "XDG_CONFIG_HOME=/config",
                    "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                ],
            },
            "HostConfig": {
                "NetworkMode": "host", "IpcMode": "private", "PidMode": "",
                "AutoRemove": False,
                "Privileged": False, "ReadonlyRootfs": True, "CapDrop": ["ALL"],
                "CapAdd": None, "SecurityOpt": ["no-new-privileges"],
                "PortBindings": None, "Devices": None, "DeviceRequests": None,
                "PidsLimit": 128, "RestartPolicy": {"Name": "no"},
                "LogConfig": {
                    "Type": "json-file", "Config": {"max-size": "10m", "max-file": "3"},
                },
                "Tmpfs": {
                    "/tmp": "rw,noexec,nosuid,size=64m",
                    "/config": "rw,noexec,nosuid,size=16m",
                },
            },
            "Mounts": [
                {"Type": "bind", "Source": "/sockets", "Destination": "/s/proxy", "RW": False},
                {"Type": "bind", "Source": "/config", "Destination": "/etc/caddy/Caddyfile", "RW": False},
                {"Type": "bind", "Source": "/data", "Destination": "/data", "RW": True},
            ],
        }
        spec.validate_inspect(inspect, "sha256:" + "d" * 64)
        for field, value in (("Privileged", True), ("CapAdd", ["NET_ADMIN"]), ("NetworkMode", "bridge")):
            altered = copy.deepcopy(inspect)
            altered["HostConfig"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Cannot safely reuse"):
                spec.validate_inspect(altered, "sha256:" + "d" * 64)
        altered = copy.deepcopy(inspect)
        altered["HostConfig"]["PidsLimit"] = 256
        with self.assertRaisesRegex(ValueError, "PID limit: expected 128, found 256"):
            spec.validate_inspect(altered, "sha256:" + "d" * 64)
        altered = copy.deepcopy(inspect)
        altered["Mounts"].append(
            {"Type": "bind", "Source": "/var/run/docker.sock", "Destination": "/run/docker.sock", "RW": True}
        )
        with self.assertRaisesRegex(ValueError, "Cannot safely reuse"):
            spec.validate_inspect(altered, "sha256:" + "d" * 64)


class CaddyLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = StackCaddy()
        self.config = CaddyIngressConfig("127.0.0.1", 4000, mode="http")
        self.spec = CaddyContainer(
            "a" * 64, "caddy@sha256:" + "b" * 64,
            Path("/opt/hls/sockets/proxy"), Path("/opt/hls/ingress/Caddyfile"),
            Path("/opt/hls/ingress/data"), "c" * 64,
        )

    def test_start_creates_only_caddy_and_stops_legacy_listener_first(self):
        events = Mock()
        result = subprocess.CompletedProcess([], 0, "d" * 64, "")
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, None)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True) as legacy,
            patch.object(self.stack, "_wait_for_caddy") as ready,
            patch("hls_stack_caddy.prepare_socket_directory"),
            patch("hls_stack_caddy.prepare_ingress_files"),
            patch("hls_stack_caddy.os.getuid", return_value=1000),
            patch("hls_stack_caddy.dependencies.run_command", return_value=result) as command,
        ):
            events.attach_mock(legacy, "legacy")
            events.attach_mock(command, "command")
            self.stack.start_caddy()
        self.assertEqual(events.mock_calls[0], call.legacy(dry_run=False))
        self.assertEqual(command.call_count, 1)
        self.assertEqual(command.call_args.args[0][:3], ["docker", "run", "-d"])
        ready.assert_called_once()

    def test_existing_running_caddy_is_not_recreated_or_reconfigured(self):
        container = ("d" * 64, "running")
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, container)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True),
            patch.object(self.stack, "_wait_for_caddy") as ready,
            patch("hls_stack_caddy.prepare_socket_directory"),
            patch("hls_stack_caddy.prepare_ingress_files") as prepare,
            patch("hls_stack_caddy.dependencies.run_command") as command,
        ):
            self.stack.start_caddy()
        prepare.assert_not_called()
        command.assert_not_called()
        ready.assert_called_once()

    def test_failed_start_stops_only_new_caddy(self):
        result = subprocess.CompletedProcess([], 0, "d" * 64, "")
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, None)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True),
            patch.object(self.stack, "_wait_for_caddy", side_effect=RuntimeError("not ready")),
            patch("hls_stack_caddy.prepare_socket_directory"),
            patch("hls_stack_caddy.prepare_ingress_files"),
            patch("hls_stack_caddy.os.getuid", return_value=1000),
            patch("hls_stack_caddy.dependencies.run_command", return_value=result) as command,
            self.assertRaises(SystemExit),
        ):
            self.stack.start_caddy()
        self.assertEqual(command.call_args_list[-1].args[0], ["docker", "stop", "d" * 64])

    def test_failed_readiness_does_not_stop_reused_caddy(self):
        container = ("d" * 64, "running")
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, container)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True),
            patch.object(self.stack, "_wait_for_caddy", side_effect=RuntimeError("not ready")),
            patch("hls_stack_caddy.prepare_socket_directory"),
            patch("hls_stack_caddy.dependencies.run_command") as command,
            self.assertRaises(SystemExit),
        ):
            self.stack.start_caddy()
        command.assert_not_called()

    def test_dry_run_does_not_change_any_service_or_file(self):
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, None)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True) as legacy,
            patch("hls_stack_caddy.prepare_socket_directory") as sockets,
            patch("hls_stack_caddy.prepare_ingress_files") as files,
            patch("hls_stack_caddy.dependencies.run_command") as command,
        ):
            self.stack.start_caddy(dry_run=True, recreate=True)
        legacy.assert_not_called()
        sockets.assert_not_called()
        files.assert_not_called()
        command.assert_not_called()

    def test_name_collision_is_not_managed(self):
        identity = "a" * 64
        name = f"hls-caddy-{identity[:32]}"
        inspected = {
            "Name": "/" + name,
            "Id": "d" * 64,
            "State": {"Status": "running"},
            "Config": {"Labels": {INGRESS_LABEL: "other-installation"}},
        }
        with (
            patch("hls_stack_caddy.dependencies.litellm_container_identity", return_value=identity),
            patch.object(self.stack, "_docker_list_container_names", return_value=[name], create=True),
            patch(
                "hls_stack_caddy.dependencies.run_command",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(inspected), ""),
            ),
            self.assertRaisesRegex(RuntimeError, "identity"),
        ):
            self.stack._managed_caddy_container()

    def test_preflight_mismatch_blocks_start_and_legacy_changes(self):
        with (
            patch.object(self.stack, "_plan_caddy_start", side_effect=RuntimeError(
                "network mode: expected 'host', found 'bridge'"
            )),
            patch.object(self.stack, "_stop_litellm_ingress", create=True) as legacy,
            patch("hls_stack_caddy.dependencies.run_command") as command,
            self.assertRaises(SystemExit),
        ):
            self.stack.start_caddy()
        legacy.assert_not_called()
        command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
