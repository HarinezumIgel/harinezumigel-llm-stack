"""Tests for rendering the Caddy ingress configuration."""

import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hls_caddy import (
    CONFIG_LABEL, INGRESS_LABEL, CaddyContainer, CaddyIngressConfig,
    prepare_ingress_files, validate_ingress_files,
)
from hls_caddy_tls import CaddyTLS
from hls_stack_caddy import StackCaddy


TEST_CA_CERT = """\
-----BEGIN CERTIFICATE-----
MIIBgDCCASegAwIBAgIUXGe7yvcqB5biL1R4DVRhgU5A4dAwCgYIKoZIzj0EAwIw
FjEUMBIGA1UEAwwLSExTIHRlc3QgQ0EwHhcNMjYxMjE4MDk1ODE2WhcNMzYxMjE1
MDk1ODE2WjAWMRQwEgYDVQQDDAtITFMgdGVzdCBDQTBZMBMGByqGSM49AgEGCCqG
SM49AwEHA0IABKHykW3AqG0t7jrfW84Pai6lcOHZmiVhoJEd/nEUlfCjtLmGCMQi
ZzEJ0LVWNiuJyI8HCz7Ki/ThNHlP4bJf1qujUzBRMB0GA1UdDgQWBBQoT+74pJJt
Ylj2oNZr/rcNZv1+EzAfBgNVHSMEGDAWgBQoT+74pJJtYlj2oNZr/rcNZv1+EzAP
BgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCICYY/xIrugkhckFHpMvd
LhVixSRtbAxq+dOwsS5+dazYAiBKpP/nbOWZaaqeaIoQJgOGIYN+ADzWaf19Q5El
Yw4ZVA==
-----END CERTIFICATE-----
"""
TEST_CA_FINGERPRINT = (
    "6C:3E:81:3F:59:45:40:E1:28:EC:1C:51:C4:D1:FA:D0:"
    "81:5F:34:E2:F1:10:5F:C2:E6:BB:19:83:08:E4:19:D7"
)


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
            Path("/opt/hls/sockets/proxy"), Path("/opt/hls/Caddy/Launcher_Caddyfile"),
            Path("/opt/hls/Caddy/data"), "c" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000), patch(
            "hls_caddy.os.geteuid", return_value=1000
        ):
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
        self.assertIn("dst=/etc/caddy/Launcher_Caddyfile,readonly", mounts[1])
        self.assertIn("/etc/caddy/Launcher_Caddyfile", command)

    def test_command_rejects_root_real_or_effective_uid(self):
        spec = CaddyContainer(
            "a" * 64, "caddy:2@sha256:" + "b" * 64,
            Path("/opt/hls/sockets/proxy"), Path("/opt/hls/Caddy/Launcher_Caddyfile"),
            Path("/opt/hls/Caddy/data"), "c" * 64,
        )
        for uid, euid in ((0, 0), (1000, 0), (0, 1000)):
            with (
                self.subTest(uid=uid, euid=euid),
                patch("hls_container_security.os.getuid", return_value=uid),
                patch("hls_container_security.os.geteuid", return_value=euid),
                self.assertRaisesRegex(ValueError, "non-root user"),
            ):
                spec.command()

    def test_rejects_unpinned_image_and_mount_injection(self):
        spec = CaddyContainer(
            "a" * 64, "caddy:latest", Path("/sockets"), Path("/config"),
            Path("/data"), "b" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000), patch(
            "hls_caddy.os.geteuid", return_value=1000
        ), self.assertRaisesRegex(ValueError, "sha256"):
            spec.command()
        spec = CaddyContainer(
            "a" * 64, "caddy@sha256:" + "b" * 64,
            Path("/sockets,bad"), Path("/config"), Path("/data"), "c" * 64,
        )
        with patch("hls_caddy.os.getuid", return_value=1000), patch(
            "hls_caddy.os.geteuid", return_value=1000
        ), self.assertRaisesRegex(ValueError, "mount path"):
            spec.command()

    def test_state_is_private_and_existing_ca_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "external"
            config, data = prepare_ingress_files(root, "first", data)
            self.assertEqual(config.read_text(), "first")
            self.assertEqual(data.stat().st_mode & 0o777, 0o700)
            (data / "key").write_text("private")
            prepare_ingress_files(root, "second", data)
            self.assertEqual(config.read_text(), "second")
            self.assertEqual((data / "key").read_text(), "private")
            data.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "0700"):
                prepare_ingress_files(root, "third", data)
            self.assertEqual(config.read_text(), "second")

    def test_state_refuses_symlinked_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Caddy").symlink_to(root)
            with self.assertRaises(OSError):
                prepare_ingress_files(root, "configuration", root / "external")

    def test_existing_state_must_match_and_remain_private(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, data = prepare_ingress_files(root, "configuration", root / "external")
            validate_ingress_files(root, "configuration", data)
            with self.assertRaisesRegex(ValueError, "Caddyfile"):
                validate_ingress_files(root, "different", data)
            config.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "Caddyfile"):
                validate_ingress_files(root, "configuration", data)
            config.chmod(0o600)
            data.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "0700"):
                validate_ingress_files(root, "configuration", data)

    def test_external_ca_path_is_configurable_and_outside_installation(self):
        root = Path("/opt/hls_llm_stack")
        self.assertEqual(CaddyTLS.resolve_directory(root, {"CADDY_CA_DIR": "/srv/caddy"}), Path("/srv/caddy"))
        self.assertEqual(
            CaddyTLS.resolve_directory(root, {"CADDY_CA_DIR": "${CA_PARENT}/caddy", "CA_PARENT": "/srv"}),
            Path("/srv/caddy"),
        )
        self.assertNotEqual(CaddyTLS.resolve_directory(root, {}), CaddyTLS.resolve_directory(Path("/srv/hls_llm_stack"), {}))
        for value in ("relative", "/opt/hls_llm_stack/data", "/opt", "/srv/../data", "/srv/a,b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CaddyTLS.resolve_directory(root, {"CADDY_CA_DIR": value})

    def test_external_ca_path_rejects_filesystem_root_and_symlinks_to_it(self):
        root = Path("/opt/hls_llm_stack")
        with tempfile.TemporaryDirectory() as directory:
            link = Path(directory) / "root"
            link.symlink_to("/", target_is_directory=True)
            for value in ("/", "/.", str(link)):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "filesystem root"):
                    CaddyTLS.resolve_directory(root, {"CADDY_CA_DIR": value})

    def test_ca_is_saved_restored_and_mismatches_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir(mode=0o700)
            internal = data / CaddyTLS.CA_DIRECTORY
            internal.mkdir(parents=True, mode=0o700)
            for path in (data / "caddy", data / "caddy/pki", data / "caddy/pki/authorities"):
                path.chmod(0o700)
            saved = Path(directory) / "saved"
            saved.mkdir(mode=0o700)
            tls = CaddyTLS(data, saved)
            for name, value in (("root.crt", "certificate"), ("root.key", "private")):
                (internal / name).write_text(value)
                (internal / name).chmod(0o600)
            self.assertEqual(tls.check(), "internal-only")
            tls.save()
            self.assertEqual(tls.check(), "matching")
            self.assertEqual(saved.stat().st_mode & 0o777, 0o700)
            self.assertEqual((saved / "root.key").stat().st_mode & 0o777, 0o600)
            for name in ("root.crt", "root.key"):
                (internal / name).unlink()
            self.assertEqual(tls.check(), "saved-only")
            tls.restore()
            self.assertEqual(tls.check(), "matching")
            for name in ("root.crt", "root.key"):
                original = (saved / name).read_text()
                (saved / name).write_text("different")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "differs"):
                    tls.check()
                (saved / name).write_text(original)
            (saved / "root.key").chmod(0o644)
            with self.assertRaisesRegex(ValueError, "0600"):
                tls.check()
            (saved / "root.key").chmod(0o600)
            (saved / "root.key").unlink()
            with self.assertRaisesRegex(ValueError, "must both exist"):
                tls.check()

    def test_missing_persistent_directory_is_not_created_by_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            saved = Path(directory) / "missing"
            with self.assertRaisesRegex(ValueError, "directory does not exist"):
                CaddyTLS(data, saved).check()
            self.assertFalse(saved.exists())

    def test_ca_directory_errors_describe_directory_not_socket(self):
        with self.assertRaisesRegex(ValueError, "Invalid directory path"):
            CaddyTLS.validate_directory(Path("relative"))
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "unsafe"
            parent.mkdir(mode=0o700)
            saved = parent / "saved"
            saved.mkdir(mode=0o700)
            parent.chmod(0o777)
            with self.assertRaisesRegex(
                ValueError, "Untrusted directory path.*unsafe ownership or permissions"
            ) as error:
                CaddyTLS.validate_directory(saved)
            self.assertIn(str(saved), str(error.exception))

    def test_ca_fingerprint_uses_the_certificate_der_and_rejects_invalid_pem(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory)
            for name, value in (("root.crt", TEST_CA_CERT), ("root.key", "private")):
                (saved / name).write_text(value)
                (saved / name).chmod(0o600)
            tls = CaddyTLS(Path(directory) / "data", saved)
            self.assertEqual(tls.fingerprint(), TEST_CA_FINGERPRINT)
            for value in ("not a certificate", TEST_CA_CERT + TEST_CA_CERT):
                with self.subTest(value=value[:32]):
                    (saved / "root.crt").write_text(value)
                    with self.assertRaisesRegex(ValueError, "Invalid Caddy CA certificate"):
                        tls.fingerprint()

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
                "Cmd": ["caddy", "run", "--config", "/etc/caddy/Launcher_Caddyfile", "--adapter", "caddyfile"],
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
                {"Type": "bind", "Source": "/config", "Destination": "/etc/caddy/Launcher_Caddyfile", "RW": False},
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
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = patch.dict(os.environ, {"CADDY_CA_DIR": directory.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.stack = StackCaddy()
        self.config = CaddyIngressConfig("127.0.0.1", 4000, mode="http")
        self.spec = CaddyContainer(
            "a" * 64, "caddy@sha256:" + "b" * 64,
            Path("/opt/hls/sockets/proxy"), Path("/opt/hls/Caddy/Launcher_Caddyfile"),
            Path("/opt/hls/Caddy/data"), "c" * 64,
        )

    def test_spec_uses_launcher_owned_caddy_paths(self):
        root = Path("/opt/hls_llm_stack")
        stack_config = SimpleNamespace(caddy_bind_host="127.0.0.1", caddy_http_port=4000)
        with (
            patch.object(self.stack, "config", stack_config, create=True),
            patch("hls_stack_caddy.dependencies.INSTALLED_BASE", root),
            patch.dict(os.environ, {
                "CADDY_DOCKER_IMAGE": self.spec.image,
                "CADDY_INGRESS_MODE": "https",
            }),
            patch("hls_caddy.os.getuid", return_value=1000),
            patch("hls_caddy.os.geteuid", return_value=1000),
        ):
            _, spec = self.stack._caddy_spec()
        self.assertEqual(spec.config_file, root / "Caddy/Launcher_Caddyfile")
        self.assertEqual(spec.data_dir, root / "Caddy/data")

    def test_https_readiness_trusts_caddy_working_certificate(self):
        tls = CaddyTLS(Path("/working-data"), Path("/saved-ca"))
        response = Mock(status=200)
        response.read.return_value = b"HLS ingress ready"
        connection = Mock()
        connection.getresponse.return_value = response
        context = Mock()
        with (
            patch.object(self.stack, "_docker_container_state", return_value="running", create=True),
            patch("hls_caddy_tls.ssl.create_default_context", return_value=context) as trust,
            patch("hls_stack_caddy.http.client.HTTPSConnection", return_value=connection) as https,
        ):
            self.stack._wait_for_caddy("id", CaddyIngressConfig("127.0.0.1", 4000), tls, timeout=1)
        trust.assert_called_once_with(cafile=str(tls.internal_certificate))
        https.assert_called_once_with("127.0.0.1", 4443, timeout=1, context=context)
        connection.close.assert_called_once()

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
            patch("hls_stack_caddy.os.geteuid", return_value=1000),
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
            patch("hls_stack_caddy.os.geteuid", return_value=1000),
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
        output = io.StringIO()
        with (
            patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, self.spec, None)),
            patch.object(self.stack, "_stop_litellm_ingress", create=True) as legacy,
            patch("hls_stack_caddy.prepare_socket_directory") as sockets,
            patch("hls_stack_caddy.prepare_ingress_files") as files,
            patch("hls_stack_caddy.dependencies.run_command") as command,
            redirect_stdout(output),
        ):
            self.stack.start_caddy(dry_run=True, recreate=True)
        legacy.assert_not_called()
        sockets.assert_not_called()
        files.assert_not_called()
        command.assert_not_called()
        self.assertIn("/opt/hls/sockets/proxy -> /s/proxy (read-only)", output.getvalue())
        self.assertIn(
            "/opt/hls/Caddy/Launcher_Caddyfile -> /etc/caddy/Launcher_Caddyfile (read-only)",
            output.getvalue(),
        )
        self.assertIn("/opt/hls/Caddy/data -> /data (read-write)", output.getvalue())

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

    def test_show_logs_labels_caddy_output(self):
        with (
            patch.object(self.stack, "_managed_caddy_container", return_value=("id", "running")),
            patch.object(self.stack, "show_container_logs", create=True) as show,
        ):
            self.stack.show_caddy_logs(tail="50", follow=True, show_log_path=False)
        show.assert_called_once_with("id", tail="50", follow=True, show_log_path=False, source="Caddy")

    def test_reuse_mismatch_reports_caddy_recreate_command(self):
        with (
            patch.object(self.stack, "_caddy_spec", return_value=(self.config, self.spec)),
            patch.object(self.stack, "_caddy_tls", return_value=Mock()),
            patch.object(self.stack, "_managed_caddy_container", return_value=("id", "running")),
            patch("hls_stack_caddy.dependencies.validate_socket_root"),
            patch("hls_stack_caddy.dependencies.PreflightChecks") as checks,
            patch("hls_stack_caddy.dependencies.program_name", return_value="hls"),
            patch("hls_stack_caddy.dependencies.run_command",
                  return_value=subprocess.CompletedProcess([], 0, "{}", "")),
            patch.object(CaddyContainer, "validate_inspect", side_effect=ValueError("fingerprint mismatch")),
            self.assertRaises(RuntimeError) as error,
        ):
            checks.return_value.check_image_available.return_value = "image-id"
            self.stack._plan_caddy_start(recreate=False)
        self.assertIn("fingerprint mismatch", str(error.exception))
        self.assertIn("hls caddy --start --recreate", str(error.exception))

    def test_recreate_restores_saved_ca_after_stopping_caddy(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "installation"
            root.mkdir(mode=0o700)
            saved = parent / "saved"
            saved.mkdir(mode=0o700)
            for name in ("root.crt", "root.key"):
                (saved / name).write_text(TEST_CA_CERT if name == "root.crt" else name)
                (saved / name).chmod(0o600)
            spec = CaddyContainer(
                self.spec.identity, self.spec.image, self.spec.socket_dir,
                root / "Caddy/Launcher_Caddyfile", root / "Caddy/data", self.spec.fingerprint,
            )
            events = []

            def stop():
                events.append("stop")

            def command(args, **kwargs):
                if args[:2] == ["docker", "rm"]:
                    return subprocess.CompletedProcess(args, 0, "", "")
                self.assertEqual(CaddyTLS(spec.data_dir, saved).check(), "matching")
                events.append("launch")
                return subprocess.CompletedProcess(args, 0, "d" * 64, "")

            with (
                patch.dict(os.environ, {"CADDY_CA_DIR": str(saved)}),
                patch("hls_stack_caddy.dependencies.INSTALLED_BASE", root),
                patch.object(self.stack, "_plan_caddy_start", return_value=(self.config, spec, ("old-id", "running"))),
                patch.object(self.stack, "_stop_litellm_ingress", create=True),
                patch.object(self.stack, "stop_caddy", side_effect=stop),
                patch.object(self.stack, "_wait_for_caddy"),
                patch("hls_stack_caddy.prepare_socket_directory"),
                patch("hls_stack_caddy.dependencies.run_command", side_effect=command),
            ):
                self.stack.start_caddy(recreate=True)
            self.assertEqual(events, ["stop", "launch"])

    def test_running_caddy_exports_ca_and_stops_before_changes_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            internal = data / CaddyTLS.CA_DIRECTORY
            internal.mkdir(parents=True, mode=0o700)
            for path in (data, data / "caddy", data / "caddy/pki", data / "caddy/pki/authorities"):
                path.chmod(0o700)
            for name, value in (("root.crt", TEST_CA_CERT), ("root.key", "private")):
                (internal / name).write_text(value)
                (internal / name).chmod(0o600)
            saved = root / "saved"
            saved.mkdir(mode=0o700)
            spec = CaddyContainer(
                self.spec.identity, self.spec.image, self.spec.socket_dir,
                self.spec.config_file, data, self.spec.fingerprint,
            )
            config = CaddyIngressConfig("127.0.0.1", 4000)
            output = io.StringIO()
            with (
                patch.dict(os.environ, {"CADDY_CA_DIR": str(saved), "TERM": "xterm"}),
                patch("hls_stack_caddy.dependencies.INSTALLED_BASE", root / "install"),
                patch.object(self.stack, "_plan_caddy_start", return_value=(config, spec, ("id", "running"))),
                patch.object(self.stack, "_stop_litellm_ingress", create=True) as legacy,
                patch.object(self.stack, "_wait_for_caddy"),
                patch("hls_stack_caddy.prepare_socket_directory"),
                patch.object(output, "isatty", return_value=True),
                redirect_stdout(output),
            ):
                self.stack.start_caddy()
                plain = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
                self.assertIn(f"Distribute the public certificate to clients using a trusted channel: {saved / 'root.crt'}", plain)
                self.assertIn("Caddy CA matches its persistent copy.", output.getvalue())
                self.assertIn(f"Caddy CA certificate SHA-256 fingerprint: {TEST_CA_FINGERPRINT}", plain)
                (saved / "root.key").write_text("different")
                legacy.reset_mock()
                with self.assertRaises(SystemExit):
                    self.stack.start_caddy(recreate=True)
                legacy.assert_not_called()
                self.assertIn("\033[1;31mERROR: Cannot start Caddy: Caddy CA differs", output.getvalue())

    def test_new_https_caddy_saves_generated_ca_and_reports_public_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            saved = root / "saved"
            saved.mkdir(mode=0o700)
            spec = CaddyContainer(
                self.spec.identity, self.spec.image, self.spec.socket_dir,
                self.spec.config_file, data, self.spec.fingerprint,
            )
            config = CaddyIngressConfig("127.0.0.1", 4000)

            def create_ca(*args, **kwargs):
                internal = data / CaddyTLS.CA_DIRECTORY
                internal.mkdir(parents=True, mode=0o700)
                for path in (data, data / "caddy", data / "caddy/pki", data / "caddy/pki/authorities"):
                    path.chmod(0o700)
                for name in ("root.crt", "root.key"):
                    (internal / name).write_text(TEST_CA_CERT if name == "root.crt" else name)
                    (internal / name).chmod(0o600)

            output = io.StringIO()
            with (
                patch.dict(os.environ, {"CADDY_CA_DIR": str(saved)}),
                patch("hls_stack_caddy.dependencies.INSTALLED_BASE", root / "install"),
                patch.object(self.stack, "_plan_caddy_start", return_value=(config, spec, None)),
                patch.object(self.stack, "_stop_litellm_ingress", create=True),
                patch.object(self.stack, "_launch_caddy_container", return_value=("id", True)),
                patch.object(self.stack, "_wait_for_caddy", side_effect=create_ca),
                redirect_stdout(output),
            ):
                self.stack.start_caddy()
            self.assertEqual(CaddyTLS(data, saved).check(), "matching")
            self.assertIn("WARNING: Created a persistent copy", output.getvalue())
            self.assertIn(str(saved / "root.crt"), output.getvalue())
            self.assertIn(f"Caddy CA certificate SHA-256 fingerprint: {TEST_CA_FINGERPRINT}", output.getvalue())

    def test_saved_ca_is_restored_before_caddy_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "installation"
            root.mkdir(mode=0o700)
            saved = parent / "saved"
            saved.mkdir(mode=0o700)
            for name in ("root.crt", "root.key"):
                (saved / name).write_text(name)
                (saved / name).chmod(0o600)
            spec = CaddyContainer(
                self.spec.identity, self.spec.image, self.spec.socket_dir,
                root / "Caddy/Launcher_Caddyfile", root / "Caddy/data", self.spec.fingerprint,
            )

            def launch(command, **kwargs):
                self.assertEqual(CaddyTLS(spec.data_dir, saved).check(), "matching")
                return subprocess.CompletedProcess(command, 0, "d" * 64, "")

            with (
                patch.dict(os.environ, {"CADDY_CA_DIR": str(saved)}),
                patch("hls_stack_caddy.dependencies.INSTALLED_BASE", root),
                patch("hls_stack_caddy.prepare_socket_directory"),
                patch("hls_stack_caddy.dependencies.run_command", side_effect=launch),
            ):
                container, started = self.stack._launch_caddy_container(self.config, spec, None)
            self.assertTrue(started)
            self.assertEqual(container, "d" * 64)


if __name__ == "__main__":
    unittest.main()
