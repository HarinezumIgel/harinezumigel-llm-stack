#!/usr/bin/env python3
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Test suite for harinezumigel-llm-stack.

This module tests the core functionality of the LLM stack launcher including:
- Environment variable loading and parsing
- Configuration validation
- Utility functions
- Docker container management
- Model deployment operations
"""

import errno
import io
import json
import os
import re
import runpy
import socket
import subprocess
import sys
import tempfile
import importlib.util
import unittest
from pathlib import Path
from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest.mock import MagicMock, patch

# Add the source directory to Python path
PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SCRIPT_DIR))
import hls_safe_logs
from hls_image_checks import ImageTagChecker
import hls_stack_support
import hls_stack_litellm

# Preload checkout helpers before mocked launcher paths redirect sibling imports.
importlib.import_module("hls_preflight")
importlib.import_module("hls_startup")
for module in (
    "hls_stack_cli",
    "hls_stack_caddy",
    "hls_stack_config",
    "hls_stack_docker",
    "hls_stack_litellm",
    "hls_stack_logs",
    "hls_stack_parser",
    "hls_stack_status",
    "hls_stack_vllm",
):
    importlib.import_module(module)
importlib.import_module("test_configured_models")

# Import the main script as a module
# Using importlib to handle the file with dashes in the name
spec = importlib.util.spec_from_file_location(
    "harinezumigel_llm_stack", SCRIPT_DIR / "harinezumigel-llm-stack.py"
)
if spec is None or spec.loader is None:
    raise RuntimeError("Failed to load harinezumigel-llm-stack.py module spec")

harinezumigel_llm_stack = importlib.util.module_from_spec(spec)
sys.modules["harinezumigel_llm_stack"] = harinezumigel_llm_stack

# Import against the example environment, never the machine's deployment or keys.
path_is_dir = Path.is_dir
path_exists = Path.exists
path_open = Path.open
path_resolve = Path.resolve


def _example_resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
    if path == SCRIPT_DIR / "harinezumigel-llm-stack.py":
        return Path("/opt/hls_llm_stack/src/harinezumigel-llm-stack.py")
    return path_resolve(path, *args, **kwargs)


def _example_exists(path: Path) -> bool:
    return path == Path("/opt/hls_llm_stack/config/env") or path_exists(path)


def _example_open(path: Path, *args: Any, **kwargs: Any) -> Any:
    return path_open(
        (
            PROJECT_DIR / "config" / "env.example"
            if path == Path("/opt/hls_llm_stack/config/env")
            else path
        ),
        *args,
        **kwargs,
    )


def _example_is_dir(path: Path) -> bool:
    return path == Path("/opt/hls_llm_stack") or path_is_dir(path)


with (
    patch.dict(os.environ, {"INSTALL_ROOT": "/opt/hls_llm_stack"}, clear=True),
    patch.object(Path, "resolve", autospec=True, side_effect=_example_resolve),
    patch.object(
        Path,
        "exists",
        autospec=True,
        side_effect=_example_exists,
    ),
    patch.object(
        Path,
        "open",
        autospec=True,
        side_effect=_example_open,
    ),
    patch.object(
        Path,
        "is_dir",
        autospec=True,
        side_effect=_example_is_dir,
    ),
):
    spec.loader.exec_module(harinezumigel_llm_stack)


def safe_unlink(path: str | Path) -> None:
    """Unlink a file path only when it exists."""
    file_path = Path(path)
    if file_path.exists():
        file_path.unlink()


class TestInstalledStartup(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "hls_llm_stack"
        script = self.root / "src" / "harinezumigel-llm-stack.py"
        script.parent.mkdir(parents=True)
        script.write_bytes((SCRIPT_DIR / script.name).read_bytes())
        self.env_file = self.root / "config" / "env"
        self.env_file.parent.mkdir()
        example = (PROJECT_DIR / "config" / "env.example").read_text()
        self.env_file.write_text(
            re.sub(
                r"^INSTALL_ROOT=.*$", f"INSTALL_ROOT={self.root}", example, flags=re.M
            )
        )
        self.command = Path(directory.name) / "bin" / "harinezumigel-llm-stack"
        self.command.parent.mkdir()
        self.command.symlink_to(script)

    def _run_startup(
        self, inherited_root: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment.pop("INSTALL_ROOT", None)
        if inherited_root is not None:
            environment["INSTALL_ROOT"] = inherited_root
        environment["PYTHONPATH"] = str(SCRIPT_DIR)
        environment["NO_COLOR"] = "1"
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "import runpy, sys; "
                "loaded = runpy.run_path(sys.argv[1]); "
                "print(loaded['INSTALLED_BASE']); "
                "print(loaded['litellm_socket_path']())",
                str(self.command),
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_symlink_startup_loads_environment_without_shell_export(self) -> None:
        result = self._run_startup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [str(self.root), str(self.root / "sockets" / "proxy" / "model.sock")],
        )

    def test_configured_root_mismatch_aborts_instead_of_redirecting(self) -> None:
        other = self.root.parent / "other" / "hls_llm_stack"
        self.env_file.write_text(f"INSTALL_ROOT={other}\n")
        result = self._run_startup(inherited_root=str(self.root))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            f"INSTALL_ROOT {other} does not match the located installation directory {self.root}",
            result.stdout,
        )
        self.assertNotIn("Traceback", result.stderr)

    def test_startup_still_rejects_missing_or_empty_loaded_root(self) -> None:
        for contents in ("", "INSTALL_ROOT=\n"):
            with self.subTest(contents=contents):
                self.env_file.write_text(contents)
                result = self._run_startup()
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("ERROR: INSTALL_ROOT must be set", result.stdout)

    def test_root_is_rejected_before_configuration_is_loaded(self) -> None:
        self.env_file.write_text("")
        environment = {**os.environ, "PYTHONPATH": str(SCRIPT_DIR)}
        for uid, euid in ((0, 0), (0, 1000), (1000, 0)):
            for args in (["--help"], ["--status"], ["all", "--start"]):
                with self.subTest(uid=uid, euid=euid, args=args):
                    result = subprocess.run(
                        [
                            sys.executable, "-c",
                            f"import os, runpy, sys; os.getuid = lambda: {uid}; "
                            f"os.geteuid = lambda: {euid}; sys.argv = sys.argv[1:]; "
                            "runpy.run_path(sys.argv[0], run_name='__main__')",
                            str(self.command), *args,
                        ],
                        env=environment, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("harinezumigel-llm-stack", result.stderr)
                    self.assertIn("cannot run as root", result.stderr)
                    self.assertIn("without sudo", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertNotIn("INSTALL_ROOT", result.stdout)

    def test_missing_caddy_ca_directory_stops_launch_and_is_reported_by_check(self) -> None:
        ca_dir = self.root.parent / "missing-ca"
        with self.env_file.open("a") as env:
            env.write(f"\nCADDY_CA_DIR={ca_dir}\n")
        environment = {**os.environ, "PYTHONPATH": str(SCRIPT_DIR), "NO_COLOR": "1"}
        for flag in ("--list", "--check-config"):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [sys.executable, str(self.command), flag],
                    env=environment, capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("Caddy CA directory does not exist", result.stdout)
                self.assertFalse(ca_dir.exists())
                if flag == "--check-config":
                    self.assertIn("Configuration check failed.", result.stdout)


class TestEnvironmentLoading(unittest.TestCase):
    """Test environment variable loading and parsing."""

    def test_load_env_file_basic(self):
        """Test loading basic KEY=value pairs."""
        from harinezumigel_llm_stack import load_env_file  # type: ignore

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix="env") as f:
            f.write("TEST_VAR1=value1\n")
            f.write("TEST_VAR2=value2\n")
            f.write("# Comment line\n")
            f.write("\n")
            f.write("TEST_VAR3=value3\n")
            temp_path = f.name

        try:
            load_env_file(temp_path)
            self.assertEqual(os.environ.get("TEST_VAR1"), "value1")
            self.assertEqual(os.environ.get("TEST_VAR2"), "value2")
            self.assertEqual(os.environ.get("TEST_VAR3"), "value3")
        finally:
            safe_unlink(temp_path)
            # Clean up environment
            for key in ["TEST_VAR1", "TEST_VAR2", "TEST_VAR3"]:
                os.environ.pop(key, None)

    def test_load_env_file_with_export(self):
        """Test loading KEY=value with export prefix."""
        from harinezumigel_llm_stack import load_env_file  # type: ignore

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix="env") as f:
            f.write("export EXPORT_VAR1=exported1\n")
            f.write("EXPORT_VAR2=exported2\n")
            temp_path = f.name

        try:
            load_env_file(temp_path)
            self.assertEqual(os.environ.get("EXPORT_VAR1"), "exported1")
            self.assertEqual(os.environ.get("EXPORT_VAR2"), "exported2")
        finally:
            safe_unlink(temp_path)
            os.environ.pop("EXPORT_VAR1", None)
            os.environ.pop("EXPORT_VAR2", None)

    def test_load_env_file_with_variable_expansion(self):
        """Test variable expansion ${VAR} and $VAR."""
        from harinezumigel_llm_stack import load_env_file  # type: ignore

        os.environ["BASE_DIR"] = "/opt/test"

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix="env") as f:
            f.write("EXPANDED1=${BASE_DIR}/subdir\n")
            f.write("EXPANDED2=$BASE_DIR/another\n")
            temp_path = f.name

        try:
            load_env_file(temp_path)
            self.assertEqual(os.environ.get("EXPANDED1"), "/opt/test/subdir")
            self.assertEqual(os.environ.get("EXPANDED2"), "/opt/test/another")
        finally:
            safe_unlink(temp_path)
            os.environ.pop("BASE_DIR", None)
            os.environ.pop("EXPANDED1", None)
            os.environ.pop("EXPANDED2", None)

    def test_load_env_file_nonexistent(self):
        """Test that loading nonexistent file doesn't raise error."""
        from harinezumigel_llm_stack import load_env_file  # type: ignore

        # Should not raise
        load_env_file("/nonexistent/fileenv")

    def test_load_env_file_inline_comments(self):
        """Strip comments without damaging quoted or embedded hash characters."""
        cases = [
            ("localhost    # <YOUR HOST>", "localhost"),
            ("0.0.0.0\t# <YOUR BIND HOST>", "0.0.0.0"),
            ("8011 # backend port", "8011"),
            ('"value # literal" # comment', "value # literal"),
            ("'value # literal' # comment", "value # literal"),
            ("secret#suffix # comment", "secret#suffix"),
            ("# comment only", ""),
            ('"" # empty value', ""),
            ('"  padded # literal  " # comment', "  padded # literal  "),
            ('"say \\"hi # literal\\"" # comment', 'say \\"hi # literal\\"'),
        ]
        with patch.dict(os.environ):
            for raw_value, expected in cases:
                with self.subTest(raw_value=raw_value):
                    with tempfile.TemporaryDirectory() as directory:
                        env_path = Path(directory) / "env"
                        env_path.write_text(
                            f"TEST_INLINE={raw_value}\n", encoding="utf-8"
                        )
                        harinezumigel_llm_stack.load_env_file(str(env_path))
                    self.assertEqual(os.environ["TEST_INLINE"], expected)

    def test_load_env_file_expands_previous_assignments_and_overrides_process(self):
        with patch.dict(os.environ, {"TEST_ENV_BASE": "old"}, clear=True):
            with tempfile.TemporaryDirectory() as directory:
                env_path = Path(directory) / "env"
                env_path.write_text(
                    "# ignored\ninvalid line\n"
                    "export TEST_ENV_BASE='new # value' # comment\n"
                    "TEST_ENV_RESULT=${TEST_ENV_BASE}/$TEST_ENV_BASE\n",
                    encoding="utf-8",
                )
                harinezumigel_llm_stack.load_env_file(str(env_path))
            self.assertEqual(os.environ["TEST_ENV_BASE"], "new # value")
            self.assertEqual(os.environ["TEST_ENV_RESULT"], "new # value/new # value")

    def test_env_string_required(self):
        """Test env_string with required flag."""
        from harinezumigel_llm_stack import env_string  # type: ignore

        os.environ["REQUIRED_VAR"] = "test_value"
        self.assertEqual(env_string("REQUIRED_VAR", required=True), "test_value")

        # Test missing required variable causes exit
        with self.assertRaises(SystemExit):
            env_string("MISSING_REQUIRED_VAR", required=True)

        os.environ.pop("REQUIRED_VAR", None)

    def test_env_string_with_default(self):
        """Test env_string with default value."""
        from harinezumigel_llm_stack import env_string  # type: ignore

        result = env_string("NONEXISTENT_VAR", default="default_value")
        self.assertEqual(result, "default_value")

    def test_env_int(self):
        """Test env_int parsing."""
        from harinezumigel_llm_stack import env_int  # type: ignore

        os.environ["INT_VAR"] = "42"
        self.assertEqual(env_int("INT_VAR"), 42)

        # Test invalid integer
        os.environ["BAD_INT"] = "not_a_number"
        with self.assertRaises(SystemExit):
            env_int("BAD_INT", required=True)

        os.environ.pop("INT_VAR", None)
        os.environ.pop("BAD_INT", None)


class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions."""

    def test_resolve_env_value_plain_string(self):
        """Test resolve_env_value with plain strings."""
        from harinezumigel_llm_stack import resolve_env_value  # type: ignore

        self.assertEqual(resolve_env_value("plain"), "plain")
        self.assertEqual(resolve_env_value(None), "")
        self.assertEqual(resolve_env_value(123), 123)

    def test_resolve_env_value_os_environ(self):
        """Test resolve_env_value with os.environ/ prefix."""
        from harinezumigel_llm_stack import resolve_env_value  # type: ignore

        os.environ["TEST_RESOLVE"] = "resolved_value"
        result = resolve_env_value("os.environ/TEST_RESOLVE")
        self.assertEqual(result, "resolved_value")
        os.environ.pop("TEST_RESOLVE", None)

    def test_resolve_env_value_shell_style(self):
        """Test resolve_env_value with shell-style variables."""
        from harinezumigel_llm_stack import resolve_env_value  # type: ignore

        os.environ["SHELL_VAR"] = "expanded"
        result = resolve_env_value("$SHELL_VAR/path")
        self.assertEqual(result, "expanded/path")
        os.environ.pop("SHELL_VAR", None)

    def test_docker_safe_name(self):
        """Test docker_safe_name conversion."""
        from harinezumigel_llm_stack import docker_safe_name  # type: ignore

        self.assertEqual(docker_safe_name("Model_Name"), "model_name")
        self.assertEqual(docker_safe_name("model@#$name"), "model-name")
        self.assertEqual(docker_safe_name("--multiple---dashes--"), "multiple-dashes")
        self.assertEqual(docker_safe_name("CamelCase123"), "camelcase123")

    def test_backend_model_without_provider(self):
        """Test backend_model_without_provider."""
        from harinezumigel_llm_stack import backend_model_without_provider  # type: ignore

        self.assertEqual(backend_model_without_provider("openai/gpt-4"), "gpt-4")
        self.assertEqual(backend_model_without_provider("model-name"), "model-name")
        self.assertEqual(backend_model_without_provider(""), "")

    def test_as_int(self):
        """Test as_int conversion."""
        from harinezumigel_llm_stack import as_int  # type: ignore

        self.assertEqual(as_int("42"), 42)
        self.assertEqual(as_int(42), 42)
        self.assertEqual(as_int("not_a_number", default=99), 99)
        self.assertIsNone(as_int(None))
        self.assertEqual(as_int(None, default=10), 10)

    def test_as_float(self):
        """Test as_float conversion."""
        from harinezumigel_llm_stack import as_float  # type: ignore

        self.assertEqual(as_float("3.14"), 3.14)
        self.assertEqual(as_float(3.14), 3.14)
        self.assertEqual(as_float("not_a_number", default=1.5), 1.5)
        self.assertIsNone(as_float(None))
        self.assertEqual(as_float(None, default=2.5), 2.5)

    def test_as_bool(self):
        """Test as_bool conversion."""
        from harinezumigel_llm_stack import as_bool  # type: ignore

        # Test truthy values
        self.assertTrue(as_bool(True))
        self.assertTrue(as_bool("true"))
        self.assertTrue(as_bool("True"))
        self.assertTrue(as_bool("1"))
        self.assertTrue(as_bool("yes"))
        self.assertTrue(as_bool("on"))

        # Test falsy values
        self.assertFalse(as_bool(False))
        self.assertFalse(as_bool("false"))
        self.assertFalse(as_bool("0"))
        self.assertFalse(as_bool("no"))
        self.assertFalse(as_bool("y"))  # 'y' removed from truthy set
        self.assertFalse(as_bool(""))
        self.assertFalse(as_bool(None))

    def test_docker_ipc_arg(self):
        """Test docker_ipc_arg normalization."""
        from harinezumigel_llm_stack import docker_ipc_arg  # type: ignore

        self.assertIsNone(docker_ipc_arg(None))
        self.assertIsNone(docker_ipc_arg(""))
        self.assertEqual(docker_ipc_arg("host"), "--ipc=host")
        self.assertEqual(docker_ipc_arg(" --ipc=host "), "--ipc=host")
        self.assertEqual(docker_ipc_arg("ipc=private"), "--ipc=private")

    def test_port_in_use(self):
        """Test port_in_use check."""
        from harinezumigel_llm_stack import port_in_use  # type: ignore

        # Create a temporary server to occupy a port
        test_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        test_socket.bind(("127.0.0.1", 0))
        _, port = test_socket.getsockname()
        test_socket.listen(1)

        try:
            # Port should be in use
            self.assertTrue(port_in_use(port, "127.0.0.1"))
        finally:
            test_socket.close()

        # Port should now be free (after a brief moment)
        import time

        time.sleep(0.1)
        self.assertFalse(port_in_use(port, "127.0.0.1"))

    @patch("harinezumigel_llm_stack.socket.socket")
    def test_port_in_use_reports_bind_errors(self, mock_socket: Any) -> None:
        """Do not misreport invalid hosts or permission errors as occupied ports."""
        errors = [
            socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
            OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address"),
            PermissionError(errno.EACCES, "Permission denied"),
        ]
        for error in errors:
            with self.subTest(error=error):
                mock_socket.return_value.bind.side_effect = error
                with (
                    patch.object(sys.stdout, "isatty", return_value=False),
                    patch("builtins.print") as mock_print,
                ):
                    with self.assertRaises(SystemExit) as context:
                        harinezumigel_llm_stack.port_in_use(8011, "invalid-host")
                self.assertEqual(context.exception.code, 1)
                mock_print.assert_called_once_with(
                    f"ERROR: Could not check port 8011 on invalid-host: {error}"
                )
                mock_socket.return_value.close.assert_called()

    def test_redact_command(self):
        """Test redact_command for sensitive data."""
        from harinezumigel_llm_stack import redact_command  # type: ignore

        cmd = [
            "litellm",
            "--api-key",
            "secret123",
            "--token",
            "token456",
            "--other-flag",
            "value",
        ]

        redacted = redact_command(cmd)

        self.assertEqual(redacted[0], "litellm")
        self.assertEqual(redacted[1], "--api-key")
        self.assertEqual(redacted[2], "***REDACTED***")
        self.assertEqual(redacted[3], "--token")
        self.assertEqual(redacted[4], "***REDACTED***")
        self.assertEqual(redacted[5], "--other-flag")
        self.assertEqual(redacted[6], "value")

    def test_extract_nvidia_driver_mismatch(self):
        """Extract required and detected versions from NVIDIA mismatch errors."""
        from hls_preflight import extract_nvidia_driver_mismatch

        message = (
            "This container was built for NVIDIA Driver Release 595.58 or later, "
            "but version 580.178.04 was detected and compatibility mode is unavailable"
        )

        self.assertEqual(
            extract_nvidia_driver_mismatch(message),
            ("595.58", "580.178.04"),
        )

    def test_extract_nvidia_driver_mismatch_no_match(self):
        """Non-mismatch messages should return None."""
        from hls_preflight import extract_nvidia_driver_mismatch

        self.assertIsNone(extract_nvidia_driver_mismatch("unrelated docker error"))


class TestFormatLogLine(unittest.TestCase):
    """Test log formatting functions."""

    def test_format_log_line_with_stacktrace(self):
        """Test _format_log_line extracts stacktrace."""
        from harinezumigel_llm_stack import _format_log_line  # type: ignore

        log_obj = {
            "level": "ERROR",
            "message": "Test error",
            "stacktrace": "line1\\nline2\\nline3",
        }
        log_line = json.dumps(log_obj)

        result = _format_log_line(log_line)

        # Should have JSON without stacktrace + actual stacktrace
        self.assertIn('"level": "ERROR"', result)
        self.assertIn('"message": "Test error"', result)
        self.assertNotIn('"stacktrace"', result.split("\n")[0])
        self.assertIn("line1\\nline2\\nline3", result)

    def test_format_log_line_without_stacktrace(self):
        """Test _format_log_line with regular JSON."""
        from harinezumigel_llm_stack import _format_log_line  # type: ignore

        log_obj = {"level": "INFO", "message": "Normal log"}
        log_line = json.dumps(log_obj)

        result = _format_log_line(log_line)
        self.assertEqual(result, log_line)

    def test_format_log_line_non_json(self):
        """Test _format_log_line with non-JSON input."""
        from harinezumigel_llm_stack import _format_log_line  # type: ignore

        plain_text = "This is not JSON"
        result = _format_log_line(plain_text)
        self.assertEqual(result, plain_text)

    def test_format_log_line_pretty_debug_json(self):
        """Test _format_log_line pretty debug output for JSON records."""
        from harinezumigel_llm_stack import _format_log_line  # type: ignore

        log_obj = {
            "timestamp": "2026-10-18T09:00:00",
            "level": "DEBUG",
            "component": "LiteLLM",
            "logger": "proxy.py:42",
            "message": "Debug message",
            "extra": "value",
            "stacktrace": "line1\\nline2",
        }
        log_line = json.dumps(log_obj)

        result = _format_log_line(log_line, pretty_debug=True)

        self.assertIn("[2026-10-18T09:00:00] DEBUG", result)
        self.assertIn("LiteLLM (proxy.py:42)", result)
        self.assertIn("Debug message", result)
        self.assertIn("extra=value", result)
        self.assertIn("stacktrace:\nline1\\nline2", result)

    def test_format_log_line_pretty_debug_non_json(self):
        """Test _format_log_line pretty debug output for plain text records."""
        from harinezumigel_llm_stack import _format_log_line  # type: ignore

        plain_text = "plain line"
        result = _format_log_line(plain_text, pretty_debug=True)
        self.assertEqual(result, plain_text)

    def test_stream_labels_each_formatted_line_and_redacts_secrets(self):
        record = json.dumps({"message": "secret", "stacktrace": "first\nsecond secret"})
        command = [sys.executable, "-c", f"print({record!r})"]
        for pretty in (False, True):
            with self.subTest(pretty=pretty), redirect_stdout(io.StringIO()) as output:
                status = hls_stack_support._stream_formatted_logs(  # pyright: ignore[reportPrivateUsage]
                    command, pretty_debug=pretty, redact_values=("secret",), source="LiteLLM"
                )
            self.assertEqual(status, 0)
            lines = output.getvalue().splitlines()
            self.assertTrue(all(line.startswith("[LiteLLM] ") for line in lines))
            self.assertIn("[LiteLLM] first\n[LiteLLM] second ***REDACTED***", output.getvalue())
            self.assertNotIn("secret", output.getvalue())


class TestAppConfig(unittest.TestCase):
    """Test AppConfig dataclass."""

    def setUp(self):
        """Set up test environment variables."""
        self.env_vars = {
            "LITELLM_CONFIG": "/opt/hls_llm_stack/config/config.yaml",
            "MODEL_ROOT": "/models",
            "LITELLM_VENV_ACTIVATE": "/opt/hls_llm_stack/venv/bin/activate",
            "LITELLM_BIN": "/opt/hls_llm_stack/venv/bin/litellm",
            "CADDY_BIND_HOST": "0.0.0.0",
            "CADDY_HTTP_PORT": "4000",
            "LITELLM_DOCKER_IMAGE": "litellm:test",
            "VLLM_HOST": "localhost",
            "VLLM_BIND_HOST": "0.0.0.0",
            "VLLM_CONTAINER_PORT": "8000",
            "VLLM_DOCKER_IMAGE": "vllm/vllm-openai:latest",
            "VLLM_MODEL_VOLUME": "/models:/models:ro",
            "VLLM_CACHE_VOLUME": "/cache:/cache",
        }
        for key, value in self.env_vars.items():
            os.environ[key] = value

    def tearDown(self):
        """Clean up test environment variables."""
        for key in self.env_vars:
            os.environ.pop(key, None)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_app_config_from_env(self, mock_load: Any) -> None:
        """Test AppConfig.from_env() loads all required fields."""
        from harinezumigel_llm_stack import AppConfig, INSTALLED_BASE  # type: ignore

        config = AppConfig.from_env()

        self.assertEqual(config.litellm_config, "/opt/hls_llm_stack/config/config.yaml")
        self.assertEqual(config.model_root, "/models")
        self.assertEqual(config.env_file, str(INSTALLED_BASE / "config" / "env"))
        self.assertEqual(config.caddy_http_port, 4000)
        self.assertEqual(config.vllm_container_port, 0)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_app_config_missing_required(self, mock_load: Any) -> None:
        """Test AppConfig.from_env() fails with missing required vars."""
        from harinezumigel_llm_stack import AppConfig  # type: ignore

        os.environ.pop("MODEL_ROOT")

        with self.assertRaises(SystemExit):
            AppConfig.from_env()

    def test_app_config_derives_config_path_from_installed_base(self) -> None:
        """The installed base determines the config path, not the environment."""
        with (
            patch.object(
                harinezumigel_llm_stack, "INSTALLED_BASE", Path("/test/install")
            ),
            patch.dict(os.environ, {"LITELLM_CONFIG": "/ignored/config.yaml"}),
        ):
            config = harinezumigel_llm_stack.AppConfig.from_env()
        self.assertEqual(config.litellm_config, "/test/install/config/config.yaml")


class TestModelRequirements(unittest.TestCase):
    """Test model requirement validation functions."""

    def test_require_model_int_valid(self):
        """Test require_model_int with valid integer."""
        from harinezumigel_llm_stack import require_model_int  # type: ignore

        model_info = {"max_tokens": 4096}
        result = require_model_int("test_model", model_info, "max_tokens")
        self.assertEqual(result, 4096)

    def test_require_model_int_missing(self):
        """Test require_model_int with missing key."""
        from harinezumigel_llm_stack import require_model_int  # type: ignore

        model_info: dict[str, Any] = {}

        with self.assertRaises(SystemExit):
            require_model_int("test_model", model_info, "missing_key")

    def test_require_model_float_valid(self):
        """Test require_model_float with valid float."""
        from harinezumigel_llm_stack import require_model_float  # type: ignore

        model_info = {"gpu_memory_utilization": 0.9}
        result = require_model_float("test_model", model_info, "gpu_memory_utilization")
        self.assertEqual(result, 0.9)

    def test_require_model_float_missing(self):
        """Test require_model_float with missing key."""
        from harinezumigel_llm_stack import require_model_float  # type: ignore

        model_info: dict[str, Any] = {}

        with self.assertRaises(SystemExit):
            require_model_float("test_model", model_info, "missing_key")


class TestLLMStackInit(unittest.TestCase):
    """Test LLMStack initialization and configuration parsing."""

    def setUp(self):
        """Set up test configuration."""
        self.env_vars = {
            "LITELLM_CONFIG": "/opt/hls_llm_stack/config/config.yaml",
            "MODEL_ROOT": "/models",
            "LITELLM_VENV_ACTIVATE": "/opt/hls_llm_stack/venv/bin/activate",
            "LITELLM_BIN": "/opt/hls_llm_stack/venv/bin/litellm",
            "CADDY_BIND_HOST": "0.0.0.0",
            "CADDY_HTTP_PORT": "4000",
            "LITELLM_DOCKER_IMAGE": "litellm:test",
            "VLLM_HOST": "localhost",
            "VLLM_BIND_HOST": "0.0.0.0",
            "VLLM_CONTAINER_PORT": "8000",
            "VLLM_DOCKER_IMAGE": "vllm/vllm-openai:latest",
            "VLLM_MODEL_VOLUME": "/models:/models:ro",
            "VLLM_CACHE_VOLUME": "/cache:/cache",
        }
        for key, value in self.env_vars.items():
            os.environ[key] = value

    def tearDown(self):
        """Clean up test environment."""
        for key in self.env_vars:
            os.environ.pop(key, None)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_llmstack_init(self, mock_load: Any) -> None:
        """Test LLMStack initialization."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        self.assertEqual(stack.config, config)
        self.assertIsInstance(stack.models, dict)
        self.assertEqual(len(stack.models), 0)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_parse_api_base(self, mock_load: Any) -> None:
        """Test _parse_api_base URL parsing."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        host, port = stack._parse_api_base("http://localhost:8001/v1")
        self.assertEqual(host, "localhost")
        self.assertEqual(port, 8001)

        host, port = stack._parse_api_base("http://127.0.0.1:9000")
        self.assertEqual(host, "127.0.0.1")
        self.assertEqual(port, 9000)

        for url, expected_port in [
            ("http://localhost/v1", 80),
            ("https://localhost/v1", 443),
        ]:
            with self.subTest(url=url):
                self.assertEqual(
                    stack._parse_api_base(url), ("localhost", expected_port)
                )

    def test_example_env_configures_caddy_ingress(self):
        """The example configures explicit ingress without backend TCP ports."""
        with patch.dict(os.environ, clear=True):
            harinezumigel_llm_stack.load_env_file(
                str(PROJECT_DIR / "config" / "env.example")
            )
            with patch("harinezumigel_llm_stack.load_env_file"):
                config = harinezumigel_llm_stack.AppConfig.from_env()
            self.assertEqual(config.caddy_bind_host, "192.168.100.50")
            self.assertEqual(os.environ["CADDY_HTTPS_PORT"], "4443")
            self.assertNotIn("QWEN3_CODER_30B_A3B_INSTRUCT_API_BASE", os.environ)

    def test_example_speculative_configs_are_forwarded_only_for_llms(self):
        with patch.dict(os.environ, clear=True):
            harinezumigel_llm_stack.load_env_file(
                str(PROJECT_DIR / "config" / "env.example")
            )
            config = replace(
                harinezumigel_llm_stack.AppConfig.from_env(),
                litellm_config=str(PROJECT_DIR / "config" / "config.yaml.example"),
            )
            stack = harinezumigel_llm_stack.LLMStack(config)
            stack.load_models()
            expected_ngram = {
                "method": "ngram",
                "num_speculative_tokens": 5,
                "prompt_lookup_max": 4,
                "prompt_lookup_min": 2,
            }
            for model in stack.models.values():
                with self.subTest(model=model.name):
                    runtime = stack._resolve_runtime_settings(model)
                    command = stack._build_vllm_command(
                        model,
                        Path("/models") / model.model_info["model_dir"],
                        model.api_base_port,
                        runtime,
                    )
                    if (
                        model.model_info.get("mode")
                        in (
                            "embedding",
                            "rerank",
                        )
                        or model.name in (
                            "qwen3-coder-30b-a3b-instruct",
                            "qwen4-35b-a3b-fp8",
                        )
                    ):
                        self.assertNotIn("speculative_config", model.model_info)
                        self.assertNotIn("--speculative-config", command)
                        continue
                    speculative = model.model_info["speculative_config"]
                    if model.name != "qwen3.8-27B":
                        self.assertEqual(speculative, expected_ngram)
                    self.assertEqual(command.count("--speculative-config"), 1)
                    self.assertEqual(
                        json.loads(command[command.index("--speculative-config") + 1]),
                        speculative,
                    )

    def test_example_load_format_is_auto_and_forwarded_for_every_model(self):
        with patch.dict(os.environ, clear=True):
            harinezumigel_llm_stack.load_env_file(
                str(PROJECT_DIR / "config" / "env.example")
            )
            config = replace(
                harinezumigel_llm_stack.AppConfig.from_env(),
                litellm_config=str(PROJECT_DIR / "config" / "config.yaml.example"),
            )
            stack = harinezumigel_llm_stack.LLMStack(config)
            stack.load_models()
            self.assertTrue(stack.models)
            for model in stack.models.values():
                with self.subTest(model=model.name):
                    self.assertEqual(model.model_info.get("load_format"), "auto")
                    command = stack._build_vllm_command(
                        model,
                        Path("/models") / model.model_info["model_dir"],
                        model.api_base_port,
                        stack._resolve_runtime_settings(model),
                    )
                    self.assertEqual(command.count("--load-format"), 1)
                    self.assertEqual(
                        command[command.index("--load-format") + 1], "auto"
                    )

            model = next(iter(stack.models.values()))
            model.model_info.pop("load_format")
            command = stack._build_vllm_command(
                model,
                Path("/models") / model.model_info["model_dir"],
                model.api_base_port,
                stack._resolve_runtime_settings(model),
            )
            self.assertNotIn("--load-format", command)

    def test_qwen4_recipe_command_and_optional_parameters(self):
        with patch.dict(os.environ, clear=True):
            harinezumigel_llm_stack.load_env_file(
                str(PROJECT_DIR / "config" / "env.example")
            )
            config = replace(
                harinezumigel_llm_stack.AppConfig.from_env(),
                litellm_config=str(PROJECT_DIR / "config" / "config.yaml.example"),
            )
            stack = harinezumigel_llm_stack.LLMStack(config)
            stack.load_models()
            model = stack.models["qwen4-35b-a3b-fp8"]
            self.assertEqual(model.model_info["model_dir"], "Qwen4-35B-A3B-FP8")
            runtime = stack._resolve_runtime_settings(model)
            command = stack._build_vllm_command(
                model, Path("/models/Qwen4-35B-A3B-FP8"), model.api_base_port, runtime
            )
            image = (
                "docker.io/vllm/vllm-openai:qwen4@sha256:"
                "63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
            )
            image_index = command.index(image)
            self.assertIn("--pull=never", command[:image_index])
            self.assertFalse(
                any(arg.startswith("VLLM_ENGINE_READY_TIMEOUT_S=") for arg in command)
            )
            self.assertIsNone(model.api_base_port)
            self.assertNotIn("--privileged", command[:image_index])
            for flag in (
                "--ipc=private",
                "--network=none",
                "--entrypoint",
            ):
                self.assertIn(flag, command[:image_index])
            self.assertEqual(command[command.index("--entrypoint") + 1], "env")
            self.assertNotIn("-c", command[:image_index + 1])
            self.assertIn(
                ["vllm-rs", "serve", "/models/Qwen4-35B-A3B-FP8"],
                [command[i : i + 3] for i in range(len(command))],
            )
            self.assertEqual(command[command.index("--uds") + 1], "/run/hls-socket/model.sock")
            self.assertNotIn("-p", command)
            self.assertNotIn("--model", command[image_index:])
            self.assertNotIn("--trust-remote-code", command[image_index:])
            for flag in (
                "--enable-prefix-caching",
                "--disable-flashinfer-autotune",
                "--enable-auto-tool-choice",
            ):
                self.assertIn(flag, command[image_index:])
            for flag, expected in (
                ("--tensor-parallel-size", "1"),
                ("--max-model-len", "1048576"),
                ("--gpu-memory-utilization", "0.75"),
                ("--max-num-seqs", "1"),
                ("--kv-cache-dtype", "fp8"),
                ("--tool-call-parser", "qwen4"),
                ("--reasoning-parser", "qwen4"),
            ):
                self.assertEqual(command[command.index(flag) + 1], expected)
            self.assertEqual(
                json.loads(command[command.index("--attention-config") + 1]),
                {"indexer_kv_dtype": "fp8"},
            )
            self.assertNotIn("--speculative-config", command)
            self.assertEqual(
                (model.context_length, model.max_input_tokens, model.max_output_tokens),
                (1048576, 786432, 262144),
            )
            with redirect_stdout(io.StringIO()) as output:
                stack._print_vllm_start_summary(
                    model,
                    Path("/models/Qwen4-35B-A3B-FP8"),
                    model.api_base_port,
                    runtime,
                    command,
                )
            summary = output.getvalue()
            for label, value in (
                ("Docker privileged", "False"),
                ("Rust frontend", "True"),
                ("Tensor parallel size", "1"),
                ("Disable FlashInfer autotune", "True"),
                ("Engine ready timeout", "not set (vLLM default)"),
                ("Max num seqs", "1 (configured)"),
                ("Trust remote code", "False (configured; flag not passed"),
            ):
                self.assertRegex(summary, rf"(?m)^{re.escape(label)}:\s+{re.escape(value)}")
            rows = summary.split("WARNING:", 1)[1].split("Docker run command:", 1)[0].splitlines()[1:]
            positions = [
                match.start(2)
                for row in rows
                if (match := re.match(r"^([^:]+:)\s+(\S.*)$", row))
            ]
            self.assertGreater(len(positions), 30)
            self.assertEqual(len(set(positions)), 1)
            for field, value in (
                ("max_model_len", "invalid"),
                ("max_model_len", 0),
                ("tensor_parallel_size", 0),
                ("tensor_parallel_size", True),
                ("engine_ready_timeout_s", 0),
                ("engine_ready_timeout_s", -1),
                ("engine_ready_timeout_s", True),
                ("engine_ready_timeout_s", 1.5),
                ("engine_ready_timeout_s", "1800"),
                ("docker_image", ""),
            ):
                with self.subTest(field=field, value=value):
                    invalid_model = replace(
                        model, model_info={**model.model_info, field: value}
                    )
                    with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                        stack._build_vllm_command(
                            invalid_model,
                            Path("/models/Qwen4-35B-A3B-FP8"),
                            model.api_base_port,
                            runtime,
                        )
            configured_model = replace(
                model, model_info={**model.model_info, "engine_ready_timeout_s": 300}
            )
            command = stack._build_vllm_command(
                configured_model,
                Path("/models/Qwen4-35B-A3B-FP8"),
                model.api_base_port,
                runtime,
            )
            timeout_index = command.index("VLLM_ENGINE_READY_TIMEOUT_S=300")
            self.assertLess(timeout_index, command.index(image))
            self.assertEqual(command[timeout_index - 1], "-e")

    def test_standalone_coding_profiles_preserve_native_precision_and_context(self):
        with patch.dict(os.environ, clear=True):
            harinezumigel_llm_stack.load_env_file(
                str(PROJECT_DIR / "config" / "env.example")
            )
            config = replace(
                harinezumigel_llm_stack.AppConfig.from_env(),
                litellm_config=str(PROJECT_DIR / "config" / "config.yaml.example"),
            )
            stack = harinezumigel_llm_stack.LLMStack(config)
            stack.load_models()
            for name in ("qwen3.8-27B", "qwen3-coder-30b-a3b-instruct"):
                with self.subTest(model=name):
                    model = stack.models[name]
                    self.assertEqual(
                        (
                            model.context_length,
                            model.max_input_tokens,
                            model.max_output_tokens,
                            model.model_info["max_tokens"],
                        ),
                        (253952, 233472, 16384, 16384),
                    )
                    self.assertEqual(model.max_num_seqs, 1)
                    self.assertIsNone(model.model_info["quantization"])
                    self.assertEqual(model.model_info["kv_cache_dtype"], "auto")
                    self.assertTrue(model.model_info["enable_prefix_caching"])
                    self.assertTrue(model.model_info["enable_chunked_prefill"])
                    self.assertFalse(model.model_info["enforce_eager"])
                    self.assertEqual(model.model_info["max_num_batched_tokens"], 16384)
                    runtime: dict[str, int | float | str | None] = {
                        "context_length": model.context_length,
                        "gpu_memory_utilization": model.gpu_memory_utilization,
                        "max_num_seqs": model.max_num_seqs,
                        "dtype": model.dtype,
                    }
                    command = stack._build_vllm_command(
                        model,
                        Path("/models") / model.model_info["model_dir"],
                        model.api_base_port,
                        runtime,
                    )
                    self.assertIn("--enable-chunked-prefill", command)
                    self.assertIn("--enable-prefix-caching", command)
                    self.assertNotIn("--enforce-eager", command)
                    self.assertEqual(
                        command[command.index("--max-model-len") + 1], "253952"
                    )
                    if name == "qwen3.8-27B":
                        self.assertEqual(
                            json.loads(command[command.index("--speculative-config") + 1]),
                            model.model_info["speculative_config"],
                        )
                    else:
                        self.assertNotIn("speculative_config", model.model_info)
                        self.assertNotIn("--speculative-config", command)
            self.assertEqual(
                stack.models["qwen3.8-27B"].model_info["speculative_config"],
                {"method": "mtp", "num_speculative_tokens": 3},
            )
            for name in ("qwen3.8-27B", "qwen3-coder-30b-a3b-instruct"):
                self.assertEqual(
                    stack.models[name].model_info["attention_backend"], "flashinfer"
                )


class _StackEnvironmentTestCase(unittest.TestCase):
    def setUp(self):
        log_root = tempfile.TemporaryDirectory()
        self.addCleanup(log_root.cleanup)
        self.assertTrue(Path(log_root.name).is_dir())
        self.assertFalse(Path(log_root.name).is_symlink())
        root_patch = patch.object(
            hls_stack_support, "INSTALLED_BASE", Path(log_root.name)
        )
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.env_vars = {
            "LITELLM_CONFIG": "/opt/hls_llm_stack/config/config.yaml",
            "MODEL_ROOT": "/models",
            "LITELLM_VENV_ACTIVATE": "/opt/hls_llm_stack/venv/bin/activate",
            "LITELLM_BIN": "/opt/hls_llm_stack/venv/bin/litellm",
            "CADDY_BIND_HOST": "0.0.0.0",
            "CADDY_HTTP_PORT": "4000",
            "LITELLM_DOCKER_IMAGE": "litellm:test",
            "VLLM_HOST": "localhost",
            "VLLM_BIND_HOST": "0.0.0.0",
            "VLLM_CONTAINER_PORT": "8000",
            "VLLM_DOCKER_IMAGE": "vllm/vllm-openai:latest",
            "VLLM_MODEL_VOLUME": "/models:/models:ro",
            "VLLM_CACHE_VOLUME": "/cache:/cache",
        }
        for key, value in self.env_vars.items():
            os.environ[key] = value

    def tearDown(self):
        for key in self.env_vars:
            os.environ.pop(key, None)


class TestLLMStackDockerOperations(_StackEnvironmentTestCase):
    """Test LLMStack Docker-related operations."""

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_docker_container_state(self, mock_run: Any, mock_load: Any) -> None:
        """Test _docker_container_state."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        # Mock running container
        mock_run.return_value = MagicMock(stdout="running\n", returncode=0)
        state = stack._docker_container_state("vllm-test")
        self.assertEqual(state, "running")

        # Mock nonexistent container
        mock_run.return_value = MagicMock(stdout="", returncode=1)
        state = stack._docker_container_state("vllm-nonexistent")
        self.assertIsNone(state)

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_docker_list_container_names(self, mock_run: Any, mock_load: Any) -> None:
        """Test _docker_list_container_names."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        mock_run.return_value = MagicMock(
            stdout="vllm-model1\nvllm-model2\nother-container\n", returncode=0
        )

        names = stack._docker_list_container_names(all_containers=False)

        # Returns all container names (filtering happens elsewhere)
        self.assertIn("vllm-model1", names)
        self.assertIn("vllm-model2", names)
        self.assertIn("other-container", names)
        self.assertEqual(len(names), 3)

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_docker_port_in_use(self, mock_run: Any, mock_load: Any) -> None:
        """Test _docker_port_in_use."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        # Mock docker ps output with port format
        mock_run.return_value = MagicMock(
            stdout="0.0.0.0:8001->8000/tcp\n0.0.0.0:8002->8000/tcp\n", returncode=0
        )
        self.assertTrue(stack._docker_port_in_use(8001))
        self.assertTrue(stack._docker_port_in_use(8002))
        self.assertFalse(stack._docker_port_in_use(8003))

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_includes_ipc_when_configured(
        self, mock_load: Any
    ) -> None:
        """model_info.ipc should add a Docker --ipc flag."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={"ipc": "none"},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }
        command = stack._build_vllm_command(
            model,
            Path("/models/test-model"),
            8001,
            runtime,
        )

        self.assertIn("--ipc=none", command)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_chunked_prefill(self, mock_load: Any) -> None:
        config = harinezumigel_llm_stack.AppConfig.from_env()
        stack = harinezumigel_llm_stack.LLMStack(config)
        model = harinezumigel_llm_stack.ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={},
            context_length=253952,
            max_input_tokens=233472,
            max_output_tokens=16384,
            gpu_memory_utilization=0.9,
            max_num_seqs=1,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )
        runtime: dict[str, int | float | str | None] = {
            "context_length": model.context_length,
            "gpu_memory_utilization": model.gpu_memory_utilization,
            "max_num_seqs": model.max_num_seqs,
            "dtype": model.dtype,
        }
        for setting in (None, True, False, "true", "false"):
            with self.subTest(setting=setting):
                model.model_info["enable_chunked_prefill"] = setting
                command = stack._build_vllm_command(
                    model, Path("/models/test-model"), 8001, runtime
                )
                self.assertEqual(
                    "--enable-chunked-prefill" in command,
                    setting in (True, "true"),
                )
                self.assertEqual(
                    "--no-enable-chunked-prefill" in command,
                    setting in (False, "false"),
                )
                self.assertEqual(
                    command[command.index("--max-model-len") + 1], "253952"
                )

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_uses_private_ipc_when_not_configured(
        self, mock_load: Any
    ) -> None:
        """No model_info.ipc should still isolate Docker IPC."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }
        command = stack._build_vllm_command(
            model,
            Path("/models/test-model"),
            8001,
            runtime,
        )

        self.assertIn("--ipc=private", command)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_includes_reasoning_config_flag(
        self, mock_load: Any
    ) -> None:
        """Normalize parser settings and preserve additional reasoning options."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={"reasoning_config": {"reasoning_parser": "qwen3"}},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }
        for as_json in (False, True):
            for top_level_parser in (None, "qwen3", "deepseek_r1"):
                for extra_options in ({}, {"reasoning_end_str": "</think>"}):
                    with self.subTest(
                        as_json=as_json,
                        top_level_parser=top_level_parser,
                        extra_options=extra_options,
                    ):
                        reasoning_options = {
                            "reasoning_parser": "qwen3",
                            **extra_options,
                        }
                        model.model_info = {
                            "reasoning_config": (
                                json.dumps(reasoning_options)
                                if as_json
                                else reasoning_options
                            ),
                            "reasoning_parser": top_level_parser,
                        }
                        if top_level_parser == "deepseek_r1":
                            with self.assertRaises(SystemExit):
                                stack._build_vllm_command(
                                    model, Path("/models/test-model"), 8001, runtime
                                )
                            continue

                        command = stack._build_vllm_command(
                            model, Path("/models/test-model"), 8001, runtime
                        )
                        self.assertEqual(command.count("--reasoning-parser"), 1)
                        parser_index = command.index("--reasoning-parser")
                        self.assertEqual(command[parser_index + 1], "qwen3")
                        if extra_options:
                            config_index = command.index("--reasoning-config")
                            self.assertEqual(
                                json.loads(command[config_index + 1]), extra_options
                            )
                        else:
                            self.assertNotIn("--reasoning-config", command)
                        self.assertNotIn("--enable-reasoning", command)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_rejects_legacy_reasoning_config_enable_flag(
        self,
        mock_load: Any,
    ) -> None:
        """Legacy reasoning_config.enable_reasoning should fail fast."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={
                "reasoning_config": {"enable_reasoning": True},
                "reasoning_parser": "qwen3",
            },
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }

        with self.assertRaises(SystemExit):
            stack._build_vllm_command(
                model,
                Path("/models/test-model"),
                8001,
                runtime,
            )

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_includes_attention_config_flag(
        self, mock_load: Any
    ) -> None:
        """model_info.attention_config should add --attention-config."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={"attention_config": {"backend": "flashinfer"}},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }
        command = stack._build_vllm_command(
            model,
            Path("/models/test-model"),
            8001,
            runtime,
        )

        self.assertIn("--attention-config", command)
        attention_config_index = command.index("--attention-config")
        self.assertEqual(
            command[attention_config_index + 1], '{"backend":"flashinfer"}'
        )

        for config_key, config_value in (
            ("compilation_config", {"mode": "max-autotune"}),
            ("structured_outputs_config", {"backend": "xgrammar"}),
        ):
            flag = f"--{config_key.replace('_', '-')}"
            self.assertNotIn(flag, command)
            for value in (config_value, json.dumps(config_value)):
                with self.subTest(config_key=config_key, value=value):
                    model.model_info = {config_key: value}
                    configured_command = stack._build_vllm_command(
                        model, Path("/models/test-model"), 8001, runtime
                    )
                    self.assertEqual(configured_command.count(flag), 1)
                    self.assertEqual(
                        json.loads(
                            configured_command[configured_command.index(flag) + 1]
                        ),
                        config_value,
                    )

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_build_vllm_command_omits_reasoning_config_flag_by_default(
        self,
        mock_load: Any,
    ) -> None:
        """Without model_info.reasoning_config, --reasoning-config should be omitted."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        model = ModelDeployment(
            name="test_model",
            backend_model="openai/test_model",
            api_base="http://localhost:8001/v1",
            api_key="sk-test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=None,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )

        runtime: dict[str, int | float | str | None] = {
            "context_length": 4096,
            "max_input_tokens": 3000,
            "max_output_tokens": 1000,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": None,
            "dtype": "auto",
        }
        command = stack._build_vllm_command(
            model,
            Path("/models/test-model"),
            8001,
            runtime,
        )

        self.assertNotIn("--reasoning-config", command)

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_nvidia_driver_check_success(
        self, mock_run: Any, mock_load: Any
    ) -> None:
        """Preflight should pass when docker GPU probe succeeds."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        stack.preflight_checks.check_nvidia_driver(dry_run=False)

        mock_run.assert_called_once_with(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--gpus",
                "all",
                "--entrypoint",
                "python3",
                config.vllm_docker_image,
                "-c",
                "import sys; sys.exit(0)",
            ],
            capture=True,
        )

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_nvidia_driver_check_mismatch_aborts(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """A confirmed driver/image mismatch must stop startup."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr=(
                "This container was built for NVIDIA Driver Release 595.58 or later, "
                "but version 580.178.04 was detected"
            ),
        )

        for dry_run in (False, True):
            with (
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit) as error,
            ):
                stack.preflight_checks.check_nvidia_driver(dry_run=dry_run)

            self.assertEqual(error.exception.code, 1)
            self.assertIn("Required NVIDIA driver: >= 595.58", output.getvalue())
            self.assertIn("Startup aborted", output.getvalue())

        self.assertEqual(mock_run.call_count, 2)

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_nvidia_driver_check_dry_run(
        self, mock_run: Any, mock_load: Any
    ) -> None:
        """Dry-run mode executes the NVIDIA compatibility probe."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        with redirect_stdout(io.StringIO()) as output:
            stack.preflight_checks.check_nvidia_driver(dry_run=True)

        mock_run.assert_called_once_with(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--gpus",
                "all",
                "--entrypoint",
                "python3",
                config.vllm_docker_image,
                "-c",
                "import sys; sys.exit(0)",
            ],
            capture=True,
        )
        self.assertIn("compatibility check (dry-run) passed", output.getvalue())

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_nvidia_driver_check_unrelated_failure_warns(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """A non-mismatch probe failure warns but does not block startup."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        stack = LLMStack(AppConfig.from_env())
        mock_run.side_effect = [
            MagicMock(returncode=1, stdout="", stderr="registry unavailable"),
            MagicMock(returncode=0, stdout="580.1", stderr=""),
        ]

        with redirect_stdout(io.StringIO()) as output:
            stack.preflight_checks.check_nvidia_driver(dry_run=True)

        self.assertIn("registry unavailable", output.getvalue())
        self.assertIn("startup will continue", output.getvalue())

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_gpu_memory_check_passes_on_dry_run(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """VRAM is checked during dry runs using the configured fraction."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="0, 8192, 16384\n1, 4096, 8192\n",
            stderr="",
        )

        with redirect_stdout(io.StringIO()) as output:
            stack.preflight_checks.check_gpu_memory(["test_model"], 0.5, dry_run=True)

        mock_run.assert_called_once_with(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture=True,
        )
        self.assertIn(
            "GPU VRAM preflight (dry-run) passed for model 'test_model'",
            output.getvalue(),
        )
        self.assertIn("Available: 8192 MiB (8.00 GiB)", output.getvalue())

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_gpu_memory_check_rejects_insufficient_memory(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """Startup stops when free VRAM is below the configured budget."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="0, 4096, 16384\n",
            stderr="",
        )

        with (
            redirect_stdout(io.StringIO()) as output,
            self.assertRaises(SystemExit) as error,
        ):
            stack.preflight_checks.check_gpu_memory(["test_model"], 0.5)

        self.assertEqual(error.exception.code, 1)
        self.assertIn("Insufficient GPU VRAM", output.getvalue())
        self.assertIn("for model 'test_model'", output.getvalue())
        self.assertIn("Available: 4096 MiB (4.00 GiB)", output.getvalue())
        self.assertIn("required: 8192 MiB", output.getvalue())

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_preflight_gpu_memory_check_names_multiple_models(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """Group VRAM failures identify the count and names of selected models."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        stack = LLMStack(AppConfig.from_env())
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="0, 4096, 16384\n",
            stderr="",
        )

        with redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit):
            stack.preflight_checks.check_gpu_memory(["model_a", "model_b"], 0.6)

        self.assertIn("for 2 selected models (model_a, model_b)", output.getvalue())
        self.assertIn("Available: 4096 MiB (4.00 GiB)", output.getvalue())

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_clean_vllm_logs_reports_missing_file_when_inspection_fails(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """A missing Docker log is reported without attempting truncation."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)
        docker_log_path = "/var/lib/docker/containers/test/test-json.log"
        mock_run.return_value = MagicMock(
            returncode=1, stdout="", stderr="No such file"
        )

        with patch.object(stack, "_resolve_model_name", return_value="test_model"):
            with patch.object(
                stack,
                "_find_all_vllm_containers",
                return_value=["vllm-test_model-8001"],
            ):
                with (
                    patch.object(
                        stack,
                        "_docker_container_log_path",
                        return_value=docker_log_path,
                    ),
                    patch.object(stack, "_sudo_prefix", return_value=["sudo", "-A"]),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    with self.assertRaises(SystemExit):
                        stack.clean_vllm_logs("test_model", dry_run=False)

        self.assertEqual(
            mock_run.call_args.args[0][:5],
            ["sudo", "-A", "/usr/bin/python3", "-I", "-S"],
        )
        self.assertEqual(mock_run.call_args.args[0][-2:], ["--clean", docker_log_path])
        self.assertIn("Failed to clean Docker log - No such file", output.getvalue())

    def test_clean_vllm_logs_reports_empty_and_truncates_nonempty_files(self) -> None:
        stack = harinezumigel_llm_stack.LLMStack(
            harinezumigel_llm_stack.AppConfig.from_env()
        )
        log_path = "/var/lib/docker/containers/test/test-json.log"
        for status in ("empty", "cleaned", "invalid"):
            result = MagicMock(returncode=0, stdout=status, stderr="")
            with (
                self.subTest(status=status),
                patch.object(stack, "_resolve_model_name", return_value="test_model"),
                patch.object(
                    stack, "_find_all_vllm_containers", return_value=["vllm-test"]
                ),
                patch.object(
                    stack, "_docker_container_log_path", return_value=log_path
                ),
                patch.object(stack, "_sudo_prefix", return_value=["sudo", "-A"]),
                patch.object(stack, "_docker_container_state", return_value="running"),
                patch.object(hls_stack_support, "run_command") as run,
                redirect_stdout(io.StringIO()) as output,
            ):
                run.return_value = result
                if status == "invalid":
                    with self.assertRaises(SystemExit):
                        stack.clean_vllm_logs("test_model")
                else:
                    stack.clean_vllm_logs("test_model")
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][-2:], ["--clean", log_path])
                if status == "cleaned":
                    self.assertIn("Status:   ✓ Cleaned", output.getvalue())
                    self.assertIn("docker restart vllm-test", output.getvalue())
                elif status == "empty":
                    self.assertIn("Status:   ✓ Already empty", output.getvalue())
                    self.assertNotIn("docker restart", output.getvalue())
                else:
                    self.assertIn(
                        "Unexpected cleanup helper response", output.getvalue()
                    )

    def test_log_cleanup_rejects_symlinks_and_preserves_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(root.is_dir())
            self.assertFalse(root.is_symlink())
            docker_root = root / "docker"
            docker_root.mkdir()
            outside = root / "outside.log"
            outside.write_text("keep", encoding="utf-8")
            directory = docker_root / "container"
            directory.mkdir()
            log = directory / "model.log"
            log.write_text("content", encoding="utf-8")
            file_link = directory / "linked.log"
            file_link.symlink_to(outside)
            directory_link = docker_root / "linked-dir"
            directory_link.symlink_to(directory, target_is_directory=True)
            self.assertTrue(docker_root.is_dir())
            self.assertTrue(log.is_file())
            self.assertTrue(file_link.is_symlink())
            self.assertTrue(directory_link.is_symlink())
            self.assertEqual(outside.read_text(encoding="utf-8"), "keep")

            with patch.object(hls_safe_logs, "DOCKER_LOG_ROOT", docker_root):
                for dry_run in (True, False):
                    for path in (file_link, directory_link / "model.log"):
                        with self.subTest(path=path, dry_run=dry_run):
                            with self.assertRaises(OSError):
                                hls_safe_logs.clean_docker_log(path, dry_run=dry_run)
                self.assertEqual(
                    hls_safe_logs.clean_docker_log(log, dry_run=True), "preview"
                )
                self.assertEqual(log.read_text(encoding="utf-8"), "content")
                self.assertEqual(
                    hls_safe_logs.clean_docker_log(log, dry_run=False), "cleaned"
                )
                self.assertEqual(
                    hls_safe_logs.clean_docker_log(log, dry_run=False), "empty"
                )
            self.assertEqual(outside.read_text(encoding="utf-8"), "keep")

    def test_docker_cleanup_stops_on_helper_refusal(self) -> None:
        stack = harinezumigel_llm_stack.LLMStack(
            harinezumigel_llm_stack.AppConfig.from_env()
        )
        for dry_run in (True, False):
            with (
                self.subTest(dry_run=dry_run),
                patch.object(stack, "_resolve_model_name", return_value="test"),
                patch.object(
                    stack, "_find_all_vllm_containers", return_value=["first", "second"]
                ),
                patch.object(
                    stack,
                    "_docker_container_log_path",
                    return_value="/var/lib/docker/containers/test/test-json.log",
                ) as log_path,
                patch.object(stack, "_sudo_prefix", return_value=["sudo", "-A"]),
                patch.object(hls_stack_support, "run_command",
                    return_value=MagicMock(
                        returncode=1, stdout="", stderr="symbolic link rejected"
                    ),
                ) as run,
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit),
            ):
                stack.clean_vllm_logs("test", dry_run=dry_run)
            log_path.assert_called_once_with("first")
            run.assert_called_once()
            self.assertEqual(
                run.call_args.args[0][-2], "--dry-run" if dry_run else "--clean"
            )
            self.assertIn("symbolic link rejected", output.getvalue())

    def test_docker_cleanup_rejects_file_replaced_by_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(root.is_dir())
            self.assertFalse(root.is_symlink())
            docker_root = root / "docker"
            docker_root.mkdir()
            log = docker_root / "model.log"
            log.write_text("model", encoding="utf-8")
            outside = root / "outside.log"
            outside.write_text("keep", encoding="utf-8")
            self.assertTrue(docker_root.is_dir())
            self.assertTrue(log.is_file())
            self.assertTrue(outside.is_file())
            real_open = os.open

            def _swap_before_open(
                path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                flags: int,
                mode: int = 0o777,
                *,
                dir_fd: int | None = None,
            ) -> int:
                if path == log.name and dir_fd is not None:
                    log.unlink()
                    log.symlink_to(outside)
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with (
                patch.object(hls_safe_logs, "DOCKER_LOG_ROOT", docker_root),
                patch.object(hls_safe_logs.os, "open", side_effect=_swap_before_open),
                self.assertRaises(OSError),
            ):
                hls_safe_logs.clean_docker_log(log, dry_run=False)
            self.assertEqual(outside.read_text(encoding="utf-8"), "keep")

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_clean_vllm_logs_skips_unexpected_log_path(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """Docker log clean should skip paths outside Docker log root."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        with patch.object(stack, "_resolve_model_name", return_value="test_model"):
            with patch.object(
                stack,
                "_find_all_vllm_containers",
                return_value=["vllm-test_model-8001"],
            ):
                with patch.object(
                    stack,
                    "_docker_container_log_path",
                    return_value="/tmp/unmanaged.log",
                ):
                    with self.assertRaises(SystemExit):
                        stack.clean_vllm_logs("test_model", dry_run=False)

        mock_run.assert_not_called()

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_docker_remove_container_rejects_unmanaged_name(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """Container removal should reject names outside managed vLLM prefix."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        with self.assertRaises(SystemExit):
            stack._docker_remove_container("postgres", dry_run=False)

        mock_run.assert_not_called()

    def test_startup_missing_deployment_aborts(self) -> None:
        """Missing installation aborts before environment loading or dispatch."""
        with (
            patch.object(Path, "resolve", autospec=True, side_effect=_example_resolve),
            patch.object(Path, "is_dir", return_value=False),
            patch.object(Path, "open") as mock_open,
            patch.object(Path, "mkdir") as mock_mkdir,
            patch.dict(os.environ, {"INSTALL_ROOT": "/opt/hls_llm_stack"}, clear=True),
            patch("builtins.print") as mock_print,
        ):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(SCRIPT_DIR / "harinezumigel-llm-stack.py"))
            self.assertEqual(caught.exception.code, 1)
            mock_print.assert_called_once_with(
                "ERROR: LiteLLM deployment directory does not exist: /opt/hls_llm_stack"
            )
            mock_open.assert_not_called()
            mock_mkdir.assert_not_called()

    def test_startup_non_absolute_base_aborts(self) -> None:
        """Non-absolute bases abort before filesystem checks or environment loading."""
        with (
            patch.object(Path, "resolve", autospec=True, side_effect=_example_resolve),
            patch.object(Path, "is_absolute", return_value=False),
            patch.object(Path, "is_dir") as mock_is_dir,
            patch.object(Path, "open") as mock_open,
            patch.object(Path, "mkdir") as mock_mkdir,
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.dict(os.environ, {"INSTALL_ROOT": "/opt/hls_llm_stack"}),
            patch("builtins.print") as mock_print,
        ):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(SCRIPT_DIR / "harinezumigel-llm-stack.py"))
            self.assertEqual(caught.exception.code, 1)
            mock_print.assert_called_once_with(
                "ERROR: INSTALLED_BASE must be an absolute path: /opt/hls_llm_stack"
            )
            mock_is_dir.assert_not_called()
            mock_open.assert_not_called()
            mock_mkdir.assert_not_called()

    def test_startup_rejects_unsafe_installed_base_even_in_diagnostic_mode(
        self,
    ) -> None:
        source = (SCRIPT_DIR / "harinezumigel-llm-stack.py").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "hls_llm_stack"
            script = root / "src" / "launcher.py"
            script.parent.mkdir(parents=True)
            (root / "config").mkdir()
            script.write_text(source, encoding="utf-8")
            for base in ("/hls_llm_stack", "/opt/../hls_llm_stack", "/opt/harinezumi"):
                expected = (
                    "must end with 'hls_llm_stack'"
                    if base == "/opt/harinezumi"
                    else "at least two path components"
                )
                with self.subTest(base=base):
                    (root / "config" / "env").write_text(f"INSTALL_ROOT={base}\n")
                    for flag in ("--check-config", "--status"):
                        result = subprocess.run(
                            [sys.executable, str(script), flag],
                            env={
                                **os.environ,
                                "INSTALL_ROOT": base,
                                "PYTHONPATH": str(SCRIPT_DIR),
                                "NO_COLOR": "1",
                            },
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(result.returncode, 1, result.stdout)
                        self.assertIn(expected, result.stdout)

    def test_litellm_logs_directory_created(self) -> None:
        """Log access creates only the deployment's logs subdirectory."""
        stack = harinezumigel_llm_stack.LLMStack(
            harinezumigel_llm_stack.AppConfig.from_env()
        )
        logs_dir = hls_stack_support.INSTALLED_BASE / "logs"
        self.assertFalse(logs_dir.exists())
        self.assertEqual(stack._litellm_logs_dir(), logs_dir)
        self.assertTrue(logs_dir.is_dir())

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_show_litellm_logs_enables_pretty_format_on_debug(
        self, mock_load: Any
    ) -> None:
        """show_litellm_logs should use pretty formatting when debug is enabled."""
        import tempfile
        import yaml  # type: ignore

        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "litellm_settings": {
                "debug": True,
                "detailed_debug": False,
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        old_config = os.environ.get("LITELLM_CONFIG")

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            with (
                patch.object(stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
                patch.object(stack, "show_container_logs") as logs,
            ):
                stack.show_litellm_logs(tail="10", follow=False, show_log_path=False)
            self.assertTrue(logs.call_args.kwargs["pretty_debug"])
        finally:
            if old_config is None:
                os.environ.pop("LITELLM_CONFIG", None)
            else:
                os.environ["LITELLM_CONFIG"] = old_config
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_show_litellm_logs_enables_pretty_format_on_detailed_debug(
        self,
        mock_load: Any,
    ) -> None:
        """show_litellm_logs should use pretty formatting when detailed_debug is enabled."""
        import tempfile
        import yaml  # type: ignore

        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "litellm_settings": {
                "debug": False,
                "detailed_debug": True,
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        old_config = os.environ.get("LITELLM_CONFIG")

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            with (
                patch.object(stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
                patch.object(stack, "show_container_logs") as logs,
            ):
                stack.show_litellm_logs(tail="10", follow=False, show_log_path=False)
            self.assertTrue(logs.call_args.kwargs["pretty_debug"])
        finally:
            if old_config is None:
                os.environ.pop("LITELLM_CONFIG", None)
            else:
                os.environ["LITELLM_CONFIG"] = old_config
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_handle_logs_all_show_log_includes_litellm_paths(
        self, mock_load: Any
    ) -> None:
        """all --show-log should show vLLM and LiteLLM log paths."""
        import argparse

        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        args = argparse.Namespace(
            model="all",
            start=False,
            show_log=True,
            show_log_path=False,
            clean_log=False,
            dry_run=False,
            follow=False,
            tail="200",
        )

        with patch.object(stack, "show_all_log_paths") as mock_show_all_log_paths:
            handled = stack.handle_logs(args)

        self.assertTrue(handled)
        mock_show_all_log_paths.assert_called_once_with()

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_handle_logs_litellm_clean_calls_litellm_clean(
        self, mock_load: Any
    ) -> None:
        """litellm --clean-log should route to clean_litellm_logs."""
        import argparse

        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        args = argparse.Namespace(
            model="litellm",
            start=False,
            show_log=False,
            show_log_path=False,
            clean_log=True,
            dry_run=True,
            follow=False,
            tail="200",
        )

        with patch.object(stack, "clean_litellm_logs") as mock_clean_litellm_logs:
            handled = stack.handle_logs(args)

        self.assertTrue(handled)
        mock_clean_litellm_logs.assert_called_once_with(dry_run=True)


class TestLLMStackModelResolution(unittest.TestCase):
    """Test model name resolution and lookup."""

    def setUp(self):
        """Set up test configuration."""
        self.env_vars = {
            "LITELLM_CONFIG": "/opt/hls_llm_stack/config/config.yaml",
            "MODEL_ROOT": "/models",
            "LITELLM_VENV_ACTIVATE": "/opt/hls_llm_stack/venv/bin/activate",
            "LITELLM_BIN": "/opt/hls_llm_stack/venv/bin/litellm",
            "CADDY_BIND_HOST": "0.0.0.0",
            "CADDY_HTTP_PORT": "4000",
            "LITELLM_DOCKER_IMAGE": "litellm/test",
            "VLLM_HOST": "localhost",
            "VLLM_BIND_HOST": "0.0.0.0",
            "VLLM_CONTAINER_PORT": "8000",
            "VLLM_DOCKER_IMAGE": "vllm/vllm-openai:latest",
            "VLLM_MODEL_VOLUME": "/models:/models:ro",
            "VLLM_CACHE_VOLUME": "/cache:/cache",
        }
        for key, value in self.env_vars.items():
            os.environ[key] = value

    def tearDown(self):
        """Clean up test environment."""
        for key in self.env_vars:
            os.environ.pop(key, None)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_resolve_model_name_exact(self, mock_load: Any) -> None:
        """Test _resolve_model_name with exact match."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        # Add a test model
        test_model = ModelDeployment(
            name="test_model",
            backend_model="test/model",
            api_base="http://localhost:8001",
            api_key="test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=256,
            dtype="auto",
            license=None,
            upstream=None,
            alias=None,
            description=None,
            detail=None,
            allow_rebuild=True,
        )
        stack.models["test_model"] = test_model

        resolved = stack._resolve_model_name("test_model")
        self.assertEqual(resolved, "test_model")

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_resolve_model_name_alias(self, mock_load: Any) -> None:
        """Test _resolve_model_name with alias."""
        from harinezumigel_llm_stack import AppConfig, LLMStack, ModelDeployment  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        # Add test model with alias
        test_model1 = ModelDeployment(
            name="mistral_7b_instruct",
            backend_model="mistralai/Mistral-7B-Instruct-v0.2",
            api_base="http://localhost:8001",
            api_key="test",
            api_base_host="localhost",
            api_base_port=8001,
            litellm_params={},
            model_info={},
            context_length=4096,
            max_input_tokens=3000,
            max_output_tokens=1000,
            gpu_memory_utilization=0.9,
            max_num_seqs=256,
            dtype="auto",
            license=None,
            upstream=None,
            alias="mistral",
            description=None,
            detail=None,
            allow_rebuild=True,
        )
        stack.models["mistral_7b_instruct"] = test_model1

        # Exact match by alias should work
        resolved = stack._resolve_model_name("mistral")
        self.assertEqual(resolved, "mistral_7b_instruct")

        # Non-matching partial should return None
        resolved = stack._resolve_model_name("mist")
        self.assertIsNone(resolved)


class TestFormatSamplingParameters(unittest.TestCase):
    """Test format_sampling_parameters utility."""

    def test_backend_defaults_are_labeled(self):
        """Backend defaults are distinct from proxy defaults."""
        from harinezumigel_llm_stack import format_sampling_parameters  # type: ignore

        result = format_sampling_parameters(
            {"temperature": 0.5, "top_p": 0.9},
            {"top_k": 20},
        )
        self.assertIn("temperature=0.5(backend default)", result)
        self.assertIn("top_p=0.9(backend default)", result)
        self.assertIn("top_k=20(proxy default)", result)

    def test_litellm_params_fallback(self):
        """Proxy-only defaults remain visible."""
        from harinezumigel_llm_stack import format_sampling_parameters  # type: ignore

        result = format_sampling_parameters(
            {},
            {"temperature": 0.2, "top_k": 20},
        )
        self.assertIn("temperature=0.2(proxy default)", result)
        self.assertIn("top_k=20(proxy default)", result)

    def test_zero_defaults_are_displayed(self):
        result = harinezumigel_llm_stack.format_sampling_parameters(
            {"temperature": 0.0}, {"presence_penalty": 0.0}
        )
        self.assertIn("temperature=0.0(backend default)", result)
        self.assertIn("presence_penalty=0.0(proxy default)", result)

    def test_empty_params_returns_empty_list(self):
        """No params configured returns empty list."""
        from harinezumigel_llm_stack import format_sampling_parameters  # type: ignore

        result = format_sampling_parameters({}, {})
        self.assertEqual(result, [])


class TestSafetyGuards(_StackEnvironmentTestCase):
    """Test that destructive operations are properly guarded."""

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_duplicate_alias_exits(self, mock_load: Any) -> None:
        """Duplicate aliases in config cause sys.exit(1)."""
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "model_a",
                    "litellm_params": {
                        "model": "openai/model_a",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "alias": "myalias",
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                },
                {
                    "model_name": "model_b",
                    "litellm_params": {
                        "model": "openai/model_b",
                        "api_base": "http://localhost:8002/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "alias": "myalias",  # duplicate
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                },
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)
            with self.assertRaises(SystemExit):
                stack.load_models()
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_load_models_reads_litellm_runtime_settings(self, mock_load: Any) -> None:
        """load_models should parse keep_alive and debug flags from litellm_settings."""
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "model_a",
                    "litellm_params": {
                        "model": "openai/model_a",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ],
            "litellm_settings": {
                "keep_alive": 30,
                "debug": True,
                "detailed_debug": False,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)
            stack.load_models()

            self.assertEqual(stack.litellm_keep_alive, 30.0)
            self.assertTrue(stack.litellm_debug)
            self.assertFalse(stack.litellm_detailed_debug)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_recreate_requires_start(self, mock_load: Any) -> None:
        """--recreate without --start must exit with an error."""
        import argparse
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "my_model",
                    "litellm_params": {
                        "model": "openai/my_model",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            args = argparse.Namespace(
                model="my_model",
                start=False,
                stop=False,
                recreate=True,
                no_reuse_existing=False,
                dry_run=False,
                show_log=True,
                show_log_path=False,
                clean_log=False,
                follow=True,
                tail="200",
                ps=False,
                list=False,
                help=False,
                port=None,
                auto_port=False,
                context_length=None,
                max_input_tokens=None,
                max_output_tokens=None,
                gpu_memory_utilization=None,
                max_num_seqs=None,
                dtype=None,
            )

            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as error:
                stack.run(args)

            self.assertEqual(error.exception.code, 1)
            self.assertIn("--recreate requires --start", output.getvalue())
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_recreate_not_allowed_with_stop(self, mock_load: Any) -> None:
        """--recreate with --stop must exit with an error."""
        import argparse
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "my_model",
                    "litellm_params": {
                        "model": "openai/my_model",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            args = argparse.Namespace(
                model="my_model",
                start=False,
                stop=True,
                recreate=True,
                no_reuse_existing=False,
                dry_run=False,
                show_log=False,
                show_log_path=False,
                clean_log=False,
                follow=False,
                tail="200",
                ps=False,
                list=False,
                help=False,
                port=None,
                auto_port=False,
                context_length=None,
                max_input_tokens=None,
                max_output_tokens=None,
                gpu_memory_utilization=None,
                max_num_seqs=None,
                dtype=None,
            )

            with self.assertRaises(SystemExit):
                stack.run(args)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_recreate_requires_start_for_litellm(self, mock_load: Any) -> None:
        """--recreate without --start is rejected for LiteLLM aliases."""
        import argparse
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {"model_list": []}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            for model_name in ("litellm", "llm-lite", "lite-llm"):
                for start, stop in ((False, True), (False, False)):
                    args = argparse.Namespace(
                        model=model_name,
                        start=start,
                        stop=stop,
                        recreate=True,
                        no_reuse_existing=False,
                        dry_run=False,
                        show_log=False,
                        show_log_path=False,
                        clean_log=False,
                        follow=False,
                        tail="200",
                        ps=False,
                        list=False,
                        help=False,
                        port=None,
                        auto_port=False,
                        context_length=None,
                        max_input_tokens=None,
                        max_output_tokens=None,
                        gpu_memory_utilization=None,
                        max_num_seqs=None,
                        dtype=None,
                    )
                    with self.assertRaises(SystemExit):
                        stack.run(args)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_litellm_show_log_path_is_supported(self, mock_load: Any) -> None:
        """litellm target should support --show-log-path."""
        import argparse
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {"model_list": []}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            args = argparse.Namespace(
                model="litellm",
                start=False,
                stop=False,
                recreate=False,
                no_reuse_existing=False,
                dry_run=False,
                show_log=False,
                show_log_path=True,
                clean_log=False,
                follow=False,
                tail="200",
                ps=False,
                list=False,
                help=False,
                port=None,
                auto_port=False,
                context_length=None,
                max_input_tokens=None,
                max_output_tokens=None,
                gpu_memory_utilization=None,
                max_num_seqs=None,
                dtype=None,
            )

            with patch.object(
                stack, "show_litellm_log_path"
            ) as mock_show_litellm_log_path:
                stack.run(args)

            mock_show_litellm_log_path.assert_called_once_with()
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_litellm_clean_log_is_supported(self, mock_load: Any) -> None:
        """litellm target should support --clean-log."""
        import argparse
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {"model_list": []}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            args = argparse.Namespace(
                model="litellm",
                start=False,
                stop=False,
                recreate=False,
                no_reuse_existing=False,
                dry_run=True,
                show_log=False,
                show_log_path=False,
                clean_log=True,
                follow=False,
                tail="200",
                ps=False,
                list=False,
                help=False,
                port=None,
                auto_port=False,
                context_length=None,
                max_input_tokens=None,
                max_output_tokens=None,
                gpu_memory_utilization=None,
                max_num_seqs=None,
                dtype=None,
            )

            with patch.object(stack, "clean_litellm_logs") as mock_clean_litellm_logs:
                stack.run(args)

            mock_clean_litellm_logs.assert_called_once_with(dry_run=True)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_rebuild_false_blocks_recreate(self, mock_load: Any) -> None:
        """rebuild: false in config.yaml must block --recreate for that model."""
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "protected_model",
                    "rebuild": False,
                    "litellm_params": {
                        "model": "openai/protected_model",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            with patch.object(sys, "argv", ["llm", "protected_model", "--start", "--recreate"]):
                args = harinezumigel_llm_stack.parse_args()

            with self.assertRaises(SystemExit):
                stack.run(args)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_stop_litellm_uses_config_scoped_patterns(
        self, mock_run: Any, mock_load: Any
    ) -> None:
        """stop_litellm checks Docker for this installation's container."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        with patch.object(stack, "_stop_litellm_ingress") as stop_ingress:
            stack.stop_litellm(dry_run=True)
        stop_ingress.assert_called_once_with(dry_run=True)

        self.assertEqual(mock_run.call_count, 1)
        commands = [call.args[0] for call in mock_run.call_args_list]
        self.assertEqual(
            commands,
            [
                ["docker", "ps", "-a", "--format", "{{.Names}}"],
            ],
        )

    @patch("harinezumigel_llm_stack.load_env_file")
    @patch("hls_stack_support.run_command")
    def test_find_litellm_pids_filters_non_process_matches(
        self,
        mock_run: Any,
        mock_load: Any,
    ) -> None:
        """Only true LiteLLM process argv entries should be matched."""
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config = AppConfig.from_env()
        stack = LLMStack(config)

        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=(
                f"1001 logview --name litellm --config {config.litellm_config}\n"
                f"1002 bash -lc litellm --config {config.litellm_config}\n"
                f"1003 /opt/old/bin/litellm --config {config.litellm_config} --port 4000\n"
                f"1004 python3 /opt/old/bin/litellm --config={config.litellm_config} --port 4001\n"
                "1005 litellm --config /tmp/other-config.yaml --port 4010\n"
            ),
            stderr="",
        )

        self.assertEqual(stack._find_litellm_pids(), ["1003", "1004"])



    @patch("harinezumigel_llm_stack.load_env_file")
    def test_top_level_rebuild_false_blocks_recreate_alias(
        self, mock_load: Any
    ) -> None:
        """Top-level rebuild: false must block --recreate when starting by alias."""
        import tempfile
        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "mistral_7b",
                    "rebuild": False,
                    "litellm_params": {
                        "model": "openai/mistral_7b",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "alias": "mistral",
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            with patch.object(sys, "argv", ["llm", "mistral", "--start", "--recreate"]):
                args = harinezumigel_llm_stack.parse_args()

            with self.assertRaises(SystemExit):
                stack.run(args)
        finally:
            safe_unlink(temp_config)

    @patch("harinezumigel_llm_stack.load_env_file")
    def test_missing_top_level_rebuild_blocks_recreate_with_message(
        self, mock_load: Any
    ) -> None:
        """Missing top-level rebuild must block --recreate even if model_info.rebuild is true."""
        import io
        import tempfile
        from contextlib import redirect_stdout

        import yaml  # type: ignore
        from harinezumigel_llm_stack import AppConfig, LLMStack  # type: ignore

        config_data = {
            "model_list": [
                {
                    "model_name": "protected_model",
                    "litellm_params": {
                        "model": "openai/protected_model",
                        "api_base": "http://localhost:8001/v1",
                        "api_key": "sk-test",
                    },
                    "model_info": {
                        "rebuild": True,
                        "context_length": 4096,
                        "max_input_tokens": 3000,
                        "max_output_tokens": 512,
                        "gpu_memory_utilization": 0.9,
                    },
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            temp_config = f.name

        try:
            config = replace(AppConfig.from_env(), litellm_config=temp_config)
            stack = LLMStack(config)

            with patch.object(sys, "argv", ["llm", "protected_model", "--start", "--recreate"]):
                args = harinezumigel_llm_stack.parse_args()

            output = io.StringIO()

            with self.assertRaises(SystemExit):
                with redirect_stdout(output):
                    stack.run(args)

            self.assertIn("--recreate requires top-level rebuild: true", output.getvalue())
        finally:
            safe_unlink(temp_config)


class TestCLIProgramName(unittest.TestCase):
    def test_configured_models_help_shows_banner_without_loading_configuration(self):
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / "src" / "test_configured_models.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "INSTALL_ROOT": "/invalid"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        title = f"* test_configured_models.py {harinezumigel_llm_stack.__version__} *"
        border = "*" * len(title)
        self.assertIn(f"{border}\n{title}\n{border}", result.stdout)
        self.assertLess(
            result.stdout.index(title),
            result.stdout.index("usage:"),
        )

    """Keep user-facing commands consistent with the invoked filename."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = replace(
            harinezumigel_llm_stack.APP,
            env_file=str(Path(directory.name) / "env"),
            litellm_config=str(Path(directory.name) / "config.yaml"),
        )
        self.stack = harinezumigel_llm_stack.LLMStack(config)

    def test_help_examples_are_aligned(self) -> None:
        for invoked in ("llm", "harinezumigel-llm-stack"):
            with (
                self.subTest(invoked=invoked),
                patch.object(sys, "argv", [invoked]),
                patch.object(sys.stdout, "isatty", return_value=False),
            ):
                text = self.stack.generate_help()
                examples = text.split("Examples:\n", 1)[1]
                commands = [
                    line
                    for line in examples.splitlines()
                    if line.lstrip().startswith(f"{invoked} ")
                ]
                self.assertTrue(commands)
                self.assertTrue(
                    all(line.startswith(f"    {invoked} ") for line in commands)
                )
                columns = {line.index("#") for line in commands if "#" in line}
                self.assertEqual(columns, {4 + len(invoked) + 1 + 42 + 1})
                self.assertIn("  Batch startup:\n  --------------\n\n", examples)
                self.assertIn(f"{invoked} snowflake-embedder --start", examples)
                self.assertIn(f"{invoked} mmarco-reranker --start", examples)
                self.assertIn("# embedding encoder alias (Snowflake)", examples)
                self.assertIn("# cross-encoder alias (mMARCO)", examples)
                self.assertIn(
                    f"{invoked} --group rag --start --startup-timeout 600", examples
                )

    def test_help_does_not_dump_model_values(self) -> None:
        self.stack.models = {"not-for-help": MagicMock()}
        text = self.stack.generate_help()
        self.assertNotIn("Current model values", text)
        self.assertNotIn("not-for-help", text)
        self.assertNotIn("gpu_mem=", text)
        self.assertIn("Run without arguments to show detailed model settings.", text)

    def test_terminal_color_respects_output_and_environment(self) -> None:
        cases = [
            (True, {"TERM": "xterm-256color"}, True),
            (True, {"TERM": "screen"}, True),
            (True, {"TERM": "xterm", "NO_COLOR": ""}, False),
            (True, {"TERM": "dumb"}, False),
            (True, {}, False),
            (False, {"TERM": "xterm-256color"}, False),
        ]
        for tty, env, colored in cases:
            with self.subTest(tty=tty, env=env):
                with patch.dict(os.environ, env, clear=True):
                    with patch.object(sys.stdout, "isatty", return_value=tty):
                        text = harinezumigel_llm_stack.terminal_style(
                            "example", accent=True
                        )
                self.assertEqual("\033[" in text, colored)
                if colored:
                    self.assertEqual(text, "\033[36mexample\033[0m")
                else:
                    self.assertEqual(text, "example")

    def test_colored_help_preserves_plain_layout(self) -> None:
        import re

        with patch.object(sys, "argv", ["llm"]):
            with patch.dict(os.environ, {"TERM": "xterm"}, clear=True):
                with patch.object(sys.stdout, "isatty", return_value=False):
                    plain = self.stack.generate_help()
                with patch.object(sys.stdout, "isatty", return_value=True):
                    colored = self.stack.generate_help()
        self.assertIn("\033[1m  Batch startup:\033[0m", colored)
        self.assertIn("\033[36m    llm --group rag --start", colored)
        self.assertEqual(re.sub(r"\033\[[0-9;]*m", "", colored), plain)
        self.assertNotIn("\033[37m", colored)
        self.assertNotIn("\033[30m", colored)

    def test_help_uses_invoked_filename(self) -> None:
        for invoked, expected in [
            ("harinezumigel-llm-stack", "harinezumigel-llm-stack"),
            ("./short.py", "short.py"),
            ("/tmp/bin/llm", "llm"),
        ]:
            with (
                self.subTest(invoked=invoked),
                patch.object(sys, "argv", [invoked]),
                patch.object(sys.stdout, "isatty", return_value=False),
            ):
                text = self.stack.generate_help()
                self.assertIn(f"{expected} — Unified LiteLLM", text)
                commands = [
                    line.strip()
                    for line in text.split("\nCLI options:\n", 1)[0].splitlines()
                    if " --" in line and not line.lstrip().startswith("-")
                ]
                self.assertGreaterEqual(len(commands), 29)
                for command in commands:
                    self.assertTrue(command.startswith(f"{expected} "), command)
                if expected != "harinezumigel-llm-stack":
                    self.assertNotIn("harinezumigel-llm-stack", text)

    def test_no_newer_tags_note_explains_family_date_and_nightly_filters(self) -> None:
        app = harinezumigel_llm_stack
        image = "nvcr.io/nvidia/vllm:26.02-py3"
        notes: dict[str, str] = {}
        report = app.ConfigCheck([], [], [], image_notes=notes)
        response = {
            "images": [
                {"tag": "26.01-py3", "pushedDate": "2026-01-01T00:00:00Z"},
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "nightly-py3", "pushedDate": "2026-03-01T00:00:00Z"},
                {"tag": "26.03-py2", "pushedDate": "2026-03-01T00:00:00Z"},
            ]
        }
        with (
            patch.object(
                hls_stack_support,
                "run_command",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ),
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
            patch.object(
                ImageTagChecker, "_read_registry_json", return_value=response
            ),
            patch.object(ImageTagChecker, "_docker_platform") as platform,
        ):
            self.stack._check_config_image(image, report)
        self.assertIn(f"No newer matching tags found for {image!r}", notes[image])
        self.assertIn("filters applied: same tag family (pattern:", notes[image])
        self.assertIn("-py3)", notes[image])
        self.assertIn("published after '26.02-py3'", notes[image])
        self.assertIn("nightly tags excluded", notes[image])
        self.assertNotIn("Docker platform", notes[image])
        platform.assert_not_called()
        self.assertEqual(report.warnings, [])

    def test_no_newer_tags_note_includes_applied_platform_filter(self) -> None:
        app = harinezumigel_llm_stack
        image = "nvcr.io/nvidia/vllm:26.02-py3"
        notes: dict[str, str] = {}
        report = app.ConfigCheck([], [], [], image_notes=notes)
        response = {
            "images": [
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "26.03-py3", "pushedDate": "2026-03-01T00:00:00Z"},
            ]
        }
        with (
            patch.object(
                hls_stack_support,
                "run_command",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ),
            patch.object(app.PreflightChecks, "check_image_update", return_value=None),
            patch.object(
                ImageTagChecker, "_read_registry_json", return_value=response
            ),
            patch.object(
                ImageTagChecker, "_docker_platform", return_value=("linux", "arm64")
            ),
            patch.object(
                ImageTagChecker,
                "_registry_tag_platforms",
                return_value=(f"sha256:{'a' * 64}", {("linux", "amd64")}),
            ) as inspect,
        ):
            self.stack._check_config_image(image, report)
        self.assertIn("filters applied:", notes[image])
        self.assertIn("supports Docker platform linux/arm64", notes[image])
        inspect.assert_called_once_with("nvcr.io/nvidia/vllm:26.03-py3")
        self.assertEqual(report.warnings, [])

    def test_missing_image_pull_guidance_requires_license_review_first(self) -> None:
        runner = MagicMock(
            return_value=subprocess.CompletedProcess([], 1, "", "No such image")
        )
        checks = harinezumigel_llm_stack.PreflightChecks("vllm/example:tag", runner)
        with self.assertRaises(RuntimeError) as error:
            checks.check_image_available()
        text = str(error.exception)
        self.assertIn("review and accept the image publisher's license terms", text)
        self.assertLess(text.index("Before downloading"), text.index("docker pull"))

    def test_updated_image_pull_guidance_requires_license_review_first(self) -> None:
        runner = MagicMock(
            return_value=subprocess.CompletedProcess(
                [], 0, '{"digest":"sha256:new"}', ""
            )
        )
        checks = harinezumigel_llm_stack.PreflightChecks(
            "nvcr.io/nvidia/vllm:26.02-py3@sha256:old", runner
        )
        with patch.object(checks._image_update_checker, "_registry_image_created", return_value="Created"):
            text = checks.check_image_update()
        assert text is not None
        self.assertIn("review and accept the image publisher's license terms", text)
        self.assertLess(text.index("Before downloading"), text.index("docker pull"))

    def test_newer_tag_pull_guidance_requires_license_review_first(self) -> None:
        checks = harinezumigel_llm_stack.PreflightChecks(
            "nvcr.io/nvidia/vllm:26.02-py3", MagicMock()
        )
        response = {
            "images": [
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "26.03-py3", "pushedDate": "2026-03-01T00:00:00Z"},
            ]
        }
        with (
            patch.object(checks._tag_checker, "_read_registry_json", return_value=response),
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=(f"sha256:{'a' * 64}", {("linux", "arm64")}),
            ),
        ):
            text = checks.check_newer_image_tags(include_digests=True)
            without_commands = checks.check_newer_image_tags()
        assert text is not None
        assert without_commands is not None
        self.assertIn("review and accept the image publisher's license terms", text)
        self.assertLess(text.index("Before downloading"), text.index("docker pull"))
        self.assertNotIn("docker pull", without_commands)
        self.assertNotIn("Before downloading", without_commands)

    def test_parser_error_uses_invoked_filename(self) -> None:
        cases = (
            (["--invalid-option"], "unrecognized arguments: --invalid-option"),
            (["--startup-timeout"], "expected one argument"),
            (["--startup-timeout", "bad"], "invalid float value"),
            (["--quiet", "--startup-logs"], "mutually exclusive"),
        )
        for arguments, message in cases:
            output = io.StringIO()
            with (
                self.subTest(arguments=arguments),
                patch.object(sys, "argv", ["/tmp/bin/llm", *arguments]),
                redirect_stderr(output),
                self.assertRaises(SystemExit) as error,
            ):
                harinezumigel_llm_stack.parse_args()
            self.assertEqual(error.exception.code, 2)
            self.assertTrue(output.getvalue().startswith("ERROR: llm: "))
            self.assertIn(message, output.getvalue())
            self.assertEqual(len(output.getvalue().splitlines()), 2)
            self.assertEqual(
                output.getvalue().splitlines()[1], "For help, run llm --help"
            )
            self.assertNotIn("usage:", output.getvalue())

    def test_parser_error_shows_full_help_command(self) -> None:
        output = io.StringIO()
        with (
            patch.object(
                sys, "argv", ["/usr/local/bin/harinezumigel-llm-stack", "--invalid"]
            ),
            redirect_stderr(output),
            self.assertRaises(SystemExit),
        ):
            harinezumigel_llm_stack.parse_args()
        self.assertEqual(
            output.getvalue().splitlines()[-1],
            "For help, run harinezumigel-llm-stack --help",
        )

    def test_banner_uses_invoked_filename(self) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["llm", "--help"]):
            with patch.object(harinezumigel_llm_stack.LLMStack, "run") as run:
                with redirect_stdout(output):
                    harinezumigel_llm_stack.main()
        self.assertIn(f" llm {harinezumigel_llm_stack.__version__} ", output.getvalue())
        self.assertNotIn("harinezumigel-llm-stack", output.getvalue())
        self.assertTrue(run.call_args.args[0].help)

    def test_missing_container_status_uses_invoked_filename(self) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["llm"]):
            with patch.object(self.stack, "_find_all_vllm_containers", return_value=[]):
                with redirect_stdout(output):
                    self.stack.show_container_status("coder")
        self.assertIn("Start with: llm coder --start", output.getvalue())
        self.assertNotIn("harinezumigel-llm-stack", output.getvalue())

    def test_missing_container_logs_use_invoked_filename(self) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["llm", "coder", "--show-log"]):
            args = harinezumigel_llm_stack.parse_args()
            with patch.object(self.stack, "_resolve_model_name", return_value="coder"):
                with patch.object(
                    self.stack, "_find_all_vllm_containers", return_value=[]
                ):
                    with (
                        redirect_stdout(output),
                        self.assertRaises(SystemExit) as error,
                    ):
                        self.stack.handle_logs(args)
        self.assertEqual(error.exception.code, 1)
        self.assertIn("  llm coder --start\n", output.getvalue())
        self.assertIn("  llm coder --start --show-log\n", output.getvalue())
        self.assertNotIn("harinezumigel-llm-stack", output.getvalue())

    def test_litellm_start_rejects_invalid_configuration_before_docker(self) -> None:
        output = io.StringIO()
        with patch.object(sys, "argv", ["llm"]):
            with patch.object(
                self.stack, "_proxy_configuration",
                side_effect=RuntimeError("invalid test configuration"),
            ), patch.object(
                self.stack, "_managed_litellm_container"
            ) as find:
                with redirect_stdout(output), self.assertRaises(SystemExit) as error:
                    self.stack.start_litellm()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("invalid test configuration", output.getvalue())
        find.assert_not_called()


class TestStackStatus(unittest.TestCase):
    """Keep global status read-only and scoped to configured services."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = replace(
            harinezumigel_llm_stack.APP,
            env_file=str(Path(directory.name) / "env"),
            litellm_config=str(Path(directory.name) / "config.yaml"),
        )
        self.stack = harinezumigel_llm_stack.LLMStack(config)
        self.stack.models = {
            "qwen_model": MagicMock(),
            "qwen_model_extra": MagicMock(),
            "missing": MagicMock(),
        }
        for name, model in self.stack.models.items():
            model.alias = name
            model.display_mode.return_value = "inference"
        self.log_path = patch.object(
            self.stack,
            "_docker_container_log_path",
            return_value="/var/lib/docker/model-json.log",
        ).start()
        self.caddy = patch.object(
            self.stack, "_managed_caddy_container", return_value=None
        ).start()
        self.addCleanup(patch.stopall)

    def test_status_rows_do_not_treat_image_colons_as_labels(self) -> None:
        self.stack.models = {
            "Qwen": MagicMock(),
            "Snowflake": MagicMock(),
            "Active": MagicMock(),
            "Restart": MagicMock(),
        }
        for name, model in self.stack.models.items():
            model.alias = name
            model.display_mode.return_value = "inference"
        containers = [
            {
                "Names": harinezumigel_llm_stack.vllm_container_name(name),
                "State": state,
                "ID": "abc123",
                "Image": "registry.example:5000/vllm/model:tag",
                "Status": state,
                "CreatedAt": "2026-11-29 15:39:35 +0100 CET",
                "Ports": "",
            }
            for name, state in (
                ("Qwen", "exited"),
                ("Snowflake", "exited"),
                ("Active", "running"),
                ("Restart", "restarting"),
            )
        ]
        with (
            patch.dict(
                os.environ,
                {"TERM": "xterm", "HLS_HEADING_COLOR": "magenta"},
                clear=True,
            ),
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(
                    returncode=0,
                    stdout="\n".join(json.dumps(item) for item in containers),
                ),
            ),
            patch.object(self.stack, "_managed_litellm_container", return_value=None),
            patch.object(self.stack, "_vllm_readiness", return_value="ready"),
        ):
            outputs = []
            for is_tty, no_color in ((True, False), (False, False), (True, True)):
                output = io.StringIO()
                env = {"NO_COLOR": "1"} if no_color else {}
                with (
                    patch.dict(os.environ, env),
                    patch.object(output, "isatty", return_value=is_tty),
                    redirect_stdout(output),
                ):
                    self.stack.show_status()
                outputs.append(output.getvalue())
        lines = outputs[0].splitlines()
        for name in ("Qwen", "Snowflake"):
            row = next(line for line in lines if line.startswith(name + " "))
            self.assertNotIn("\033[", row)
            self.assertIn("registry.example:5000/vllm/model:tag", row)
        self.assertTrue(any(line.startswith("\033[32mActive ") for line in lines))
        self.assertTrue(any(line.startswith("\033[36mRestart ") for line in lines))
        self.assertEqual(re.sub(r"\033\[[0-9;]*m", "", outputs[0]), outputs[1])
        self.assertEqual(outputs[1], outputs[2])

    def test_status_includes_docker_details_and_configured_litellm(self) -> None:
        self.stack.models["paused"] = MagicMock()
        self.stack.models["paused"].alias = "paused"
        self.stack.models["paused"].display_mode.return_value = "inference"
        containers = [
            {
                "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model"),
                "State": "running",
                "ID": "abc123",
                "Image": "vllm/example:tag",
                "Status": "Up 2 hours (healthy)",
                "CreatedAt": "2026-11-29 15:39:35 +0100 CET",
                "Ports": "0.0.0.0:8001->8000/tcp",
            },
            {
                "Names": harinezumigel_llm_stack.vllm_container_name("paused"),
                "State": "paused",
                "ID": "paused123",
                "Image": "vllm/example:tag",
                "Status": "Up 1 hour (Paused)",
                "CreatedAt": "2026-11-29 13:39:35 +0000 UTC",
                "Ports": "8000/tcp",
            },
            {
                "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model_extra"),
                "State": "exited",
                "ID": "def456",
                "Image": "vllm/old:tag",
                "Status": "Exited (1) 3 minutes ago",
                "CreatedAt": "2026-11-28 14:39:35 +0000 UTC",
                "Ports": "",
            },
        ]
        for name in (
            "unrelated",
            "vllm-unconfigured-8004",
            "vllm-qwen_model-8001",
            "vllm-qwen_model-8001-helper",
            "vllm-qwen_model-１２",
        ):
            containers.append({**containers[0], "Names": name})
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["llm", "--status"]),
            patch.object(
                self.stack,
                "check_config",
                return_value=harinezumigel_llm_stack.ConfigCheck(
                    [], [], list(self.stack.models),
                    model_display={
                        name: (name, "inference") for name in self.stack.models
                    },
                ),
            ),
            patch.object(self.stack, "_vllm_readiness", return_value="ready"),
            patch.object(
                self.stack, "_managed_litellm_container",
                return_value=("a" * 64, "running"),
            ),
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(
                    returncode=0,
                    stdout="\n".join(json.dumps(item) for item in containers),
                ),
            ) as run,
            redirect_stdout(output),
        ):
            self.stack.run(harinezumigel_llm_stack.parse_args())
        self.assertEqual(
            [call.args[0] for call in run.call_args_list],
            [
                ["docker", "ps", "-a", "--format", "{{json .}}"],
            ],
        )
        text = output.getvalue()
        for container in containers[:3]:
            for value in container.values():
                if value and value != container["CreatedAt"]:
                    self.assertIn(value, text)
        for container in containers[3:]:
            self.assertNotIn(container["Names"], text)
        self.assertIn("missing", text)
        self.assertIn("not created", text)
        self.assertIn("STATE/READY", text)
        self.assertIn("running/ready", text)
        self.assertIn("2026-11-29 14:39:35Z", text)
        self.assertNotIn("+0000 UTC", text)
        self.assertIn("LiteLLM: running", text)
        self.assertIn("Container: hls-litellm-", text)
        self.assertIn("Readiness: unknown", text)
        self.assertIn("Log file: /var/lib/docker/model-json.log", text)
        self.assertIn(
            f"Socket: {harinezumigel_llm_stack.vllm_socket_path('qwen_model')}", text
        )
        running_position = text.index(containers[0]["Names"])
        for value in ("not created", containers[1]["Names"], containers[2]["Names"]):
            self.assertGreater(running_position, text.index(value))
        self.assertGreater(
            text.index("=== LiteLLM Status ==="),
            text.index(containers[2]["Names"]),
        )
        extra_rows = [
            line for line in text.splitlines() if containers[2]["Names"] in line
        ]
        self.assertEqual(len(extra_rows), 1)
        self.assertTrue(extra_rows[0].startswith("qwen_model_extra "))

    def test_status_with_no_containers_or_proxy(self) -> None:
        output = io.StringIO()
        with (
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(returncode=0, stdout=""),
            ),
            patch.object(self.stack, "_managed_litellm_container", return_value=None),
            redirect_stdout(output),
        ):
            self.stack.show_status()
        self.assertEqual(output.getvalue().count("not created"), 5)
        self.assertIn("LiteLLM: not created", output.getvalue())

    def test_status_shows_caddy_state_and_configured_ingress(self) -> None:
        self.stack.models = {}
        self.stack.config = replace(
            self.stack.config, caddy_bind_host="::1", caddy_http_port=4000
        )
        for mode, caddy, http, https in (
            ("http", ("a" * 64, "running"), True, False),
            ("https", ("b" * 64, "exited"), False, True),
            ("both", None, True, True),
            ("invalid", None, False, False),
        ):
            output = io.StringIO()
            self.caddy.return_value = caddy
            with (
                self.subTest(mode=mode),
                patch.dict(os.environ, {"CADDY_INGRESS_MODE": mode, "CADDY_HTTPS_PORT": "4443"}, clear=True),
                patch.object(hls_stack_support, "run_command", return_value=MagicMock(returncode=0, stdout="")),
                patch.object(self.stack, "_managed_litellm_container", return_value=None),
                redirect_stdout(output),
            ):
                self.stack.show_status()
            text = output.getvalue()
            caddy_status, litellm_status = text.split("=== LiteLLM Status ===")
            self.assertIn("=== Caddy Status ===", caddy_status)
            self.assertIn(f"Caddy: {caddy[1] if caddy else 'not created'}", caddy_status)
            self.assertEqual("  HTTP bind: [::1]:4000" in caddy_status, http)
            self.assertEqual("  HTTPS bind: [::1]:4443" in caddy_status, https)
            self.assertNotIn("bind:", litellm_status.lower())
            if caddy:
                name = f"hls-caddy-{hls_stack_support.litellm_container_identity()[:32]}"
                self.assertIn(f"  Container: {name} ({caddy[0][:12]})", caddy_status)
            else:
                self.assertNotIn("  Container:", caddy_status)

    def test_container_status_does_not_show_socket_paths(self) -> None:
        model_names = list(self.stack.models)
        output = io.StringIO()

        def find_vllm_containers(name: str) -> list[str]:
            return [harinezumigel_llm_stack.vllm_container_name(name)]

        with (
            patch.object(
                self.stack,
                "_find_all_vllm_containers",
                side_effect=find_vllm_containers,
            ),
            patch.object(self.stack, "_docker_container_state", return_value="running"),
            redirect_stdout(output),
        ):
            self.stack.show_container_status(model_names[0])
            self.stack.show_all_container_status()

        text = output.getvalue()
        for model_name in model_names:
            self.assertNotIn(
                str(harinezumigel_llm_stack.vllm_socket_path(model_name)), text
            )

    def test_running_connections_include_only_running_configured_models(self) -> None:
        self.stack.models["qwen_model"].alias = "inference"
        self.stack.models["qwen_model"].display_mode.return_value = "inference"
        self.stack.config = replace(
            self.stack.config, caddy_bind_host="192.168.100.50", caddy_http_port=4000
        )
        name = harinezumigel_llm_stack.vllm_container_name("qwen_model")
        self.caddy.return_value = ("caddy-id", "running")
        output = io.StringIO()
        with patch.dict(os.environ, {"CADDY_INGRESS_MODE": "http"}), redirect_stdout(output):
            self.stack.show_running_model_connections(
                containers=[
                    {"Names": name, "ID": "running-id", "State": "running"},
                    {
                        "Names": harinezumigel_llm_stack.vllm_container_name("missing"),
                        "ID": "stopped-id",
                        "State": "exited",
                    },
                    {"Names": "unrelated", "ID": "other-id", "State": "running"},
                ],
                proxy=("proxy-id", "running"),
            )
        text = output.getvalue()
        self.assertIn("\nInference\ninference\n", text)
        self.assertIn("Model: qwen_model", text)
        self.assertIn("Published endpoint: http://192.168.100.50:4000/v1", text)
        self.assertIn("Log file: /var/lib/docker/model-json.log", text)
        self.assertIn(
            f"Socket: {harinezumigel_llm_stack.vllm_socket_path('qwen_model')}", text
        )
        self.assertNotIn("missing", text)
        self.assertNotIn("unrelated", text)
        self.log_path.assert_called_once_with("running-id")

    def test_running_connections_do_not_claim_publication_without_proxy(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.stack.show_running_model_connections(
                containers=[
                    {
                        "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model"),
                        "ID": "running-id",
                        "State": "running",
                    }
                ],
            )
        self.assertIn(
            "Published endpoint: (not published: Caddy or LiteLLM is not running)",
            output.getvalue(),
        )

    def test_running_connections_reject_invalid_docker_response(self) -> None:
        output = io.StringIO()
        with (
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(
                    returncode=0, stdout='{"Names": "model", "State": "running"}'
                ),
            ),
            redirect_stdout(output),
            self.assertRaises(SystemExit),
        ):
            self.stack.show_running_model_connections()
        self.assertIn("ERROR: Docker connection response", output.getvalue())

    def test_running_connections_group_backend_modes(self) -> None:
        names = list(self.stack.models)
        for name, mode in zip(names, ("inference", "embedding", "rerank")):
            self.stack.models[name].display_mode.return_value = mode
        output = io.StringIO()
        with redirect_stdout(output):
            self.stack.show_running_model_connections(
                containers=[
                    {
                        "Names": harinezumigel_llm_stack.vllm_container_name(name),
                        "ID": name,
                        "State": "running",
                    }
                    for name in names
                ],
                proxy=("proxy", "running"),
            )
        text = output.getvalue()
        for category, name in zip(
            ("Inference", "Embeddings", "Reranking"), names
        ):
            self.assertIn(f"\n{category}\n{name}\n", text)
        self.assertNotIn("PID(s):", output.getvalue())

    def test_running_status_is_green_only_on_capable_terminals(self) -> None:
        containers = [
            {
                "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model"),
                "State": "running",
                "ID": "abc123",
                "Image": "vllm/example:tag",
                "Status": "Up 2 hours",
                "CreatedAt": "2026-11-29 14:39:35 +0000 UTC",
                "Ports": "8000/tcp",
            },
            {
                "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model_extra"),
                "State": "exited",
                "ID": "def456",
                "Image": "vllm/example:tag",
                "Status": "Exited (0)",
                "CreatedAt": "2026-11-28 14:39:35 +0000 UTC",
                "Ports": "",
            },
        ]
        for tty, env, green in (
            (True, {"TERM": "xterm"}, True),
            (False, {"TERM": "xterm"}, False),
            (True, {"TERM": "xterm", "NO_COLOR": ""}, False),
            (True, {"TERM": "dumb"}, False),
        ):
            output = io.StringIO()
            with (
                self.subTest(tty=tty, env=env),
                patch.dict(os.environ, env, clear=True),
                patch.object(hls_stack_support, "run_command",
                    return_value=MagicMock(
                        returncode=0,
                        stdout="\n".join(json.dumps(item) for item in containers),
                    ),
                ),
                patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
                patch.object(self.stack, "_vllm_readiness", return_value="ready"),
                patch.object(self.stack, "_litellm_readiness", return_value="ready"),
                redirect_stdout(output),
                patch.object(output, "isatty", return_value=tty),
            ):
                self.stack.show_status()
            lines = output.getvalue().splitlines()
            running = next(line for line in lines if containers[0]["Names"] in line)
            exited = next(
                line for line in lines if containers[1]["Names"] in line
            )
            missing = next(line for line in lines if "not created" in line)
            proxy = next(line for line in lines if "LiteLLM:" in line)
            self.assertEqual(running.startswith("\033[32m"), green)
            self.assertIn("LiteLLM: running", re.sub(r"\033\[[0-9;]*m", "", proxy))
            self.assertNotIn("\033[", exited)
            self.assertNotIn("\033[", missing)
            if not green:
                self.assertNotIn("\033[", output.getvalue())

    def test_status_with_empty_configuration_still_shows_proxy(self) -> None:
        self.stack.models = {}
        output = io.StringIO()
        with (
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(returncode=0, stdout=""),
            ),
            patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
            patch.object(self.stack, "_litellm_readiness", return_value="unknown"),
            redirect_stdout(output),
        ):
            self.stack.show_status()
        self.assertIn("LiteLLM: running", output.getvalue())

    def test_starting_and_unknown_rows_are_turquoise_and_last(self) -> None:
        containers = [
            {
                "Names": harinezumigel_llm_stack.vllm_container_name(name),
                "State": state,
                "ID": "id",
                "Image": "image",
                "Status": state,
                "CreatedAt": "2026-11-29 14:39:35 +0000 UTC",
                "Ports": "",
            }
            for name, state in (
                ("qwen_model", "running"),
                ("qwen_model_extra", "restarting"),
            )
        ]
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(hls_stack_support, "run_command",
                return_value=MagicMock(
                    returncode=0,
                    stdout="\n".join(json.dumps(item) for item in containers),
                ),
            ),
            patch.object(self.stack, "_managed_litellm_container", return_value=("a" * 64, "running")),
            patch.object(self.stack, "_vllm_readiness", return_value="starting"),
            patch.object(self.stack, "_litellm_readiness", return_value="unknown"),
            redirect_stdout(output),
            patch.object(output, "isatty", return_value=True),
        ):
            self.stack.show_status()
        lines = output.getvalue().splitlines()
        missing = next(i for i, line in enumerate(lines) if "not created" in line)
        for name in (container["Names"] for container in containers):
            index = next(i for i, line in enumerate(lines) if name in line)
            self.assertGreater(index, missing)
            self.assertTrue(lines[index].startswith("\033[36m"))
        plain = re.sub(r"\033\[[0-9;]*m", "", output.getvalue())
        self.assertIn("LiteLLM: running", plain)
        self.assertIn("Readiness: unknown", plain)

    def test_vllm_readiness_uses_logs_since_current_container_start(self) -> None:
        for text, code, expected in (
            ("INFO: Application startup complete.\n", 0, "ready"),
            (
                "\033[32mINFO\033[0m:     "
                "\033[1mApplication startup complete.\033[0m\n",
                0,
                "ready",
            ),
            (
                "\033[0;36m(RustFrontend pid=164)\033[0m "
                "\033[32mINFO\033[0m \033[90m12-11 09:44:47\033[0m "
                "\033[90m[server/src/lib.rs:485]\033[0m "
                "OpenAI server is ready to accept requests "
                '\033[3mbind_address\033[0m\033[2m=\033[0m"0.0.0.0:8000"\n',
                0,
                "ready",
            ),
            (
                "\033[33mWARNING\033[0m 12-11 09:44:47 "
                "[server/src/lib.rs:485] OpenAI server is ready to accept requests\n",
                0,
                "starting",
            ),
            (
                "(RustFrontend pid=164) INFO 12-11 09:44:47 "
                "[server/src/lib.rs:485] OpenAI server is ready to accept requests "
                'bind_address="0.0.0.0:8000" scheme="http" model="qwen4"\n',
                0,
                "ready",
            ),
            (
                "(RustFrontend pid=164) INFO 12-11 09:44:47 "
                '[server/src/lib.rs:362] starting vLLM server model="qwen4"\n',
                0,
                "starting",
            ),
            (
                "(RustFrontend pid=164) WARNING 12-11 09:44:47 "
                "[server/src/lib.rs:485] OpenAI server is ready to accept requests\n",
                0,
                "starting",
            ),
            (
                "(RustFrontend pid=164) INFO 12-11 09:44:47 "
                "[server/src/lib.rs:485] OpenAI server is ready to accept requests "
                'bind_address="0.0.0.0:8000"\n',
                1,
                "unknown",
            ),
            ("loading model\n", 0, "starting"),
            ("INFO: Application startup complete.\n", 1, "unknown"),
        ):
            with self.subTest(expected=expected):
                process = MagicMock()
                process.stdout = io.StringIO(text)
                process.wait.return_value = code
                context = MagicMock()
                context.__enter__.return_value = process
                with (
                    patch.object(hls_stack_support, "run_command",
                        return_value=MagicMock(
                            returncode=0, stdout="2026-11-11T14:00:00Z running\n"
                        ),
                    ),
                    patch.object(
                        harinezumigel_llm_stack.subprocess,
                        "Popen",
                        return_value=context,
                    ) as popen,
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(self.stack._vllm_readiness("vllm-test"), expected)
                self.assertEqual(
                    popen.call_args.args[0],
                    ["docker", "logs", "--since", "2026-11-11T14:00:00Z", "vllm-test"],
                )

    def test_vllm_readiness_detects_restart_during_log_read(self) -> None:
        process = MagicMock()
        process.stdout = io.StringIO("INFO: Application startup complete.\n")
        process.wait.return_value = 0
        context = MagicMock()
        context.__enter__.return_value = process
        with (
            patch.object(hls_stack_support, "run_command",
                side_effect=[
                    MagicMock(returncode=0, stdout="old-start running"),
                    MagicMock(returncode=0, stdout="new-start running"),
                ],
            ),
            patch.object(
                harinezumigel_llm_stack.subprocess, "Popen", return_value=context
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(self.stack._vllm_readiness("vllm-test"), "unknown")
        self.assertIn("state changed", output.getvalue())

    def test_litellm_readiness_rejects_old_runs_and_other_pids(self) -> None:
        now = 1_800_000_000.0
        stamp = harinezumigel_llm_stack.datetime.datetime.fromtimestamp(
            now - 5, harinezumigel_llm_stack.datetime.timezone.utc
        ).isoformat()
        old_stamp = harinezumigel_llm_stack.datetime.datetime.fromtimestamp(
            now - 100, harinezumigel_llm_stack.datetime.timezone.utc
        ).isoformat()

        def _entry(message: str, timestamp: str = stamp) -> str:
            return json.dumps(
                {
                    "component": "uvicorn.error",
                    "message": message,
                    "timestamp": timestamp,
                }
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            logs = Path(temp_dir) / "logs"
            logs.mkdir()
            path = logs / "litellm_20261111_100000.log"
            with (
                patch.object(hls_stack_support, "INSTALLED_BASE", Path(temp_dir)),
                patch.object(harinezumigel_llm_stack.time, "time", return_value=now),
                patch.object(hls_stack_support, "run_command",
                    return_value=MagicMock(returncode=0, stdout="10\n"),
                ),
            ):
                for content, expected in (
                    (
                        [
                            _entry("Started server process [123]", old_stamp),
                            _entry("Application startup complete."),
                        ],
                        "unknown",
                    ),
                    (
                        [
                            _entry("Started server process [456]"),
                            _entry("Application startup complete."),
                        ],
                        "unknown",
                    ),
                    ([_entry("Started server process [123]")], "starting"),
                    (
                        [
                            _entry("Started server process [123]"),
                            _entry("Application startup complete."),
                        ],
                        "ready",
                    ),
                    (
                        [
                            _entry("Started server process [123]"),
                            _entry("Application startup complete."),
                            json.dumps({"event": "litellm_start_attempt"}),
                            _entry("Started server process [123]"),
                        ],
                        "starting",
                    ),
                ):
                    with self.subTest(expected=expected, content=content):
                        path.write_text("\n".join(content), encoding="utf-8")
                        os.utime(path, (now, now))
                        self.assertEqual(
                            self.stack._litellm_readiness(["123"]), expected
                        )

    def test_status_query_errors_are_not_reported_as_stopped(self) -> None:
        cases = [
            (1, "", "permission denied", "Failed to query Docker"),
            (0, "not json", "", "Invalid Docker status response"),
            (0, "{}", "", "missing expected text fields"),
            (0, "[]", "", "missing expected text fields"),
            (0, '{"Names": 42}', "", "missing expected text fields"),
            (
                0,
                json.dumps({
                    "Names": harinezumigel_llm_stack.vllm_container_name("qwen_model"),
                    "State": "running", "ID": "id", "Image": "image",
                    "Status": "Up 1m", "CreatedAt": "unknown", "Ports": "",
                }),
                "",
                "Invalid Docker creation timestamp",
            ),
        ]
        for returncode, stdout, stderr, message in cases:
            with self.subTest(stdout=stdout, returncode=returncode):
                output = io.StringIO()
                with (
                    patch.object(hls_stack_support, "run_command",
                        return_value=MagicMock(
                            returncode=returncode, stdout=stdout, stderr=stderr
                        ),
                    ),
                    redirect_stdout(output),
                    self.assertRaises(SystemExit) as error,
                ):
                    self.stack.show_status()
                self.assertEqual(error.exception.code, 1)
                self.assertIn(message, output.getvalue())
                self.assertNotIn("stopped", output.getvalue())

    def test_status_process_query_failure_is_an_error(self) -> None:
        output = io.StringIO()
        with (
            patch.object(hls_stack_support, "run_command",
                side_effect=[
                    MagicMock(returncode=0, stdout=""),
                    MagicMock(returncode=2, stdout="", stderr="process query failed"),
                ],
            ),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as error,
        ):
            self.stack.show_status()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Failed to query Docker containers", output.getvalue())
        self.assertNotIn("LiteLLM: stopped", output.getvalue())


class TestLiteLLMContainerManagement(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = harinezumigel_llm_stack.LLMStack(
            harinezumigel_llm_stack.APP
        )
        self.name = harinezumigel_llm_stack.litellm_container_name()
        self.container_id = "a" * 64
        self.inspection = {
            "Id": self.container_id,
            "Name": f"/{self.name}",
            "State": {"Status": "running"},
            "Config": {
                "Labels": {
                    harinezumigel_llm_stack.LITELLM_CONTAINER_LABEL:
                        harinezumigel_llm_stack.litellm_container_identity()
                }
            },
        }

    def test_start_rejects_root_before_container_changes(self) -> None:
        output = io.StringIO()
        with (
            patch("hls_container_security.os.getuid", return_value=0),
            patch("hls_container_security.os.geteuid", return_value=0),
            patch("hls_stack_support.run_command") as run,
            redirect_stdout(output),
            self.assertRaises(SystemExit) as error,
        ):
            self.stack.start_litellm()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("non-root user", output.getvalue())
        run.assert_not_called()

    def test_identity_validation_and_name_collision(self) -> None:
        with patch.object(
            self.stack, "_docker_list_container_names", return_value=[self.name]
        ), patch.object(
            hls_stack_support, "run_command"
        ) as run:
            run.return_value = subprocess.CompletedProcess(
                [], 0, json.dumps(self.inspection), ""
            )
            self.assertEqual(
                self.stack._managed_litellm_container(),
                (self.container_id, "running"),
            )
            self.inspection["Config"]["Labels"] = {}
            run.return_value.stdout = json.dumps(self.inspection)
            with self.assertRaises(SystemExit):
                self.stack._managed_litellm_container()

    def test_inspection_failure_is_not_treated_as_missing(self) -> None:
        with patch.object(
            self.stack, "_docker_list_container_names", return_value=[self.name]
        ), patch.object(
            hls_stack_support, "run_command",
            return_value=subprocess.CompletedProcess([], 1, "", "daemon error"),
        ), self.assertRaises(SystemExit):
            self.stack._managed_litellm_container()

    def test_proxy_reuse_reports_mismatches_without_exposing_environment(self) -> None:
        self.stack.config = replace(self.stack.config, litellm_docker_image="test-image")
        root = hls_stack_support.INSTALLED_BASE
        socket_root = root / "sockets"
        mounts = [
            (socket_root, "/s", False),
            (socket_root / "proxy", "/s/proxy", True),
            (Path(self.stack.config.litellm_config).resolve(), "/plugin/config.yaml", False),
            (Path(hls_stack_litellm.__file__).resolve().with_name("hls_litellm_socket.py"),
             "/plugin/hls_litellm_socket.py", False),
            (Path(hls_stack_litellm.__file__).resolve().with_name("hls_unix_sockets.py"),
             "/plugin/hls_unix_sockets.py", False),
        ]
        env = [
            "PATH=/image/bin", "TEST_PROXY_SECRET=private-value",
            "PYTHONPATH=/plugin", "HOME=/tmp", "HLS_PROXY_CONFIG=/plugin/config.yaml",
            "HLS_PROXY_SOCKET_ROOT=/s", "CONFIG_FILE_PATH=/plugin/config.yaml",
            "LITELLM_LOCAL_MODEL_COST_MAP=True",
        ]
        data = {
            "Image": "sha256:" + "b" * 64,
            "Config": {
                "Labels": {harinezumigel_llm_stack.LITELLM_CONFIG_LABEL: "fingerprint"},
                "Image": "test-image", "User": f"{os.getuid()}:{os.getgid()}",
                "Entrypoint": ["/app/.venv/bin/uvicorn"],
                "Cmd": ["litellm.proxy.proxy_server:app", "--uds", "/s/proxy/model.sock"],
                "Env": env,
            },
            "HostConfig": {
                "NetworkMode": "none", "Privileged": False, "ReadonlyRootfs": True,
                "AutoRemove": False,
                "CapDrop": ["ALL"], "CapAdd": None, "SecurityOpt": ["no-new-privileges"],
                "PortBindings": None, "IpcMode": "private", "PidMode": "",
                "Devices": None, "DeviceRequests": None, "PidsLimit": 128,
                "RestartPolicy": {"Name": "no"},
                "LogConfig": {"Type": "json-file", "Config": {"max-size": "10m", "max-file": "3"}},
                "Tmpfs": {"/tmp": "rw,noexec,nosuid,size=64m"},
            },
            "Mounts": [
                {"Type": "bind", "Source": str(source), "Destination": dest, "RW": writable}
                for source, dest, writable in mounts
            ],
            "NetworkSettings": {"Networks": {"none": {}}},
        }

        def verify() -> None:
            with patch.object(
                hls_stack_support, "run_command",
                side_effect=[
                    subprocess.CompletedProcess([], 0, json.dumps(data), ""),
                    subprocess.CompletedProcess([], 0, json.dumps(["PATH=/image/bin"]), ""),
                ],
            ):
                self.stack._validate_proxy_container(
                    self.container_id, "fingerprint", ["TEST_PROXY_SECRET"], "sha256:" + "b" * 64
                )

        with patch.dict(os.environ, {"TEST_PROXY_SECRET": "private-value"}):
            verify()
            data["Mounts"][2]["Source"] = str(root / "config" / ".litellm-runtime.yaml")
            with self.assertRaisesRegex(RuntimeError, "bind mounts"):
                verify()
            data["Mounts"][2]["Source"] = str(Path(self.stack.config.litellm_config).resolve())
            data["HostConfig"]["PidsLimit"] = 256
            data["Config"]["Env"][1] = "TEST_PROXY_SECRET=other-private-value"
            with self.assertRaises(RuntimeError) as settings_error:
                verify()
            self.assertNotIn("configured model", str(settings_error.exception))
            data["Config"]["Labels"][harinezumigel_llm_stack.LITELLM_CONFIG_LABEL] = "old-fingerprint"
            with self.assertRaises(RuntimeError) as error:
                verify()
        self.assertIn("configuration fingerprint: expected True, found False", str(error.exception))
        self.assertIn("configured model or LiteLLM configuration", str(error.exception))
        self.assertIn("referenced environment", str(error.exception))
        self.assertIn("socket integration", str(error.exception))
        self.assertIn("review the configuration", str(error.exception))
        self.assertIn("PID limit: expected 128, found 256", str(error.exception))
        self.assertIn("environment matches image and configuration", str(error.exception))
        self.assertIn(
            f"{hls_stack_support.program_name()} litellm --start --recreate",
            str(error.exception),
        )
        self.assertNotIn("private-value", str(error.exception))

    def test_proxy_preflight_mismatch_blocks_start(self) -> None:
        with (
            patch.object(self.stack, "_plan_litellm_start", side_effect=RuntimeError(
                "PID limit: expected 128, found 256"
            )),
            patch.object(self.stack, "_stop_litellm_ingress") as legacy,
            patch.object(hls_stack_support, "run_command") as command,
            self.assertRaises(SystemExit),
        ):
            self.stack.start_litellm()
        legacy.assert_not_called()
        command.assert_not_called()

    def test_stop_uses_verified_id_and_checks_shutdown(self) -> None:
        with patch.object(
            self.stack, "_managed_litellm_container",
            return_value=(self.container_id, "running"),
        ), patch.object(
            self.stack, "_stop_litellm_ingress"
        ), patch.object(hls_stack_support, "run_command") as run:
            run.side_effect = [
                subprocess.CompletedProcess([], 0, self.container_id, ""),
                subprocess.CompletedProcess([], 0, "exited\n", ""),
            ]
            self.stack.stop_litellm()
            self.assertEqual(run.call_args_list[0].args[0], ["docker", "stop", self.container_id])
            self.assertEqual(run.call_args_list[1].args[0][-1], self.container_id)

    def test_dry_run_does_not_stop(self) -> None:
        with patch.object(
            self.stack, "_managed_litellm_container",
            return_value=(self.container_id, "running"),
        ), patch.object(
            self.stack, "_stop_litellm_ingress"
        ), patch.object(hls_stack_support, "run_command") as run:
            self.stack.stop_litellm(dry_run=True)
            run.assert_not_called()

    def test_log_operations_use_verified_id(self) -> None:
        with patch.object(
            self.stack, "_managed_litellm_container",
            return_value=(self.container_id, "running"),
        ), patch.object(self.stack, "show_container_logs") as show:
            self.stack.show_litellm_logs(tail="10", follow=False, show_log_path=False)
            self.assertEqual(show.call_args.args[0], self.container_id)
            self.assertEqual(show.call_args.kwargs["source"], "LiteLLM")
        with patch.object(
            self.stack, "_managed_litellm_container",
            return_value=(self.container_id, "running"),
        ), patch.object(self.stack, "_clean_docker_logs") as clean:
            self.stack.clean_litellm_logs(dry_run=True)
            clean.assert_called_once_with(
                [self.container_id], dry_run=True, require_path=True, service="LiteLLM"
            )

    def test_cleanup_leaves_legacy_logs_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            legacy = root / "logs" / "litellm_20261018_101010.log"
            legacy.write_text("keep", encoding="utf-8")
            for dry_run in (True, False):
                with (
                    self.subTest(dry_run=dry_run),
                    patch.object(hls_stack_support, "INSTALLED_BASE", root),
                    patch.object(self.stack, "_managed_litellm_container",
                                 return_value=(self.container_id, "running")),
                    patch.object(self.stack, "_clean_docker_logs") as clean,
                    redirect_stdout(io.StringIO()) as output,
                ):
                    self.stack.clean_litellm_logs(dry_run=dry_run)
                clean.assert_called_once_with(
                    [self.container_id], dry_run=dry_run, require_path=True, service="LiteLLM"
                )
                self.assertEqual(legacy.read_text(encoding="utf-8"), "keep")
                self.assertNotIn("=== Cleaning LiteLLM logs ===", output.getvalue())

    def test_cleanup_reports_missing_litellm_container(self) -> None:
        with (
            patch.object(self.stack, "_managed_litellm_container", return_value=None),
            patch.object(self.stack, "_clean_docker_logs") as clean,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.stack.clean_litellm_logs()
        clean.assert_not_called()
        self.assertIn("No managed LiteLLM container found.", output.getvalue())

    def test_listener_stops_even_when_container_is_missing(self) -> None:
        with patch.object(
            self.stack, "_litellm_ingress_state", side_effect=["active", None]
        ), patch.object(
            self.stack, "_managed_litellm_container", return_value=None
        ), patch.object(
            hls_stack_support, "run_command",
            return_value=subprocess.CompletedProcess([], 0, "", ""),
        ) as run:
            self.stack.stop_litellm()
        self.assertEqual(
            run.call_args.args[0],
            ["systemctl", "--user", "--no-ask-password", "stop",
             harinezumigel_llm_stack.litellm_ingress_unit()],
        )

    def test_listener_collision_is_not_stopped(self) -> None:
        collision = (
            "LoadState=loaded\nActiveState=active\n"
            "Transient=no\nDescription=unrelated\n"
        )
        with patch.object(
            hls_stack_support, "run_command",
            return_value=subprocess.CompletedProcess([], 0, collision, ""),
        ) as run, self.assertRaises(SystemExit):
            self.stack.stop_litellm()
        self.assertEqual(run.call_count, 1)

    def test_listener_dry_run_does_not_stop(self) -> None:
        with patch.object(
            self.stack, "_litellm_ingress_state", return_value="active"
        ), patch.object(hls_stack_support, "run_command") as run:
            self.stack._stop_litellm_ingress(dry_run=True)
            run.assert_not_called()

    def test_listener_stop_requires_verified_shutdown(self) -> None:
        with patch.object(
            self.stack, "_litellm_ingress_state", side_effect=["active", "active"]
        ), patch.object(
            hls_stack_support, "run_command",
            return_value=subprocess.CompletedProcess([], 0, "", ""),
        ), self.assertRaises(SystemExit):
            self.stack._stop_litellm_ingress(dry_run=False)

    def test_unavailable_service_manager_is_an_error(self) -> None:
        with patch.object(
            hls_stack_support, "run_command",
            side_effect=FileNotFoundError("systemctl unavailable"),
        ), self.assertRaises(SystemExit):
            self.stack._stop_litellm_ingress(dry_run=False)

    def test_litellm_start_shows_socket_and_log_file(self) -> None:
        output = io.StringIO()
        with patch.object(
            self.stack,
            "_plan_litellm_start",
            return_value=([], "fingerprint", (self.container_id, "running")),
        ), patch.object(
            self.stack, "_wait_for_litellm_socket"
        ), patch.object(
            self.stack, "_stop_litellm_ingress"
        ), patch.object(
            self.stack,
            "_docker_container_log_path",
            return_value="/var/lib/docker/litellm.log",
        ), redirect_stdout(output):
            self.stack.start_litellm()

        text = output.getvalue()
        self.assertIn(
            f"Socket: {harinezumigel_llm_stack.litellm_socket_path()}", text
        )
        root = hls_stack_support.INSTALLED_BASE / "sockets"
        self.assertIn(f"{root} -> /s (read-only)", text)
        self.assertIn(f"{root / 'proxy'} -> /s/proxy (read-write)", text)
        self.assertIn(
            f"{Path(self.stack.config.litellm_config).resolve()} -> /plugin/config.yaml (read-only)",
            text,
        )
        for module in ("hls_litellm_socket.py", "hls_unix_sockets.py"):
            source = Path(hls_stack_litellm.__file__).resolve().with_name(module)
            self.assertIn(f"{source} -> /plugin/{module} (read-only)", text)
        self.assertIn("Log file: /var/lib/docker/litellm.log", text)

    def test_proxy_config_requires_callback_and_tracks_settings(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            callback = "hls_litellm_socket.socket_handler"
            config = {
                "model_list": [],
                "litellm_settings": {"callbacks": ["existing.callback", callback]},
                "general_settings": {"master_key": "os.environ/HLS_TEST_MASTER"},
            }
            text = yaml.safe_dump(config)
            path.write_text(text, encoding="utf-8")
            self.stack.config = replace(
                self.stack.config,
                litellm_config=str(path),
                litellm_docker_image="test-image",
            )
            with patch.dict(os.environ, {"HLS_TEST_MASTER": "test-key"}):
                keys, initial = self.stack._proxy_configuration()
                self.assertEqual(keys, ["HLS_TEST_MASTER"])
                self.assertEqual(path.read_text(encoding="utf-8"), text)
                with patch.dict(os.environ, {"HLS_TEST_MASTER": "changed-key"}):
                    self.assertNotEqual(initial, self.stack._proxy_configuration()[1])
                path.write_text(text + "# changed\n", encoding="utf-8")
                self.assertNotEqual(initial, self.stack._proxy_configuration()[1])
                for callbacks in ([], callback, [callback, 1]):
                    with self.subTest(callbacks=callbacks):
                        config["litellm_settings"]["callbacks"] = callbacks
                        path.write_text(yaml.safe_dump(config), encoding="utf-8")
                        with self.assertRaisesRegex(RuntimeError, "litellm_settings.callbacks"):
                            self.stack._proxy_configuration()
                path.write_text(text, encoding="utf-8")
            with patch.dict(os.environ, {"HLS_TEST_MASTER": "sk-change-me"}):
                with self.assertRaisesRegex(RuntimeError, "non-placeholder"):
                    self.stack._proxy_configuration()

    def test_stop_all_stops_listener_before_backends(self) -> None:
        import argparse

        calls: list[str] = []

        def record_listener(**_: Any) -> None:
            calls.append("listener")

        def record_caddy(**_: Any) -> None:
            calls.append("caddy")

        def record_models(**_: Any) -> None:
            calls.append("models")

        with patch.object(
            self.stack, "_stop_litellm_ingress",
            side_effect=record_listener,
        ), patch.object(
            self.stack, "stop_caddy", side_effect=record_caddy
        ), patch.object(
            self.stack, "_managed_litellm_container", return_value=None
        ), patch.object(
            self.stack, "stop_all_vllm", side_effect=record_models
        ):
            self.stack.handle_stop(
                argparse.Namespace(stop=True, model="all", dry_run=False)
            )
        self.assertEqual(calls, ["caddy", "listener", "models"])

    def test_standalone_recreate_is_passed_to_proxy_start(self) -> None:
        with patch.object(
            sys, "argv", ["llm", "litellm", "--start", "--recreate"]
        ), patch.object(
            self.stack, "load_models"
        ), patch.object(self.stack, "start_litellm") as start:
            self.stack.run(harinezumigel_llm_stack.parse_args())
        start.assert_called_once_with(dry_run=False, follow_log=False, recreate=True)

    def test_socket_start_failure_stops_new_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "sockets" / "proxy").mkdir(parents=True)
            config_path = root / "config" / "config.yaml"
            config_path.write_text("model_list: []\n", encoding="utf-8")
            self.stack.config = replace(
                self.stack.config, litellm_docker_image="litellm:test",
                litellm_config=str(config_path),
            )
            with patch.object(
                hls_stack_support, "INSTALLED_BASE", root
            ), patch.object(
                self.stack, "_plan_litellm_start",
                return_value=([], "fingerprint", None),
            ), patch.object(
                hls_stack_support, "prepare_model_socket"
            ), patch.object(
                self.stack, "_wait_for_litellm_socket", side_effect=RuntimeError("socket failed")
            ), patch.object(
                self.stack, "_stop_litellm_ingress"
            ) as stop_ingress, patch.object(
                hls_stack_support, "run_command",
                side_effect=[
                    subprocess.CompletedProcess([], 0, self.container_id, ""),
                    subprocess.CompletedProcess([], 0, self.container_id, ""),
                ],
            ) as run, self.assertRaises(SystemExit):
                self.stack.start_litellm()
            self.assertEqual(config_path.read_text(encoding="utf-8"), "model_list: []\n")
            self.assertFalse((root / "config" / ".litellm-runtime.yaml").exists())
        command = run.call_args_list[0].args[0]
        self.assertIn("--network=none", command)
        self.assertNotIn("-p", command)
        self.assertIn(
            f"type=bind,src={config_path},dst=/plugin/config.yaml,readonly", command
        )
        self.assertEqual(run.call_args_list[1].args[0], ["docker", "stop", self.container_id])
        self.assertEqual(stop_ingress.call_count, 1)
        self.assertTrue(all(call.kwargs == {"dry_run": False} for call in stop_ingress.call_args_list))


class TestCLIParseArgs(unittest.TestCase):
    """Test CLI argument parsing behavior."""

    def test_check_config_runs_when_deployment_and_environment_are_missing(
        self,
    ) -> None:
        original_open = Path.open
        original_is_dir = Path.is_dir
        original_exists = Path.exists
        base = Path("/opt/hls_llm_stack")

        def _open(path: Path, *args: Any, **kwargs: Any) -> Any:
            if path in (base / "config" / "env", base / "config" / "config.yaml"):
                raise FileNotFoundError(2, "No such file or directory", str(path))
            return original_open(path, *args, **kwargs)

        def _is_dir(path: Path) -> bool:
            return path != base and original_is_dir(path)

        def _exists(path: Path) -> bool:
            return path != base / "config" / "env" and original_exists(path)

        output = io.StringIO()
        with (
            patch.dict(os.environ, {"INSTALL_ROOT": "/opt/hls_llm_stack"}, clear=True),
            patch.object(Path, "resolve", autospec=True, side_effect=_example_resolve),
            patch.object(sys, "argv", ["llm", "--check-config"]),
            patch.object(
                Path,
                "is_dir",
                autospec=True,
                side_effect=_is_dir,
            ),
            patch.object(
                Path,
                "exists",
                autospec=True,
                side_effect=_exists,
            ),
            patch.object(Path, "open", autospec=True, side_effect=_open),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as error,
        ):
            runpy.run_path(
                str(SCRIPT_DIR / "harinezumigel-llm-stack.py"), run_name="__main__"
            )
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Required environment variable MODEL_ROOT", output.getvalue())
        self.assertIn("Cannot read LiteLLM config", output.getvalue())
        self.assertIn("Configuration check failed.", output.getvalue())

    def test_status_is_standalone(self) -> None:
        with patch.object(sys, "argv", ["llm", "--status"]):
            args = harinezumigel_llm_stack.parse_args()
        self.assertTrue(args.status)
        self.assertIsNone(args.model)

    def test_status_rejects_other_actions_and_selections(self) -> None:
        for extra in (
            ["--start"],
            ["--stop"],
            ["--clean-log"],
            ["--recreate"],
            ["--ps"],
            ["--list"],
            ["--show-log"],
            ["--stream-log"],
            ["--startup-logs"],
            ["--quiet"],
            ["--startup-timeout", "900"],
            ["--no-reuse-existing"],
            ["--show-log-path"],
            ["--follow"],
            ["--tail", "all"],
            ["--tail=all"],
            ["--dry-run"],
            ["--help"],
            ["--status"],
            ["--"],
            ["--group", "rag"],
            ["qwen"],
            ["litellm"],
            ["all"],
        ):
            with (
                self.subTest(extra=extra),
                patch.object(sys, "argv", ["llm", "--status", *extra]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                harinezumigel_llm_stack.parse_args()
            self.assertEqual(error.exception.code, 2)

    def test_status_rejects_preceding_options(self) -> None:
        for extra in (["--help"], ["--tail", "all"], ["qwen"]):
            with (
                self.subTest(extra=extra),
                patch.object(sys, "argv", ["llm", *extra, "--status"]),
                redirect_stderr(io.StringIO()) as output,
                self.assertRaises(SystemExit) as error,
            ):
                harinezumigel_llm_stack.parse_args()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--status must be used alone", output.getvalue())

    def test_litellm_missing_action_lists_stream_log(self) -> None:
        """The LiteLLM action error should list --stream-log as a valid action."""
        import argparse

        from harinezumigel_llm_stack import LLMStack  # type: ignore

        stack = LLMStack(harinezumigel_llm_stack.APP)
        args = argparse.Namespace(
            model="litellm",
            recreate=False,
            start=False,
            stop=False,
            ps=False,
            show_log=False,
            follow=False,
            clean_log=False,
            show_log_path=False,
        )
        output = io.StringIO()

        with redirect_stdout(output), self.assertRaises(SystemExit) as error:
            stack.run(args)

        self.assertEqual(error.exception.code, 1)
        self.assertIn("--stream-log", output.getvalue())

    def test_stream_log_sets_show_log_and_follow(self) -> None:
        """--stream-log should normalize to --show-log + --follow."""
        from harinezumigel_llm_stack import parse_args  # type: ignore

        with patch.object(
            sys, "argv", ["harinezumigel-llm-stack", "mistral_7b", "--stream-log"]
        ):
            args = parse_args()

        self.assertTrue(args.stream_log)
        self.assertTrue(args.show_log)
        self.assertTrue(args.follow)

    def test_stream_log_conflicts_with_show_log(self) -> None:
        """--stream-log and --show-log cannot be used together."""
        from harinezumigel_llm_stack import parse_args  # type: ignore

        with patch.object(
            sys,
            "argv",
            ["harinezumigel-llm-stack", "mistral_7b", "--stream-log", "--show-log"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_stream_log_conflicts_with_follow(self) -> None:
        """--stream-log and --follow cannot be used together."""
        from harinezumigel_llm_stack import parse_args  # type: ignore

        with patch.object(
            sys,
            "argv",
            ["harinezumigel-llm-stack", "mistral_7b", "--stream-log", "--follow"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_show_log_with_follow_still_valid(self) -> None:
        """Existing --show-log --follow behavior should remain valid."""
        from harinezumigel_llm_stack import parse_args  # type: ignore

        with patch.object(
            sys,
            "argv",
            ["harinezumigel-llm-stack", "mistral_7b", "--show-log", "--follow"],
        ):
            args = parse_args()

        self.assertFalse(args.stream_log)
        self.assertTrue(args.show_log)
        self.assertTrue(args.follow)


class TestRunCommand(unittest.TestCase):
    """Test run_command utility."""

    def test_run_command_success(self):
        """Test run_command with successful execution."""
        from harinezumigel_llm_stack import run_command  # type: ignore

        result = run_command(["echo", "test"], capture=True, check=False)

        self.assertEqual(result.returncode, 0)
        self.assertIn("test", result.stdout)

    def test_run_command_failure(self):
        """Test run_command with failed execution."""
        from harinezumigel_llm_stack import run_command  # type: ignore

        result = run_command(["false"], capture=True, check=False)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    # Run tests with verbose output
    unittest.main(verbosity=2)
