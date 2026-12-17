#!/usr/bin/env python3
"""Tests for the interactive deployment setup."""

import io
import os
import pty
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Callable
from unittest.mock import call, patch

import yaml

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(PROJECT / "src"))
import setup
import fix_settings

QWEN4 = "qwen4-35b-a3b-fp8"


class TestSetup(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "hls_llm_stack"
        self.root.mkdir()
        (self.root / setup.INSTALL_FORMAT_FILE).write_text(
            setup.INSTALL_FORMAT_VERSION, encoding="ascii"
        )
        self.config = self.root / "config"
        self.config.mkdir()
        self.env = self.config / "env"
        self.yaml = self.config / "config.yaml"
        self.env.write_text(
            setup._update_environment(
                (PROJECT / "config" / "env.example").read_text(encoding="utf-8"),
                {"INSTALL_ROOT": str(self.root)},
            ),
            encoding="utf-8",
        )
        self.yaml.write_text(
            (PROJECT / "config" / "config.yaml.example").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    def run_wizard(
        self,
        answers: list[str],
        secrets: list[str] | None = None,
        image_presence: Callable[[str], tuple[bool | None, str | None]] | None = None,
        ingress_answers: list[str] | None = None,
    ) -> str:
        output = io.StringIO()
        if image_presence is None:

            def _missing_image(_image: str) -> tuple[bool | None, str | None]:
                return False, None

            image_presence = _missing_image
        remaining = iter(answers)
        ingress = iter(ingress_answers or [])

        def _answer(prompt: str) -> str:
            if "Caddy ingress mode" in prompt or "Caddy HTTPS port" in prompt:
                return next(ingress, "")
            answer = next(remaining)
            if "Caddy bind host" in prompt and not answer:
                return "127.0.0.1"
            return answer

        with (
            patch("builtins.input", side_effect=_answer),
            patch("setup._masked_secret", side_effect=secrets or []),
            patch("setup._docker_image_presence", side_effect=image_presence),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        return output.getvalue()

    def test_examples_do_not_require_backend_ports_or_urls(self) -> None:
        env = self.env.read_text(encoding="utf-8")
        variables = {
            line.partition("=")[0]
            for line in env.splitlines()
            if line and not line.startswith("#") and "=" in line
        }
        self.assertEqual(
            {name for name in variables if name.endswith("_PORT")},
            {"CADDY_HTTP_PORT", "CADDY_HTTPS_PORT"},
        )
        self.assertFalse(any(name.endswith("_API_BASE") for name in variables))
        models = yaml.safe_load(self.yaml.read_text(encoding="utf-8"))["model_list"]
        for model in models:
            params = model["litellm_params"]
            self.assertNotIn("api_base", params)
            key = params["api_key"]
            self.assertTrue(key.startswith("os.environ/"))
            self.assertIn(key.removeprefix("os.environ/"), variables)

    def test_wizard_does_not_prompt_for_backend_tcp_settings(self) -> None:
        prompts: list[str] = []

        def answer(prompt: str) -> str:
            prompts.append(prompt)
            return "127.0.0.1" if "Caddy bind host" in prompt else ""

        with (
            patch("builtins.input", side_effect=answer),
            patch("setup._docker_image_presence", return_value=(False, None)),
            redirect_stdout(io.StringIO()),
        ):
            setup.run_setup(self.root)
        self.assertFalse(
            any("vLLM container port" in prompt or "vLLM connection host" in prompt
                or "vLLM bind host" in prompt for prompt in prompts)
        )

    def test_wizard_rejects_legacy_backend_tcp_settings(self) -> None:
        self.env.write_text(
            self.env.read_text() + "\nVLLM_HOST=127.0.0.1\nOLD_API_BASE=http://localhost\n"
        )
        text = self.yaml.read_text()
        text = text.replace(
            "      model: hosted_vllm/bge-m3\n",
            "      model: hosted_vllm/bge-m3\n"
            "      api_base: os.environ/OLD_API_BASE\n",
            1,
        )
        self.yaml.write_text(text)
        with self.assertRaisesRegex(ValueError, "TCP backend"):
            self.run_wizard([""] * 12)
        self.assertIn("VLLM_HOST=127.0.0.1", self.env.read_text())
        self.assertIn("OLD_API_BASE=http://localhost", self.env.read_text())
        self.assertIn("api_base: os.environ/OLD_API_BASE", self.yaml.read_text())

    def test_masked_secret_on_terminal_and_terminal_restoration(self) -> None:
        for entered, expected, result in (
            (b"abX\x7fc\x1b[DZ\n", "abcZ", "OK"),
            (b"discard\x15\n", "", "OK"),
            (b"\x04", "", "EOF"),
        ):
            with self.subTest(result=result, entered=entered):
                program = (
                    "import os, termios, setup\n"
                    "fd = os.open('/dev/tty', os.O_RDWR)\n"
                    "before = termios.tcgetattr(fd)\n"
                    "try:\n"
                    "    value = setup._masked_secret('Key: ')\n"
                    f"    result = 'OK' if value == {expected!r} else 'BAD'\n"
                    "except EOFError:\n"
                    "    result = 'EOF'\n"
                    "restored = before == termios.tcgetattr(fd)\n"
                    "os.close(fd)\n"
                    "print('RESULT=' + result + ' RESTORED=' + str(restored))\n"
                )
                pid, master = pty.fork()
                if pid == 0:
                    os.execl(sys.executable, sys.executable, "-c", program)
                reaped = False
                try:
                    output = b""
                    deadline = time.monotonic() + 10
                    while b"Key: " not in output:
                        remaining = deadline - time.monotonic()
                        self.assertGreater(remaining, 0, output)
                        ready, _, _ = select.select([master], [], [], remaining)
                        self.assertTrue(ready, output)
                        output += os.read(master, 4096)
                    os.write(master, entered)
                    while b"RESTORED=" not in output:
                        remaining = deadline - time.monotonic()
                        self.assertGreater(remaining, 0, output)
                        ready, _, _ = select.select([master], [], [], remaining)
                        self.assertTrue(ready, output)
                        output += os.read(master, 4096)
                    _, status = os.waitpid(pid, 0)
                    reaped = True
                    self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                    self.assertIn(f"RESULT={result} RESTORED=True".encode(), output)
                    self.assertNotIn(
                        expected.encode() if expected else b"discard", output
                    )
                    if expected:
                        self.assertIn(b"*", output)
                finally:
                    if not reaped:
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
                    os.close(master)

    def test_masked_secret_without_controlling_terminal_uses_getpass(self) -> None:
        with (
            patch("setup.open", side_effect=OSError("no terminal"), create=True),
            patch("setup.getpass", return_value="secret") as getpass,
        ):
            self.assertEqual(setup._masked_secret("Key: "), "secret")
        getpass.assert_called_once_with("Key: ")

    def test_setup_prechecks_installed_install_root_before_logs_or_prompts(
        self,
    ) -> None:
        original = self.env.read_text(encoding="utf-8")
        old_yaml = self.yaml.read_bytes()
        for root in (
            "/",
            "/opt",
            "/hls_llm_stack",
            "/opt/xx",
            "relative/hls_llm_stack",
            "/opt/../hls_llm_stack",
            "",
        ):
            with self.subTest(root=root):
                self.env.write_text(
                    setup._update_environment(original, {"INSTALL_ROOT": root}),
                    encoding="utf-8",
                )
                old_env = self.env.read_bytes()
                with (
                    patch("builtins.input") as prompt,
                    self.assertRaisesRegex(ValueError, "Invalid INSTALL_ROOT"),
                ):
                    setup.run_setup(self.root)
                prompt.assert_not_called()
                self.assertFalse((self.root / "logs").exists())
                self.assertFalse((self.root / "old_configs").exists())
                self.assertEqual(self.env.read_bytes(), old_env)
                self.assertEqual(self.yaml.read_bytes(), old_yaml)

    def test_configure_only_reports_invalid_installed_install_root(self) -> None:
        self.env.write_text(
            setup._update_environment(self.env.read_text(), {"INSTALL_ROOT": "/"}),
            encoding="utf-8",
        )
        (self.root / setup.INSTALL_FORMAT_FILE).write_text(
            setup.INSTALL_FORMAT_VERSION, encoding="ascii"
        )
        error = io.StringIO()
        with (
            patch.object(setup, "_configured_install_root", return_value=self.root),
            patch.object(sys, "argv", ["setup.py", "--configure-only"]),
            patch("builtins.input") as prompt,
            redirect_stderr(error),
        ):
            self.assertEqual(setup.main(), 1)
        self.assertIn("Invalid INSTALL_ROOT", error.getvalue())
        self.assertIn(str(self.env), error.getvalue())
        prompt.assert_not_called()
        self.assertFalse((self.root / "logs").exists())

    def test_configure_only_rejects_mismatched_valid_install_root(self) -> None:
        self.env.write_text(
            setup._update_environment(
                self.env.read_text(), {"INSTALL_ROOT": "/srv/other/hls_llm_stack"}
            )
        )
        (self.root / setup.INSTALL_FORMAT_FILE).write_text(
            setup.INSTALL_FORMAT_VERSION, encoding="ascii"
        )
        old_env = self.env.read_bytes()
        error = io.StringIO()
        with (
            patch.object(setup, "_configured_install_root", return_value=self.root),
            patch.object(sys, "argv", ["setup.py", "--configure-only"]),
            patch("builtins.input") as prompt,
            redirect_stderr(error),
        ):
            self.assertEqual(setup.main(), 1)
        self.assertIn("does not match the located installation", error.getvalue())
        prompt.assert_not_called()
        self.assertFalse((self.root / "logs").exists())
        self.assertEqual(self.env.read_bytes(), old_env)

    def test_setup_rejects_unsafe_stored_model_root_before_prompts(self) -> None:
        original = self.env.read_text()
        link = self.root / "root-link"
        link.symlink_to("/", target_is_directory=True)
        for root in ("/", "/opt/..", str(link), ""):
            with self.subTest(root=root):
                self.env.write_text(
                    setup._update_environment(original, {"MODEL_ROOT": root})
                )
                old_env = self.env.read_bytes()
                with (
                    patch("builtins.input") as prompt,
                    self.assertRaisesRegex(ValueError, "Invalid MODEL_ROOT"),
                ):
                    setup.run_setup(self.root)
                prompt.assert_not_called()
                self.assertFalse((self.root / "logs").exists())
                self.assertEqual(self.env.read_bytes(), old_env)

    def test_model_root_prompt_rejects_root_and_accepts_other_absolute_path(
        self,
    ) -> None:
        output = self.run_wizard(["/", "/opt/..", "/models"] + [""] * 11)
        self.assertEqual(output.count("Invalid value;"), 2)
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["MODEL_ROOT"], "/models")

    def test_defaults_generate_private_secrets_and_decline_remote_code(self) -> None:
        old_env = self.env.read_bytes()
        old_yaml = self.yaml.read_bytes()
        output = self.run_wizard([""] * 12)
        values = setup._read_environment(self.env.read_text(encoding="utf-8"))
        self.assertEqual(values["CADDY_BIND_HOST"], "127.0.0.1")
        self.assertNotEqual(values["LITELLM_MASTER_KEY"], "sk-change-me")
        self.assertNotEqual(values["LITELLM_MASTER_KEY"], values["LOCAL_VLLM_API_KEY"])
        self.assertEqual(self.yaml.read_bytes(), old_yaml)
        self.assertIn(f"Model {QWEN4}: trust_remote_code", output)
        self.assertIn("the model requires true to run", output)
        self.assertIn("*** Assess the risks ***", output)
        self.assertIn("can be overridden", output)
        self.assertIn("updating every caller", output)
        self.assertIn("For access from outside this host", output)
        self.assertIn("ensure the host is reachable over the network", output)
        self.assertIn("Update your callers with the new master key", output)
        self.assertIn(f"Configuration: {self.yaml}", output)
        self.assertIn(f"Environment: {self.env}", output)
        self.assertIn("Model root: /opt/models", output)
        self.assertIn("shared image used by all defined models", output)
        self.assertIn("overridden by model_info.docker_image", output)
        self.assertIn("Caddy uses host networking", output)
        self.assertIn("harinezumigel-llm-stack --check-config", output)
        self.assertNotIn("Restart LiteLLM to apply env changes.", output)
        backups = list((self.root / "old_configs").glob("env_*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), old_env)
        self.assertEqual(self.env.stat().st_mode & 0o777, 0o600)
        log = next((self.root / "logs").glob("setup_*.log"))
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)
        self.assertIn("Setup completed", log.read_text(encoding="utf-8"))
        for secret in (values["LITELLM_MASTER_KEY"], values["LOCAL_VLLM_API_KEY"]):
            self.assertNotIn(secret, output)
            self.assertNotIn(secret, log.read_text(encoding="utf-8"))

    def test_bind_host_prompt_highlights_address_choices(self) -> None:
        original_env = self.env.read_text()
        for no_color in (False, True):
            with self.subTest(no_color=no_color):
                self.env.write_text(original_env)
                output = io.StringIO()
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = "1"
                with (
                    patch(
                        "builtins.input", side_effect=["", "127.0.0.1"] + [""] * 10
                    ) as prompt,
                    patch("setup._docker_image_presence", return_value=(False, None)),
                    patch.object(output, "isatty", return_value=True),
                    patch.dict(os.environ, environment, clear=True),
                    redirect_stdout(output),
                ):
                    setup.run_setup(self.root)
                host_prompt = next(
                    args.args[0]
                    for args in prompt.call_args_list
                    if "External IP of this host" in args.args[0]
                )
                self.assertNotIn("[127.0.0.1]", host_prompt)
                if no_color:
                    self.assertNotIn("\033[", host_prompt)
                else:
                    self.assertIn(
                        "\033[33m127.0.0.1 or External IP of this host\033[0m",
                        host_prompt,
                    )

    def test_bind_host_requires_explicit_valid_ip(self) -> None:
        output = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=["", "", "localhost", "300.1.1.1", "192.0.2.5"] + [""] * 10,
            ) as prompt,
            patch("setup._docker_image_presence", return_value=(False, None)),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        host_prompts = [
            item.args[0]
            for item in prompt.call_args_list
            if "Caddy bind host" in item.args[0]
        ]
        self.assertEqual(len(host_prompts), 4)
        self.assertTrue(all("[" not in item for item in host_prompts))
        self.assertEqual(output.getvalue().count("Invalid value;"), 3)
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["CADDY_BIND_HOST"], "192.0.2.5")

    def test_existing_bind_host_is_not_used_when_entry_is_blank(self) -> None:
        self.env.write_text(
            setup._update_environment(
                self.env.read_text(), {"CADDY_BIND_HOST": "192.0.2.7"}
            )
        )
        output = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=["", "", "2001:db8::1"] + [""] * 10,
            ),
            patch("setup._docker_image_presence", return_value=(False, None)),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        self.assertIn("Invalid value;", output.getvalue())
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["CADDY_BIND_HOST"], "2001:db8::1")

    def test_setup_configures_each_ingress_mode_and_both_ports(self) -> None:
        original_env = self.env.read_text()
        for mode, host, http_enabled, https_enabled in (
            ("https", "2001:db8::1", False, True),
            ("both", "192.0.2.5", True, True),
            ("http", "0.0.0.0", True, False),
        ):
            with self.subTest(mode=mode):
                self.env.write_text(original_env)
                output = self.run_wizard(
                    ["", host, "8080"] + [""] * 12,
                    ingress_answers=[mode, "8443"],
                )
                values = setup._read_environment(self.env.read_text())
                self.assertEqual(values["CADDY_INGRESS_MODE"], mode)
                self.assertEqual(values["CADDY_HTTP_PORT"], "8080")
                self.assertEqual(values["CADDY_HTTPS_PORT"], "8443")
                url_host = {"2001:db8::1": "[2001:db8::1]", "0.0.0.0": "<host-ip>"}.get(host, host)
                self.assertIn(
                    f"HTTP URL: http://{url_host}:8080/v1 ({'enabled' if http_enabled else 'disabled'})",
                    output,
                )
                self.assertIn(
                    f"HTTPS URL: https://{url_host}:8443/v1 ({'enabled' if https_enabled else 'disabled'})",
                    output,
                )
                self.assertEqual("HTTP sends API keys and requests without encryption" in output, http_enabled)
                self.assertIn("Recreate Caddy to apply ingress changes", output)

    def test_setup_reprompts_for_invalid_ingress_and_conflicting_ports(self) -> None:
        output = self.run_wizard(
            ["", "192.0.2.5", "80", "8080"] + [""] * 12,
            ingress_answers=["invalid", "both", "8080", "99999", "8443"],
        )
        self.assertEqual(output.count("Invalid value;"), 4)
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["CADDY_INGRESS_MODE"], "both")
        self.assertEqual(values["CADDY_HTTP_PORT"], "8080")
        self.assertEqual(values["CADDY_HTTPS_PORT"], "8443")

    def test_setup_retains_existing_ingress_choices_by_default(self) -> None:
        self.env.write_text(setup._update_environment(self.env.read_text(), {
            "CADDY_BIND_HOST": "127.0.0.1",
            "CADDY_INGRESS_MODE": "both",
            "CADDY_HTTP_PORT": "8080",
            "CADDY_HTTPS_PORT": "8443",
        }))
        output = self.run_wizard([""] * 12)
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["CADDY_INGRESS_MODE"], "both")
        self.assertEqual(values["CADDY_HTTP_PORT"], "8080")
        self.assertEqual(values["CADDY_HTTPS_PORT"], "8443")
        self.assertIn("HTTP URL: http://127.0.0.1:8080/v1 (enabled)", output)
        self.assertIn("HTTPS URL: https://127.0.0.1:8443/v1 (enabled)", output)

    def test_setup_requires_specific_host_for_https(self) -> None:
        output = io.StringIO()
        answers = iter(["", "0.0.0.0", "", "both", "0.0.0.0", "192.0.2.5", ""] + [""] * 12)
        with (
            patch("builtins.input", side_effect=lambda _prompt: next(answers)),
            patch("setup._docker_image_presence", return_value=(False, None)),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        self.assertIn("HTTPS requires a specific bind IP", output.getvalue())
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["CADDY_BIND_HOST"], "192.0.2.5")
        self.assertEqual(values["CADDY_INGRESS_MODE"], "both")

    def test_image_prompt_shows_pull_commands_for_suggested_and_selected_images(
        self,
    ) -> None:
        image = "registry.example/vllm:custom"
        suggested = setup._read_environment(self.env.read_text())["VLLM_DOCKER_IMAGE"]
        output = self.run_wizard([""] * 3 + [image] + [""] * 5)
        self.assertIn(f"Docker image not found: {suggested}", output)
        self.assertIn(f"Docker image not found: {image}", output)
        self.assertIn(shlex.join(["docker", "pull", suggested]), output)
        self.assertIn(shlex.join(["docker", "pull", image]), output)
        self.assertEqual(
            setup._read_environment(self.env.read_text())["VLLM_DOCKER_IMAGE"], image
        )

    def test_setup_checks_and_reports_qwen4_model_specific_image(self) -> None:
        qwen = next(
            model
            for model in yaml.safe_load(self.yaml.read_text())["model_list"]
            if model["model_name"] == QWEN4
        )
        image = qwen["model_info"]["docker_image"]
        target = Path("/opt/models") / qwen["model_info"]["model_dir"]
        shared = setup._read_environment(self.env.read_text())["VLLM_DOCKER_IMAGE"]
        output = self.run_wizard(
            [""] * 12,
            image_presence=lambda candidate: (candidate == shared, None),
        )
        self.assertIn(f"Docker image found: {shared}", output)
        self.assertIn(
            f"Docker image not found: {image} (model-specific image for {QWEN4})",
            output,
        )
        self.assertIn(
            f"Target directory for model-specific image for {QWEN4}: {target}", output
        )
        self.assertIn(
            f"{shlex.join(['docker', 'pull', image])}  # target directory: {target}",
            output,
        )

    def test_model_image_target_and_pull_command_are_violet_on_tty(self) -> None:
        image = "docker.io/vllm/vllm-openai:qwen4"
        target = Path("/opt/models/Qwen4-35B-A3B-FP8")
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            redirect_stdout(output),
            patch("setup._docker_image_presence", return_value=(False, None)),
        ):
            with patch.object(sys.stdout, "isatty", return_value=True):
                setup._report_docker_image(
                    image,
                    [("model-specific image for qwen4", target)],
                )
        self.assertIn(
            f"\033[38;5;141mTarget directory for model-specific image for qwen4: {target}\033[0m",
            output.getvalue(),
        )
        self.assertIn(
            f"\033[38;5;141mDownload command: docker pull {image}  "
            f"# target directory: {target}\033[0m",
            output.getvalue(),
        )

    def test_docker_image_presence_uses_local_image_inspection(self) -> None:
        image = "docker.io/vllm/vllm-openai:qwen4@sha256:" + "a" * 64
        command = ["docker", "image", "inspect", "--format={{.Id}}", image]
        with patch(
            "setup.subprocess.run",
            return_value=subprocess.CompletedProcess(command, 0, "sha256:abc", ""),
        ) as run:
            self.assertEqual(setup._docker_image_presence(image), (True, None))
        run.assert_called_once_with(
            command, capture_output=True, text=True, check=False
        )

        with patch(
            "setup.subprocess.run",
            return_value=subprocess.CompletedProcess(
                command, 1, "", f"Error response from daemon: No such image: {image}"
            ),
        ) as run:
            self.assertEqual(setup._docker_image_presence(image), (False, None))
        run.assert_called_once_with(
            command, capture_output=True, text=True, check=False
        )

    def test_setup_keeps_requirement_setting_by_default(self) -> None:
        original = self.yaml.read_text(encoding="utf-8")
        output = self.run_wizard([""] * 12)
        changed = self.yaml.read_text(encoding="utf-8")
        findings = setup._required_model_settings(changed)
        self.assertEqual(
            [(item["model"], item["setting"], item["configured"]) for item in findings],
            [(QWEN4, "trust_remote_code", False)],
        )
        self.assertIn(f"Model {QWEN4}: trust_remote_code", output)
        self.assertIn("Review the model code and dependencies", output)
        self.assertIn("not an exhaustive safety audit", output)
        self.assertEqual(changed, original)
        self.assertIn("# Qwen4 requires this for the supplied checkpoint.", changed)
        self.assertFalse(list((self.root / "old_configs").glob("config.yaml_*.bak")))

    def test_requirement_status_is_brown_on_tty(self) -> None:
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            patch.object(output, "isatty", return_value=True),
            patch("builtins.input", side_effect=["", "127.0.0.1"] + [""] * 10),
            patch("setup._docker_image_presence", return_value=(False, None)),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        self.assertIn(
            "\033[38;5;130mConfigured value: false; "
            "the model requires true to run.\033[0m",
            output.getvalue(),
        )

    def test_setup_can_enable_and_disable_remote_code_with_backups(self) -> None:
        original = self.yaml.read_text(encoding="utf-8")
        node = setup._setting_node(original, QWEN4, "trust_remote_code")
        for choice, enabled in (("2", True), ("3", False)):
            with self.subTest(choice=choice):
                before = self.yaml.read_bytes()
                preceding_prompts = 8 if enabled else 10
                self.run_wizard([""] * preceding_prompts + ["invalid", choice])
                updated = self.yaml.read_text(encoding="utf-8")
                qwen = next(
                    model
                    for model in yaml.safe_load(updated)["model_list"]
                    if model["model_name"] == QWEN4
                )
                self.assertIs(qwen["model_info"]["trust_remote_code"], enabled)
                self.assertEqual(
                    updated,
                    original[: node.start_mark.index]
                    + str(enabled).lower()
                    + original[node.end_mark.index :],
                )
                backups = (self.root / "old_configs").glob("config.yaml_*.bak")
                self.assertTrue(
                    any(backup.read_bytes() == before for backup in backups)
                )

    def test_setup_can_enable_remote_code_when_setting_is_missing(self) -> None:
        original = self.yaml.read_text(encoding="utf-8")
        self.yaml.write_text(
            original.replace("      trust_remote_code: false\n", ""),
            encoding="utf-8",
        )
        self.run_wizard([""] * 8 + ["2"])
        qwen = next(
            model
            for model in yaml.safe_load(self.yaml.read_text())["model_list"]
            if model["model_name"] == QWEN4
        )
        self.assertIs(qwen["model_info"]["trust_remote_code"], True)
        self.assertIs(
            qwen["model_info"]["required_settings"]["trust_remote_code"]["value"], True
        )

    def test_existing_settings_and_explicit_opt_in_are_preserved(self) -> None:
        text = self.env.read_text(encoding="utf-8")
        text = setup._update_environment(
            text,
            {
                "CADDY_BIND_HOST": "127.0.0.1",
                "LITELLM_MASTER_KEY": "sk-existing-master",
                "LOCAL_VLLM_API_KEY": "sk-existing-backend",
            },
        )
        self.env.write_text(text, encoding="utf-8")
        original = self.yaml.read_text(encoding="utf-8")
        original = original.replace(
            "trust_remote_code: false", "trust_remote_code: true"
        )
        self.yaml.write_text(original, encoding="utf-8")
        self.run_wizard([""] * 14)
        self.assertEqual(self.env.read_text(encoding="utf-8"), text)
        self.assertEqual(self.yaml.read_text(encoding="utf-8"), original)
        self.assertFalse((self.root / "old_configs").exists())

    def test_existing_remote_code_opt_in_is_not_changed(self) -> None:
        original = self.yaml.read_text(encoding="utf-8")
        self.yaml.write_text(
            original.replace("trust_remote_code: false", "trust_remote_code: true"),
            encoding="utf-8",
        )
        output = self.run_wizard([""] * 12)
        self.assertIn("Configured value: true; the model requires true", output)
        model = next(
            item
            for item in yaml.safe_load(self.yaml.read_text())["model_list"]
            if item["model_name"] == QWEN4
        )
        self.assertTrue(model["model_info"]["trust_remote_code"])

    def test_model_root_updates_volume_and_missing_qwen_setting(self) -> None:
        original = self.yaml.read_text(encoding="utf-8")
        node = setup._setting_node(original, QWEN4, "trust_remote_code")
        start = original.rfind("\n", 0, node.start_mark.index) + 1
        end = original.find("\n", node.end_mark.index) + 1
        self.yaml.write_text(original[:start] + original[end:], encoding="utf-8")
        self.run_wizard(["/srv/models"] + [""] * 11)
        values = setup._read_environment(self.env.read_text(encoding="utf-8"))
        self.assertEqual(values["MODEL_ROOT"], "/srv/models")
        self.assertEqual(values["VLLM_MODEL_VOLUME"], "/srv/models:/models")
        updated = yaml.safe_load(self.yaml.read_text(encoding="utf-8"))
        qwen = next(
            model for model in updated["model_list"] if model["model_name"] == QWEN4
        )
        self.assertNotIn("trust_remote_code", qwen["model_info"])

    def test_model_volume_explains_mount_and_preserves_read_only_mode(self) -> None:
        env = self.env.read_text(encoding="utf-8")
        values = setup._read_environment(env)
        volume = f'{values["MODEL_ROOT"]}:/models:ro'
        self.env.write_text(
            setup._update_environment(env, {"VLLM_MODEL_VOLUME": volume}),
            encoding="utf-8",
        )
        output = self.run_wizard(["/srv/models"] + [""] * 11)
        self.assertIn("mounts that directory at /models inside each container", output)
        self.assertIn(":ro makes it read-only", output)
        self.assertEqual(
            setup._read_environment(self.env.read_text())["VLLM_MODEL_VOLUME"],
            "/srv/models:/models:ro",
        )

    def test_setup_uses_colors_only_on_supported_terminals(self) -> None:
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=["", "127.0.0.1"] + [""] * 10),
            patch.object(output, "isatty", return_value=True),
            patch.dict(os.environ, {"TERM": "xterm"}, clear=True),
            redirect_stdout(output),
        ):
            setup.run_setup(self.root)
        self.assertIn("\033[36m", output.getvalue())
        self.assertIn("\033[33m", output.getvalue())

    def test_equal_keys_are_allowed_with_warning(self) -> None:
        text = setup._update_environment(
            self.env.read_text(encoding="utf-8"),
            {
                "LITELLM_MASTER_KEY": "sk-same-key",
                "LOCAL_VLLM_API_KEY": "sk-same-key",
            },
        )
        self.env.write_text(text, encoding="utf-8")
        output = self.run_wizard(
            [""] * 6 + ["no", "no", "no", "no", ""],
            secrets=["sk-same-key", "sk-same-key"],
        )
        self.assertIn("LITELLM_MASTER_KEY and LOCAL_VLLM_API_KEY", output)
        self.assertIn("Using separate secrets is recommended", output)
        values = setup._read_environment(self.env.read_text(encoding="utf-8"))
        self.assertEqual(values["LITELLM_MASTER_KEY"], "sk-same-key")
        self.assertEqual(values["LOCAL_VLLM_API_KEY"], "sk-same-key")

    def test_required_settings_default_to_keep_for_each_model(self) -> None:
        self.yaml.write_text(
            "model_list:\n"
            "  - model_name: alpha\n"
            "    model_info:\n"
            "      trust_remote_code: false\n"
            "      required_settings:\n"
            "        trust_remote_code:\n"
            "          value: true\n"
            "  - model_name: beta\n"
            "    model_info:\n"
            "      mode: inference\n"
            "      required_settings:\n"
            "        trust_remote_code:\n"
            "          value: true\n",
            encoding="utf-8",
        )
        original = self.yaml.read_bytes()
        output = self.run_wizard([""] * 13)
        self.assertIn("Model alpha: trust_remote_code", output)
        self.assertIn("Model beta: trust_remote_code", output)
        self.assertEqual(output.count("Review the model code and dependencies"), 2)
        self.assertEqual(output.count("*** Assess the risks ***"), 2)
        updated = yaml.safe_load(self.yaml.read_text(encoding="utf-8"))
        models = {
            model["model_name"]: model["model_info"] for model in updated["model_list"]
        }
        self.assertIs(models["alpha"]["trust_remote_code"], False)
        self.assertNotIn("trust_remote_code", models["beta"])
        self.assertEqual(self.yaml.read_bytes(), original)

    def test_custom_master_key_entry_keeps_callers_unchanged(self) -> None:
        output = self.run_wizard(
            [""] * 6 + ["no"] + [""] * 2, secrets=["sk-custom-master"]
        )
        values = setup._read_environment(self.env.read_text(encoding="utf-8"))
        self.assertEqual(values["LITELLM_MASTER_KEY"], "sk-custom-master")
        self.assertNotEqual(values["LOCAL_VLLM_API_KEY"], "sk-change-me")
        self.assertNotIn("Update your callers with the new master key", output)
        self.assertNotIn("sk-custom-master", output)

    def test_blank_existing_keys_are_accepted_with_warnings(self) -> None:
        env = setup._update_environment(
            self.env.read_text(),
            {
                "LITELLM_MASTER_KEY": "sk-existing-master",
                "LOCAL_VLLM_API_KEY": "sk-existing-backend",
            },
        )
        self.env.write_text(env)
        output = self.run_wizard(
            [""] * 6 + ["no", "no", "no", "no", ""], secrets=["", ""]
        )
        self.assertIn("WARNING: LITELLM_MASTER_KEY is blank", output)
        self.assertIn("WARNING: LOCAL_VLLM_API_KEY is blank", output)
        values = setup._read_environment(self.env.read_text())
        self.assertEqual(values["LITELLM_MASTER_KEY"], "")
        self.assertEqual(values["LOCAL_VLLM_API_KEY"], "")

    def test_blank_placeholder_key_is_accepted_with_warning(self) -> None:
        output = self.run_wizard(
            [""] * 6 + ["no"] + [""] * 2,
            secrets=[""],
        )
        self.assertIn("WARNING: LITELLM_MASTER_KEY is blank", output)
        self.assertEqual(
            setup._read_environment(self.env.read_text())["LITELLM_MASTER_KEY"],
            "",
        )

    def test_declined_placeholder_or_interruption_does_not_change_config(self) -> None:
        for answers, secret_answers in (
            (["", "127.0.0.1"] + [""] * 4 + ["no"], [""]),
            (["", "127.0.0.1", ""], []),
        ):
            with self.subTest(answers=answers):
                old_env = self.env.read_bytes()
                old_yaml = self.yaml.read_bytes()
                output = io.StringIO()
                with (
                    patch("builtins.input", side_effect=answers),
                    patch("setup._masked_secret", side_effect=secret_answers),
                    redirect_stdout(output),
                    self.assertRaises((ValueError, StopIteration)),
                ):
                    setup.run_setup(self.root)
                self.assertEqual(self.env.read_bytes(), old_env)
                self.assertEqual(self.yaml.read_bytes(), old_yaml)
                self.assertFalse((self.root / "old_configs").exists())

    def test_duplicate_env_setting_is_rejected(self) -> None:
        text = self.env.read_text(encoding="utf-8") + "\nMODEL_ROOT=/other\n"
        with self.assertRaisesRegex(ValueError, "Duplicate MODEL_ROOT"):
            setup._read_environment(text)


class TestInstaller(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.install = self.root / "hls_llm_stack"
        self.install.mkdir()
        self.home = self.root / "home"
        self.log = io.StringIO()
        self.installer = setup.Installer(PROJECT, self.install, self.home, self.log)

    def test_socket_notice_includes_full_config_check_command(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            setup._print_socket_migration_notice()
        self.assertIn("harinezumigel-llm-stack --check-config", output.getvalue())

    def test_shortcut_rejects_legacy_or_tcp_installations_before_writes(self) -> None:
        marker = self.install / setup.INSTALL_FORMAT_FILE
        config = self.install / "config"
        config.mkdir()
        env = config / "env"
        models = config / "config.yaml"
        for version, env_text, yaml_text in (
            (None, "MODEL_ROOT=/models\n", "model_list: []\n"),
            ("1", "MODEL_ROOT=/models\n", "model_list: []\n"),
            ("3", "MODEL_ROOT=/models\n", "model_list: []\n"),
            ("2", "VLLM_HOST=localhost\n", "model_list: []\n"),
            ("2", "LITELLM_BIN=/old/litellm\n", "model_list: []\n"),
            ("2", "MODEL_ROOT=/models\n",
             "model_list:\n- litellm_params:\n    api_base: http://localhost:8000\n"),
        ):
            with self.subTest(version=version, env=env_text, models=yaml_text):
                if marker.exists():
                    marker.unlink()
                if version is not None:
                    marker.write_text(version)
                env.write_text(env_text)
                models.write_text(yaml_text)
                before = {p.relative_to(self.install): p.read_bytes()
                          for p in self.install.rglob("*") if p.is_file()}
                with self.assertRaises(ValueError):
                    fix_settings.copy_deployment(PROJECT, self.install)
                after = {p.relative_to(self.install): p.read_bytes()
                         for p in self.install.rglob("*") if p.is_file()}
                self.assertEqual(before, after)
                self.assertFalse((self.install / "old_configs").exists())

    def test_legacy_install_reaches_installer_for_confirmation(self) -> None:
        (self.install / setup.INSTALL_FORMAT_FILE).write_text("1")
        with (
            patch("setup.os.geteuid", return_value=1000),
            patch.object(setup, "_configured_install_root", return_value=self.install),
            patch("builtins.input", return_value=""),
            patch.object(setup, "install_log") as log,
            patch.object(setup, "Installer") as installer,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(setup._install_main(), 0)
        log.assert_called_once()
        installer.return_value.run.assert_called_once()
        self.assertEqual(
            (self.install / setup.INSTALL_FORMAT_FILE).read_text(), "1"
        )

    def test_confirmed_legacy_reinstall_validates_new_configuration(self) -> None:
        config = self.install / "config"
        config.mkdir()
        old_env = "LITELLM_BIN=/old/litellm\n"
        old_yaml = (
            "model_list:\n- litellm_params:\n"
            "    api_base: http://localhost:8000\n"
        )
        (config / "env").write_text(old_env)
        (config / "config.yaml").write_text(old_yaml)
        (self.install / setup.INSTALL_FORMAT_FILE).write_text("1")
        with (
            patch("builtins.input", return_value="DELETE"),
            patch.object(self.installer, "validate_sources"),
            patch.object(self.installer, "check_prerequisites"),
            patch.object(self.installer, "install_launcher_pyyaml"),
            patch.object(self.installer, "install_launcher"),
            patch.object(self.installer, "update_install_root"),
            patch.object(self.installer, "run_wizard") as wizard,
            patch.object(self.installer, "report"),
            patch.object(
                setup, "validate_installation_format",
                wraps=setup.validate_installation_format,
            ) as validate,
        ):
            self.installer.run()
        validate.assert_called_once_with(self.install, allow_empty=False)
        wizard.assert_called_once()
        self.assertEqual(self.installer.backups[config / "env"].read_text(), old_env)
        self.assertEqual(
            self.installer.backups[config / "config.yaml"].read_text(), old_yaml
        )

    def test_installer_and_shortcut_validate_socket_path_boundary(self) -> None:
        valid = Path("/" + "a" * 38 + "/hls_llm_stack")
        too_long = Path("/" + "a" * 39 + "/hls_llm_stack")
        for validate in (setup._validate_install_root, fix_settings._validate_install_root):
            with self.subTest(validate=validate.__module__):
                validate(valid)
                with self.assertRaisesRegex(ValueError, "107 bytes"):
                    validate(too_long)
                with self.assertRaisesRegex(ValueError, "comma"):
                    validate(Path("/tmp/invalid,name/hls_llm_stack"))

    def test_invalid_socket_root_is_rejected_before_installer_or_shortcut_writes(self) -> None:
        invalid = Path("/" + "a" * 39 + "/hls_llm_stack")
        installer = setup.Installer(PROJECT, invalid, self.home, self.log)
        with (
            patch.object(installer, "create_install_dir") as create,
            self.assertRaisesRegex(ValueError, "107 bytes"),
        ):
            installer.run()
        create.assert_not_called()
        with self.assertRaisesRegex(ValueError, "107 bytes"):
            fix_settings.copy_deployment(PROJECT, invalid)

    def test_docker_check_failure_suggests_permission_and_diagnostics(self) -> None:
        failure = subprocess.CalledProcessError(
            1, ["docker", "info"], stderr="permission denied"
        )
        with (
            patch("setup.shutil.which", return_value="/usr/bin/docker"),
            patch("setup._run", side_effect=failure) as run,
            self.assertRaises(setup.InstallError) as raised,
        ):
            self.installer.check_prerequisites()
        run.assert_called_once_with(["docker", "info"], capture=True)
        self.assertIn("permission", str(raised.exception))
        self.assertIn("docker info", str(raised.exception))
        self.assertIs(raised.exception.__cause__, failure)

    def test_setup_errors_show_recovery_commands(self) -> None:
        for args in (["setup.py"], ["setup.py", "--configure-only"]):
            with self.subTest(args=args):
                error = io.StringIO()
                with (
                    patch.object(sys, "argv", args),
                    patch.object(setup, "_install_main", return_value=1),
                    patch.object(
                        setup, "_configured_install_root", return_value=Path("/")
                    ),
                    redirect_stderr(error),
                ):
                    self.assertEqual(setup.main(), 1)
                self.assertIn("python3 setup.py", error.getvalue())
                self.assertIn("To recover if the error persists", error.getvalue())
                self.assertIn(
                    "git clone https://github.com/HarinezumIgel/"
                    "harinezumigel-llm-stack.git",
                    error.getvalue(),
                )
                self.assertIn("after confirmation", error.getvalue())

    def test_successful_setup_does_not_show_recovery_commands(self) -> None:
        error = io.StringIO()
        with (
            patch.object(sys, "argv", ["setup.py"]),
            patch.object(setup, "_install_main", return_value=0),
            redirect_stderr(error),
        ):
            self.assertEqual(setup.main(), 0)
        self.assertNotIn("git clone", error.getvalue())

    def test_invalid_parameters_do_not_show_recovery_commands(self) -> None:
        error = io.StringIO()
        with (
            patch.object(sys, "argv", ["setup.py", "--invalid"]),
            redirect_stderr(error),
        ):
            self.assertEqual(setup.main(), 2)
        self.assertIn("Usage: python3 setup.py", error.getvalue())
        self.assertNotIn("To recover", error.getvalue())
        self.assertNotIn("git clone", error.getvalue())

    def test_recovery_commands_use_stderr_terminal_colors(self) -> None:
        for no_color in (False, True):
            with self.subTest(no_color=no_color):
                error = io.StringIO()
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = "1"
                with (
                    patch.object(sys, "argv", ["setup.py"]),
                    patch.object(setup, "_install_main", return_value=1),
                    patch.object(error, "isatty", return_value=True),
                    patch.dict(os.environ, environment, clear=True),
                    redirect_stderr(error),
                ):
                    self.assertEqual(setup.main(), 1)
                self.assertEqual(
                    error.getvalue().count("\033[32m"), 0 if no_color else 3
                )
                if not no_color:
                    self.assertIn("\033[32mpython3 setup.py\033[0m", error.getvalue())
                    self.assertIn("\033[32mgit clone ", error.getvalue())
                    self.assertIn('\033[32mcd "$HOME/', error.getvalue())
                self.assertIn("Reinstallation replaces", error.getvalue())

    def test_installation_prompt_validates_before_logs_and_uses_selected_root(self):
        selected = self.root / "services" / "hls_llm_stack"
        old_installation = self.root / "litellm"
        old_installation.mkdir()
        sentinel = old_installation / "keep"
        sentinel.write_text("unchanged")
        symlink = self.root / "linked" / "hls_llm_stack"
        symlink.parent.mkdir()
        symlink.symlink_to(self.install, target_is_directory=True)
        unsafe = [
            "/",
            "/opt",
            "/opt/litellm",
            "/opt/xx",
            "relative/hls_llm_stack",
            "/opt/../hls_llm_stack",
            str(symlink),
        ]
        output = io.StringIO()
        with (
            patch("setup.os.geteuid", return_value=1000),
            patch("builtins.input", side_effect=unsafe + [str(selected)]),
            patch("setup.install_log") as log,
            patch("setup.Installer") as installer,
            redirect_stdout(output),
        ):
            self.assertEqual(setup._install_main(), 0)
        log.assert_called_once_with(PROJECT, selected)
        installer.assert_called_once_with(
            PROJECT, selected, Path.home(), log.return_value.__enter__.return_value
        )
        installer.return_value.run.assert_called_once()
        installer.return_value.offer_config_views.assert_called_once()
        self.assertEqual(output.getvalue().count("Invalid value;"), len(unsafe))
        self.assertIn(f"Installation destination: {selected}", output.getvalue())
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertFalse(selected.exists())

    def test_installation_prompt_accepts_example_default_and_aborts_before_logs(self):
        for answer in ("", EOFError()):
            with self.subTest(answer=answer):
                with (
                    patch("setup.os.geteuid", return_value=1000),
                    patch("builtins.input", side_effect=[answer]),
                    patch("setup.validate_installation_format"),
                    patch("setup.install_log") as log,
                    patch("setup.Installer"),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    status = setup._install_main()
                if isinstance(answer, EOFError):
                    self.assertEqual(status, 1)
                    log.assert_not_called()
                else:
                    self.assertEqual(status, 0)
                    self.assertEqual(
                        log.call_args.args,
                        (PROJECT, Path("/opt/hls_llm_stack")),
                    )

    def test_configure_only_validates_installation_root_without_prompt(self):
        for root in ("/", "/opt", "/opt/litellm", "/opt/xx", "relative/hls_llm_stack"):
            with self.subTest(root=root):
                with (
                    patch.object(
                        setup, "_configured_install_root", return_value=Path(root)
                    ),
                    patch.object(sys, "argv", ["setup.py", "--configure-only"]),
                    patch("builtins.input") as prompt,
                    patch("setup.run_setup") as wizard,
                    redirect_stderr(io.StringIO()) as error,
                ):
                    self.assertEqual(setup.main(), 1)
                self.assertIn("Cannot determine installation root", error.getvalue())
                prompt.assert_not_called()
                wizard.assert_not_called()

    def test_selected_installation_root_is_written_to_env(self):
        self.installer.config.mkdir()
        env = self.installer.config / "env"
        original = (
            "export INSTALL_ROOT=/opt/hls_llm_stack\n"
            "LOCAL_VLLM_API_KEY=keep-key\n"
        )
        env.write_text(original)
        self.installer.update_install_root()
        values = setup._read_environment(env.read_text(), keys=("INSTALL_ROOT",))
        self.assertEqual(values["INSTALL_ROOT"], str(self.install))
        self.assertIn("LOCAL_VLLM_API_KEY=keep-key", env.read_text())
        self.assertEqual(self.installer.backups[env].read_text(), original)

    def test_create_install_dir_uses_terminal_sudo_prompt(self) -> None:
        missing = self.root / "new-install" / "hls_llm_stack"
        installer = setup.Installer(PROJECT, missing, self.home, self.log)
        with (
            patch.object(installer, "ask", return_value=True),
            patch("setup._run") as run,
        ):
            installer.create_install_dir()
        self.assertEqual(
            run.call_args_list,
            [
                call(["sudo", "mkdir", "-p", str(missing)]),
                call(["sudo", "chown", f"{os.getuid()}:{os.getgid()}", str(missing)]),
            ],
        )

    def test_install_launcher_pyyaml_uses_terminal_sudo_prompt(self) -> None:
        for manager, commands in (
            (
                "apt",
                [["apt", "update", "-qq"], ["apt", "install", "-y", "python3-yaml"]],
            ),
            ("dnf", [["dnf", "install", "-y", "python3-pyyaml"]]),
        ):
            with self.subTest(manager=manager):
                with (
                    patch(
                        "setup._run",
                        side_effect=[subprocess.CalledProcessError(1, ["python"])]
                        + [""] * (len(commands) + 1),
                    ) as run,
                    patch(
                        "setup.shutil.which", side_effect=lambda name: name == manager
                    ),
                ):
                    self.installer.install_launcher_pyyaml()
                self.assertEqual(
                    run.call_args_list[1:-1],
                    [call(["sudo", *command]) for command in commands],
                )

    def test_shallow_or_traversing_installation_paths_are_rejected(self) -> None:
        for path in (
            Path("/"),
            Path("/opt"),
            Path("/opt/../etc"),
            Path("relative/path"),
        ):
            with self.subTest(path=path):
                installer = setup.Installer(PROJECT, path, self.home, self.log)
                with patch.object(installer, "ask") as ask:
                    with self.assertRaisesRegex(
                        setup.InstallationPathError, "directory"
                    ):
                        installer.create_install_dir()
                ask.assert_not_called()
                with self.assertRaises(setup.InstallationPathError):
                    installer.remove_existing_installation()

    def test_installation_symlink_resolving_to_shallow_path_is_rejected(self) -> None:
        link = self.root / "shallow-link"
        link.symlink_to("/opt", target_is_directory=True)
        with self.assertRaisesRegex(setup.InstallationPathError, "unsafe path"):
            setup.validate_install_dir(link)

    def test_installation_root_must_end_in_hls_llm_stack(self) -> None:
        setup.validate_install_dir(Path("/opt/harinezumi/hls_llm_stack"))
        with self.assertRaisesRegex(
            setup.InstallationPathError, "must end with 'hls_llm_stack'"
        ):
            setup.validate_install_dir(Path("/opt/harinezumi"))


    def test_configured_install_root_must_end_in_hls_llm_stack(self) -> None:
        repository = self.root / "repository"
        config = repository / "config"
        config.mkdir(parents=True)
        example = config / "env.example"
        example.write_text("INSTALL_ROOT=/srv/services/hls_llm_stack\n")
        self.assertEqual(
            setup._configured_install_root(repository),
            Path("/srv/services/hls_llm_stack"),
        )

        for root in (
            "/",
            "/opt",
            "/hls_llm_stack",
            "relative/hls_llm_stack",
            "/opt/../hls_llm_stack",
            "/opt/xx",
            "/srv/services/llm-stack",
        ):
            with self.subTest(root=root):
                example.write_text(f"INSTALL_ROOT={root}\n")
                with self.assertRaises(setup.InstallationPathError):
                    setup._configured_install_root(repository)

    def test_configured_install_root_checks_resolved_path(self) -> None:
        repository = self.root / "repository"
        config = repository / "config"
        config.mkdir(parents=True)
        example = config / "env.example"
        link = repository / "hls_llm_stack"
        for target in (Path("/"), Path("/opt"), self.root / "other"):
            with self.subTest(target=target):
                link.symlink_to(target, target_is_directory=True)
                try:
                    example.write_text(f"INSTALL_ROOT={link}\n")
                    with self.assertRaises(setup.InstallationPathError):
                        setup._configured_install_root(repository)
                finally:
                    link.unlink()

    def test_missing_checkout_examples_fail_before_installation_changes(self) -> None:
        repository = self.root / "incomplete-checkout"
        repository.mkdir()
        error = io.StringIO()
        with (
            patch.object(setup, "REPOSITORY", repository),
            patch("setup.os.geteuid", return_value=1000),
            patch("builtins.input") as prompt,
            patch("setup.install_log") as log,
            redirect_stderr(error),
        ):
            self.assertEqual(setup._install_main(), 1)
        self.assertIn("complete repository checkout", error.getvalue())
        prompt.assert_not_called()
        log.assert_not_called()

    def test_fix_settings_uses_install_root_and_rejects_other_names(self) -> None:
        install_root = self.root / "hls_llm_stack"
        with patch.dict(os.environ, {"INSTALL_ROOT": str(install_root)}):
            self.assertEqual(fix_settings._install_root(), install_root)
        with patch.dict(os.environ, {"INSTALL_ROOT": "/srv/services/llm-stack"}):
            with self.assertRaisesRegex(
                setup.InstallationPathError, "must end with 'hls_llm_stack'"
            ):
                fix_settings._install_root()


    def test_configure_only_reports_missing_installation_before_running_wizard(
        self,
    ) -> None:
        missing = self.root / "missing" / "hls_llm_stack"
        error = io.StringIO()
        with (
            patch.object(setup, "_configured_install_root", return_value=missing),
            patch.object(sys, "argv", ["setup.py", "--configure-only"]),
            patch.object(setup, "run_setup") as wizard,
            redirect_stderr(error),
        ):
            status = setup.main()
        self.assertEqual(status, 1)
        self.assertIn(f"{missing} does not exist", error.getvalue())
        self.assertIn("Run ./setup.py without --configure-only", error.getvalue())
        wizard.assert_not_called()
        self.assertFalse(missing.exists())

    def test_configure_only_reports_permission_errors_without_claiming_missing(
        self,
    ) -> None:
        error = io.StringIO()
        with (
            patch.object(setup, "_configured_install_root", return_value=self.install),
            patch.object(sys, "argv", ["setup.py", "--configure-only"]),
            patch.object(Path, "stat", side_effect=PermissionError("access denied")),
            redirect_stderr(error),
        ):
            status = setup.main()
        self.assertEqual(status, 1)
        self.assertIn("Cannot inspect", error.getvalue())
        self.assertIn("access denied", error.getvalue())
        self.assertNotIn("does not exist", error.getvalue())

    def test_configure_only_refuses_missing_or_outdated_installation_format(
        self,
    ) -> None:
        marker = self.install / setup.INSTALL_FORMAT_FILE
        for value in (None, "0", "1", "future"):
            with self.subTest(value=value):
                if value is not None:
                    marker.write_text(value)
                error = io.StringIO()
                with (
                    patch.object(
                        setup, "_configured_install_root", return_value=self.install
                    ),
                    patch.object(sys, "argv", ["setup.py", "--configure-only"]),
                    patch.object(setup, "run_setup") as wizard,
                    redirect_stderr(error),
                ):
                    status = setup.main()
                self.assertEqual(status, 1)
                self.assertIn("old or incomplete installation", error.getvalue())
                self.assertIn("no migration was performed", error.getvalue())
                wizard.assert_not_called()

    def test_configure_only_allows_current_installation(self) -> None:
        self.installer.write_install_format()
        with (
            patch.object(setup, "_configured_install_root", return_value=self.install),
            patch.object(sys, "argv", ["setup.py", "--configure-only"]),
            patch.object(setup, "run_setup") as wizard,
        ):
            self.assertEqual(setup.main(), 0)
        wizard.assert_called_once_with(self.install)

    def test_configure_only_uses_explicit_root_instead_of_checkout_default(
        self,
    ) -> None:
        self.installer.write_install_format()
        with (
            patch.object(setup, "_configured_install_root") as default_root,
            patch.object(
                sys,
                "argv",
                [
                    "setup.py",
                    "--configure-only",
                    "--install-root",
                    str(self.install),
                ],
            ),
            patch.object(setup, "run_setup") as wizard,
        ):
            self.assertEqual(setup.main(), 0)
        default_root.assert_not_called()
        wizard.assert_called_once_with(self.install)

    def test_configure_only_rejects_unsafe_explicit_root(self) -> None:
        with (
            patch.object(
                sys, "argv", ["setup.py", "--configure-only", "--install-root", "/"]
            ),
            patch.object(setup, "run_setup") as wizard,
            redirect_stderr(io.StringIO()) as error,
        ):
            self.assertEqual(setup.main(), 1)
        self.assertIn("Cannot determine installation root", error.getvalue())
        wizard.assert_not_called()

    def test_old_installations_cannot_be_reused_if_cleanup_is_declined(self) -> None:
        marker = self.install / setup.INSTALL_FORMAT_FILE
        data = self.install / "keep"
        data.touch()
        for value in (None, "0"):
            with self.subTest(value=value):
                if value is not None:
                    marker.write_text(value)
                with patch("builtins.input", return_value="no") as confirmation:
                    with self.assertRaisesRegex(setup.InstallError, "unchanged"):
                        self.installer.create_install_dir()
                confirmation.assert_called_once()
                self.assertTrue(data.exists())
                self.assertEqual(marker.exists(), value is not None)

    def test_confirmed_legacy_cleanup_preserves_logs(self) -> None:
        config = self.install / "config"
        config.mkdir()
        (config / "old").touch()
        logs = self.install / "logs"
        logs.mkdir()
        (logs / "keep").touch()
        with (
            patch.object(self.installer, "ask", return_value=True),
            patch("builtins.input", return_value="DELETE"),
        ):
            self.installer.create_install_dir()
        self.assertFalse(config.exists())
        self.assertTrue((logs / "keep").exists())
        self.assertFalse((self.install / setup.INSTALL_FORMAT_FILE).exists())

    def test_failed_launcher_install_does_not_mark_installation_current(self) -> None:
        with (
            patch.object(self.installer, "validate_sources"),
            patch.object(self.installer, "check_prerequisites"),
            patch.object(self.installer, "install_launcher_pyyaml"),
            patch.object(self.installer, "create_install_dir"),
            patch.object(self.installer, "configure_files"),
            patch.object(
                self.installer, "install_launcher", side_effect=setup.InstallError("failed")
            ),
            self.assertRaisesRegex(setup.InstallError, "failed"),
        ):
            self.installer.run()
        self.assertFalse(setup._is_current_installation(self.install))

    def test_format_marker_is_written_after_launcher_install_before_wizard(self) -> None:
        with (
            patch.object(self.installer, "validate_sources"),
            patch.object(self.installer, "check_prerequisites"),
            patch.object(self.installer, "install_launcher_pyyaml"),
            patch.object(self.installer, "create_install_dir"),
            patch.object(self.installer, "configure_files"),
            patch.object(self.installer, "install_launcher"),
            patch.object(self.installer, "update_install_root"),
            patch.object(
                self.installer,
                "run_wizard",
                side_effect=lambda: self.assertTrue(
                    setup._is_current_installation(self.install)
                ),
            ) as wizard,
            patch.object(self.installer, "report"),
        ):
            self.installer.run()
        wizard.assert_called_once()

    def test_symlinked_installation_marker_is_removed_without_following_it(
        self,
    ) -> None:
        marker = self.install / setup.INSTALL_FORMAT_FILE
        outside = self.root / "keep"
        outside.write_text("unchanged")
        marker.symlink_to(outside)
        with patch("builtins.input", return_value="DELETE"):
            self.installer.create_install_dir()
        self.assertFalse(marker.is_symlink())
        self.assertEqual(outside.read_text(), "unchanged")

    def test_clean_install_requires_confirmation_and_preserves_logs(self) -> None:
        self.installer.write_install_format()
        for directory in (
            "config",
            "venv",
            "old_configs",
            "logs",
            "install_logs",
        ):
            path = self.install / directory
            path.mkdir()
            (path / "data").write_text(directory)
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "keep").touch()
        (self.install / "external-link").symlink_to(outside, target_is_directory=True)

        with patch("builtins.input", return_value="no"):
            with self.assertRaisesRegex(setup.InstallError, "unchanged"):
                self.installer.create_install_dir()
        self.assertTrue((self.install / "config/data").exists())

        with (
            patch.object(self.installer, "ask", return_value=True),
            patch("builtins.input", return_value="DELETE") as confirm,
        ):
            self.installer.create_install_dir()
        confirm.assert_called_once_with(
            f"Type DELETE to back up configuration and reinstall {self.install}: "
        )
        self.assertEqual(
            {path.name for path in self.install.iterdir()},
            {"logs", "install_logs", "old_configs"},
        )
        self.assertTrue((self.install / "logs/data").exists())
        self.assertTrue((self.install / "install_logs/data").exists())
        self.assertEqual((self.install / "old_configs/data").read_text(), "old_configs")
        self.assertTrue((outside / "keep").exists())

    def test_reinstall_preserves_live_backend_socket(self) -> None:
        socket_dir = self.install / "sockets"
        socket_dir.mkdir()
        socket_path = socket_dir / "model.sock"
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(socket_path))
            server.listen()
            with patch("builtins.input", return_value="DELETE"):
                self.installer.create_install_dir()
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(1)
                client.connect(str(socket_path))
            self.assertTrue(socket_path.exists())

    def test_clean_install_refuses_mounts_and_symlinked_installation(self) -> None:
        config = self.install / "config"
        config.mkdir()
        (config / "keep").touch()
        with (
            patch("builtins.input", return_value="DELETE"),
            patch("setup._mounted_paths", return_value={config / "mounted"}),
            self.assertRaisesRegex(setup.InstallError, "mounted path"),
        ):
            self.installer.remove_existing_installation()
        self.assertTrue((config / "keep").exists())
        link = self.root / "link" / "hls_llm_stack"
        link.parent.mkdir()
        link.symlink_to(self.install, target_is_directory=True)
        installer = setup.Installer(PROJECT, link, self.home, self.log)
        with self.assertRaisesRegex(setup.InstallError, "unsafe"):
            installer.remove_existing_installation()
        self.assertTrue((config / "keep").exists())

    def test_reinstall_backs_up_configs_before_deleting_and_initializes_examples(
        self,
    ) -> None:
        self.installer.config.mkdir()
        sources = [
            self.installer.config / "env",
            self.installer.config / "config.yaml",
            self.installer.config / ".env",
            self.install / "env",
            self.install / ".env",
            self.install / "config.yaml",
        ]
        for index, source in enumerate(sources):
            source.write_text(f"original {index}")
        output = io.StringIO()
        with (
            patch("builtins.input", return_value="DELETE") as confirmation,
            patch.object(self.installer, "ask") as ask,
            redirect_stdout(output),
        ):
            self.installer.create_install_dir()
            self.installer.configure_files()
        confirmation.assert_called_once()
        ask.assert_not_called()
        self.assertIn(
            "Kept: logs/, install_logs/, sockets/, and existing old_configs/",
            output.getvalue(),
        )
        self.assertEqual(len(self.installer.backups), len(sources))
        for index, source in enumerate(sources):
            backup = self.installer.backups[source]
            self.assertEqual(backup.read_text(), f"original {index}")
            self.assertEqual(backup.stat().st_mode & 0o777, 0o600)
        for name in ("env", "config.yaml"):
            self.assertEqual(
                (self.installer.config / name).read_bytes(),
                (PROJECT / "config" / f"{name}.example").read_bytes(),
            )

    def test_reinstall_aborts_before_deletion_if_backup_fails(self) -> None:
        self.installer.config.mkdir()
        source = self.installer.config / "env"
        source.write_text("keep configuration")
        with (
            patch("builtins.input", return_value="DELETE"),
            patch.object(
                self.installer, "backup_config", side_effect=OSError("disk full")
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.installer.create_install_dir()
        self.assertEqual(source.read_text(), "keep configuration")

    def test_reinstall_refuses_symlinked_backup_directory(self) -> None:
        outside = self.root / "outside-backups"
        outside.mkdir()
        (self.install / "old_configs").symlink_to(outside, target_is_directory=True)
        with (
            patch("builtins.input") as confirmation,
            self.assertRaisesRegex(setup.InstallError, "unsafe configuration backup"),
        ):
            self.installer.create_install_dir()
        confirmation.assert_not_called()
        self.assertEqual(list(outside.iterdir()), [])

    def test_pinned_requirements_preserve_reviewed_hashes(self) -> None:
        yaml = (PROJECT / "config" / "installer-pyyaml-requirements.txt").read_text()
        hashes = re.findall(r"--hash=sha256:([0-9a-f]{64})", yaml)
        self.assertTrue(yaml.startswith("pyyaml==6.0.3 \\\n"))
        self.assertEqual(len(hashes), 72)
        self.assertEqual(len(set(hashes)), 72)

    def test_backend_example_image_is_digest_pinned(self) -> None:
        env = (PROJECT / "config" / "env.example").read_text()
        images = re.findall(r"^VLLM_DOCKER_IMAGE=(.+)$", env, re.MULTILINE)
        self.assertEqual(len(images), 1)
        self.assertRegex(
            images[0], r"^nvcr\.io/nvidia/vllm:26\.11-py3@sha256:[0-9a-f]{64}$"
        )

    def test_missing_and_empty_files_initialize_and_back_up_empty_file(self) -> None:
        config = self.install / "config"
        config.mkdir()
        (config / "env").touch()
        self.installer.configure_files()
        for name in ("env", "config.yaml"):
            self.assertEqual(
                (config / name).read_bytes(),
                (PROJECT / "config" / f"{name}.example").read_bytes(),
            )
            self.assertEqual((config / name).stat().st_mode & 0o777, 0o600)
        backups = list((self.install / "old_configs").glob("env_*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), b"")
        self.assertEqual(backups[0].stat().st_mode & 0o777, 0o600)

    def test_existing_configs_are_only_replaced_after_confirmation(self) -> None:
        config = self.install / "config"
        config.mkdir()
        for name in ("env", "config.yaml"):
            (config / name).write_text(f"original {name}")
        with patch.object(self.installer, "ask", side_effect=[False, True]) as ask:
            self.installer.configure_files()
        self.assertEqual(
            [call.args[0] for call in ask.call_args_list],
            [
                f"replace {config / 'env'} with the content of env.example?",
                f"Replace {config / 'config.yaml'} with content of config.yaml.example?",
            ],
        )
        self.assertEqual((config / "env").read_text(), "original env")
        self.assertEqual(
            (config / "config.yaml").read_bytes(),
            (PROJECT / "config" / "config.yaml.example").read_bytes(),
        )
        backups = list((self.install / "old_configs").glob("*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(), "original config.yaml")

    def test_legacy_configurations_are_backed_up_and_never_deleted(self) -> None:
        config = self.install / "config"
        config.mkdir()
        legacy = [config / ".env", self.install / "env", self.install / ".env"]
        legacy.append(self.install / "config.yaml")
        for index, path in enumerate(legacy):
            path.write_text(f"legacy {index}")
        self.installer.configure_files()
        for index, path in enumerate(legacy):
            self.assertEqual(path.read_text(), f"legacy {index}")
            self.assertEqual(
                self.installer.backups[path].read_text(), f"legacy {index}"
            )
        self.assertEqual(len(set(self.installer.backups.values())), 4)
        self.assertEqual((self.install / "old_configs").stat().st_mode & 0o777, 0o700)

    def test_launcher_refuses_to_delete_regular_file_without_confirmation(self) -> None:
        link = self.home / ".local/bin/harinezumigel-llm-stack"
        link.parent.mkdir(parents=True)
        link.write_text("unrelated file")
        with patch.object(self.installer, "ask", return_value=False):
            with self.assertRaisesRegex(setup.InstallError, "remains unchanged"):
                self.installer.install_launcher()
        self.assertEqual(link.read_text(), "unrelated file")
        with patch.object(self.installer, "ask", return_value=True):
            self.installer.install_launcher()
        self.assertTrue(link.is_symlink())
        self.assertEqual(
            link.resolve(), self.install / "src/harinezumigel-llm-stack.py"
        )
        self.installer.install_launcher()
        self.assertFalse((self.install / "src/setup.py").exists())
        for module in setup.RUNTIME_MODULES:
            with self.subTest(module=module):
                self.assertEqual(
                    (self.install / "src" / module).read_bytes(),
                    (PROJECT / "src" / module).read_bytes(),
                )

    def test_installed_launcher_loads_modular_runtime_for_help(self) -> None:
        self.installer.install_launcher()
        config = self.install / "config"
        config.mkdir()
        (config / "env").write_text(
            "\n".join(
                (
                    f"INSTALL_ROOT={self.install}",
                    "MODEL_ROOT=/models",
                    "CADDY_BIND_HOST=127.0.0.1",
                    "CADDY_HTTP_PORT=4000",
                    "VLLM_DOCKER_IMAGE=vllm/vllm-openai:latest",
                    "VLLM_MODEL_VOLUME=/models:/models:ro",
                    "VLLM_CACHE_VOLUME=/cache:/cache",
                    "LITELLM_DOCKER_IMAGE=litellm:latest",
                )
            )
            + "\n",
            encoding="utf-8",
        )
        (config / "config.yaml").write_text("model_list: []\n", encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                str(self.install / "src" / "harinezumigel-llm-stack.py"),
                "--help",
            ],
            env={**os.environ, "NO_COLOR": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CLI options:", result.stdout)
        self.assertIn("--start", result.stdout)

    def test_unrelated_directory_at_launcher_path_is_not_removed(self) -> None:
        link = self.home / ".local/bin/harinezumigel-llm-stack"
        link.mkdir(parents=True)
        marker = link / "keep"
        marker.touch()
        with self.assertRaisesRegex(setup.InstallError, "non-file"):
            self.installer.install_launcher()
        self.assertTrue(marker.exists())

    def test_installer_links_both_commands_and_retargets_test_script(self) -> None:
        bin_dir = self.home / ".local/bin"
        bin_dir.mkdir(parents=True)
        test_command = bin_dir / "test_configured_models"
        test_command.symlink_to(self.root / "missing-script")
        self.installer.install_launcher()
        self.assertEqual(
            (bin_dir / "harinezumigel-llm-stack").resolve(),
            self.install / "src/harinezumigel-llm-stack.py",
        )
        self.assertEqual(
            test_command.resolve(), self.install / "src/test_configured_models.py"
        )
        result = subprocess.run(
            [sys.executable, str(test_command), "--help"],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--preview", result.stdout)
        self.assertIn("--recreate", result.stdout)
        self.assertIn("* test_configured_models ", result.stdout)

    def test_test_script_link_preserves_regular_file_until_confirmed(self) -> None:
        link = self.home / ".local/bin/test_configured_models"
        link.parent.mkdir(parents=True)
        link.write_text("keep this file")
        with patch.object(self.installer, "ask", return_value=False):
            with self.assertRaisesRegex(setup.InstallError, "remains unchanged"):
                self.installer.install_launcher()
        self.assertEqual(link.read_text(), "keep this file")
        with patch.object(self.installer, "ask", return_value=True):
            self.installer.install_launcher()
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), self.install / "src/test_configured_models.py")

    def _local_helper_fixture(self) -> tuple[Path, Path, str, str]:
        self.installer.write_install_format()
        config = self.install / "config"
        config.mkdir()
        env = config / "env"
        model_config = config / "config.yaml"
        original_env = setup._update_environment(
            (PROJECT / "config" / "env.example").read_text(),
            {
                "INSTALL_ROOT": str(self.install),
                "LITELLM_MASTER_KEY": "private-proxy-key",
                "LOCAL_VLLM_API_KEY": "private-backend-key",
            },
        )
        original_env = "\n".join(
            line for line in original_env.splitlines()
            if not line.startswith("CADDY_")
        ) + "\nLITELLM_BIND_HOST=192.0.2.10\nLITELLM_PORT=4001\n"
        original_models = (PROJECT / "config" / "config.yaml.example").read_text()
        original_models = original_models.replace(
            "  caddy_litellm:\n    - caddy\n    - litellm\n", ""
        ).replace("    - caddy\n    - litellm\n", "    - litellm\n")
        env.write_text(original_env)
        env.chmod(0o600)
        model_config.write_text(original_models)
        return env, model_config, original_env, original_models

    def test_local_helper_preserves_and_migrates_installed_files(self) -> None:
        env, model_config, original_env, original_models = self._local_helper_fixture()
        venv = self.install / "venv"
        venv.mkdir()
        marker = venv / "keep"
        marker.write_text("existing environment")
        ca = self.install / "ingress" / "data" / "root.crt"
        ca.parent.mkdir(parents=True)
        ca.write_text("keep certificate")
        output = io.StringIO()
        with patch.object(fix_settings, "_install_root", return_value=self.install), redirect_stdout(output):
            fix_settings.main()
        backups = list((self.install / "old_configs").glob("*.bak"))
        self.assertIn(original_env, [p.read_text() for p in backups])
        self.assertIn(original_models, [p.read_text() for p in backups])
        self.assertTrue(all(p.stat().st_mode & 0o077 == 0 for p in backups))
        values = fix_settings._environment_values(env.read_text())
        self.assertEqual(values["LITELLM_MASTER_KEY"], "private-proxy-key")
        self.assertEqual(values["LOCAL_VLLM_API_KEY"], "private-backend-key")
        self.assertEqual(values["CADDY_BIND_HOST"], "192.0.2.10")
        self.assertEqual(values["CADDY_HTTP_PORT"], "4001")
        self.assertEqual(values["CADDY_HTTPS_PORT"], "4443")
        self.assertEqual(values["CADDY_INGRESS_MODE"], "https")
        self.assertNotIn("LITELLM_BIND_HOST", values)
        self.assertNotIn("LITELLM_PORT", values)
        expected = yaml.safe_load(original_models)
        qwen4 = next(model for model in expected["model_list"] if model["model_name"] == QWEN4)
        qwen4["model_info"]["trust_remote_code"] = True
        for members in expected["model_groups"].values():
            if "litellm" in members and "caddy" not in members:
                members.insert(members.index("litellm"), "caddy")
        expected["model_groups"]["caddy_litellm"] = ["caddy", "litellm"]
        self.assertEqual(yaml.safe_load(model_config.read_text()), expected)
        self.assertNotIn("private-proxy-key", output.getvalue())
        self.assertNotIn("private-backend-key", output.getvalue())
        self.assertIn("checkpoint-provided code", output.getvalue())
        self.assertIn("Updated explicit service groups", output.getvalue())
        self.assertIn("host firewall", output.getvalue())
        launcher = self.install / "src/harinezumigel-llm-stack.py"
        self.assertEqual(
            launcher.read_bytes(), (PROJECT / "src" / launcher.name).read_bytes()
        )
        self.assertTrue(os.access(launcher, os.X_OK))
        checker = self.install / "src/test_configured_models.py"
        self.assertEqual(
            checker.read_bytes(), (PROJECT / "src" / checker.name).read_bytes()
        )
        self.assertTrue(os.access(checker, os.X_OK))
        self.assertFalse((self.install / "src/fix_settings.py").exists())
        self.assertTrue((env.parent / "installer-pyyaml-requirements.txt").is_file())
        self.assertEqual(env.stat().st_mode & 0o077, 0)
        self.assertEqual(marker.read_text(), "existing environment")
        self.assertEqual(ca.read_text(), "keep certificate")
        self.assertEqual(fix_settings._updated_environment(env.read_text(), self.install), env.read_text())

    def test_local_helper_rejects_ambiguous_or_unsafe_ingress_before_writes(self) -> None:
        env, model_config, original_env, original_models = self._local_helper_fixture()
        for invalid, message in (
            (original_env.replace("192.0.2.10", "0.0.0.0"), "specific CADDY_BIND_HOST"),
            (original_env + "CADDY_BIND_HOST=192.0.2.11\n", "conflicts"),
            (original_env + "OTHER=${LITELLM_PORT}\n", "references a legacy"),
            (original_env + "LITELLM_PORT=4002\n", "Duplicate"),
        ):
            with self.subTest(message=message):
                env.write_text(invalid)
                with patch.object(fix_settings, "_install_root", return_value=self.install):
                    with self.assertRaisesRegex(ValueError, message):
                        fix_settings.main()
                self.assertEqual(env.read_text(), invalid)
                self.assertEqual(model_config.read_text(), original_models)
                self.assertFalse((self.install / "src").exists())

    def test_local_helper_preserves_explicit_ingress_mode_and_ports(self) -> None:
        _, _, original_env, _ = self._local_helper_fixture()
        text = original_env + (
            "CADDY_INGRESS_MODE=both\n"
            "CADDY_HTTPS_PORT=9443\n"
        )
        values = fix_settings._environment_values(
            fix_settings._updated_environment(text, self.install)
        )
        self.assertEqual(values["CADDY_INGRESS_MODE"], "both")
        self.assertEqual(values["CADDY_HTTP_PORT"], "4001")
        self.assertEqual(values["CADDY_HTTPS_PORT"], "9443")

    def test_local_helper_reports_enabled_security_risks_without_keys(self) -> None:
        env, model_config, original_env, original_models = self._local_helper_fixture()
        env.write_text(original_env + "CADDY_INGRESS_MODE=both\nCADDY_ALLOW_UI=true\n")
        env.chmod(0o644)
        model_config.write_text(original_models.replace(
            "      trust_remote_code: false", "      trust_remote_code: true"
        ))
        output = io.StringIO()
        with patch.object(fix_settings, "_install_root", return_value=self.install), redirect_stdout(output):
            fix_settings.main()
        self.assertIn("HTTP ingress transmits API credentials without encryption", output.getvalue())
        self.assertIn("LiteLLM UI is exposed", output.getvalue())
        self.assertIn("checkpoint-provided code", output.getvalue())
        self.assertIn("authorities/local/root.crt", output.getvalue())
        self.assertIn("accessible by other users", output.getvalue())
        self.assertNotIn("private-proxy-key", output.getvalue())
        self.assertNotIn("private-backend-key", output.getvalue())

    def test_local_helper_rejects_conflicting_service_group(self) -> None:
        env, model_config, original_env, original_models = self._local_helper_fixture()
        model_config.write_text(original_models.replace(
            "model_groups:\n", "model_groups:\n  caddy_litellm:\n    - custom\n"
        ))
        with patch.object(fix_settings, "_install_root", return_value=self.install):
            with self.assertRaisesRegex(ValueError, "caddy_litellm group conflicts"):
                fix_settings.main()
        self.assertEqual(env.read_text(), original_env)
        self.assertFalse((self.install / "src").exists())

    def test_local_helper_preserves_custom_groups_and_migrates_proxy_aliases(self) -> None:
        original = (
            "model_groups:\n"
            "  custom:\n    - model\n"
            "  old_proxy:\n    - llm-lite  # keep comment\n"
            "model_list: []\n"
        )
        updated, changed = fix_settings._updated_groups(original, self.install / "config.yaml")
        groups = yaml.safe_load(updated)["model_groups"]
        self.assertEqual(groups["custom"], ["model"])
        self.assertEqual(groups["old_proxy"], ["caddy", "llm-lite"])
        self.assertEqual(groups["caddy_litellm"], ["caddy", "litellm"])
        self.assertIn("- llm-lite  # keep comment", updated)
        self.assertEqual(changed, ["old_proxy", "caddy_litellm"])
        self.assertEqual(fix_settings._updated_groups(updated, self.install / "config.yaml"), (updated, []))

    def test_local_helper_makes_copied_commands_executable(self) -> None:
        self.installer.write_install_format()
        repository = self.root / "checkout"
        source_dir = repository / "src"
        source_dir.mkdir(parents=True)
        config_dir = repository / "config"
        config_dir.mkdir()
        commands = ("harinezumigel-llm-stack.py", "test_configured_models.py")
        for name in commands:
            source = source_dir / name
            source.write_text("#!/usr/bin/env python3\n")
            source.chmod(0o644)
        setup_source = source_dir / "setup.py"
        setup_source.write_text("checkout only\n")
        for name in ("env", "config.yaml"):
            (config_dir / f"{name}.example").write_text("")
        with redirect_stdout(io.StringIO()):
            fix_settings.copy_deployment(repository, self.install)
        for name in commands:
            installed = self.install / "src" / name
            self.assertEqual(installed.read_bytes(), (source_dir / name).read_bytes())
            self.assertEqual(installed.stat().st_mode & 0o777, 0o755)
            self.assertEqual((source_dir / name).stat().st_mode & 0o777, 0o644)
        self.assertFalse((self.install / "src/setup.py").exists())
        self.assertEqual(setup_source.read_text(), "checkout only\n")

    def test_local_helper_backup_failure_prevents_copying(self) -> None:
        env, model_config, original_env, original_models = self._local_helper_fixture()
        with (
            patch.object(fix_settings, "_install_root", return_value=self.install),
            patch("fix_settings.tempfile.NamedTemporaryFile", side_effect=OSError("backup failed")),
            self.assertRaisesRegex(OSError, "backup failed"),
        ):
            fix_settings.main()
        self.assertEqual(env.read_text(), original_env)
        self.assertEqual(model_config.read_text(), original_models)
        self.assertFalse((self.install / "src").exists())

    def test_local_helper_refuses_symlinked_destination(self) -> None:
        self.installer.write_install_format()
        outside = self.root / "outside"
        outside.mkdir()
        (self.install / "src").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            fix_settings.copy_deployment(PROJECT, self.install)
        self.assertEqual(list(outside.iterdir()), [])



    def test_env_path_changes_are_backed_up_and_duplicate_keys_rejected(self) -> None:
        self.installer.config.mkdir()
        env = self.installer.config / "env"
        original = "INSTALL_ROOT=/old\n"
        env.write_text(original)
        self.installer.update_install_root()
        self.assertEqual(self.installer.backups[env].read_text(), original)
        self.assertIn(str(self.install), env.read_text())
        env.write_text(original + "INSTALL_ROOT=/duplicate\n")
        with self.assertRaisesRegex(setup.InstallError, "Duplicate"):
            self.installer.update_install_root()
        self.assertIn("/duplicate", env.read_text())

    def test_log_is_private_mandatory_and_copied(self) -> None:
        with redirect_stdout(io.StringIO()):
            with setup.install_log(self.root, self.install) as log:
                print("installer output")
                with patch("builtins.input", return_value="yes"):
                    setup._confirm("Continue?", log)
        path = next((self.root / "install_logs").glob("*.log"))
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(
            path.read_bytes(), (self.install / "install_logs" / path.name).read_bytes()
        )
        self.assertIn("[answer: 'yes']", path.read_text())
        self.assertIn("exit status 0", path.read_text())
        bad_root = self.root / "bad"
        bad_root.mkdir()
        (bad_root / "install_logs").touch()
        with self.assertRaisesRegex(setup.InstallError, "create install log"):
            with setup.install_log(bad_root, self.install):
                self.fail("must not proceed without a log")

    def test_failure_is_recorded_in_install_log(self) -> None:
        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(setup.InstallError, "stop"),
            setup.install_log(self.root, self.install),
        ):
            raise setup.InstallError("stop")
        path = next((self.root / "install_logs").glob("*.log"))
        self.assertIn("exit status 1", path.read_text())
        self.assertEqual(
            path.read_bytes(), (self.install / "install_logs" / path.name).read_bytes()
        )

    def test_editor_prompts_follow_setup_and_do_not_log_secrets(self) -> None:
        self.installer.config.mkdir()
        for name in ("env", "config.yaml"):
            (self.installer.config / name).write_text("secret")
        with (
            patch("builtins.input", side_effect=["yes", "no"]),
            patch.dict(os.environ, {"EDITOR": "editor --wait"}),
            patch("setup.subprocess.run") as run,
        ):
            self.installer.offer_config_views()
        run.assert_called_once_with(
            ["editor", "--wait", str(self.installer.config / "env")], check=True
        )
        self.assertNotIn("secret", self.log.getvalue())

    def test_wizard_uses_host_python_without_log_capture(
        self,
    ) -> None:
        self.installer.config.mkdir()
        for name in ("env", "config.yaml"):
            (self.installer.config / name).write_text("content")
        with patch("setup.subprocess.run") as run:
            self.installer.run_wizard()
        self.assertEqual(
            run.call_args.args[0],
            [
                sys.executable,
                str(PROJECT / "setup.py"),
                "--configure-only",
                "--install-root",
                str(self.install),
            ],
        )
        self.assertIn("not included", self.log.getvalue())




if __name__ == "__main__":
    unittest.main()
