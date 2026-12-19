"""Tests for the unittest discovery entry point."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent


class TestRunner(unittest.TestCase):
    def test_runs_selected_python_from_repository_and_forwards_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            interpreter = Path(directory) / "python"
            interpreter.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "print(json.dumps({'cwd': os.getcwd(), 'args': sys.argv[1:]}))\n"
                "sys.exit(23)\n",
                encoding="utf-8",
            )
            interpreter.chmod(0o755)
            result = subprocess.run(
                [sys.executable, str(ROOT / "run_tests.py"), "-p", "test_*.py", "-v"],
                cwd=directory,
                env={**os.environ, "PYTHON": str(interpreter), "TMPDIR": directory},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 23)
        self.assertIn("WARNING: Tests create and delete", result.stderr)
        self.assertIn("They are not sandboxed.", result.stderr)
        self.assertIn(f"Runner's default temporary directory: {directory}", result.stderr)
        self.assertNotIn("\033[", result.stderr)
        invocation = json.loads(result.stdout)
        self.assertEqual(invocation["cwd"], str(ROOT))
        self.assertEqual(
            invocation["args"],
            ["-m", "unittest", "discover", "-s", "tests", "-b", "-p", "test_*.py", "-v"],
        )

    def test_missing_python_fails_explicitly(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_tests.py")],
            env={**os.environ, "PYTHON": "/nonexistent-hls-python"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 127)
        self.assertIn("Cannot execute", result.stderr)

    def test_warning_is_yellow_on_terminal_unless_color_is_disabled(self) -> None:
        for no_color in (False, True):
            with self.subTest(no_color=no_color):
                environment = {**os.environ, "PYTHON": "/nonexistent-hls-python", "TERM": "xterm"}
                environment.pop("HLS_WARNING_COLOR", None)
                environment.pop("NO_COLOR", None)
                if no_color:
                    environment["NO_COLOR"] = "1"
                master, slave = os.openpty()
                try:
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "run_tests.py")],
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=slave,
                        check=False,
                    )
                    output = os.read(master, 8192).decode()
                finally:
                    os.close(master)
                    os.close(slave)
                self.assertEqual(result.returncode, 127)
                if no_color:
                    self.assertNotIn("\033[", output)
                else:
                    self.assertRegex(
                        output,
                        r"\033\[33mWARNING: [^\r\n]+\r?\n"
                        r"Runner's default temporary directory: [^\r\n]+\033\[0m",
                    )


if __name__ == "__main__":
    unittest.main()
