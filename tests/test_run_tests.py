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
                env={**os.environ, "PYTHON": str(interpreter)},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 23)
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


if __name__ == "__main__":
    unittest.main()
