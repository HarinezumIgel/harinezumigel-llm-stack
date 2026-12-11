#!/usr/bin/env python3
# pyright: reportPrivateUsage=false
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import test_configured_models as check


class TestConfiguredModelRegeneration(unittest.TestCase):
    def setUp(self) -> None:
        self.models = {
            name: SimpleNamespace(
                name=name,
                model_info={"model_dir": name},
                api_key="backend-key",
            )
            for name in ("first", "second")
        }
        stack = SimpleNamespace(
            models=self.models,
            config=SimpleNamespace(
                model_root="/unused", litellm_bind_host="127.0.0.1", litellm_port=4000
            ),
            load_models=Mock(),
            check_config=Mock(return_value=SimpleNamespace(errors=[], warnings=[])),
        )
        self.launcher = SimpleNamespace(APP=None, LLMStack=Mock(return_value=stack))

    def test_preview_does_not_prompt_or_change_services(self) -> None:
        with (
            patch.object(sys, "argv", ["check", "--recreate", "--preview"]),
            patch("builtins.input") as confirmation,
            patch.object(check, "_load_launcher", return_value=self.launcher),
            patch.object(check, "_missing_files", return_value=None),
            patch.object(check, "_run_launcher") as run,
            patch.object(check, "_request") as request,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(check._main(), 0)
        confirmation.assert_not_called()
        run.assert_not_called()
        request.assert_not_called()
        for name in self.models:
            self.assertIn(f"PLAN {name}:", output.getvalue())
        self.assertIn("start with recreate -> test -> stop", output.getvalue())

    def test_reports_and_stops_before_next_model(self) -> None:
        for scenario in (
            "success",
            "startup_failure",
            "request_failure",
            "stop_failure",
        ):
            output = io.StringIO()
            errors = io.StringIO()
            events = Mock()

            def _run(model: str, *options: str) -> None:
                if model == "first" and "--start" in options:
                    if scenario == "startup_failure":
                        raise subprocess.CalledProcessError(1, ["launcher", model])
                if model == "first" and "--stop" in options:
                    status = (
                        "PASS" if scenario in ("success", "stop_failure") else "FAIL"
                    )
                    self.assertIn(
                        f"{status} first:", output.getvalue() + errors.getvalue()
                    )
                    if scenario == "stop_failure":
                        raise subprocess.CalledProcessError(1, ["launcher", model])

            def _test(base: str, key: str, model: SimpleNamespace, tokens: int) -> str:
                if model.name == "first" and scenario == "request_failure":
                    raise ValueError("invalid response")
                return "CHECK_OK"

            with (
                self.subTest(scenario=scenario),
                patch.object(sys, "argv", ["check", "--recreate"]),
                patch("builtins.input", return_value="yes"),
                patch.dict(os.environ, {"LITELLM_MASTER_KEY": "proxy-key"}),
                patch.object(check, "_load_launcher", return_value=self.launcher),
                patch.object(check, "_missing_files", return_value=None),
                patch.object(check, "_running_backends", return_value=[]),
                patch.object(check, "_wait_for_proxy"),
                patch.object(check, "_run_launcher", side_effect=_run) as run,
                patch.object(check, "_test_model", side_effect=_test) as test,
                contextlib.redirect_stdout(output),
                contextlib.redirect_stderr(errors),
            ):
                events.attach_mock(run, "run")
                events.attach_mock(test, "test")
                if scenario == "stop_failure":
                    with self.assertRaises(subprocess.CalledProcessError):
                        check._main()
                else:
                    self.assertEqual(check._main(), int(scenario != "success"))
                start_options = (
                    "--start",
                    "--startup-logs",
                    "--startup-timeout",
                    "1800",
                    "--recreate",
                )
                expected = [
                    call.run("all", "--stop"),
                    call.run("litellm", "--start"),
                    call.run("first", *start_options),
                ]
                if scenario != "startup_failure":
                    expected.append(
                        call.test(
                            "http://127.0.0.1:4000",
                            "proxy-key",
                            self.models["first"],
                            1024,
                        )
                    )
                expected.append(call.run("first", "--stop"))
                if scenario != "stop_failure":
                    expected.extend(
                        [
                            call.run("second", *start_options),
                            call.test(
                                "http://127.0.0.1:4000",
                                "proxy-key",
                                self.models["second"],
                                1024,
                            ),
                            call.run("second", "--stop"),
                        ]
                    )
                    self.assertIn("PASS second: CHECK_OK", output.getvalue())
                expected.append(call.run("all", "--stop"))
                self.assertEqual(events.mock_calls, expected)


class TestModelChecks(unittest.TestCase):
    def test_missing_and_indexed_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.assertEqual(check._missing_files(directory), "config.json missing")
            (directory / "config.json").write_text("{}")
            (directory / "tokenizer.json").write_text("{}")
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"layer": "model.safetensors"}})
            )
            self.assertIn("weight shard missing", check._missing_files(directory) or "")
            (directory / "model.safetensors").write_bytes(b"weights")
            self.assertIsNone(check._missing_files(directory))

    def test_execution_and_cleanup(self) -> None:
        def _resolve_model_name(selection: str) -> str | None:
            return "guard" if selection in ("guard", "guard-alias") else None

        model = SimpleNamespace(
            name="guard",
            alias="guard-alias",
            model_info={"model_dir": "guard", "mode": "inference"},
            max_output_tokens=64,
            api_key="private-backend-key",
        )
        stack = SimpleNamespace(
            models={"guard": model},
            config=SimpleNamespace(
                model_root="/unused", litellm_bind_host="127.0.0.1", litellm_port=4000
            ),
            load_models=lambda: None,
            check_config=Mock(return_value=SimpleNamespace(errors=[], warnings=[])),
            _resolve_model_name=_resolve_model_name,
        )
        launcher = SimpleNamespace(
            APP=None, LLMStack=Mock(return_value=stack), __file__="/unused/launcher.py"
        )
        for scenario in (
            "preview",
            "selected_alias",
            "blocked",
            "cancelled",
            "success",
            "recreate",
            "reasoning_only",
            "request_failure",
            "empty",
        ):
            with (
                self.subTest(scenario=scenario),
                patch.object(
                    check, "_load_launcher", return_value=launcher
                ) as load_launcher,
                patch.object(check, "_missing_files", return_value=None),
                patch.object(
                    check,
                    "_running_backends",
                    return_value=["vllm-other"] if scenario == "blocked" else [],
                ),
                patch.object(check, "_run_launcher") as run,
                patch.object(check, "_request") as request,
                patch.dict(os.environ, {"LITELLM_MASTER_KEY": "private-proxy-key"}),
                patch.object(
                    sys,
                    "argv",
                    ["check"]
                    + (
                        ["--preview"]
                        if scenario == "preview"
                        else (
                            ["--model", "guard-alias"]
                            if scenario == "selected_alias"
                            else (
                                ["--recreate"]
                                if scenario in ("cancelled", "recreate")
                                else []
                            )
                        )
                    ),
                ),
                patch(
                    "builtins.input",
                    return_value="yes" if scenario == "recreate" else "no",
                ),
                patch.object(
                    check, "terminal_style", wraps=check.terminal_style
                ) as style,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                request.side_effect = [
                    {},
                    (
                        OSError("connection failed")
                        if scenario == "request_failure"
                        else {
                            "choices": [
                                {
                                    "message": {
                                        "content": (
                                            ""
                                            if scenario in ("empty", "reasoning_only")
                                            else "safe"
                                        ),
                                        "reasoning_content": (
                                            "CHECK_OK"
                                            if scenario == "reasoning_only"
                                            else ""
                                        ),
                                    }
                                }
                            ]
                        }
                    ),
                ]
                if scenario == "blocked":
                    with self.assertRaisesRegex(RuntimeError, "still running"):
                        check._main()
                elif scenario == "cancelled":
                    self.assertEqual(check._main(), 1)
                    load_launcher.assert_not_called()
                else:
                    result = check._main()
                    self.assertEqual(
                        result,
                        1 if scenario in ("request_failure", "empty") else 0,
                    )
                if scenario in ("cancelled", "recreate"):
                    style.assert_any_call(
                        "WARNING: --recreate removes and rebuilds each selected model "
                        "container. Container-local data will be lost.",
                        code="1;31",
                    )
                if scenario == "preview" or scenario == "cancelled":
                    run.assert_not_called()
                    request.assert_not_called()
                elif scenario == "blocked":
                    self.assertEqual(run.call_args_list[0].args, ("all", "--stop"))
                    self.assertEqual(run.call_args_list[-1].args, ("all", "--stop"))
                    request.assert_not_called()
                else:
                    self.assertEqual(run.call_count, 5)
                    self.assertEqual(run.call_args_list[0].args, ("all", "--stop"))
                    self.assertEqual(run.call_args_list[1].args, ("litellm", "--start"))
                    start_args = run.call_args_list[2].args
                    if scenario == "recreate":
                        self.assertIn("--recreate", start_args)
                    else:
                        self.assertNotIn("--recreate", start_args)
                    self.assertEqual(run.call_args_list[3].args, ("guard", "--stop"))
                    self.assertEqual(run.call_args_list[4].args, ("all", "--stop"))
                    self.assertEqual(request.call_count, 2)
                    self.assertTrue(
                        request.call_args_list[0].args[0].endswith("/v1/models")
                    )
                    self.assertEqual(
                        request.call_args.args[2]["messages"][0]["content"],
                        "Reply with exactly CHECK_OK and no other text.",
                    )

    def test_embedding_and_rerank_requests(self) -> None:
        cases: tuple[tuple[str, dict[str, object], str, str], ...] = (
            (
                "embedding",
                {"data": [{"embedding": [0.1, 0.2]}]},
                "http://proxy/v1/embeddings",
                "embedding dimensions=2",
            ),
            (
                "rerank",
                {"results": [{"index": 0, "relevance_score": 0.9}]},
                "http://proxy/rerank",
                "reranked documents=1",
            ),
        )
        for mode, response, expected_url, expected in cases:
            model = SimpleNamespace(name="test_model", model_info={"mode": mode})
            with (
                self.subTest(mode=mode),
                patch.object(check, "_request", return_value=response) as request,
            ):
                self.assertEqual(
                    check._test_model("http://proxy", "key", model, 16), expected
                )
                self.assertEqual(request.call_args.args[0], expected_url)
                self.assertEqual(request.call_args.args[2]["model"], "test_model")

    def test_launcher_uses_public_command(self) -> None:
        with patch.object(check.subprocess, "run") as run:
            check._run_launcher("guard", "--start")
        self.assertEqual(
            run.call_args.args[0], ["harinezumigel-llm-stack", "guard", "--start"]
        )

    def test_model_option_accepts_alias_and_defaults_to_all(self) -> None:
        from argparse import ArgumentParser

        parser = ArgumentParser()
        parser.add_argument("--models", "--model", nargs="+", dest="models")
        self.assertIsNone(parser.parse_args([]).models)
        self.assertEqual(
            parser.parse_args(["--model", "guard-alias"]).models, ["guard-alias"]
        )
        self.assertEqual(
            parser.parse_args(["--models", "guard", "guard-alias"]).models,
            ["guard", "guard-alias"],
        )
        self.assertEqual(
            check._normalize_model_selections(["Qwen3-Coder-Next-AWQ,", " qwen3.5"]),
            ["Qwen3-Coder-Next-AWQ", "qwen3.5"],
        )
        self.assertEqual(
            check._normalize_model_selections(["guard,guard-alias", " mistral "]),
            ["guard", "guard-alias", "mistral"],
        )
        self.assertIsNone(check._normalize_model_selections(None))

    def test_request_uses_supplied_bearer_key(self) -> None:
        response = io.BytesIO(b"{}")
        with patch.object(check, "build_opener") as build_opener:
            build_opener.return_value.open.return_value.__enter__.return_value = (
                response
            )
            check._request("http://proxy/v1/models", "test-key")
        request = build_opener.return_value.open.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")


if __name__ == "__main__":
    unittest.main()
