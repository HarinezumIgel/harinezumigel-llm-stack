#!/usr/bin/env python3
"""Preview or run sequential model smoke tests through the local LiteLLM proxy."""

import argparse
import contextlib
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import ssl
import subprocess
import sys
import time
from typing import Any, TextIO, cast
from urllib.error import HTTPError
from urllib.request import (
    BaseHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from hls_caddy import CaddyIngressConfig
from hls_caddy_tls import CaddyTLS
from hls_container_security import reject_root_command
from hls_paths import validate_install_dir
from hls_terminal import (
    print_banner,
    style_status_line,
    terminal_print as print,
    terminal_style,
)
from hls_version import __version__


class _SmokeLogStream:
    def __init__(self, original: TextIO, log: TextIO) -> None:
        self.original = original
        self.log = log

    def write(self, text: str) -> int:
        written = self.original.write(text)
        self.log.write(text)
        self.log.flush()
        return written

    def flush(self) -> None:
        self.original.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return self.original.isatty()

    def fileno(self) -> int:
        return self.original.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def _smoke_log_context() -> Any:
    configured_root = os.environ.get("INSTALL_ROOT")
    install_root = (
        Path(configured_root)
        if configured_root
        else Path(__file__).resolve().parent.parent
    )
    log_dir = install_root / "install_logs"
    if not log_dir.is_dir():
        return contextlib.nullcontext(None)

    log_dir.chmod(0o700)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_path = log_dir / f"model-check-{timestamp}.log"
    log = log_path.open("w", encoding="utf-8")
    log_path.chmod(0o600)

    class _Context:
        def __enter__(self) -> None:
            self.original_stdout = sys.stdout
            self.original_stderr = sys.stderr
            sys.stdout = cast(TextIO, _SmokeLogStream(self.original_stdout, log))
            sys.stderr = cast(TextIO, _SmokeLogStream(self.original_stderr, log))
            print(f"Smoke test log: {log_path}")

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            sys.stdout = self.original_stdout
            sys.stderr = self.original_stderr
            log.close()

    return _Context()


def _load_launcher() -> Any:
    configured_root = os.environ.get("INSTALL_ROOT")
    install_root = (
        Path(configured_root)
        if configured_root is not None
        else Path(__file__).resolve().parent.parent
    )
    validate_install_dir(install_root)

    path = Path(__file__).resolve().with_name("harinezumigel-llm-stack.py")
    spec = importlib.util.spec_from_file_location("model_check_launcher", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load launcher: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _missing_files(directory: Path) -> str | None:
    if not directory.is_dir():
        return "model directory missing"
    if not (directory / "config.json").is_file():
        return "config.json missing"
    if not any(directory.glob("tokenizer*")):
        return "tokenizer files missing"
    indexes = list(directory.glob("*.index.json"))
    for index in indexes:
        data = json.loads(index.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Invalid weight index: {index}")
        mapping = cast(dict[str, Any], data).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Missing weight_map in {index}")
        names = cast(dict[str, Any], mapping).values()
        for name in names:
            if not isinstance(name, str):
                raise ValueError(f"Invalid shard name in {index}")
            shard = (directory / name).resolve()
            if not shard.is_relative_to(directory.resolve()):
                raise ValueError(f"Shard outside model directory in {index}")
            if not shard.is_file() or shard.stat().st_size == 0:
                return f"weight shard missing or empty: {name}"
    weights = list(directory.glob("*.safetensors")) + list(
        directory.glob("pytorch_model*.bin")
    )
    if not weights or any(path.stat().st_size == 0 for path in weights):
        return "weight files missing or empty"
    return None


def _running_backends() -> list[str]:
    result = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [name for name in result.stdout.splitlines() if name.startswith("vllm-")]


def _request(
    url: str,
    key: str,
    payload: dict[str, Any] | None = None,
    *,
    tls_context: ssl.SSLContext | None = None,
) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    handlers: list[BaseHandler] = [ProxyHandler({})]
    if tls_context is not None:
        handlers.append(HTTPSHandler(context=tls_context))
    with build_opener(*handlers).open(request, timeout=120) as response:
        return json.load(response)


def _wait_for_proxy(
    base: str, key: str, timeout: float, *, tls_context: ssl.SSLContext | None = None
) -> None:
    """Wait for LiteLLM's model-list endpoint to respond after startup."""
    deadline = time.monotonic() + timeout
    last_error: OSError | ValueError | None = None
    while True:
        try:
            _request(f"{base}/v1/models", key, tls_context=tls_context)
            return
        except (OSError, ValueError) as error:
            last_error = error
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"LiteLLM did not become ready within {timeout:g} seconds: "
                f"{last_error}"
            ) from last_error
        time.sleep(min(1, remaining))


def _run_launcher(model: str, *options: str) -> None:
    result = subprocess.run(
        ["harinezumigel-llm-stack", model, *options],
        capture_output=True,
        text=True,
        check=True,
    )
    if isinstance(result.stdout, str) and result.stdout:
        sys.stdout.write(result.stdout)
        if not result.stdout.endswith("\n"):
            sys.stdout.write("\n")
    if isinstance(result.stderr, str) and result.stderr:
        sys.stderr.write(result.stderr)
        if not result.stderr.endswith("\n"):
            sys.stderr.write("\n")


def _normalize_model_selections(selections: list[str] | None) -> list[str] | None:
    if selections is None:
        return None
    names = [
        name.strip()
        for selection in selections
        for name in selection.split(",")
        if name.strip()
    ]
    return names or None


def _test_model(
    base: str,
    key: str,
    model: Any,
    max_tokens: int,
    *,
    tls_context: ssl.SSLContext | None = None,
) -> str:
    """Call the endpoint appropriate for this model and validate its response."""
    mode = str(model.model_info.get("mode", "inference")).lower()
    if mode == "embedding":
        response = _request(
            f"{base}/v1/embeddings",
            key,
            {"model": model.name, "input": "A short model availability check."},
            tls_context=tls_context,
        )
        raw_embedding = response["data"][0]["embedding"]
        if not isinstance(raw_embedding, list) or not raw_embedding:
            raise ValueError("Model returned no embedding values")
        embedding = cast(list[Any], raw_embedding)
        return f"embedding dimensions={len(embedding)}"

    if mode == "rerank":
        response = _request(
            f"{base}/rerank",
            key,
            {
                "model": model.name,
                "query": "A short model availability check.",
                "documents": [
                    "A short model availability check.",
                    "An unrelated document about gardening.",
                ],
            },
            tls_context=tls_context,
        )
        raw_results = response["results"]
        if not isinstance(raw_results, list) or not raw_results:
            raise ValueError("Model returned no reranking results")
        results = cast(list[Any], raw_results)
        return f"reranked documents={len(results)}"

    response = _request(
        f"{base}/v1/chat/completions",
        key,
        {
            "model": model.name,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with exactly CHECK_OK and no other text.",
                }
            ],
            "max_tokens": min(model.max_output_tokens, max_tokens),
            "stream": False,
        },
        tls_context=tls_context,
    )
    content = response["choices"][0]["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        choice = response["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            return (
                "completion returned reasoning-only output "
                f"({len(reasoning.strip())} characters; final content was empty)"
            )
        raise ValueError(
            "Model returned no nonempty text content; "
            f"finish_reason={choice.get('finish_reason')}; usage={response.get('usage')}"
        )
    return content.strip()[:200]


def _main_impl() -> int:
    print_banner(f"{Path(sys.argv[0]).name} {__version__}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        action="store_true",
        help="List planned model checks without starting containers",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Prompt for confirmation, then recreate Caddy, LiteLLM and selected models",
    )
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument(
        "--models",
        "--model",
        nargs="+",
        dest="models",
        metavar="MODEL_OR_ALIAS",
        help="Test only these configured model names or aliases (default: all)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    args.models = _normalize_model_selections(args.models)
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error("--startup-timeout must be finite and greater than zero")

    if args.recreate and not args.preview:
        print(
            "\n"
            + terminal_style(
                "WARNING: --recreate removes and rebuilds Caddy, LiteLLM, and "
                "each selected model container. Container-local data and Docker "
                "logs will be lost.",
                code="1;31",
            )
        )
        try:
            confirmation = input(
                "Type 'yes' to recreate Caddy, LiteLLM and the selected models: "
            )
        except EOFError:
            confirmation = ""
        if confirmation.strip().lower() != "yes":
            print("Recreation cancelled; no containers or requests changed.")
            return 1

    launcher = _load_launcher()
    stack = launcher.LLMStack(launcher.APP)
    report = stack.check_config(
        image_models=set(args.models) if args.models is not None else None
    )
    for error in report.errors:
        print(f"ERROR: {error}", file=sys.stderr)
    for warning in report.warnings:
        message = f"WARNING: {warning}"
        if warning.startswith("Image update:") and sys.stderr.isatty():
            message = "\n".join(style_status_line(line) for line in message.split("\n"))
        print(message, file=sys.stderr)
    if report.errors:
        return 1
    stack.load_models()
    selected_models: set[str] | None = None
    if args.models:
        selected_models = set()
        unknown: list[str] = []
        for selection in args.models:
            resolved = stack._resolve_model_name(selection)
            if resolved is None:
                unknown.append(selection)
            else:
                selected_models.add(resolved)
        if unknown:
            parser.error("Unknown model names or aliases: " + ", ".join(unknown))
    models: list[Any] = []
    results: list[tuple[str, str]] = []
    for model in stack.models.values():
        if selected_models is not None and model.name not in selected_models:
            continue
        directory = Path(stack.config.model_root) / model.model_info["model_dir"]
        reason = _missing_files(directory)
        if reason:
            results.append((model.name, f"SKIP: {reason}"))
            print(f"SKIP {model.name}: {reason}")
        else:
            models.append(model)
            print(
                f"PLAN {model.name}: "
                f"{model.model_info.get('mode', 'inference')} -> start"
                f"{' with recreate' if args.recreate else ''} -> test -> stop"
            )

    print(
        f"PLAN Caddy and LiteLLM: start{' with recreate' if args.recreate else ''} -> stop"
    )
    if args.preview:
        print(
            "\nPreview only; no containers or requests changed. "
            "Run without --preview to start, test, and stop the listed models."
        )
        return 0

    key = os.environ.get("LITELLM_MASTER_KEY", "")
    if not key:
        raise RuntimeError("LITELLM_MASTER_KEY is required")
    ingress = CaddyIngressConfig.from_environment(
        stack.config.caddy_bind_host, stack.config.caddy_http_port, os.environ
    )
    host = ingress.bind_host
    if ingress.mode == "http" and host in ("0.0.0.0", "::"):
        host = "127.0.0.1" if host == "0.0.0.0" else "::1"
    url_host = f"[{host}]" if ":" in host else host
    scheme = "http" if ingress.mode == "http" else "https"
    port = ingress.http_port if scheme == "http" else ingress.https_port
    base = f"{scheme}://{url_host}:{port}"
    failed = bool(results)
    try:
        print("\nStopping LiteLLM and all configured model backends before testing.")
        _run_launcher("all", "--stop")
        running = _running_backends()
        if running:
            raise RuntimeError(
                "Backends are still running after 'harinezumigel-llm-stack all "
                "--stop': " + ", ".join(running)
            )

        print("\nStarting Caddy and LiteLLM for API checks.")
        proxy_options = ("--start", "--recreate") if args.recreate else ("--start",)
        _run_launcher("caddy", *proxy_options)
        _run_launcher("litellm", *proxy_options)
        tls_context = None
        if scheme == "https":
            tls_context = CaddyTLS.from_environment(
                launcher.INSTALLED_BASE, os.environ
            ).client_context()
        proxy_status = "FAIL"
        try:
            _wait_for_proxy(base, key, args.startup_timeout, tls_context=tls_context)
            proxy_status = "PASS"
            print("PASS LiteLLM: model-list API responded.")
        finally:
            results.append(("LiteLLM", proxy_status))

        for model in models:
            if _running_backends():
                raise RuntimeError("Another vLLM backend started; refusing to continue")
            status = "FAIL"
            try:
                options = [
                    "--start",
                    "--startup-logs",
                    "--startup-timeout",
                    str(args.startup_timeout),
                ]
                if args.recreate:
                    options.append("--recreate")
                _run_launcher(model.name, *options)
                result = _test_model(
                    base, key, model, args.max_tokens, tls_context=tls_context
                )
                status = "PASS"
                print(f"PASS {model.name}: {result}")
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                subprocess.CalledProcessError,
            ) as error:
                detail = str(error)
                if isinstance(error, HTTPError):
                    detail += ": " + error.read(4096).decode(errors="replace")
                for secret in (key, model.api_key):
                    if secret:
                        detail = detail.replace(secret, "***REDACTED***")
                print(f"FAIL {model.name}: {detail}", file=sys.stderr)
                failed = True
            finally:
                results.append((model.name, status))
                # Stop even after a startup timeout; never overlap model allocations.
                _run_launcher(model.name, "--stop")
                if _running_backends():
                    raise RuntimeError("Backend still running after stop; aborting")
    finally:
        print("\nStopping Caddy, LiteLLM and model backends.")
        _run_launcher("all", "--stop")
        print("\n=== Model check summary ===")
        status_colors = {"PASS": "32", "FAIL": "31", "SKIP": "33"}
        for name, status in results:
            label = terminal_style(name, code="35")
            outcome = terminal_style(
                status, code=status_colors[status.partition(":")[0]]
            )
            print(f"{label}: {outcome}")
        print("Caddy, LiteLLM and configured model backends were stopped.")
    return 1 if failed else 0


def _main() -> int:
    reject_root_command("test_configured_models")
    with _smoke_log_context():
        return _main_impl()


if __name__ == "__main__":
    try:
        raise SystemExit(_main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from None
