"""Bounded Docker startup logs and HTTP readiness monitoring."""

from __future__ import annotations

import codecs
import builtins
import datetime
import http.client
import json
import os
import selectors
import shlex
import socket
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from hls_terminal import (
    STYLE_SUCCESS_BOLD,
    terminal_print as print,
    terminal_style,
)
from hls_unix_sockets import secure_model_socket


class StartupError(RuntimeError):
    """A backend or its startup log follower failed."""


@dataclass(frozen=True)
class BackendHandle:
    """The actual container and its HTTP or Unix-socket health endpoint."""

    container: str
    health_url: str | None = None
    socket_path: str | None = None

    def __post_init__(self) -> None:
        if bool(self.health_url) == bool(self.socket_path):
            raise ValueError("A backend needs exactly one health endpoint")


@dataclass(frozen=True)
class StartupJob:
    """An explicitly planned launch, independent of the stack/CLI implementation."""

    name: str
    label: str
    port: int | None
    backend: BackendHandle | None
    launch: Callable[[], None]
    reused: bool
    secrets: tuple[str, ...]
    monitor: bool = True
    mode: str = "inference"
    readiness_in_launch: bool = False


def startup_category(mode: str) -> str:
    """Return the display category for a backend mode."""
    labels = {
        "inference": "Inference",
        "embedding": "Embeddings",
        "rerank": "Reranking",
        "proxy": "Proxy",
    }
    return labels.get(mode, mode)


def group_startup_jobs(jobs: list[StartupJob]) -> dict[str, list[StartupJob]]:
    """Group display rows by mode, retaining first-seen category and target order."""
    groups: dict[str, list[StartupJob]] = {}
    for job in jobs:
        label = startup_category(job.mode)
        groups.setdefault(label, []).append(job)
    return groups


def _print_ready_banner(job: StartupJob, backend: BackendHandle) -> None:
    """Announce that a backend is ready and where it can be reached."""
    message = f"READY: {job.label}"
    border = "=" * (len(message) + 4)
    banner = f"{border}\n| {message} |\n{border}"
    endpoint = (
        f"Socket: {backend.socket_path}"
        if backend.socket_path is not None
        else f"Port: {job.port}"
    )
    print(
        f"\n{terminal_style(banner, code=STYLE_SUCCESS_BOLD)}\n{endpoint}\n",
        flush=True,
    )


def _wait_until_ready(
    job: StartupJob, *, timeout: float, quiet: bool, format_line: Callable[[str], str]
) -> None:
    """Wait for a launched backend, showing its logs with secrets removed."""
    if job.backend is None or (job.port is None and job.backend.socket_path is None):
        raise StartupError(f"Missing readiness endpoint for {job.name}")
    # A reused container is already running, so its older logs are not interesting.
    since = (
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds")
        if job.reused
        else container_started_at(job.backend.container)
    )

    def sanitized_line(line: str) -> str:
        for secret in job.secrets:
            if secret:
                line = line.replace(secret, "***REDACTED***")
        return format_line(line)

    StartupMonitor(sanitized_line).wait(
        job.backend,
        timeout=timeout,
        show_logs=not quiet,
        since=since,
    )
    _print_ready_banner(job, job.backend)


def _summary_endpoint(job: StartupJob, result: str) -> str:
    """Describe where a target can be reached or how it was checked."""
    if job.backend is not None and job.backend.socket_path is not None:
        return f"socket={job.backend.socket_path}"
    if job.readiness_in_launch:
        return "launch checks passed" if result == "started" else ""
    return f"port={job.port}" if job.port is not None else "no readiness check"


def _print_startup_summary(jobs: list[StartupJob], results: list[str]) -> None:
    """Print the result of every job, grouped by category."""
    print("\n=== Startup summary ===")
    results_by_name = {job.name: result for job, result in zip(jobs, results)}
    label_width = max(24, max((len(job.label) for job in jobs), default=0))
    for category, members in group_startup_jobs(jobs).items():
        print("\n" + terminal_style(category, accent=True))
        for job in members:
            result = results_by_name[job.name]
            endpoint = _summary_endpoint(job, result)
            print(f"{job.label:<{label_width}} {result:<16} {endpoint}")


def run_startup(
    jobs: list[StartupJob],
    *,
    timeout: float,
    quiet: bool,
    dry_run: bool,
    program: str,
    format_line: Callable[[str], str],
    diagnose: Callable[[StartupJob], None],
    show_connections: Callable[[], None] | None = None,
) -> int:
    """Execute a validated sequence, retaining backends on failure or interruption.

    Returns:
        The process exit code: 0, 1 after a failure, or 130 after Ctrl+C.
    """
    results = ["not loaded"] * len(jobs)
    exit_code = 0
    for index, job in enumerate(jobs):
        print(f"\n=== [{index + 1}/{len(jobs)}] Starting {job.label} ===", flush=True)
        try:
            job.launch()
            if dry_run:
                results[index] = "dry-run"
                continue
            if not job.monitor:
                results[index] = "started"
                continue
            _wait_until_ready(
                job, timeout=timeout, quiet=quiet, format_line=format_line
            )
            results[index] = "ready"
        except KeyboardInterrupt:
            results[index] = "interrupted"
            print("\nStartup interrupted; started containers are left running.")
            exit_code = 130
            break
        except (RuntimeError, ValueError, OSError, SystemExit) as exc:
            # launch() may call sys.exit(); the summary must still be printed.
            results[index] = "failed"
            print(f"ERROR: Startup failed for {job.name}: {exc}")
            try:
                diagnose(job)
            except (RuntimeError, ValueError, OSError, SystemExit) as log_exc:
                print(f"ERROR: Cannot display failure logs: {log_exc}")
            print(f"Follow logs: {program} {shlex.quote(job.name)} --stream-log")
            print("Startup stopped; previously started containers are left running.")
            exit_code = 1
            break
    if exit_code:
        for job, result in zip(jobs, results):
            if result == "not loaded":
                print(f"WARNING: {job.label} has not been loaded.")
    if not dry_run and show_connections is not None:
        show_connections()
    _print_startup_summary(jobs, results)
    return exit_code


def container_started_at(container: str) -> str:
    """Return Docker's start timestamp for filtering logs to the current run."""
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.StartedAt}}", container],
        capture_output=True,
        text=True,
        check=False,
    )
    started_at = result.stdout.strip()
    if result.returncode or not started_at:
        detail = result.stderr.strip()
        suffix = f": {detail}" if detail else ""
        raise StartupError(f"Cannot determine start time for {container}{suffix}")
    return started_at


def container_state(container: str) -> tuple[str, int]:
    """Read container state, surfacing Docker errors rather than treating them as absence."""
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{json .State}}", container],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise StartupError(f"Cannot inspect {container}: {result.stderr.strip()}")
    try:
        state = json.loads(result.stdout)
        return str(state["Status"]), int(state["ExitCode"])
    except (ValueError, KeyError, TypeError) as exc:
        raise StartupError(f"Invalid Docker state for {container}") from exc


def health_ready(url: str, timeout: float = 2.0) -> bool:
    """Probe a direct local endpoint without inheriting HTTP proxy settings."""
    try:
        with build_opener(ProxyHandler({})).open(
            Request(url),
            timeout=timeout,
        ) as response:
            return response.status == 200
    except (URLError, TimeoutError, ConnectionError):
        return False


def unix_health_ready(path: str, timeout: float = 2.0) -> bool:
    """Probe a backend's health endpoint through its Unix socket."""
    try:
        if not secure_model_socket(Path(path)):
            return False
    except (OSError, ValueError) as exc:
        raise StartupError(f"Unsafe Unix socket {path}: {exc}") from exc
    connection = http.client.HTTPConnection("localhost", timeout=timeout)
    try:
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.sock.settimeout(timeout)
        connection.sock.connect(path)
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (
        FileNotFoundError,
        ConnectionError,
        TimeoutError,
        http.client.RemoteDisconnected,
    ):
        return False
    except (OSError, http.client.HTTPException) as exc:
        raise StartupError(f"Cannot check Unix socket {path}: {exc}") from exc
    finally:
        connection.close()


def _require_active_container(container: str) -> str:
    """Return the container's status; raise StartupError if it has stopped."""
    status, exit_code = container_state(container)
    if status not in ("running", "created", "restarting"):
        raise StartupError(f"{container} is {status} (exit code {exit_code})")
    return status


def _backend_is_ready(backend: BackendHandle, timeout: float) -> bool:
    """Probe the backend's socket or HTTP health endpoint once."""
    if backend.socket_path is not None:
        return unix_health_ready(backend.socket_path, timeout)
    if backend.health_url is not None:
        return health_ready(backend.health_url, timeout)
    raise StartupError("Missing backend health endpoint")


class _LogPrinter:
    """Turn raw ``docker logs --timestamps`` output into printed lines.

    Output arrives in chunks that can end inside a line or even inside a UTF-8
    character, so incomplete data is kept until the rest arrives.
    """

    def __init__(
        self, format_line: Callable[[str], str], oldest_log_time: str | None
    ) -> None:
        self._format_line = format_line
        self._oldest_log_time = (
            datetime.datetime.fromisoformat(oldest_log_time)
            if oldest_log_time is not None
            else None
        )
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._incomplete_line = ""

    def add(self, chunk: bytes, *, final: bool = False) -> None:
        """Print all lines completed by this chunk."""
        self._incomplete_line += self._decoder.decode(chunk, final=final)
        while "\n" in self._incomplete_line:
            line, self._incomplete_line = self._incomplete_line.split("\n", 1)
            self._print_line(line)

    def finish(self) -> None:
        """Print the last line if it did not end with a newline."""
        self.add(b"", final=True)
        if self._incomplete_line:
            self._print_line(self._incomplete_line)
            self._incomplete_line = ""

    def _print_line(self, line: str) -> None:
        """Print a line without Docker's timestamp, skipping earlier runs."""
        timestamp, separator, message = line.partition(" ")
        if separator:
            try:
                recorded_at = datetime.datetime.fromisoformat(timestamp)
            except ValueError:
                pass
            else:
                if recorded_at.tzinfo is not None:
                    if (
                        self._oldest_log_time is not None
                        and recorded_at < self._oldest_log_time
                    ):
                        return
                    line = message
        builtins.print(self._format_line(line.rstrip("\r")), flush=True)


def _start_log_follower(container: str, since: str | None) -> subprocess.Popen[bytes]:
    """Start ``docker logs --follow``; the caller must stop the process."""
    command = [
        "docker",
        "logs",
        # _LogPrinter uses the timestamps to skip earlier runs, then removes them.
        "--timestamps",
        "--tail",
        "200",
        "--follow",
    ]
    if since is not None:
        command.extend(["--since", since])
    command.append(container)
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _stop_log_follower(
    follower: subprocess.Popen[bytes], log_printer: _LogPrinter
) -> None:
    """Stop the log follower and print the output that is still buffered."""
    try:
        if follower.poll() is None:
            follower.terminate()
        try:
            follower.wait(timeout=3)
        except subprocess.TimeoutExpired:
            follower.kill()
            follower.wait()
        assert follower.stdout is not None
        while True:
            chunk = follower.stdout.read(65536)
            if not chunk:
                break
            log_printer.add(chunk)
        log_printer.finish()
    finally:
        if follower.stdout is not None:
            follower.stdout.close()


class StartupMonitor:
    """Follow one backend's logs until healthy, failed, interrupted, or timed out."""

    def __init__(self, format_line: Callable[[str], str]) -> None:
        self.format_line = format_line

    def wait(
        self,
        backend: BackendHandle,
        *,
        timeout: float,
        show_logs: bool,
        since: str | None = None,
    ) -> None:
        """Wait for real readiness and always close/reap the log follower.

        Raises:
            StartupError: If the container stops, the logs end or time runs out.
        """
        deadline = time.monotonic() + timeout
        follower: subprocess.Popen[bytes] | None = None
        log_printer = _LogPrinter(self.format_line, since)

        with selectors.DefaultSelector() as selector:
            try:
                while True:
                    status = _require_active_container(backend.container)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise StartupError(
                            f"Readiness timeout after {timeout:g}s; "
                            f"{backend.container} is still {status}"
                        )
                    if status == "running" and _backend_is_ready(
                        backend, min(2.0, remaining)
                    ):
                        break
                    if show_logs and follower is None:
                        follower = _start_log_follower(backend.container, since)
                        assert follower.stdout is not None
                        # Our end of the log pipe: reading it while it is empty must
                        # not delay the readiness checks. Set this only after
                        # follower is assigned, so that finally can stop the process
                        # if it fails.
                        os.set_blocking(follower.stdout.fileno(), False)
                        selector.register(follower.stdout, selectors.EVENT_READ)

                    pause = min(0.5, max(0, deadline - time.monotonic()))
                    if follower is None:
                        time.sleep(pause)
                        continue
                    # Wait for new log output, but not longer than the pause.
                    for ready_stream, _ in selector.select(pause):
                        chunk = os.read(ready_stream.fd, 65536)
                        if chunk:
                            log_printer.add(chunk)
                        else:
                            selector.unregister(ready_stream.fileobj)
                    if follower.poll() is not None:
                        # If the container has exited, report that instead of
                        # only the closed log pipe.
                        _require_active_container(backend.container)
                        raise StartupError(
                            f"Startup log follower ended unexpectedly "
                            f"(exit code {follower.returncode})"
                        )
            finally:
                if follower is not None:
                    _stop_log_follower(follower, log_printer)
