"""StackLogs methods for the launcher runtime."""

from __future__ import annotations

import datetime
import os
import stat
import sys
from pathlib import Path

import hls_stack_support as dependencies
from hls_stack_base import StackBase


class StackLogs(StackBase):
    """Log display and cleanup operations."""

    def show_container_logs(
        self,
        container_name: str,
        *,
        tail: str = "200",
        follow: bool = False,
        show_log_path: bool = False,
        since: str | None = None,
        redact_values: tuple[str, ...] = (),
        pretty_debug: bool = False,
    ) -> None:
        """Show Docker logs for one container."""
        state = self._docker_container_state(container_name)

        dependencies.print()
        dependencies.print("=== Docker logs ===")
        dependencies.print(f"Container: {container_name}")
        dependencies.print(f"State:     {state or 'unknown'}")

        if show_log_path:
            log_path = self._docker_container_log_path(container_name)
            dependencies.print(f"Log path:  {log_path or '(not available)'}")

        dependencies.print()

        if since is not None:
            command = ["docker", "logs", "--since", since]
        else:
            command = ["docker", "logs", "--tail", str(tail)]

        if follow:
            if since is None:
                result = dependencies.run_command(
                    ["docker", "inspect", "-f", "{{.State.StartedAt}}", container_name],
                    capture=True,
                )
                started_at = result.stdout.strip()
                if result.returncode != 0 or not started_at:
                    dependencies.print(f"ERROR: Cannot determine latest start for {container_name}")
                    dependencies.print(result.stderr.strip())
                    sys.exit(1)
                command.extend(["--since", started_at])
            command.append("-f")

        command.append(container_name)

        returncode = dependencies._stream_formatted_logs(  # pyright: ignore[reportPrivateUsage]
            command, pretty_debug=pretty_debug, redact_values=redact_values
        )

        if returncode != 0:
            dependencies.print(f"ERROR: Failed to read logs for container: {container_name}")
            sys.exit(returncode)

    def _litellm_logs_dir(self, *, create: bool = True) -> Path:
        """Use only the logs directory under the existing LiteLLM deployment."""
        logs_dir = dependencies.INSTALLED_BASE / "logs"
        if logs_dir.is_symlink():
            dependencies.print(f"ERROR: LiteLLM logs directory must not be a symlink: {logs_dir}")
            sys.exit(1)

        if create:
            try:
                logs_dir.mkdir(exist_ok=True)
            except OSError as exc:
                dependencies.print(f"ERROR: Failed to create LiteLLM log directory: {logs_dir}")
                dependencies.print(str(exc))
                sys.exit(1)

        return logs_dir

    def _litellm_log_path(self) -> Path | None:
        """Return the latest managed LiteLLM log path, if present."""
        logs_dir = self._litellm_logs_dir()

        if logs_dir.exists() and logs_dir.is_dir():
            paths = sorted(
                path
                for path in logs_dir.glob("litellm_*.log")
                if path.is_file() and not path.is_symlink()
            )
            if paths:
                return paths[-1]

        return None

    def _new_litellm_log_path(self, *, create: bool = True) -> Path:
        """Return the next timestamped LiteLLM log file path."""
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return self._litellm_logs_dir(create=create) / f"litellm_{stamp}.log"

    def _tail_file_logs(
        self,
        log_path: Path,
        *,
        tail: str,
        follow: bool,
        pretty_debug: bool = False,
    ) -> int:
        """Tail a local log file and stream output through the formatter."""
        if tail.lower() == "all":
            command = ["tail", "-n", "+1"]
        else:
            command = ["tail", "-n", str(tail)]

        if follow:
            command.append("-f")

        command.append(str(log_path))
        return dependencies._stream_formatted_logs(  # pyright: ignore[reportPrivateUsage]
            command, pretty_debug=pretty_debug
        )

    def show_litellm_logs(
        self,
        *,
        tail: str,
        follow: bool,
        show_log_path: bool,
    ) -> None:
        """Show logs only for this installation's verified LiteLLM container."""
        proxy = self._managed_litellm_container()
        if proxy is None:
            dependencies.print("No managed LiteLLM container found.")
            return
        self._load_litellm_runtime_settings_from_file()
        self.show_container_logs(
            proxy[0],
            tail=tail,
            follow=follow,
            show_log_path=show_log_path,
            pretty_debug=self.litellm_debug or self.litellm_detailed_debug,
            redact_values=tuple(
                value
                for value in (
                    os.environ.get("LITELLM_MASTER_KEY", ""),
                    os.environ.get("LOCAL_VLLM_API_KEY", ""),
                )
                if value
            ),
        )

    def show_litellm_log_path(self) -> None:
        """Show the Docker log path of the verified LiteLLM container."""
        proxy = self._managed_litellm_container()
        if proxy is None:
            dependencies.print("No managed LiteLLM container found.")
            return
        path = self._docker_container_log_path(proxy[0])
        dependencies.print(f"\n{dependencies.litellm_container_name()}")
        dependencies.print(f"  state:    {proxy[1]}")
        dependencies.print(f"  log_path: {path or '(not available)'}\n")

    def clean_litellm_logs(self, *, dry_run: bool = False) -> None:
        """Clean the managed container log and legacy LiteLLM log files."""
        proxy = self._managed_litellm_container()
        if proxy is not None:
            self._clean_docker_logs([proxy[0]], dry_run=dry_run, require_path=True)
        logs_dir = self._litellm_logs_dir(create=False)

        dependencies.print()
        dependencies.print("=== Cleaning LiteLLM logs ===")
        dependencies.print("litellm")
        dependencies.print(f"  Logs dir: {logs_dir}")

        try:
            directory = dependencies.open_directory_no_symlinks(logs_dir)
        except FileNotFoundError:
            dependencies.print("  Status:   Skipped - logs directory does not exist")
            dependencies.print()
            return
        except (OSError, ValueError) as exc:
            dependencies.print(f"  Status:   ✗ Refused unsafe logs directory: {exc}")
            dependencies.print()
            sys.exit(1)

        removed = 0
        failures: list[str] = []
        try:
            names = sorted(
                name
                for name in os.listdir(directory)
                if name.startswith("litellm_") and name.endswith(".log")
            )
            safe_names: list[str] = []
            for name in names:
                try:
                    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        dependencies.print(
                            f"  Status:   ✗ Symbolic link rejected: {logs_dir / name}"
                        )
                        sys.exit(1)
                    elif stat.S_ISREG(info.st_mode):
                        safe_names.append(name)
                except OSError as exc:
                    dependencies.print(f"  Status:   ✗ Failed to inspect {logs_dir / name}: {exc}")
                    sys.exit(1)
            if dry_run:
                dependencies.print(f"  Action:   Would remove {len(safe_names)} file(s) (dry run)")
            else:
                for name in safe_names:
                    try:
                        # unlinkat removes the entry itself, never a symlink target.
                        os.unlink(name, dir_fd=directory)
                        removed += 1
                    except OSError as exc:
                        failures.append(f"{logs_dir / name}: {exc}")
        finally:
            os.close(directory)

        if failures:
            action = "Would remove" if dry_run else "Removed"
            dependencies.print(f"  Status:   ✗ {action} {removed}, failed {len(failures)}")
            for failure in failures:
                dependencies.print(f"            {failure}")
        elif not dry_run:
            if removed:
                dependencies.print(f"  Status:   ✓ Removed {removed} file(s)")
            else:
                dependencies.print("  Status:   ✓ Cleaned")

        dependencies.print()

    def show_all_log_paths(self) -> None:
        """Show log paths for all vLLM containers and LiteLLM."""
        self.show_vllm_log_paths("all")
        self.show_caddy_log_path()
        self.show_litellm_log_path()

    def clean_all_logs(self, *, dry_run: bool = False) -> None:
        """Clean/truncate all vLLM logs and remove LiteLLM managed logs."""
        self.clean_vllm_logs("all", dry_run=dry_run)
        self.clean_caddy_logs(dry_run=dry_run)
        self.clean_litellm_logs(dry_run=dry_run)

    def _vllm_log_containers(self, target: str) -> list[str]:
        if target == "all":
            containers: list[str] = []
            for model_name in self.models:
                containers.extend(self._find_all_vllm_containers(model_name))
            return sorted(set(containers))

        resolved = self._resolve_model_name(target)
        if resolved is None:
            dependencies.print(f"ERROR: Unknown model '{target}'")
            sys.exit(1)
        return self._find_all_vllm_containers(resolved)

    def show_vllm_logs(
        self,
        target: str,
        *,
        tail: str,
        follow: bool,
        show_log_path: bool,
    ) -> None:
        """Show logs for one model or all models."""
        containers = self._vllm_log_containers(target)

        if not containers:
            dependencies.print("No vLLM containers found.")
            return

        if follow and len(containers) > 1:
            dependencies.print(
                "ERROR: --follow can only be used when exactly one container matches."
            )

            for container in containers:
                dependencies.print(f"  {container}")

            sys.exit(1)

        for container in containers:
            self.show_container_logs(
                container,
                tail=tail,
                follow=follow,
                show_log_path=show_log_path,
            )

    def show_vllm_log_paths(self, target: str) -> None:
        """Show Docker log file paths."""
        containers = self._vllm_log_containers(target)

        if not containers:
            dependencies.print("No vLLM containers found.")
            return

        dependencies.print()
        dependencies.print("=== Docker log paths ===")

        for container in containers:
            state = self._docker_container_state(container)
            path = self._docker_container_log_path(container)

            dependencies.print(f"{container}")
            dependencies.print(f"  state:    {state or 'unknown'}")
            dependencies.print(f"  log_path: {path or '(not available)'}")
            dependencies.print()

    def clean_vllm_logs(self, target: str, *, dry_run: bool = False) -> None:
        """Clean/truncate Docker log files for vLLM containers.

        Safety:
            - Requires sudo permissions to truncate Docker log files
            - Only affects containers for models in configuration
            - Respects dry_run flag
        """
        containers = self._vllm_log_containers(target)

        if not containers:
            dependencies.print("No vLLM containers found.")
            return

        self._clean_docker_logs(containers, dry_run=dry_run)

    @staticmethod
    def _sudo_prefix() -> list[str] | None:
        """Choose askpass when configured, else sudo's own terminal prompt."""
        askpass = os.environ.get("SUDO_ASKPASS")
        if askpass and os.access(askpass, os.X_OK):
            return ["sudo", "-A"]
        if sys.stdin.isatty():
            return ["sudo"]
        return None

    def _clean_docker_logs(
        self, containers: list[str], *, dry_run: bool, require_path: bool = False
    ) -> None:
        """Safely truncate Docker logs for previously verified containers."""
        dependencies.print()
        dependencies.print("=== Cleaning Docker logs ===")

        for container in containers:
            log_path = self._docker_container_log_path(container)

            if not log_path:
                dependencies.print(f"{container}: No log path found")
                if require_path:
                    sys.exit(1)
                continue

            dependencies.print(f"{container}")
            dependencies.print(f"  Log path: {log_path}")

            if not self._is_safe_docker_log_path(log_path):
                dependencies.print(f"  Status:   ✗ Skipped — unexpected log path: {log_path}")
                dependencies.print(f"            Allowed root: {dependencies.DOCKER_LOG_ROOT}")
                sys.exit(1)
            sudo = self._sudo_prefix()
            if sudo is None:
                dependencies.print(
                    "  Status:   ✗ sudo needs a password but no terminal or "
                    "SUDO_ASKPASS program is available"
                )
                sys.exit(1)
            result = dependencies.run_command(
                [
                    *sudo,
                    "/usr/bin/python3",
                    "-I",
                    "-S",
                    str(Path(__file__).resolve().with_name("hls_safe_logs.py")),
                    "--dry-run" if dry_run else "--clean",
                    log_path,
                ],
                capture=True,
            )
            status = result.stdout.strip()
            if result.returncode != 0:
                detail = (
                    result.stderr.strip() or f"helper exited with {result.returncode}"
                )
                dependencies.print(f"  Status:   ✗ Failed to clean Docker log - {detail}")
                sys.exit(1)
            elif status == "preview" and dry_run:
                dependencies.print("  Action:   Would truncate (dry run)")
            elif status == "empty" and not dry_run:
                dependencies.print("  Status:   ✓ Already empty")
            elif status == "cleaned" and not dry_run:
                state = self._docker_container_state(container)
                dependencies.print("  Status:   ✓ Cleaned")
                if state == "running":
                    # docker logs caches the old EOF offset; restart resets the reader
                    dependencies.print(
                        "  Warning:  'docker logs' won't show new entries "
                        "until the container is restarted."
                    )
                    dependencies.print(
                        dependencies.terminal_style(
                            f"            Run: docker restart {container}",
                            code="33",
                        )
                    )
            else:
                dependencies.print(f"  Status:   ✗ Unexpected cleanup helper response: {status!r}")
                sys.exit(1)

            dependencies.print()
