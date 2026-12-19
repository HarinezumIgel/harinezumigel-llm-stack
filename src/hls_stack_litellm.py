"""StackLitellm methods for the launcher runtime."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import yaml

import hls_stack_support as dependencies
from hls_container_security import require_container_settings, sandbox_settings
from hls_stack_base import StackBase


class StackLitellm(StackBase):
    """LiteLLM container and ingress lifecycle."""

    def _litellm_ingress_state(self) -> str | None:
        """Inspect the installation's transient listener, rejecting collisions."""
        unit = dependencies.litellm_ingress_unit()
        try:
            result = dependencies.run_command(
                [
                    "systemctl",
                    "--user",
                    "--no-ask-password",
                    "show",
                    unit,
                    "--property=LoadState,ActiveState,Description,Transient",
                    "--no-pager",
                ],
                capture=True,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Cannot inspect LiteLLM ingress service {unit}: {exc}"
            ) from exc
        if result.returncode:
            raise RuntimeError(
                f"Cannot inspect LiteLLM ingress service {unit}: {result.stderr.strip()}"
            )
        fields: dict[str, str] = {}
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            if not separator or key in fields:
                raise RuntimeError(f"Invalid service inspection response for {unit}")
            fields[key] = value
        if fields.get("LoadState") == "not-found":
            return None
        description = f"HLS LiteLLM ingress {dependencies.litellm_container_identity()}"
        state = fields.get("ActiveState")
        if (
            fields.get("LoadState") != "loaded"
            or fields.get("Transient") != "yes"
            or fields.get("Description") != description
            or state
            not in (
                "active",
                "inactive",
                "failed",
                "activating",
                "deactivating",
                "reloading",
            )
        ):
            raise RuntimeError(
                f"Refusing to manage unrecognized ingress service {unit}"
            )
        return state

    def _stop_litellm_ingress(self, *, dry_run: bool) -> None:
        """Stop the verified listener even if its LiteLLM container is absent."""
        try:
            state = self._litellm_ingress_state()
            if state is None or state in ("inactive", "failed"):
                return
            unit = dependencies.litellm_ingress_unit()
            dependencies.print(f"Stopping LiteLLM ingress service: {unit}")
            if dry_run:
                dependencies.print("Dry run only. LiteLLM ingress was not stopped.")
                return
            result = dependencies.run_command(
                ["systemctl", "--user", "--no-ask-password", "stop", unit],
                capture=True,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Cannot stop LiteLLM ingress service {unit}: {result.stderr.strip()}"
                )
            state = self._litellm_ingress_state()
            if state not in (None, "inactive", "failed"):
                raise RuntimeError(f"LiteLLM ingress service is still {state}: {unit}")
        except (RuntimeError, OSError) as exc:
            dependencies.print(f"ERROR: {exc}")
            sys.exit(1)

    def _proxy_configuration(self) -> tuple[str, list[str], str]:
        """Build the container configuration and identify referenced environment keys."""
        try:
            loaded: object = yaml.safe_load(
                Path(self.config.litellm_config).read_text(encoding="utf-8")
            )
        except (OSError, yaml.YAMLError) as exc:
            raise RuntimeError(f"Cannot read LiteLLM configuration: {exc}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError("LiteLLM configuration must contain a model_list")
        data = cast("dict[str, Any]", loaded)
        if not isinstance(data.get("model_list"), list):
            raise RuntimeError("LiteLLM configuration must contain a model_list")
        settings_value: object = data.setdefault("litellm_settings", {})
        if not isinstance(settings_value, dict):
            raise RuntimeError("litellm_settings must be a mapping")
        settings = cast("dict[str, Any]", settings_value)
        callbacks_value: object = settings.get("callbacks", [])
        if isinstance(callbacks_value, str):
            callbacks_value = [callbacks_value]
        if not isinstance(callbacks_value, list):
            raise RuntimeError(
                "litellm_settings.callbacks must be a string or list of strings"
            )
        callbacks: list[str] = []
        for item in cast("list[object]", callbacks_value):
            if not isinstance(item, str):
                raise RuntimeError(
                    "litellm_settings.callbacks must be a string or list of strings"
                )
            callbacks.append(item)
        callback = "hls_litellm_socket.socket_handler"
        if callback not in callbacks:
            callbacks.append(callback)
        settings["callbacks"] = callbacks
        general_value: object = data.get("general_settings")
        if not isinstance(general_value, dict):
            raise RuntimeError("LiteLLM general_settings.master_key is required")
        general = cast("dict[str, Any]", general_value)
        if not isinstance(general.get("master_key"), str):
            raise RuntimeError("LiteLLM general_settings.master_key is required")
        master_key = dependencies.resolve_env_value(general["master_key"])
        if not master_key or master_key == "sk-change-me":
            raise RuntimeError("Configure a non-placeholder LiteLLM master key")

        keys: set[str] = set()

        def collect(value: object) -> None:
            if isinstance(value, dict):
                for item in cast("dict[object, object]", value).values():
                    collect(item)
            elif isinstance(value, list):
                for item in cast("list[object]", value):
                    collect(item)
            elif isinstance(value, str) and value.startswith("os.environ/"):
                name = value.removeprefix("os.environ/")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    raise RuntimeError(f"Invalid environment reference: {value!r}")
                if not os.environ.get(name):
                    raise RuntimeError(f"Missing LiteLLM environment variable: {name}")
                keys.add(name)

        collect(data)
        text = yaml.safe_dump(data, sort_keys=False)
        identity = hashlib.sha256()
        identity.update(text.encode("utf-8"))
        identity.update(self.config.litellm_docker_image.encode("utf-8"))
        for key in sorted(keys):
            identity.update(
                key.encode("utf-8") + b"\0" + os.environ[key].encode("utf-8") + b"\0"
            )
        for module in ("hls_litellm_socket.py", "hls_unix_sockets.py"):
            identity.update(Path(__file__).resolve().with_name(module).read_bytes())
        return text, sorted(keys), identity.hexdigest()

    def _validate_proxy_container(
        self, container_id: str, fingerprint: str, env_keys: list[str], image_id: str
    ) -> None:
        """Verify the immutable configuration and isolation before reuse."""
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{json .}}", container_id], capture=True
        )
        fingerprint_differs = False
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Docker inspect failed")
            data = json.loads(result.stdout)
            host = data["HostConfig"]
            config = data["Config"]
            mounts = data["Mounts"]
            image_result = dependencies.run_command(
                [
                    "docker",
                    "image",
                    "inspect",
                    "--format={{json .Config.Env}}",
                    self.config.litellm_docker_image,
                ],
                capture=True,
            )
            if image_result.returncode:
                raise ValueError(
                    f"Cannot inspect image environment: {image_result.stderr.strip()}"
                )
            image_env: object = json.loads(image_result.stdout)
            if image_env is None:
                image_env = []
            if not isinstance(image_env, list):
                raise ValueError("Invalid image environment")
            expected_env: dict[str, str] = {}
            for item in cast(list[object], image_env):
                if not isinstance(item, str) or "=" not in item:
                    raise ValueError("Invalid image environment")
                key, value = item.split("=", 1)
                if key in expected_env:
                    raise ValueError("Duplicate image environment key")
                expected_env[key] = value
            expected_env.update({key: os.environ[key] for key in env_keys})
            expected_env.update(
                {
                    "PYTHONPATH": "/plugin",
                    "HOME": "/tmp",
                    "HLS_PROXY_CONFIG": "/plugin/config.yaml",
                    "HLS_PROXY_SOCKET_ROOT": "/s",
                    "CONFIG_FILE_PATH": "/plugin/config.yaml",
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                }
            )
            actual_env = dict(item.split("=", 1) for item in config["Env"])
            root = dependencies.INSTALLED_BASE / "sockets"
            expected = {
                (str(root), "/s", False),
                (str(root / "proxy"), "/s/proxy", True),
                (
                    str(
                        dependencies.INSTALLED_BASE / "config" / ".litellm-runtime.yaml"
                    ),
                    "/plugin/config.yaml",
                    False,
                ),
                (
                    str(Path(__file__).resolve().with_name("hls_litellm_socket.py")),
                    "/plugin/hls_litellm_socket.py",
                    False,
                ),
                (
                    str(Path(__file__).resolve().with_name("hls_unix_sockets.py")),
                    "/plugin/hls_unix_sockets.py",
                    False,
                ),
            }
            actual = {
                (m["Source"], m["Destination"], m["RW"])
                for m in mounts
                if m["Type"] == "bind"
            }
            fingerprint_differs = (
                config["Labels"].get(dependencies.LITELLM_CONFIG_LABEL) != fingerprint
            )
            require_container_settings(
                [
                    (
                        "configuration fingerprint",
                        not fingerprint_differs,
                        True,
                    ),
                    ("image", config["Image"], self.config.litellm_docker_image),
                    ("image ID", data["Image"], image_id),
                    ("user", config["User"], f"{os.getuid()}:{os.getgid()}"),
                    ("entrypoint", config["Entrypoint"], ["/app/.venv/bin/uvicorn"]),
                    (
                        "command",
                        config["Cmd"],
                        [
                            "litellm.proxy.proxy_server:app",
                            "--uds",
                            "/s/proxy/model.sock",
                        ],
                    ),
                    (
                        "environment matches image and configuration (values redacted)",
                        len(actual_env) == len(config["Env"])
                        and actual_env == expected_env,
                        True,
                    ),
                    *sandbox_settings(
                        host,
                        network_mode="none",
                        tmpfs={"/tmp": "rw,noexec,nosuid,size=64m"},
                    ),
                    (
                        "network attachments are isolated",
                        not (set(data["NetworkSettings"]["Networks"]) - {"none"}),
                        True,
                    ),
                    ("mount count", len(mounts), len(expected)),
                    ("bind mounts", sorted(actual), sorted(expected)),
                ]
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            hint = (
                " A configured model or LiteLLM configuration value, referenced "
                "environment value, image, or socket integration may have changed, "
                "or the container's configuration record may be missing; "
                "review the configuration before recreating;"
                if fingerprint_differs
                else ""
            )
            raise RuntimeError(
                f"Cannot reuse LiteLLM container: {exc};{hint} "
                f"use {dependencies.program_name()} litellm --start --recreate"
            ) from exc

    @staticmethod
    def _validate_proxy_runtime_file(path: Path, expected: str) -> None:
        directory = dependencies.open_directory_no_symlinks(path.parent)
        try:
            fd = os.open(
                path.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                dir_fd=directory,
            )
            with os.fdopen(fd, "r", encoding="utf-8") as file:
                info = os.fstat(file.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600
                    or file.read() != expected
                ):
                    raise RuntimeError(
                        "Proxy runtime configuration differs or has unsafe ownership or permissions; "
                        f"use {dependencies.program_name()} litellm --start --recreate"
                    )
        finally:
            os.close(directory)

    def _plan_litellm_start(
        self, *, recreate: bool
    ) -> tuple[str, list[str], str, tuple[str, str] | None]:
        """Check proxy configuration before any batch services are changed."""
        text, env_keys, fingerprint = self._proxy_configuration()
        image = self.config.litellm_docker_image
        if not image:
            raise RuntimeError("LITELLM_DOCKER_IMAGE is required")
        image_id = dependencies.PreflightChecks(
            image, dependencies.run_command
        ).check_image_available(include_id=True)
        if image_id is None:
            raise RuntimeError("Cannot determine LiteLLM image ID")
        proxy = self._managed_litellm_container()
        if proxy and not recreate:
            self._validate_proxy_container(proxy[0], fingerprint, env_keys, image_id)
            config_path = (
                dependencies.INSTALLED_BASE / "config" / ".litellm-runtime.yaml"
            )
            self._validate_proxy_runtime_file(config_path, text)
        dependencies.validate_socket_root(dependencies.INSTALLED_BASE / "sockets")
        self._litellm_ingress_state()
        return text, env_keys, fingerprint, proxy

    def _wait_for_litellm_socket(
        self, container_id: str, socket_path: Path, *, timeout: float
    ) -> None:
        deadline = time.monotonic() + timeout
        while True:
            state = self._docker_container_state(container_id)
            if state != "running":
                raise RuntimeError(f"LiteLLM container is {state or 'unavailable'}")
            try:
                try:
                    present = dependencies.secure_model_socket(socket_path)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"Unsafe LiteLLM socket: {exc}") from exc
                if not present:
                    raise FileNotFoundError(socket_path)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(1)
                    probe.connect(str(socket_path))
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("LiteLLM Unix socket did not become ready")
                time.sleep(0.25)

    def _print_litellm_container_settings(self) -> None:
        dependencies.print("LiteLLM required container settings:")
        dependencies.print(f"  Image: {self.config.litellm_docker_image}")
        dependencies.print(
            f"  User: {os.getuid()}:{os.getgid()}; network: none; IPC: private"
        )
        dependencies.print(
            "  Read-only root; all capabilities dropped; no-new-privileges; PID limit: 128"
        )
        dependencies.print(
            "  Not privileged; no added capabilities, published ports or devices; private PID namespace"
        )
        dependencies.print(
            "  Restart policy: no; automatic removal: false; environment verified without showing secrets"
        )
        dependencies.print(
            "  tmpfs: /tmp (64m, noexec, nosuid); Docker logs: json-file, 10m x 3"
        )
        dependencies.print(
            "  Mounts: backend sockets read-only; proxy socket writable; config and plugins read-only"
        )

    def _create_litellm_container(
        self, text: str, env_keys: list[str], fingerprint: str, socket_path: Path
    ) -> subprocess.CompletedProcess[str]:
        config_path = dependencies.INSTALLED_BASE / "config" / ".litellm-runtime.yaml"
        directory = dependencies.open_directory_no_symlinks(config_path.parent)
        os.close(directory)
        generated = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=config_path.parent, delete=False
        )
        temporary_path = Path(generated.name)
        try:
            with generated:
                os.fchmod(generated.fileno(), 0o600)
                generated.write(text)
            os.replace(temporary_path, config_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        root = dependencies.INSTALLED_BASE / "sockets"
        command = [
            "docker",
            "run",
            "-d",
            "--pull=never",
            "--name",
            dependencies.litellm_container_name(),
            "--label",
            f"{dependencies.LITELLM_CONTAINER_LABEL}={dependencies.litellm_container_identity()}",
            "--label",
            f"{dependencies.LITELLM_CONFIG_LABEL}={fingerprint}",
            "--network=none",
            "--ipc=private",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--pids-limit",
            "128",
            "--log-driver=json-file",
            "--log-opt=max-size=10m",
            "--log-opt=max-file=3",
            "--mount",
            f"type=bind,src={root},dst=/s,readonly",
            "--mount",
            f"type=bind,src={socket_path.parent},dst=/s/proxy",
            "--mount",
            f"type=bind,src={config_path},dst=/plugin/config.yaml,readonly",
        ]
        for module in ("hls_litellm_socket.py", "hls_unix_sockets.py"):
            source = Path(__file__).resolve().with_name(module)
            command.extend(
                ["--mount", f"type=bind,src={source},dst=/plugin/{module},readonly"]
            )
        for env in env_keys:
            command.extend(["--env", env])
        for env in (
            "PYTHONPATH=/plugin",
            "HOME=/tmp",
            "HLS_PROXY_CONFIG=/plugin/config.yaml",
            "HLS_PROXY_SOCKET_ROOT=/s",
            "CONFIG_FILE_PATH=/plugin/config.yaml",
            "LITELLM_LOCAL_MODEL_COST_MAP=True",
        ):
            command.extend(["--env", env])
        command.extend(
            [
                "--entrypoint",
                "/app/.venv/bin/uvicorn",
                self.config.litellm_docker_image,
                "litellm.proxy.proxy_server:app",
                "--uds",
                "/s/proxy/model.sock",
            ]
        )
        return dependencies.run_command(command, capture=True)

    def start_litellm(
        self,
        *,
        dry_run: bool = False,
        follow_log: bool = False,
        recreate: bool = False,
        timeout: float = 900,
    ) -> None:
        """Start only the isolated proxy; ingress is managed separately."""
        started_container: str | None = None
        try:
            self._print_litellm_container_settings()
            text, env_keys, fingerprint, proxy = self._plan_litellm_start(
                recreate=recreate
            )
            socket_path = dependencies.litellm_socket_path()
            dependencies.print(
                f"LiteLLM container: {dependencies.litellm_container_name()}"
            )
            dependencies.print(f"Socket: {socket_path}")
            if dry_run:
                dependencies.print("Dry run only. LiteLLM was not started.")
                return
            self._stop_litellm_ingress(dry_run=False)
            if proxy and recreate:
                self.stop_litellm()
                result = dependencies.run_command(
                    ["docker", "rm", proxy[0]], capture=True
                )
                if result.returncode:
                    raise RuntimeError(
                        f"Cannot remove LiteLLM container: {result.stderr.strip()}"
                    )
                dependencies.print(
                    "Recreation removed the previous LiteLLM container and its Docker logs."
                )
                proxy = None
            active_container_id = proxy[0] if proxy else None
            if proxy and proxy[1] == "running":
                self._wait_for_litellm_socket(proxy[0], socket_path, timeout=timeout)
                dependencies.print("LiteLLM container is already running.")
            else:
                dependencies.prepare_model_socket(socket_path)
                if proxy:
                    result = dependencies.run_command(
                        ["docker", "start", proxy[0]], capture=True
                    )
                else:
                    result = self._create_litellm_container(
                        text, env_keys, fingerprint, socket_path
                    )
                if result.returncode:
                    raise RuntimeError(
                        f"Cannot start LiteLLM container: {result.stderr.strip()}"
                    )
                container_id = result.stdout.strip()
                if not re.fullmatch(r"[0-9a-f]{64}", container_id):
                    raise RuntimeError(
                        "Docker returned an invalid LiteLLM container ID"
                    )
                active_container_id = container_id
                started_container = container_id
                self._wait_for_litellm_socket(
                    container_id, socket_path, timeout=timeout
                )
                started_container = None
                dependencies.print("LiteLLM started.")
            log_path = (
                self._docker_container_log_path(active_container_id)
                if active_container_id is not None
                else None
            )
            dependencies.print(f"Log file: {log_path or '(not available)'}")
            if follow_log:
                self.show_litellm_logs(tail="100", follow=True, show_log_path=False)
        except (RuntimeError, ValueError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot start LiteLLM: {exc}")
            if started_container is not None:
                result = dependencies.run_command(
                    ["docker", "stop", started_container], capture=True
                )
                if result.returncode:
                    dependencies.print(
                        f"ERROR: Could not stop failed LiteLLM container: {result.stderr.strip()}"
                    )
            sys.exit(1)

    def _find_litellm_pids(self) -> list[str]:
        """Find LiteLLM process IDs.

        Matches only real LiteLLM CLI processes for this LITELLM_CONFIG.

        Uses ``pgrep -fa`` so we can inspect the full argv for each candidate.
        This avoids false positives from wrapper tools (for example log viewers
        or shell commands) that merely contain "litellm" in their command line.
        """
        pids: list[str] = []
        target_config = os.path.normpath(self.config.litellm_config)
        result = dependencies.run_command(["pgrep", "-fa", "litellm"], capture=True)

        if result.returncode not in (0, 1):
            dependencies.print("ERROR: Failed to query LiteLLM processes")
            dependencies.print(result.stderr.strip())
            sys.exit(1)

        def _extract_config(argv: list[str]) -> str | None:
            """Return the --config value from argv, if present."""
            for index, token in enumerate(argv):
                if token == "--config" and index + 1 < len(argv):
                    return argv[index + 1]
                if token.startswith("--config="):
                    return token.split("=", 1)[1]
            return None

        def _is_litellm_argv(argv: list[str]) -> bool:
            """Return True only for direct LiteLLM CLI process argv forms."""
            if not argv:
                return False

            executable = Path(argv[0]).name

            if executable == "litellm":
                return True

            if executable.startswith("python"):
                if len(argv) > 1 and Path(argv[1]).name == "litellm":
                    return True

                for index, token in enumerate(argv):
                    if token == "-m" and index + 1 < len(argv):
                        module_name = argv[index + 1]
                        if module_name == "litellm" or module_name.startswith(
                            "litellm."
                        ):
                            return True

            return False

        for line in result.stdout.splitlines():
            pid_and_cmd = line.strip().split(maxsplit=1)

            if len(pid_and_cmd) != 2:
                continue

            pid = pid_and_cmd[0]

            if not pid.isdigit():
                continue

            try:
                argv = shlex.split(pid_and_cmd[1])
            except ValueError:
                continue

            if not _is_litellm_argv(argv):
                continue

            config_value = _extract_config(argv)

            if config_value is None:
                continue

            if os.path.normpath(config_value) != target_config:
                continue

            pids.append(pid)

        return sorted(set(pids))

    def stop_litellm(self, *, dry_run: bool = False) -> None:
        """Stop the verified LiteLLM container and any legacy listener."""
        self._stop_litellm_ingress(dry_run=dry_run)
        proxy = self._managed_litellm_container()
        if proxy is None or proxy[1] not in ("running", "restarting", "paused"):
            dependencies.print("No running managed LiteLLM container found.")
            return
        container_id = proxy[0]
        dependencies.print(
            f"\n=== Stopping LiteLLM: {dependencies.litellm_container_name()} ({container_id[:12]}) ==="
        )
        if dry_run:
            dependencies.print("Dry run only. LiteLLM was not stopped.")
            return
        result = dependencies.run_command(
            ["docker", "stop", container_id], capture=True
        )
        if result.returncode != 0:
            dependencies.print("ERROR: Failed to stop LiteLLM container")
            dependencies.print(result.stderr.strip())
            sys.exit(1)

        def remaining() -> list[str]:
            inspected = dependencies.run_command(
                ["docker", "inspect", "-f", "{{.State.Status}}", container_id],
                capture=True,
            )
            if inspected.returncode:
                dependencies.print(
                    f"ERROR: Cannot verify LiteLLM container state: {inspected.stderr.strip()}"
                )
                sys.exit(1)
            state = inspected.stdout.strip()
            if state not in (
                "created",
                "running",
                "paused",
                "restarting",
                "removing",
                "exited",
                "dead",
            ):
                dependencies.print(
                    f"ERROR: Unexpected LiteLLM container state: {state!r}"
                )
                sys.exit(1)
            return (
                [container_id] if state in ("running", "restarting", "paused") else []
            )

        self._wait_for_stop(
            "LiteLLM",
            remaining,
        )

    def _start_litellm_for_batch(
        self, *, dry_run: bool, recreate: bool, timeout: float = 900
    ) -> None:
        """Start the proxy as part of a batch."""
        self.start_litellm(dry_run=dry_run, recreate=recreate, timeout=timeout)
