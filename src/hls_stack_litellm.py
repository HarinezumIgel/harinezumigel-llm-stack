"""StackLitellm methods for the launcher runtime."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import yaml

import hls_stack_support as dependencies
from hls_container_security import (
    BindMount,
    bind_mount_arguments,
    bind_mount_settings,
    container_user_setting,
    environment_arguments,
    format_bind_mounts,
    require_container_settings,
    require_non_root_invocation,
    sandbox_arguments,
    sandbox_settings,
)
from hls_stack_base import StackBase

# _create_litellm_container() starts the proxy with these values and
# _validate_proxy_container() checks for the same values before reuse.
PROXY_ENTRYPOINT = "/app/.venv/bin/uvicorn"
PROXY_COMMAND = ["litellm.proxy.proxy_server:app", "--uds", "/s/proxy/model.sock"]
PROXY_ENVIRONMENT = {
    "PYTHONPATH": "/plugin",
    "HOME": "/tmp",
    "HLS_PROXY_CONFIG": "/plugin/config.yaml",
    "HLS_PROXY_SOCKET_ROOT": "/s",
    "CONFIG_FILE_PATH": "/plugin/config.yaml",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}
PROXY_TMPFS = {"/tmp": "rw,noexec,nosuid,size=64m"}
# Mounted into the container. Their contents are part of the configuration
# fingerprint, so editing either file forces users to recreate LiteLLM.
PROXY_PLUGIN_MODULES = ("hls_litellm_socket.py", "hls_unix_sockets.py")
ACTIVE_CONTAINER_STATES = ("running", "restarting", "paused")


class StackLitellm(StackBase):
    """LiteLLM container lifecycle."""

    def _proxy_configuration(self) -> tuple[list[str], str]:
        """Validate config.yaml for the proxy container.

        Returns:
            The names of the environment variables that the container needs, and a
            fingerprint of everything that requires a new container if it changes.
        """
        try:
            config_text = Path(self.config.litellm_config).read_text(encoding="utf-8")
            raw_config: object = yaml.safe_load(config_text)
        except (OSError, yaml.YAMLError) as exc:
            raise RuntimeError(f"Cannot read LiteLLM configuration: {exc}") from exc
        if not isinstance(raw_config, dict):
            raise RuntimeError("LiteLLM configuration must contain a model_list")
        config_data = cast("dict[str, Any]", raw_config)
        if not isinstance(config_data.get("model_list"), list):
            raise RuntimeError("LiteLLM configuration must contain a model_list")
        raw_settings: object = config_data.get("litellm_settings", {})
        if not isinstance(raw_settings, dict):
            raise RuntimeError("litellm_settings must be a mapping")
        settings = cast("dict[str, Any]", raw_settings)
        callbacks: object = settings.get("callbacks", [])
        if not isinstance(callbacks, list) or not all(
            isinstance(item, str) for item in cast("list[object]", callbacks)
        ):
            raise RuntimeError(
                "litellm_settings.callbacks must be a list of strings"
            )
        callback = "hls_litellm_socket.socket_handler"
        if callback not in callbacks:
            raise RuntimeError(f"litellm_settings.callbacks must include {callback}")
        raw_general_settings: object = config_data.get("general_settings")
        if not isinstance(raw_general_settings, dict):
            raise RuntimeError("LiteLLM general_settings.master_key is required")
        general_settings = cast("dict[str, Any]", raw_general_settings)
        if not isinstance(general_settings.get("master_key"), str):
            raise RuntimeError("LiteLLM general_settings.master_key is required")
        master_key = dependencies.resolve_env_value(general_settings["master_key"])
        if not master_key or master_key == "sk-change-me":
            raise RuntimeError("Configure a non-placeholder LiteLLM master key")

        env_names: set[str] = set()

        def collect_env_names(value: object) -> None:
            """Find all os.environ/NAME references in nested YAML values."""
            if isinstance(value, dict):
                for item in cast("dict[object, object]", value).values():
                    collect_env_names(item)
            elif isinstance(value, list):
                for item in cast("list[object]", value):
                    collect_env_names(item)
            elif isinstance(value, str) and value.startswith("os.environ/"):
                name = value.removeprefix("os.environ/")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    raise RuntimeError(f"Invalid environment reference: {value!r}")
                if not os.environ.get(name):
                    raise RuntimeError(f"Missing LiteLLM environment variable: {name}")
                env_names.add(name)

        collect_env_names(config_data)
        fingerprint_hash = hashlib.sha256()
        fingerprint_hash.update(config_text.encode("utf-8"))
        fingerprint_hash.update(self.config.litellm_docker_image.encode("utf-8"))
        for key in sorted(env_names):
            fingerprint_hash.update(
                key.encode("utf-8") + b"\0" + os.environ[key].encode("utf-8") + b"\0"
            )
        # A running proxy keeps the code it loaded at start, so changed code needs
        # a new container.
        for module in PROXY_PLUGIN_MODULES:
            fingerprint_hash.update(Path(__file__).resolve().with_name(module).read_bytes())
        return sorted(env_names), fingerprint_hash.hexdigest()

    def _proxy_bind_mounts(self, socket_path: Path) -> tuple[BindMount, ...]:
        """Return (host path, container path, writable) for each mount."""
        root = dependencies.INSTALLED_BASE / "sockets"
        return (
            # The proxy may use all model sockets, but only create its own one.
            (str(root), "/s", False),
            (str(socket_path.parent), "/s/proxy", True),
            (str(Path(self.config.litellm_config).resolve()), "/plugin/config.yaml", False),
            *(
                (str(Path(__file__).resolve().with_name(module)), f"/plugin/{module}", False)
                for module in PROXY_PLUGIN_MODULES
            ),
        )

    def _validate_proxy_container(
        self, container_id: str, fingerprint: str, env_keys: list[str], image_id: str
    ) -> None:
        """Verify the immutable configuration and isolation before reuse."""
        result = dependencies.inspect_container(container_id)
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
            expected_env.update(PROXY_ENVIRONMENT)
            actual_env = dict(item.split("=", 1) for item in config["Env"])
            expected = set(self._proxy_bind_mounts(dependencies.litellm_socket_path()))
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
                    container_user_setting(config["User"]),
                    ("entrypoint", config["Entrypoint"], [PROXY_ENTRYPOINT]),
                    ("command", config["Cmd"], PROXY_COMMAND),
                    (
                        "environment matches image and configuration (values redacted)",
                        len(actual_env) == len(config["Env"])
                        and actual_env == expected_env,
                        True,
                    ),
                    *sandbox_settings(
                        host,
                        network_mode="none",
                        tmpfs=PROXY_TMPFS,
                    ),
                    (
                        "network attachments are isolated",
                        not (set(data["NetworkSettings"]["Networks"]) - {"none"}),
                        True,
                    ),
                    *bind_mount_settings(mounts, expected),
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

    def _plan_litellm_start(
        self, *, recreate: bool
    ) -> tuple[list[str], str, tuple[str, str] | None]:
        """Check proxy configuration before any batch services are changed.

        Returns:
            The required environment names, the configuration fingerprint and the
            existing container as (ID, state), or None if there is none.
        """
        require_non_root_invocation()
        env_keys, fingerprint = self._proxy_configuration()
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
            container_id, _ = proxy
            self._validate_proxy_container(
                container_id, fingerprint, env_keys, image_id
            )
        dependencies.validate_socket_root(dependencies.INSTALLED_BASE / "sockets")
        return env_keys, fingerprint, proxy

    def _wait_for_litellm_socket(
        self, container_id: str, socket_path: Path, *, timeout: float
    ) -> None:
        """Wait until the proxy accepts connections on its private socket."""
        deadline = time.monotonic() + timeout
        while True:
            state = self._docker_container_state(container_id)
            if state != "running":
                raise RuntimeError(f"LiteLLM container is {state or 'unavailable'}")
            try:
                try:
                    socket_exists = dependencies.secure_model_socket(socket_path)
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"Unsafe LiteLLM socket: {exc}") from exc
                if not socket_exists:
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
        """Show the isolation settings of the container."""
        dependencies.print_container_settings(
            "LiteLLM",
            self.config.litellm_docker_image,
            network="none",
            environment_note="without showing secrets",
            tmpfs_note="/tmp (64m, noexec, nosuid)",
        )

    def _create_litellm_container(
        self, env_keys: list[str], fingerprint: str, socket_path: Path
    ) -> subprocess.CompletedProcess[str]:
        """Create and start the container; the caller checks the result."""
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
            *sandbox_arguments(network_mode="none", tmpfs=PROXY_TMPFS),
            *bind_mount_arguments(self._proxy_bind_mounts(socket_path)),
        ]
        # Pass only the name, so Docker reads the value from this process and the
        # secret never appears in the command line.
        for env_name in env_keys:
            command.extend(["--env", env_name])
        command.extend(environment_arguments(PROXY_ENVIRONMENT))
        command.extend(
            [
                "--entrypoint",
                PROXY_ENTRYPOINT,
                self.config.litellm_docker_image,
                *PROXY_COMMAND,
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
        # Set only between start and readiness, so that a failure stops a container
        # started by this call, but never one that was already running.
        container_to_stop_on_failure: str | None = None
        try:
            self._print_litellm_container_settings()
            env_keys, fingerprint, proxy = self._plan_litellm_start(recreate=recreate)
            socket_path = dependencies.litellm_socket_path()
            dependencies.print(
                f"LiteLLM container: {dependencies.litellm_container_name()}"
            )
            dependencies.print(f"Socket: {socket_path}")
            dependencies.print("  Bind mounts:")
            dependencies.print(format_bind_mounts(self._proxy_bind_mounts(socket_path)))
            if dry_run:
                dependencies.print("Dry run only. LiteLLM was not started.")
                return
            container_id, state = proxy if proxy else (None, None)
            if container_id is not None and recreate:
                self.stop_litellm()
                dependencies.remove_replaced_container(container_id, "LiteLLM")
                container_id, state = None, None
            if container_id is not None and state == "running":
                self._wait_for_litellm_socket(
                    container_id, socket_path, timeout=timeout
                )
                dependencies.print("LiteLLM container is already running.")
            else:
                dependencies.prepare_model_socket(socket_path)
                if container_id is not None:
                    result = dependencies.run_command(
                        ["docker", "start", container_id], capture=True
                    )
                else:
                    result = self._create_litellm_container(
                        env_keys, fingerprint, socket_path
                    )
                if result.returncode:
                    raise RuntimeError(
                        f"Cannot start LiteLLM container: {result.stderr.strip()}"
                    )
                container_id = dependencies.require_container_id(
                    result.stdout, "LiteLLM"
                )
                container_to_stop_on_failure = container_id
                self._wait_for_litellm_socket(
                    container_id, socket_path, timeout=timeout
                )
                container_to_stop_on_failure = None
                dependencies.print("LiteLLM started.")
            log_path = self._docker_container_log_path(container_id)
            dependencies.print(f"Log file: {log_path or '(not available)'}")
            if follow_log:
                self.show_litellm_logs(tail="100", follow=True, show_log_path=False)
        except (RuntimeError, ValueError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot start LiteLLM: {exc}")
            if container_to_stop_on_failure is not None:
                result = dependencies.run_command(
                    ["docker", "stop", container_to_stop_on_failure], capture=True
                )
                if result.returncode:
                    dependencies.print(
                        "ERROR: Could not stop failed LiteLLM container: "
                        f"{result.stderr.strip()}"
                    )
            sys.exit(1)

    def stop_litellm(self, *, dry_run: bool = False) -> None:
        """Stop the verified LiteLLM container."""
        proxy = self._managed_litellm_container()
        if proxy is None or proxy[1] not in ACTIVE_CONTAINER_STATES:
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
            """Return the container ID while the container is still active."""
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
                [container_id] if state in ACTIVE_CONTAINER_STATES else []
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
