"""Caddy ingress lifecycle for the launcher."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import sys
import time
from pathlib import Path

import hls_stack_support as dependencies
from hls_caddy import (
    INGRESS_LABEL,
    CaddyContainer,
    CaddyIngressConfig,
    caddy_container_name,
    loopback_for_wildcard,
    prepare_ingress_files,
    validate_ingress_files,
)
from hls_caddy_tls import CaddyTLS
from hls_stack_base import StackBase
from hls_container_security import format_bind_mounts, managed_container_identity
from hls_unix_sockets import prepare_socket_directory


INACTIVE_CONTAINER_STATES = ("created", "exited", "dead")


class StackCaddy(StackBase):
    """Manage this installation's independently selected ingress container."""

    def _caddy_tls(self, spec: CaddyContainer) -> CaddyTLS:
        """Return the CA of this container and its persistent copy."""
        saved_ca_dir = CaddyTLS.resolve_directory(
            dependencies.INSTALLED_BASE, os.environ
        )
        return CaddyTLS(spec.data_dir, saved_ca_dir)

    def _caddy_spec(self) -> tuple[CaddyIngressConfig, CaddyContainer]:
        """Return the ingress settings and the container derived from them.

        Raises:
            ValueError: If a setting is invalid.
        """
        config = CaddyIngressConfig.from_environment(
            self.config.caddy_bind_host, self.config.caddy_http_port, os.environ
        )
        caddyfile_text = config.render()
        image = os.environ.get("CADDY_DOCKER_IMAGE", "")
        root = dependencies.INSTALLED_BASE
        # A new image or Caddyfile changes this value and requires a new container.
        fingerprint = hashlib.sha256(
            (image + "\0" + caddyfile_text).encode()
        ).hexdigest()
        spec = CaddyContainer(
            dependencies.litellm_container_identity(),
            image,
            dependencies.litellm_socket_path().parent,
            root / "Caddy" / "Launcher_Caddyfile",
            root / "Caddy" / "data",
            fingerprint,
        )
        spec.command()  # Validates the settings; the command is not needed yet.
        return config, spec

    def _managed_caddy_container(self) -> tuple[str, str] | None:
        """Return the verified container ID and state, or None if there is none.

        Raises:
            RuntimeError: If the container does not belong to this installation.
        """
        identity = dependencies.litellm_container_identity()
        name = caddy_container_name(identity)
        if name not in self._docker_list_container_names(all_containers=True):
            return None
        result = dependencies.inspect_container(name)
        try:
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Docker inspect failed")
            return managed_container_identity(
                result.stdout,
                name,
                INGRESS_LABEL,
                identity,
                allowed_states=(
                    "created",
                    "running",
                    "paused",
                    "restarting",
                    "exited",
                    "dead",
                ),
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                f"Cannot safely manage Caddy container {name}: {exc}"
            ) from exc

    def _plan_caddy_start(
        self, *, recreate: bool
    ) -> tuple[CaddyIngressConfig, CaddyContainer, tuple[str, str] | None]:
        """Check the CA, image and existing container without changing anything.

        Raises:
            RuntimeError: If the existing container must be recreated.
        """
        config, spec = self._caddy_spec()
        self._caddy_tls(spec).check()
        dependencies.validate_socket_root(dependencies.INSTALLED_BASE / "sockets")
        image_id = dependencies.PreflightChecks(
            spec.image, dependencies.run_command
        ).check_image_available(include_id=True)
        if image_id is None:
            raise RuntimeError("Cannot determine Caddy image ID")
        container = self._managed_caddy_container()
        if container and not recreate:
            container_id, _ = container
            result = dependencies.inspect_container(container_id)
            if result.returncode:
                raise RuntimeError(
                    f"Cannot inspect Caddy container: {result.stderr.strip()}"
                )
            try:
                spec.validate_inspect(json.loads(result.stdout), image_id)
                validate_ingress_files(
                    dependencies.INSTALLED_BASE, config.render(), spec.data_dir
                )
            except (ValueError, OSError) as exc:
                raise RuntimeError(
                    f"Cannot reuse Caddy: {exc}; "
                    f"use {dependencies.program_name()} caddy --start --recreate"
                ) from exc
        return config, spec, container

    def _wait_for_caddy(
        self,
        container_id: str,
        config: CaddyIngressConfig,
        tls: CaddyTLS,
        *,
        timeout: float,
    ) -> None:
        """Wait until each enabled listener answers its readiness path."""
        # Caddy starts within seconds; do not wait as long as for a model.
        deadline = time.monotonic() + min(timeout, 30)
        host = loopback_for_wildcard(config.bind_host)
        for scheme, port in config.listeners():
            while True:
                state = self._docker_container_state(container_id)
                if state != "running":
                    raise RuntimeError(f"Caddy container is {state or 'unavailable'}")
                try:
                    if scheme == "https":
                        # Create it on each try: Caddy writes its CA only on
                        # first start, so the file may not exist yet.
                        context = tls.client_context(internal=True)
                        connection = http.client.HTTPSConnection(
                            host, port, timeout=1, context=context
                        )
                    else:
                        connection = http.client.HTTPConnection(host, port, timeout=1)
                    try:
                        connection.request("GET", "/__hls_ingress_ready")
                        response = connection.getresponse()
                        if (
                            response.status != 200
                            or response.read(64) != b"HLS ingress ready"
                        ):
                            raise OSError("Unexpected response from ingress listener")
                    finally:
                        connection.close()
                    break
                except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Caddy {scheme} listener did not become ready: {exc}"
                        ) from exc
                    time.sleep(0.25)

    def _print_caddy_container_settings(self) -> None:
        """Show the isolation settings of the container."""
        dependencies.print_container_settings(
            "Caddy",
            os.environ.get("CADDY_DOCKER_IMAGE", "(not configured)"),
            network="host",
            environment_note="on reuse",
            tmpfs_note="/tmp (64m) and /config (16m), noexec, nosuid",
        )

    def _print_caddy_ingress_settings(
        self, config: CaddyIngressConfig, spec: CaddyContainer
    ) -> None:
        """Show listeners, mounts and limits, with warnings about exposure."""
        dependencies.print(f"Caddy container: {spec.name}")
        dependencies.print(f"Ingress mode: {config.mode}; bind: {config.bind_host}")
        dependencies.print("  Bind mounts:")
        dependencies.print(format_bind_mounts(spec.bind_mounts()))
        if config.http_enabled:
            dependencies.print(f"  HTTP port: {config.http_port}")
        if config.https_enabled:
            dependencies.print(f"  HTTPS port: {config.https_port}")
            dependencies.print(f"  CA certificate: {self._caddy_tls(spec).certificate}")
        dependencies.print(
            f"  LiteLLM UI: {'allowed' if config.allow_ui else 'blocked'}"
        )
        dependencies.print(f"  Request size limit: {config.max_body_mb} MB")
        dependencies.print(
            "WARNING: Host networking bypasses container network isolation; verify firewall rules."
        )
        if config.http_enabled:
            dependencies.print(
                "WARNING: HTTP sends API keys and requests without encryption."
            )

    def _launch_caddy_container(
        self,
        config: CaddyIngressConfig,
        spec: CaddyContainer,
        container: tuple[str, str] | None,
    ) -> tuple[str, bool]:
        """Start or create the container unless it is already running.

        Returns:
            The container ID and whether this call started it.
        """
        prepare_socket_directory(dependencies.litellm_socket_path())
        if container:
            container_id, state = container
            if state == "running":
                return container_id, False
            if state not in ("created", "exited"):
                raise RuntimeError(f"Cannot start Caddy in state {state}")
            result = dependencies.run_command(
                ["docker", "start", container_id], capture=True
            )
        else:
            prepare_ingress_files(
                dependencies.INSTALLED_BASE, config.render(), spec.data_dir
            )
            tls = self._caddy_tls(spec)
            if tls.check() == "saved-only":
                tls.restore()
            result = dependencies.run_command(spec.command(), capture=True)
        if result.returncode:
            raise RuntimeError(f"Cannot start Caddy container: {result.stderr.strip()}")
        return dependencies.require_container_id(result.stdout, "Caddy"), True

    def start_caddy(
        self,
        *,
        dry_run: bool = False,
        follow_log: bool = False,
        recreate: bool = False,
        timeout: float = 900,
    ) -> None:
        """Start the ingress container and keep its CA and the saved copy in sync.

        Exits with status 1 on failure. A container started by this call is then
        stopped; one that was already running is left alone.
        """
        container_to_stop_on_failure: str | None = None
        try:
            self._print_caddy_container_settings()
            config, spec, container = self._plan_caddy_start(recreate=recreate)
            self._print_caddy_ingress_settings(config, spec)
            if dry_run:
                dependencies.print("Dry run only. Caddy was not started.")
                return
            tls = self._caddy_tls(spec)
            ca_state = tls.check()
            is_running = container is not None and container[1] == "running"
            if ca_state == "saved-only" and is_running and not recreate:
                raise RuntimeError(
                    "Caddy's CA files are missing while its container is running; "
                    "stop Caddy first"
                )
            # Save the CA before anything can remove it, so clients keep trusting it.
            if ca_state == "internal-only":
                tls.save()
                self._report_saved_caddy_ca(tls.saved_dir)
            if container and recreate:
                container_id, _ = container
                self.stop_caddy()
                dependencies.remove_replaced_container(container_id, "Caddy")
                container = None
            if container and tls.check() == "saved-only":
                tls.restore()
            container_id, newly_started = self._launch_caddy_container(
                config, spec, container
            )
            if newly_started:
                container_to_stop_on_failure = container_id
            self._wait_for_caddy(container_id, config, tls, timeout=timeout)
            # On its first start Caddy has just created a new CA.
            ca_state = tls.check()
            if ca_state == "internal-only":
                tls.save()
                self._report_saved_caddy_ca(tls.saved_dir)
                ca_state = "matching"
            if config.https_enabled and ca_state != "matching":
                raise RuntimeError("Caddy CA is missing after HTTPS startup")
            if ca_state == "matching":
                dependencies.print("Caddy CA matches its persistent copy.")
                dependencies.print(
                    f"Caddy CA certificate SHA-256 fingerprint: {tls.fingerprint()}"
                )
            container_to_stop_on_failure = None
            dependencies.print("Caddy ingress is ready.")
            if follow_log:
                self.show_caddy_logs(tail="100", follow=True, show_log_path=False)
        except (RuntimeError, ValueError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot start Caddy: {exc}")
            if container_to_stop_on_failure is not None:
                result = dependencies.run_command(
                    ["docker", "stop", container_to_stop_on_failure], capture=True
                )
                if result.returncode:
                    dependencies.print(
                        f"ERROR: Cannot stop failed Caddy container: {result.stderr.strip()}"
                    )
            sys.exit(1)

    def _report_saved_caddy_ca(self, saved_dir: Path) -> None:
        """Tell the user to distribute and protect the CA files."""
        dependencies.print(
            "WARNING: Created a persistent copy of Caddy's CA certificate and private key.\n"
            f"Distribute the public certificate to clients using a trusted channel: {saved_dir / CaddyTLS.CERTIFICATE}\n"
            "Keep root.key private and securely backed up."
        )

    def stop_caddy(self, *, dry_run: bool = False) -> None:
        """Stop this installation's Caddy container; exit if that fails."""
        try:
            container = self._managed_caddy_container()
            if container is None or container[1] in INACTIVE_CONTAINER_STATES:
                dependencies.print("No running managed Caddy container found.")
                return
            container_id, _ = container
            if dry_run:
                dependencies.print("Dry run only. Caddy was not stopped.")
                return
            result = dependencies.run_command(
                ["docker", "stop", container_id], capture=True
            )
            if result.returncode:
                raise RuntimeError(
                    f"Cannot stop Caddy container: {result.stderr.strip()}"
                )

            def remaining() -> list[str]:
                current = self._managed_caddy_container()
                if current is None or current[1] in INACTIVE_CONTAINER_STATES:
                    return []
                return [current[0]]

            self._wait_for_stop("Caddy", remaining)
        except (RuntimeError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot stop Caddy: {exc}")
            sys.exit(1)

    def show_caddy_logs(self, *, tail: str, follow: bool, show_log_path: bool) -> None:
        """Show or follow the logs of the managed Caddy container."""
        container = self._managed_caddy_container()
        if container is None:
            dependencies.print("No managed Caddy container found.")
            return
        self.show_container_logs(
            container[0],
            tail=tail,
            follow=follow,
            show_log_path=show_log_path,
            source="Caddy",
        )

    def show_caddy_log_path(self) -> None:
        """Show the state and Docker log path of the container."""
        container = self._managed_caddy_container()
        if container is None:
            dependencies.print("No managed Caddy container found.")
            return
        container_id, state = container
        path = self._docker_container_log_path(container_id)
        dependencies.print(
            f"\nCaddy\n  state:    {state}\n  log_path: {path or '(not available)'}\n"
        )

    def clean_caddy_logs(self, *, dry_run: bool = False) -> None:
        """Truncate the Docker log of the managed Caddy container."""
        container = self._managed_caddy_container()
        if container is None:
            dependencies.print("No managed Caddy container found.")
            return
        self._clean_docker_logs(
            [container[0]], dry_run=dry_run, require_path=True, service="Caddy"
        )
