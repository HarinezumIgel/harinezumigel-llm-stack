"""Caddy ingress lifecycle for the launcher."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import time
from pathlib import Path

import hls_stack_support as dependencies
from hls_caddy import (
    INGRESS_LABEL,
    CaddyContainer,
    CaddyIngressConfig,
    prepare_ingress_files,
    validate_ingress_files,
)
from hls_caddy_tls import CaddyTLS
from hls_stack_base import StackBase
from hls_container_security import managed_container_identity
from hls_unix_sockets import prepare_socket_directory


class StackCaddy(StackBase):
    """Manage this installation's independently selected ingress container."""

    def _caddy_tls(self, spec: CaddyContainer) -> CaddyTLS:
        saved = CaddyTLS.resolve_directory(dependencies.INSTALLED_BASE, os.environ)
        return CaddyTLS(spec.data_dir, saved)

    def _caddy_spec(self) -> tuple[CaddyIngressConfig, CaddyContainer]:
        config = CaddyIngressConfig.from_environment(
            self.config.caddy_bind_host, self.config.caddy_http_port, os.environ
        )
        text = config.render()
        image = os.environ.get("CADDY_DOCKER_IMAGE", "")
        root = dependencies.INSTALLED_BASE
        fingerprint = hashlib.sha256((image + "\0" + text).encode()).hexdigest()
        spec = CaddyContainer(
            dependencies.litellm_container_identity(),
            image,
            dependencies.litellm_socket_path().parent,
            root / "Caddy" / "Launcher_Caddyfile",
            root / "Caddy" / "data",
            fingerprint,
        )
        spec.command()
        return config, spec

    def _managed_caddy_container(self) -> tuple[str, str] | None:
        identity = dependencies.litellm_container_identity()
        name = f"hls-caddy-{identity[:32]}"
        if name not in self._docker_list_container_names(all_containers=True):
            return None
        result = dependencies.run_command(
            ["docker", "inspect", "-f", "{{json .}}", name], capture=True
        )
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
            result = dependencies.run_command(
                ["docker", "inspect", "-f", "{{json .}}", container[0]], capture=True
            )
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
        self._litellm_ingress_state()
        return config, spec, container

    def _wait_for_caddy(
        self,
        container_id: str,
        config: CaddyIngressConfig,
        tls: CaddyTLS,
        *,
        timeout: float,
    ) -> None:
        deadline = time.monotonic() + min(timeout, 30)
        endpoints: list[tuple[str, int]] = []
        if config.mode in ("http", "both"):
            endpoints.append(("http", config.http_port))
        if config.mode in ("https", "both"):
            endpoints.append(("https", config.https_port))
        for scheme, port in endpoints:
            while True:
                state = self._docker_container_state(container_id)
                if state != "running":
                    raise RuntimeError(f"Caddy container is {state or 'unavailable'}")
                try:
                    host = config.bind_host
                    if host in ("0.0.0.0", "::"):
                        host = "127.0.0.1" if host == "0.0.0.0" else "::1"
                    if scheme == "https":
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
        dependencies.print("Caddy required container settings:")
        dependencies.print(
            f"  Image: {os.environ.get('CADDY_DOCKER_IMAGE', '(not configured)')}"
        )
        dependencies.print(
            f"  User: {os.getuid()}:{os.getgid()}; network: host; IPC: private"
        )
        dependencies.print(
            "  Read-only root; all capabilities dropped; no-new-privileges; PID limit: 128"
        )
        dependencies.print(
            "  Not privileged; no added capabilities, published ports or devices; private PID namespace"
        )
        dependencies.print(
            "  Restart policy: no; automatic removal: false; environment verified on reuse"
        )
        dependencies.print(
            "  tmpfs: /tmp (64m) and /config (16m), noexec, nosuid; Docker logs: json-file, 10m x 3"
        )
        dependencies.print(
            "  Mounts: proxy socket and Caddyfile read-only; CA data writable"
        )

    def _print_caddy_ingress_settings(
        self, config: CaddyIngressConfig, spec: CaddyContainer
    ) -> None:
        dependencies.print(f"Caddy container: {spec.name}")
        dependencies.print(f"Ingress mode: {config.mode}; bind: {config.bind_host}")
        dependencies.print(f"  Launcher Caddyfile: {spec.config_file}")
        dependencies.print(f"  Caddy data: {spec.data_dir}")
        if config.mode in ("http", "both"):
            dependencies.print(f"  HTTP port: {config.http_port}")
        if config.mode in ("https", "both"):
            dependencies.print(f"  HTTPS port: {config.https_port}")
            dependencies.print(f"  CA certificate: {self._caddy_tls(spec).certificate}")
        dependencies.print(
            f"  LiteLLM UI: {'allowed' if config.allow_ui else 'blocked'}"
        )
        dependencies.print(f"  Request size limit: {config.max_body_mb} MB")
        dependencies.print(
            "WARNING: Host networking bypasses container network isolation; verify firewall rules."
        )
        if config.mode in ("http", "both"):
            dependencies.print(
                "WARNING: HTTP sends API keys and requests without encryption."
            )

    def _launch_caddy_container(
        self,
        config: CaddyIngressConfig,
        spec: CaddyContainer,
        container: tuple[str, str] | None,
    ) -> tuple[str, bool]:
        prepare_socket_directory(dependencies.litellm_socket_path())
        if container and container[1] == "running":
            return container[0], False
        if container:
            if container[1] not in ("created", "exited"):
                raise RuntimeError(f"Cannot start Caddy in state {container[1]}")
            result = dependencies.run_command(
                ["docker", "start", container[0]], capture=True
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
        container_id = result.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
            raise RuntimeError("Docker returned an invalid Caddy container ID")
        return container_id, True

    def start_caddy(
        self,
        *,
        dry_run: bool = False,
        follow_log: bool = False,
        recreate: bool = False,
        timeout: float = 900,
    ) -> None:
        started: str | None = None
        try:
            self._print_caddy_container_settings()
            config, spec, container = self._plan_caddy_start(recreate=recreate)
            self._print_caddy_ingress_settings(config, spec)
            if dry_run:
                dependencies.print("Dry run only. Caddy was not started.")
                return
            tls = self._caddy_tls(spec)
            ca_state = tls.check()
            if (
                ca_state == "saved-only"
                and container
                and container[1] == "running"
                and not recreate
            ):
                raise RuntimeError(
                    "Caddy's CA files are missing while its container is running; stop Caddy first"
                )
            if ca_state == "internal-only":
                tls.save()
                self._report_saved_caddy_ca(tls.saved_dir)
            self._stop_litellm_ingress(dry_run=False)
            if container and recreate:
                self.stop_caddy()
                result = dependencies.run_command(
                    ["docker", "rm", container[0]], capture=True
                )
                if result.returncode:
                    raise RuntimeError(
                        f"Cannot remove Caddy container: {result.stderr.strip()}"
                    )
                dependencies.print(
                    "Recreation removed the previous Caddy container and its Docker logs."
                )
                container = None
            if container and tls.check() == "saved-only":
                tls.restore()
            container_id, newly_started = self._launch_caddy_container(
                config, spec, container
            )
            if newly_started:
                started = container_id
            self._wait_for_caddy(container_id, config, tls, timeout=timeout)
            ca_state = tls.check()
            if ca_state == "internal-only":
                tls.save()
                self._report_saved_caddy_ca(tls.saved_dir)
                ca_state = "matching"
            if config.mode in ("https", "both") and ca_state != "matching":
                raise RuntimeError("Caddy CA is missing after HTTPS startup")
            if ca_state == "matching":
                dependencies.print("Caddy CA matches its persistent copy.")
                dependencies.print(
                    f"Caddy CA certificate SHA-256 fingerprint: {tls.fingerprint()}"
                )
            started = None
            dependencies.print("Caddy ingress is ready.")
            if follow_log:
                self.show_caddy_logs(tail="100", follow=True, show_log_path=False)
        except (RuntimeError, ValueError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot start Caddy: {exc}")
            if started is not None:
                result = dependencies.run_command(
                    ["docker", "stop", started], capture=True
                )
                if result.returncode:
                    dependencies.print(
                        f"ERROR: Cannot stop failed Caddy container: {result.stderr.strip()}"
                    )
            sys.exit(1)

    def _report_saved_caddy_ca(self, saved_dir: Path) -> None:
        dependencies.print(
            "WARNING: Created a persistent copy of Caddy's CA certificate and private key.\n"
            f"Distribute the public certificate to clients using a trusted channel: {saved_dir / CaddyTLS.CERTIFICATE}\n"
            "Keep root.key private and securely backed up."
        )

    def stop_caddy(self, *, dry_run: bool = False) -> None:
        try:
            container = self._managed_caddy_container()
            if container is None or container[1] in ("created", "exited", "dead"):
                dependencies.print("No running managed Caddy container found.")
                return
            if dry_run:
                dependencies.print("Dry run only. Caddy was not stopped.")
                return
            result = dependencies.run_command(
                ["docker", "stop", container[0]], capture=True
            )
            if result.returncode:
                raise RuntimeError(
                    f"Cannot stop Caddy container: {result.stderr.strip()}"
                )

            def remaining() -> list[str]:
                current = self._managed_caddy_container()
                return (
                    [current[0]]
                    if current and current[1] not in ("created", "exited", "dead")
                    else []
                )

            self._wait_for_stop("Caddy", remaining)
        except (RuntimeError, OSError) as exc:
            dependencies.print(f"ERROR: Cannot stop Caddy: {exc}")
            sys.exit(1)

    def show_caddy_logs(self, *, tail: str, follow: bool, show_log_path: bool) -> None:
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
        container = self._managed_caddy_container()
        if container is None:
            dependencies.print("No managed Caddy container found.")
            return
        path = self._docker_container_log_path(container[0])
        dependencies.print(
            f"\nCaddy\n  state:    {container[1]}\n  log_path: {path or '(not available)'}\n"
        )

    def clean_caddy_logs(self, *, dry_run: bool = False) -> None:
        container = self._managed_caddy_container()
        if container is None:
            dependencies.print("No managed Caddy container found.")
            return
        self._clean_docker_logs(
            [container[0]], dry_run=dry_run, require_path=True, service="Caddy"
        )
