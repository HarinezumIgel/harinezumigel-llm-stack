"""Caddy ingress configuration for the isolated LiteLLM proxy."""

from __future__ import annotations

import ipaddress
import os
import re
import secrets
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hls_unix_sockets import (
    _open_trusted_directory,
)  # pyright: ignore[reportPrivateUsage]
from hls_container_security import require_container_settings, sandbox_settings

INGRESS_LABEL = "org.harinezumigel.llm-stack.ingress"
CONFIG_LABEL = "org.harinezumigel.llm-stack.ingress-config"


def validate_caddy_image(image: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}", image):
        raise ValueError("CADDY_DOCKER_IMAGE must include a sha256 digest")


@dataclass(frozen=True)
class CaddyIngressConfig:
    """Listener settings for the launcher-managed Caddy container."""

    bind_host: str
    http_port: int
    https_port: int = 4443
    mode: str = "https"
    allow_ui: bool = False
    max_body_mb: int = 256

    @classmethod
    def from_environment(
        cls, bind_host: str, http_port: int, environment: Mapping[str, str]
    ) -> CaddyIngressConfig:
        """Parse ingress options without silently accepting invalid values."""
        mode = environment.get("CADDY_INGRESS_MODE", "https").strip().lower()
        allow_ui = environment.get("CADDY_ALLOW_UI", "false").strip().lower()
        if allow_ui not in ("true", "false"):
            raise ValueError("CADDY_ALLOW_UI must be true or false")
        try:
            https_port = int(environment.get("CADDY_HTTPS_PORT", "4443"))
            max_body_mb = int(environment.get("CADDY_MAX_REQUEST_MB", "256"))
        except ValueError as exc:
            raise ValueError("Ingress port and request limit must be integers") from exc
        config = cls(
            bind_host, http_port, https_port, mode, allow_ui == "true", max_body_mb
        )
        config.render()
        return config

    def render(self) -> str:
        """Validate settings and render a Caddyfile with a Unix-socket upstream."""
        try:
            address = ipaddress.ip_address(self.bind_host)
        except ValueError as exc:
            raise ValueError("CADDY_BIND_HOST must be a literal IP address") from exc
        if address.version == 6 and address.scope_id is not None:
            raise ValueError("Scoped IPv6 addresses are not supported for ingress")
        if self.mode not in ("http", "https", "both"):
            raise ValueError("CADDY_INGRESS_MODE must be http, https, or both")
        ports: list[tuple[str, int]] = []
        if self.mode in ("http", "both"):
            ports.append(("CADDY_HTTP_PORT", self.http_port))
        if self.mode in ("https", "both"):
            if address.is_unspecified:
                raise ValueError(
                    "HTTPS requires a specific CADDY_BIND_HOST IP for the certificate"
                )
            ports.append(("CADDY_HTTPS_PORT", self.https_port))
        for name, port in ports:
            if (
                isinstance(port, bool)
                or not isinstance(port, int)
                or not 1024 <= port <= 65535
            ):
                raise ValueError(f"{name} must be a port between 1024 and 65535")
        if len(ports) == 2 and ports[0][1] == ports[1][1]:
            raise ValueError("HTTP and HTTPS ingress ports must be different")
        if (
            isinstance(self.max_body_mb, bool)
            or not isinstance(self.max_body_mb, int)
            or self.max_body_mb < 1
        ):
            raise ValueError(
                "Ingress request size limit must be a positive number of MB"
            )

        host = f"[{address}]" if address.version == 6 else str(address)
        lines = [
            "{",
            "    admin off",
            "    persist_config off",
            "    auto_https disable_redirects",
            "    skip_install_trust",
            "    servers {",
            "        timeouts {",
            "            read_header 15s",
            "            idle 2m",
            "        }",
            "    }",
            "}",
            "",
        ]
        for scheme, port in (
            (("http", self.http_port),)
            if self.mode == "http"
            else (
                (("https", self.https_port),)
                if self.mode == "https"
                else (("http", self.http_port), ("https", self.https_port))
            )
        ):
            # A wildcard is a bind address, not an HTTP Host matcher.
            site = f":{port}" if address.is_unspecified else f"{host}:{port}"
            lines.append(f"{scheme}://{site} {{")
            lines.append(f"    bind {address}")
            if scheme == "https":
                lines.append("    tls internal")
            lines.extend(
                [
                    "    @hls_ready path /__hls_ingress_ready",
                    '    respond @hls_ready "HLS ingress ready" 200',
                ]
            )
            if not self.allow_ui:
                lines.extend(
                    ["    @admin path /ui /ui/*", '    respond @admin "Not found" 404']
                )
            lines.extend(
                [
                    "    request_body {",
                    f"        max_size {self.max_body_mb}MB",
                    "    }",
                    "    reverse_proxy unix//s/proxy/model.sock {",
                    "        header_up -Forwarded",
                    "        header_up X-Forwarded-For {remote_host}",
                    "        header_up X-Forwarded-Host {host}",
                    "        header_up X-Forwarded-Proto {scheme}",
                    "    }",
                    "}",
                    "",
                ]
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class CaddyContainer:
    """Container settings derived from a validated installation."""

    identity: str
    image: str
    socket_dir: Path
    config_file: Path
    data_dir: Path
    fingerprint: str

    @property
    def name(self) -> str:
        return f"hls-caddy-{self.identity[:32]}"

    def command(self) -> list[str]:
        """Construct a no-pull, host-network container command."""
        if not re.fullmatch(r"[0-9a-f]{64}", self.identity):
            raise ValueError("Invalid ingress installation identity")
        if not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise ValueError("Invalid ingress configuration fingerprint")
        validate_caddy_image(self.image)
        if os.getuid() == 0:
            raise ValueError("Caddy ingress must be launched by a non-root user")
        for path in (self.socket_dir, self.config_file, self.data_dir):
            if not path.is_absolute() or ".." in path.parts or "," in str(path):
                raise ValueError(f"Invalid Caddy mount path: {path}")
        return [
            "docker",
            "run",
            "-d",
            "--pull=never",
            "--name",
            self.name,
            "--label",
            f"{INGRESS_LABEL}={self.identity}",
            "--label",
            f"{CONFIG_LABEL}={self.fingerprint}",
            "--network=host",
            "--ipc=private",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit",
            "128",
            "--log-driver=json-file",
            "--log-opt=max-size=10m",
            "--log-opt=max-file=3",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--tmpfs",
            "/config:rw,noexec,nosuid,size=16m",
            "--mount",
            f"type=bind,src={self.socket_dir},dst=/s/proxy,readonly",
            "--mount",
            f"type=bind,src={self.config_file},dst=/etc/caddy/Launcher_Caddyfile,readonly",
            "--mount",
            f"type=bind,src={self.data_dir},dst=/data",
            "--env",
            "HOME=/tmp",
            "--env",
            "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "--env",
            "XDG_DATA_HOME=/data",
            "--env",
            "XDG_CONFIG_HOME=/config",
            self.image,
            "caddy",
            "run",
            "--config",
            "/etc/caddy/Launcher_Caddyfile",
            "--adapter",
            "caddyfile",
        ]

    def validate_inspect(self, data: dict[str, Any], image_id: str) -> None:
        """Refuse reuse if the container differs from the intended sandbox."""
        try:
            config = data["Config"]
            host = data["HostConfig"]
            mounts = data["Mounts"]
            labels = config["Labels"]
            expected_mounts = {
                (str(self.socket_dir), "/s/proxy", False),
                (str(self.config_file), "/etc/caddy/Launcher_Caddyfile", False),
                (str(self.data_dir), "/data", True),
            }
            actual_mounts = {
                (mount["Source"], mount["Destination"], mount["RW"])
                for mount in mounts
                if mount["Type"] == "bind"
            }
            environment = dict(item.split("=", 1) for item in config["Env"])
            require_container_settings(
                [
                    ("container name", data["Name"], f"/{self.name}"),
                    (
                        "installation identity",
                        labels.get(INGRESS_LABEL) == self.identity,
                        True,
                    ),
                    (
                        "configuration fingerprint",
                        labels.get(CONFIG_LABEL) == self.fingerprint,
                        True,
                    ),
                    ("image", config["Image"], self.image),
                    ("image ID", data["Image"], image_id),
                    ("user", config["User"], f"{os.getuid()}:{os.getgid()}"),
                    ("entrypoint", config["Entrypoint"] in (None, []), True),
                    (
                        "command",
                        config["Cmd"],
                        [
                            "caddy",
                            "run",
                            "--config",
                            "/etc/caddy/Launcher_Caddyfile",
                            "--adapter",
                            "caddyfile",
                        ],
                    ),
                    (
                        "environment matches baseline",
                        (
                            not set(environment)
                            - {
                                "PATH",
                                "CADDY_VERSION",
                                "HOME",
                                "XDG_DATA_HOME",
                                "XDG_CONFIG_HOME",
                            }
                            and len(environment) == len(config["Env"])
                            and environment.get("HOME") == "/tmp"
                            and environment.get("PATH")
                            == "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                            and environment.get("XDG_DATA_HOME") == "/data"
                            and environment.get("XDG_CONFIG_HOME") == "/config"
                        ),
                        True,
                    ),
                    *sandbox_settings(
                        host,
                        network_mode="host",
                        tmpfs={
                            "/tmp": "rw,noexec,nosuid,size=64m",
                            "/config": "rw,noexec,nosuid,size=16m",
                        },
                    ),
                    ("mount count", len(mounts), len(expected_mounts)),
                    ("bind mounts", sorted(actual_mounts), sorted(expected_mounts)),
                ]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot safely reuse Caddy container: {exc}") from exc


def prepare_ingress_files(
    install_root: Path, caddyfile: str, data_dir: Path
) -> tuple[Path, Path]:
    """Create private Caddy state and atomically write its configuration."""
    parent = _open_trusted_directory(install_root)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

    def open_private(directory: int, component: str) -> int:
        created = False
        try:
            os.mkdir(component, 0o700, dir_fd=directory)
            created = True
        except FileExistsError:
            pass
        child = os.open(component, flags, dir_fd=directory)
        valid = False
        try:
            if created:
                os.fchmod(child, 0o700)
            info = os.fstat(child)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError(
                    f"Ingress directory must be owned by this user and mode 0700: {component}"
                )
            valid = True
        finally:
            if not valid:
                os.close(child)
        return child

    try:
        ingress = open_private(parent, "Caddy")
        try:
            data_parent = _open_trusted_directory(data_dir.parent)
            try:
                data = open_private(data_parent, data_dir.name)
                os.close(data)
            finally:
                os.close(data_parent)
            name = f".caddyfile-{secrets.token_hex(16)}"
            fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=ingress,
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    os.fchmod(file.fileno(), 0o600)
                    file.write(caddyfile)
                os.replace(
                    name, "Launcher_Caddyfile", src_dir_fd=ingress, dst_dir_fd=ingress
                )
            finally:
                try:
                    os.unlink(name, dir_fd=ingress)
                except FileNotFoundError:
                    pass
        finally:
            os.close(ingress)
    finally:
        os.close(parent)
    return install_root / "Caddy" / "Launcher_Caddyfile", data_dir


def validate_ingress_files(install_root: Path, caddyfile: str, data_dir: Path) -> None:
    """Verify the files mounted by an existing container before reusing it."""
    ingress_path = install_root / "Caddy"
    ingress = _open_trusted_directory(ingress_path)
    try:
        info = os.fstat(ingress)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError(
                f"Ingress directory must be user-owned and mode 0700: {ingress_path}"
            )
        data = _open_trusted_directory(data_dir)
        try:
            info = os.fstat(data)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError(
                    "Ingress data directory must be user-owned and mode 0700"
                )
        finally:
            os.close(data)
        fd = os.open(
            "Launcher_Caddyfile",
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
            dir_fd=ingress,
        )
        with os.fdopen(fd, "r", encoding="utf-8") as file:
            info = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o600
                or file.read() != caddyfile
            ):
                raise ValueError(
                    "Caddyfile differs or has unsafe ownership or permissions"
                )
    finally:
        os.close(ingress)
