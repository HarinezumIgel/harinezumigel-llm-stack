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
from hls_container_security import (
    BindMount,
    bind_mount_arguments,
    bind_mount_settings,
    container_user_setting,
    require_container_settings,
    environment_arguments,
    require_non_root_invocation,
    sandbox_arguments,
    sandbox_settings,
)

INGRESS_LABEL = "org.harinezumigel.llm-stack.ingress"
CONFIG_LABEL = "org.harinezumigel.llm-stack.ingress-config"

# command() starts the container with these values and validate_inspect() checks
# for the same values before reuse, so both must read them from here.
CADDY_COMMAND = [
    "caddy",
    "run",
    "--config",
    "/etc/caddy/Launcher_Caddyfile",
    "--adapter",
    "caddyfile",
]
CADDY_ENVIRONMENT = {
    "HOME": "/tmp",
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "XDG_DATA_HOME": "/data",
    "XDG_CONFIG_HOME": "/config",
}
CADDY_TMPFS = {
    "/tmp": "rw,noexec,nosuid,size=64m",
    "/config": "rw,noexec,nosuid,size=16m",
}


def caddy_container_name(identity: str) -> str:
    """Return the container name reserved for an installation."""
    return f"hls-caddy-{identity[:32]}"


def loopback_for_wildcard(host: str) -> str:
    """Return an address a local client can connect to.

    0.0.0.0 and :: mean "listen everywhere"; they are not valid destinations.
    """
    if host == "0.0.0.0":
        return "127.0.0.1"
    if host == "::":
        return "::1"
    return host


def bracket_ipv6(host: str) -> str:
    """Wrap an IPv6 address in the brackets that URLs require."""
    return f"[{host}]" if ":" in host else host


def validate_caddy_image(image: str) -> None:
    """Require a digest, so the image cannot change unnoticed."""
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

    @property
    def http_enabled(self) -> bool:
        """Whether Caddy serves plain HTTP."""
        return self.mode in ("http", "both")

    @property
    def https_enabled(self) -> bool:
        """Whether Caddy serves HTTPS."""
        return self.mode in ("https", "both")

    def listeners(self) -> list[tuple[str, int]]:
        """Return (scheme, port) for each enabled listener, HTTP first."""
        listeners: list[tuple[str, int]] = []
        if self.http_enabled:
            listeners.append(("http", self.http_port))
        if self.https_enabled:
            listeners.append(("https", self.https_port))
        return listeners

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
        if self.http_enabled:
            ports.append(("CADDY_HTTP_PORT", self.http_port))
        if self.https_enabled:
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
        for scheme, port in self.listeners():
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
        """The container name of this installation."""
        return caddy_container_name(self.identity)

    def bind_mounts(self) -> tuple[BindMount, ...]:
        """Return (host path, container path, writable) for each mount."""
        return (
            (str(self.socket_dir), "/s/proxy", False),
            (str(self.config_file), "/etc/caddy/Launcher_Caddyfile", False),
            (str(self.data_dir), "/data", True),
        )

    def command(self) -> list[str]:
        """Construct a no-pull, host-network container command."""
        if not re.fullmatch(r"[0-9a-f]{64}", self.identity):
            raise ValueError("Invalid ingress installation identity")
        if not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise ValueError("Invalid ingress configuration fingerprint")
        validate_caddy_image(self.image)
        require_non_root_invocation()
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
            *sandbox_arguments(network_mode="host", tmpfs=CADDY_TMPFS),
            *bind_mount_arguments(self.bind_mounts()),
            *environment_arguments(CADDY_ENVIRONMENT),
            self.image,
            *CADDY_COMMAND,
        ]

    def validate_inspect(self, data: dict[str, Any], image_id: str) -> None:
        """Refuse reuse if the container differs from the intended sandbox."""
        try:
            config = data["Config"]
            host = data["HostConfig"]
            mounts = data["Mounts"]
            labels = config["Labels"]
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
                    container_user_setting(config["User"]),
                    ("entrypoint", config["Entrypoint"] in (None, []), True),
                    (
                        "command",
                        config["Cmd"],
                        CADDY_COMMAND,
                    ),
                    (
                        "environment matches baseline",
                        (
                            not set(environment)
                            # The official image adds CADDY_VERSION itself.
                            - {*CADDY_ENVIRONMENT, "CADDY_VERSION"}
                            and len(environment) == len(config["Env"])
                            and all(
                                environment.get(name) == value
                                for name, value in CADDY_ENVIRONMENT.items()
                            )
                        ),
                        True,
                    ),
                    *sandbox_settings(
                        host,
                        network_mode="host",
                        tmpfs=CADDY_TMPFS,
                    ),
                    *bind_mount_settings(mounts, set(self.bind_mounts())),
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
        """Create or open a directory that only this user may access."""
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
