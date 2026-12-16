#!/usr/bin/env python3
"""Forward a host TCP listener to an isolated LiteLLM Unix socket."""

import argparse
import asyncio
import ipaddress
import logging
import os
import socket
from pathlib import Path


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()
        await writer.drain()


async def forward(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, socket_path: Path
) -> None:
    """Forward both directions until the peers finish or the connection fails."""
    backend_writer: asyncio.StreamWriter | None = None
    tasks: list[asyncio.Task[None]] = []
    try:
        backend_reader, backend_writer = await asyncio.open_unix_connection(socket_path)
        tasks = [
            asyncio.create_task(_copy(reader, backend_writer)),
            asyncio.create_task(_copy(backend_reader, writer)),
        ]
        await asyncio.gather(*tasks)
    except (OSError, asyncio.IncompleteReadError) as exc:
        logging.warning("Ingress connection failed: %s", exc)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for stream in (writer, backend_writer):
            if stream is not None:
                stream.close()
                try:
                    await stream.wait_closed()
                except OSError as exc:
                    logging.warning("Failed to close ingress connection: %s", exc)


async def serve(host: str, port: int, socket_path: Path) -> None:
    """Bind exactly the configured IP family and serve until interrupted."""
    address = ipaddress.ip_address(host)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    if not socket_path.is_absolute() or ".." in socket_path.parts:
        raise ValueError("Proxy socket path must be absolute and contain no '..'")
    family = socket.AF_INET if address.version == 4 else socket.AF_INET6
    listener = socket.socket(family, socket.SOCK_STREAM)
    server: asyncio.Server | None = None
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        listener.bind((str(address), port))
        listener.listen(socket.SOMAXCONN)
        listener.setblocking(False)
        server = await asyncio.start_server(
            lambda reader, writer: forward(reader, writer, socket_path),
            sock=listener,
        )
    finally:
        if server is None:
            listener.close()
    assert server is not None
    async with server:
        notify_socket = os.environ.get("NOTIFY_SOCKET")
        if notify_socket:
            notify_address = (
                "\0" + notify_socket[1:]
                if notify_socket.startswith("@")
                else notify_socket
            )
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
                notifier.connect(notify_address)
                notifier.sendall(b"READY=1")
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Literal host IP address")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--socket", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        asyncio.run(serve(args.host, args.port, args.socket))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: Cannot run LiteLLM ingress: {exc}\n")


if __name__ == "__main__":
    main()
