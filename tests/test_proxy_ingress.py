"""Loopback-only tests for the LiteLLM ingress stream forwarder."""

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hls_proxy_ingress import forward, serve


class TestProxyIngress(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.socket_path = Path(self.temporary.name) / "proxy.sock"

    async def test_streams_both_directions_and_preserves_half_close(self) -> None:
        async def backend(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            self.assertEqual(await reader.readexactly(4), b"ping")
            writer.write(b"pong")
            await writer.drain()
            self.assertEqual(await reader.read(), b"")
            writer.write(b"done")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        unix_server = await asyncio.start_unix_server(backend, path=self.socket_path)
        tcp_server = await asyncio.start_server(
            lambda reader, writer: forward(reader, writer, self.socket_path),
            "127.0.0.1",
            0,
        )
        try:
            port = tcp_server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"ping")
            await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.readexactly(4), 2), b"pong")
            writer.write_eof()
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"done")
            writer.close()
            await writer.wait_closed()
        finally:
            tcp_server.close()
            unix_server.close()
            await tcp_server.wait_closed()
            await unix_server.wait_closed()

    async def test_missing_backend_closes_connection_and_reports_error(self) -> None:
        server = await asyncio.start_server(
            lambda reader, writer: forward(reader, writer, self.socket_path),
            "127.0.0.1",
            0,
        )
        try:
            port = server.sockets[0].getsockname()[1]
            with self.assertLogs(level="WARNING") as logs:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
                writer.close()
                await writer.wait_closed()
            self.assertIn("Ingress connection failed", logs.output[0])
        finally:
            server.close()
            await server.wait_closed()

    async def test_independent_connections_run_concurrently(self) -> None:
        both_connected = asyncio.Event()
        connected = 0

        async def backend(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            nonlocal connected
            connected += 1
            if connected == 2:
                both_connected.set()
            await both_connected.wait()
            writer.write(await reader.readexactly(1))
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        unix_server = await asyncio.start_unix_server(backend, path=self.socket_path)
        tcp_server = await asyncio.start_server(
            lambda reader, writer: forward(reader, writer, self.socket_path),
            "127.0.0.1",
            0,
        )
        try:
            port = tcp_server.sockets[0].getsockname()[1]

            async def request(value: bytes) -> bytes:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    writer.write(value)
                    await writer.drain()
                    return await reader.readexactly(1)
                finally:
                    writer.close()
                    await writer.wait_closed()

            responses = await asyncio.wait_for(
                asyncio.gather(request(b"a"), request(b"b")), 2
            )
            self.assertEqual(responses, [b"a", b"b"])
        finally:
            tcp_server.close()
            unix_server.close()
            await tcp_server.wait_closed()
            await unix_server.wait_closed()

    async def test_invalid_listener_configuration_is_rejected(self) -> None:
        for host, port, path in (
            ("localhost", 4000, self.socket_path),
            ("127.0.0.1", 0, self.socket_path),
            ("127.0.0.1", 4000, Path("relative.sock")),
        ):
            with self.subTest(host=host, port=port, path=path):
                with self.assertRaises(ValueError):
                    await serve(host, port, path)


if __name__ == "__main__":
    unittest.main()
