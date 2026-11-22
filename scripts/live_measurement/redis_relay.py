"""Dev fixed-destination Redis relay (crawler egress boundary, option a).

Listens on 127.0.0.1:6380 and forwards raw TCP to the deployment's Redis
Cloud endpoint — the single-label ``redis-relay`` host the crawler egress
boundary requires as the sanctioned internal bypass destination. Plain
byte pipe in both directions; Redis Cloud terminates its own TLS.

Run as the systemd unit ``agentnexus-redis-relay`` (see the unit create
command in the handoff). One-shot per connection, unbounded lifetime.
"""

from __future__ import annotations

import asyncio
import os
from urllib.parse import urlparse

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 6380


def _target() -> tuple[str, int]:
    from app.platform.config import get_settings  # noqa: PLC0415 — repo-root import

    parsed = urlparse(get_settings().REDIS_URL)
    return parsed.hostname or "", parsed.port or 6379


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except Exception:  # noqa: BLE001 — best-effort teardown
            pass


async def handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
    host, port = _target()
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(host, port)
    except OSError as exc:
        client_writer.close()
        print(f"relay: upstream connect failed ({host}:{port}): {exc}", flush=True)
        return
    await asyncio.gather(_pipe(client_reader, upstream_writer), _pipe(upstream_reader, client_writer))


async def main() -> None:
    server = await asyncio.start_server(handle, LISTEN_HOST, LISTEN_PORT)
    print(f"redis-relay listening on {LISTEN_HOST}:{LISTEN_PORT} -> {_target()[0]}:{_target()[1]}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
