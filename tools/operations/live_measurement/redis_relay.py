"""Fixed-destination, mTLS Redis relay for the host-native crawler smoke.

This is intentionally a narrow TCP boundary: the listener is loopback-only,
every client must present a certificate signed by ``CLIENT_CA_FILE``, and the
upstream is read once from a 0600 URL file and must use ``rediss://``. The
upstream hostname and certificate chain are verified. Redis credentials stay
in the worker's client connection and are never copied into relay config.

Environment variables:
``REDIS_RELAY_UPSTREAM_URL_FILE`` (required) contains the provider URL.
``REDIS_RELAY_SERVER_CERT_FILE`` / ``REDIS_RELAY_SERVER_KEY_FILE`` (required)
contain the relay certificate and private key.
``REDIS_RELAY_CLIENT_CA_FILE`` (required) authenticates worker clients.
``REDIS_RELAY_UPSTREAM_CA_FILE`` optionally selects a CA bundle.
``REDIS_RELAY_LISTEN_HOST`` / ``REDIS_RELAY_LISTEN_PORT`` are loopback-only.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import ssl
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 6380
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
_CHUNK_SIZE = 64 * 1024


@dataclass(frozen=True, slots=True)
class RelayConfig:
    """Validated relay configuration with no secret-bearing fields."""

    listen_host: str
    listen_port: int
    upstream_host: str
    upstream_port: int
    upstream_ca_file: str | None
    server_cert_file: str
    server_key_file: str
    client_ca_file: str


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        message = f"{name} must be configured"
        raise ValueError(message)
    return value


def _secure_file(path_text: str, *, private: bool = False) -> str:
    path = Path(path_text).expanduser()
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        message = f"relay material is not a regular file: {path}"
        raise ValueError(message)
    if private and info.st_mode & 0o077:
        message = f"relay private key must not be group/world accessible: {path}"
        raise ValueError(message)
    return str(path)


def _read_upstream(path_text: str) -> tuple[str, int]:
    path = Path(_secure_file(path_text, private=True))
    value = path.read_text(encoding="utf-8").strip()
    parsed = urlparse(value)
    if parsed.scheme != "rediss" or parsed.hostname is None:
        message = "relay upstream URL must be an absolute rediss:// URL"
        raise ValueError(message)
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        message = "relay upstream URL must contain only scheme, host, and port"
        raise ValueError(message)
    return parsed.hostname, parsed.port or 6379


def load_config() -> RelayConfig:
    """Load fixed relay settings without printing credentials."""
    listen_host = os.environ.get("REDIS_RELAY_LISTEN_HOST", DEFAULT_LISTEN_HOST).strip()
    if listen_host not in _LOOPBACK_HOSTS:
        message = "REDIS_RELAY_LISTEN_HOST must be loopback-only"
        raise ValueError(message)
    listen_port = int(os.environ.get("REDIS_RELAY_LISTEN_PORT", str(DEFAULT_LISTEN_PORT)))
    if not 1024 <= listen_port <= 65535:
        message = "REDIS_RELAY_LISTEN_PORT must be between 1024 and 65535"
        raise ValueError(message)

    upstream_host, upstream_port = _read_upstream(_required_env("REDIS_RELAY_UPSTREAM_URL_FILE"))
    server_cert_file = _secure_file(_required_env("REDIS_RELAY_SERVER_CERT_FILE"))
    server_key_file = _secure_file(_required_env("REDIS_RELAY_SERVER_KEY_FILE"), private=True)
    client_ca_file = _secure_file(_required_env("REDIS_RELAY_CLIENT_CA_FILE"))
    upstream_ca_file = os.environ.get("REDIS_RELAY_UPSTREAM_CA_FILE", "").strip() or None
    if upstream_ca_file is not None:
        upstream_ca_file = _secure_file(upstream_ca_file)
    return RelayConfig(
        listen_host=listen_host,
        listen_port=listen_port,
        upstream_host=upstream_host,
        upstream_port=upstream_port,
        upstream_ca_file=upstream_ca_file,
        server_cert_file=server_cert_file,
        server_key_file=server_key_file,
        client_ca_file=client_ca_file,
    )


def _server_context(config: RelayConfig) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(config.server_cert_file, config.server_key_file)
    context.load_verify_locations(cafile=config.client_ca_file)
    return context


def _upstream_context(config: RelayConfig) -> ssl.SSLContext:
    context = ssl.create_default_context(cafile=config.upstream_ca_file)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(_CHUNK_SIZE):
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        return
    finally:
        if writer.can_write_eof():
            with suppress(ConnectionError, OSError):
                writer.write_eof()


async def _close(writer: asyncio.StreamWriter | None) -> None:
    if writer is None:
        return
    writer.close()
    with suppress(ConnectionError, OSError):
        await writer.wait_closed()


async def handle(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    *,
    config: RelayConfig,
    upstream_context: ssl.SSLContext,
) -> None:
    upstream_writer: asyncio.StreamWriter | None = None
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(
            config.upstream_host,
            config.upstream_port,
            ssl=upstream_context,
            server_hostname=config.upstream_host,
        )
        tasks = (
            asyncio.create_task(_copy(client_reader, upstream_writer)),
            asyncio.create_task(_copy(upstream_reader, client_writer)),
        )
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.gather(*done, return_exceptions=True)
    except (ConnectionError, OSError, ssl.SSLError):
        # Provider errors can contain endpoint details; never emit them.
        pass
    finally:
        await _close(upstream_writer)
        await _close(client_writer)


async def serve(config: RelayConfig) -> None:
    server_context = _server_context(config)
    upstream_context = _upstream_context(config)
    active: set[asyncio.Task[None]] = set()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(name, stop.set)

    async def start_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(
            handle(reader, writer, config=config, upstream_context=upstream_context)
        )
        active.add(task)
        task.add_done_callback(active.discard)

    server = await asyncio.start_server(
        start_client,
        config.listen_host,
        config.listen_port,
        ssl=server_context,
        ssl_handshake_timeout=5.0,
    )
    async with server:
        await stop.wait()
        server.close()
        await server.wait_closed()
        if active:
            await asyncio.wait(active, timeout=10.0)
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    asyncio.run(serve(load_config()))


if __name__ == "__main__":
    main()
