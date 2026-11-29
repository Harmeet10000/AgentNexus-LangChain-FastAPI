"""Canonical same-origin comparison for browser mutation guards."""

import ipaddress
import re
from urllib.parse import urlsplit

from fastapi import Request

_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


def has_same_origin(request: Request, *, origin_required: bool = True) -> bool:
    """Compare one serialized Origin with the framework-reconstructed URL.

    Forwarded headers are intentionally not read here. Uvicorn reconstructs
    the request scheme from trusted peers before FastAPI sees the request.
    """
    origins = request.headers.getlist("origin")
    if not origins:
        return not origin_required
    if len(origins) != 1:
        return False

    received = _canonical_origin(origins[0], serialized_origin=True)
    expected = _canonical_origin(str(request.url), serialized_origin=False)
    return received is not None and received == expected


def _canonical_origin(value: str, *, serialized_origin: bool) -> tuple[str, str, int | None] | None:
    if not value or value != value.strip() or any(ord(char) < 0x20 for char in value):
        return None
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.netloc:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        if serialized_origin and (parsed.path or parsed.query or parsed.fragment):
            return None
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None

    if not hostname or any(char in hostname for char in ",%\\"):
        return None
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            hostname = hostname.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError:
            return None
        if not hostname or any(not _DNS_LABEL.fullmatch(label) for label in hostname.split(".")):
            return None
        normalized_host = hostname
    else:
        normalized_host = address.compressed.lower()

    if port == (80 if scheme == "http" else 443):
        port = None
    return scheme, normalized_host, port
