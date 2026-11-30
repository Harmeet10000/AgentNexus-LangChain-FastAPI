"""Client identity resolution through explicitly trusted proxies.

``X-Forwarded-For`` is caller-controlled. It may influence an identity only
when the peer that delivered the request is a configured trusted proxy; every
other peer falls back to the socket peer. The chain is walked from the right
(the hop closest to this server) towards the left, skipping configured proxies
and malformed entries, so a forged leftmost value cannot claim another
client's quota.
"""

from __future__ import annotations

import ipaddress


def is_trusted_proxy(host: str, trusted_proxies: list[str]) -> bool:
    """Return whether ``host`` is an IP covered by any configured proxy entry.

    Entries are IP literals or CIDRs; an unparseable entry is compared as a
    literal host, which keeps malformed configuration from trusting anything
    beyond exactly what was written.
    """
    try:
        address: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(host)
    except ValueError:
        return False
    for configured in trusted_proxies:
        try:
            if address in ipaddress.ip_network(configured, strict=False):
                return True
        except ValueError:
            if host == configured:
                return True
    return False


def _canonical_ip(value: str) -> str | None:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return None


def resolve_client_ip(
    direct_peer: str,
    forwarded_for: str | None,
    trusted_proxies: list[str],
    *,
    canonicalize: bool = True,
) -> str:
    """Resolve a canonical client IP from a request's peer and forwarding header.

    When the direct peer is not trusted, or the header is absent, malformed, or
    exhausted, the canonicalized ``direct_peer`` is returned. This is a
    fail-closed identity decision: no exception is raised, so the limiter stays
    fail-open as an auth gate while never granting a spoofed identity. Valid
    addresses are canonicalized so equivalent IPv6 spellings share one quota;
    callers persisting the identity verbatim can opt out with
    ``canonicalize=False`` to keep existing stored owners reachable.
    """
    canonical_peer = _canonical_ip(direct_peer) or direct_peer
    fallback = canonical_peer if canonicalize else direct_peer
    if not forwarded_for or not is_trusted_proxy(direct_peer, trusted_proxies):
        return fallback
    for candidate in reversed([part.strip() for part in forwarded_for.split(",") if part.strip()]):
        if is_trusted_proxy(candidate, trusted_proxies):
            continue
        canonical = _canonical_ip(candidate)
        if canonical is None:
            continue
        return canonical if canonicalize else candidate
    return fallback
