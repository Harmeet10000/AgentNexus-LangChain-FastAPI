"""Trusted-proxy client identity: forwarding headers are evidence, not truth.

The resolver is the shared boundary used by both the rate limiter and the
crawler. These tests pin the exact trust boundary: the direct peer decides
whether the chain is consulted, and the chain is walked from the right while
skipping configured proxies and malformed entries.
"""

import pytest

from app.platform.http.client_ip import is_trusted_proxy, resolve_client_ip


@pytest.mark.parametrize(
    ("host", "trusted", "expected"),
    [
        ("10.0.0.5", ["10.0.0.0/8"], True),
        ("10.0.0.5", ["10.0.0.5"], True),
        ("2001:db8::5", ["2001:db8::/32"], True),
        ("203.0.113.7", ["10.0.0.0/8"], False),
        ("not-an-ip", ["not-an-ip"], False),
        ("10.0.0.5", [], False),
    ],
)
def test_is_trusted_proxy(host: str, trusted: list[str], expected: bool) -> None:
    assert is_trusted_proxy(host, trusted) is expected


def test_no_trusted_proxies_ignores_forwarded_header() -> None:
    assert resolve_client_ip("203.0.113.7", "198.51.100.9, 203.0.113.7", []) == "203.0.113.7"


def test_untrusted_peer_ignores_forwarded_header() -> None:
    assert resolve_client_ip("203.0.113.7", "198.51.100.9", ["10.0.0.0/8"]) == "203.0.113.7"


def test_missing_header_uses_direct_peer() -> None:
    assert resolve_client_ip("10.0.0.1", None, ["10.0.0.1"]) == "10.0.0.1"


def test_trusted_peer_selects_single_client() -> None:
    assert resolve_client_ip("10.0.0.1", "198.51.100.9", ["10.0.0.1"]) == "198.51.100.9"


def test_multi_hop_chain_skips_trusted_proxies_left_and_right() -> None:
    chain = "10.0.0.2, 198.51.100.9, 10.0.0.1"
    assert resolve_client_ip("10.0.0.1", chain, ["10.0.0.1", "10.0.0.2"]) == "198.51.100.9"


def test_malformed_entries_are_skipped() -> None:
    chain = "garbage, 198.51.100.9, 10.0.0.1"
    assert resolve_client_ip("10.0.0.1", chain, ["10.0.0.1"]) == "198.51.100.9"


def test_malformed_hop_right_of_client_is_skipped() -> None:
    chain = "198.51.100.9, garbage, 10.0.0.1"
    assert resolve_client_ip("10.0.0.1", chain, ["10.0.0.1"]) == "198.51.100.9"


def test_equivalent_ipv6_spellings_share_one_identity() -> None:
    expanded = "2001:0db8:0:0:0:0:0:1"
    assert resolve_client_ip("203.0.113.7", expanded, ["203.0.113.7"]) == "2001:db8::1"
    assert resolve_client_ip(expanded, None, []) == "2001:db8::1"


def test_persisted_owner_spelling_can_opt_out_of_canonicalization() -> None:
    expanded = "2001:0db8:0:0:0:0:0:1"
    assert (
        resolve_client_ip("203.0.113.7", expanded, ["203.0.113.7"], canonicalize=False) == expanded
    )
    assert resolve_client_ip(expanded, None, [], canonicalize=False) == expanded


def test_all_trusted_chain_falls_back_to_direct_peer() -> None:
    assert resolve_client_ip("10.0.0.1", "10.0.0.2, 10.0.0.1", ["10.0.0.1", "10.0.0.2"]) == (
        "10.0.0.1"
    )


def test_empty_and_malformed_chain_falls_back_to_direct_peer() -> None:
    assert resolve_client_ip("10.0.0.1", " , nonsense, ", ["10.0.0.1"]) == "10.0.0.1"
