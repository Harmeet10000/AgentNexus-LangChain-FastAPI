from __future__ import annotations

import json
import stat
from uuid import NAMESPACE_URL, uuid5

import pytest
from tools.operations.live_measurement.agui_browser_fixtures import (
    _FIXTURE_SOURCE_ID,
    _append_history_sessions,
    _build_manifest,
    _fixture_uuid,
    _guard,
    _new_namespace,
    _read_principals,
    _record_browser_run,
    _redis_lock_keys,
    _synthetic_embedding,
    _write_manifest,
)


def test_fixture_guard_requires_nonproduction_and_explicit_acknowledgment() -> None:
    with pytest.raises(SystemExit, match="ENVIRONMENT"):
        _guard("production", True)
    with pytest.raises(SystemExit, match="explicitly"):
        _guard("development", False)
    _guard("test", True)


def test_fixture_manifest_uses_registered_ids_and_deterministic_run_namespace(
    tmp_path,
) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "user_id": "registered-root-id",
                "tenant_id": "personal:registered-root-id",
                "password": "credential-sentinel",
                "cookies": {"access_token": "session-sentinel"},
                "personas": {
                    "viewer": {
                        "user_id": "registered-viewer-id",
                        "tenant_id": "personal:registered-viewer-id",
                    },
                    "cross_tenant": {
                        "user_id": "registered-cross-tenant-id",
                        "tenant_id": "personal:registered-cross-tenant-id",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    principals = _read_principals(registry)
    namespace = _new_namespace(day="20261129", entropy="0123456789abcdef")
    manifest = _build_manifest(namespace, principals)
    manifest_path = tmp_path / "fixture-manifest.json"
    _write_manifest(manifest_path, manifest)

    serialized = manifest_path.read_text(encoding="utf-8")
    assert principals["root"]["user_id"] == "registered-root-id"
    assert manifest["source_fixture_id"] == _FIXTURE_SOURCE_ID
    assert manifest["documents"]["root_team"] == str(_fixture_uuid(namespace, "document:root_team"))
    assert len(manifest["history_sessions"]) == 40
    assert manifest["run_threads"]["plan"] == str(_fixture_uuid(namespace, "run-thread:plan"))
    assert "credential-sentinel" not in serialized
    assert "session-sentinel" not in serialized
    assert "registered-root-id" in serialized
    assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o600


def test_history_extension_is_deterministic_and_never_removes_identity() -> None:
    principals = {
        name: {"user_id": f"registered-{name}-id", "tenant_id": f"personal:{name}"}
        for name in ("root", "viewer", "cross_tenant")
    }
    manifest = _build_manifest(
        _new_namespace(day="20261129", entropy="1122334455667788"), principals
    )
    expected = list(manifest["history_sessions"])
    manifest["history_sessions"] = expected[:20]

    assert _append_history_sessions(manifest, 40) == expected[20:]
    assert manifest["history_sessions"] == expected
    assert _append_history_sessions(manifest, 40) == []
    with pytest.raises(ValueError, match="cannot remove"):
        _append_history_sessions(manifest, 20)


def test_fixture_cleanup_keys_are_exact_and_run_scoped() -> None:
    principals = {
        name: {"user_id": f"registered-{name}-id", "tenant_id": f"personal:{name}"}
        for name in ("root", "viewer", "cross_tenant")
    }
    manifest = _build_manifest(
        _new_namespace(day="20261129", entropy="fedcba9876543210"), principals
    )

    keys = _redis_lock_keys(manifest)

    assert len(keys) == len(set(keys)) == 10
    assert all(key.startswith("saul:thread_lock:") for key in keys)
    assert all("*" not in key and "?" not in key for key in keys)
    assert keys[:5] == [
        f"saul:thread_lock:{thread_id}" for thread_id in manifest["run_threads"].values()
    ]
    assert all(key.rsplit(":", 1)[-1].isalnum() for key in keys[5:])


def test_retrieval_embedding_is_deterministic_nonzero_and_provider_free() -> None:
    first = _synthetic_embedding("agui_accept_20261129_0123456789abcdef", "SYN-01", 768)

    assert first == _synthetic_embedding("agui_accept_20261129_0123456789abcdef", "SYN-01", 768)
    assert len(first) == 768
    assert len([value for value in first if value > 0]) == 1
    with pytest.raises(ValueError, match="dimension"):
        _synthetic_embedding("agui_accept_20261129_0123456789abcdef", "SYN-01", 0)


def test_browser_thread_registration_is_exact_and_idempotent(tmp_path) -> None:
    principals = {
        name: {"user_id": f"registered-{name}-id", "tenant_id": f"personal:{name}"}
        for name in ("root", "viewer", "cross_tenant")
    }
    manifest = _build_manifest(
        _new_namespace(day="20261129", entropy="0011223344556677"), principals
    )
    path = tmp_path / "manifest.json"
    _write_manifest(path, manifest)
    thread_id = str(uuid5(NAMESPACE_URL, "agui-acceptance/browser-thread"))
    message_id = str(uuid5(NAMESPACE_URL, "agui-acceptance/browser-message"))
    resume_message_id = str(uuid5(NAMESPACE_URL, "agui-acceptance/browser-resume"))

    first_count = _record_browser_run(path, thread_id, message_id)
    second_count = _record_browser_run(path, thread_id, message_id)
    resumed_count = _record_browser_run(path, thread_id, resume_message_id)
    repeated_resume_count = _record_browser_run(path, thread_id, resume_message_id)

    assert first_count == second_count == 6
    assert resumed_count == repeated_resume_count == 7
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert thread_id in saved["run_threads"].values()
    assert {message_id, resume_message_id}.issubset(saved["run_message_ids"].values())
    assert len(_redis_lock_keys(saved)) == len(set(_redis_lock_keys(saved)))
