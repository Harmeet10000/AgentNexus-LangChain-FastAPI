from __future__ import annotations

from app.platform.config.settings import Settings


def test_retrieval_feedback_console_flag_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("RETRIEVAL_FEEDBACK_CONSOLE_ENABLED", raising=False)

    settings = Settings(_env_file=None)

    assert settings.RETRIEVAL_FEEDBACK_CONSOLE_ENABLED is False
