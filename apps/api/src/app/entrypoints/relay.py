"""Transactional outbox relay entrypoint."""


def main() -> None:
    from app.platform.outbox.replay import (  # noqa: PLC0415 — process runtime
        main as replay_outbox,
    )

    replay_outbox()
