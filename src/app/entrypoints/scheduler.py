"""Celery scheduler process entrypoint."""


def main() -> None:
    from app.worker.celery.cli import beat  # noqa: PLC0415 — process-specific runtime

    beat()
