"""Celery worker process entrypoint."""


def main() -> None:
    from app.platform.worker.celery.cli import main as run_worker  # noqa: PLC0415 — process runtime

    run_worker()
