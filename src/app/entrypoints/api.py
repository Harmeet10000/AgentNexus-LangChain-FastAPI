"""HTTP API process entrypoint."""


def main() -> None:
    from app.server import main as serve  # noqa: PLC0415 — process-specific runtime

    serve()
