"""Entrypoint for running the notes-core local server."""

from __future__ import annotations

import uvicorn

from notes_core.api import create_app
from notes_core.config import AppConfig


def get_app():
    return create_app()


def run() -> None:
    cfg = AppConfig()
    uvicorn.run(
        "notes_core.api:create_app",
        factory=True,
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
