"""Uvicorn entrypoint: ``python -m backend.main`` or ``uvicorn backend.main:app``."""

from __future__ import annotations

import uvicorn

from backend.app import create_app
from backend.settings import load_backend_settings

settings = load_backend_settings()
app = create_app(settings)


def main() -> None:
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
