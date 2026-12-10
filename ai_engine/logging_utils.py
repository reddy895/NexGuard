"""Structured rotating JSON file logging and console logging utilities."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_RTSP_CRED_RE = re.compile(r"(rtsp://)([^:/@\s]+):([^@/\s]+)@", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """Mask embedded credentials in RTSP URLs or log strings."""
    return _RTSP_CRED_RE.sub(r"\1***:***@", text)


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects with redacted messages."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=True)


def setup_logging(
    level: str = "INFO",
    logs_dir: str | Path = "storage/logs",
    process_name: str = "nexguard",
) -> logging.Logger:
    """Configure root logger with rotating JSON file handler and console stream."""
    log_path = Path(logs_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    file_handler = RotatingFileHandler(
        log_path / f"{process_name}.jsonl",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(JsonLogFormatter())

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    return root_logger
