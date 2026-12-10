"""Tests for structured logging and credential redaction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ai_engine.logging_utils import redact_secrets, setup_logging


def test_redact_secrets_masks_rtsp_credentials() -> None:
    masked = redact_secrets("Connecting to rtsp://admin:SuperSecret123@192.168.1.50:554/stream1")
    assert "SuperSecret123" not in masked
    assert "admin" not in masked
    assert "rtsp://***:***@192.168.1.50:554/stream1" in masked


def test_setup_logging_writes_json_records(tmp_path: Path) -> None:
    setup_logging("INFO", logs_dir=tmp_path, process_name="unit_test")
    logger = logging.getLogger("nexguard.test")
    logger.info("Camera connected rtsp://user:pass@10.0.0.5/cam")
    for h in logging.getLogger().handlers:
        h.flush()

    log_file = tmp_path / "unit_test.jsonl"
    assert log_file.exists()
    data = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert data["level"] == "INFO"
    assert "pass" not in data["message"]
