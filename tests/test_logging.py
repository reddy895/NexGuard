import json
import logging

from ai_engine.logging_utils import JsonFormatter, setup_logging


def test_json_formatter_emits_structured_payload():
    record = logging.LogRecord(
        name="nexguard.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="camera lost",
        args=(),
        exc_info=None,
    )
    record.camera_id = "CAM-01"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "WARNING"
    assert payload["message"] == "camera lost"
    assert payload["camera_id"] == "CAM-01"
    assert "ts" in payload


def test_setup_logging_creates_rotating_file(tmp_path):
    logger = setup_logging("DEBUG", tmp_path, process_name="unit-test-logger")
    logger.info("hello", extra={"incident_id": "NG-00001"})
    for handler in logging.getLogger().handlers:
        handler.flush()
    content = (tmp_path / "unit-test-logger.log").read_text()
    assert '"incident_id": "NG-00001"' in content
