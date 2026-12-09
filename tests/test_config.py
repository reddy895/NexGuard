import pytest

from ai_engine.config import load_settings, parse_camera_source, resolve_device


def _clear(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("NEXGUARD_"):
            monkeypatch.delenv(key, raising=False)


def test_defaults_and_camera_parsing(monkeypatch):
    _clear(monkeypatch)
    settings = load_settings(env_file="/nonexistent/.env")
    assert settings.camera_endpoint == 0
    assert parse_camera_source("rtsp://cam/stream") == "rtsp://cam/stream"
    assert parse_camera_source(1) == 1
    assert settings.max_fps == 20.0


def test_invalid_fps_is_rejected(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("NEXGUARD_MAX_FPS", "45")
    settings = load_settings(env_file="/nonexistent/.env")
    assert any("MAX_FPS" in error for error in settings.validate())


def test_bad_boolean_raises(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("NEXGUARD_DRY_RUN", "maybe")
    with pytest.raises(ValueError):
        load_settings(env_file="/nonexistent/.env")


def test_resolve_device_unknown_raises():
    with pytest.raises(ValueError):
        resolve_device("tpu")
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}


def test_require_valid_reports_example_api_key(monkeypatch):
    _clear(monkeypatch)
    settings = load_settings(env_file="/nonexistent/.env")
    with pytest.raises(ValueError):
        settings.require_valid()
