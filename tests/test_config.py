"""Unit tests for runtime configuration loading, validation, and device resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_engine.config import (
    Settings,
    format_international_phone,
    inspect_hardware,
    load_settings,
    normalize_whatsapp_target,
    resolve_device,
)


def test_default_settings_are_valid() -> None:
    settings = Settings()
    assert settings.max_fps == 20
    assert settings.validate() == []


def test_load_settings_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("CAMERA_ID", "CAMERA_LOCATION", "MAX_FPS", "WHATSAPP_TARGET", "DEVICE"):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "CAMERA_ID=CAM-99",
                "CAMERA_LOCATION=Highway Gate 4",
                "MAX_FPS=15",
                "WHATSAPP_TARGET=919999999999",
                "DEVICE=cpu",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_path=env_file, base_dir=tmp_path)
    assert settings.camera_id == "CAM-99"
    assert settings.camera_location == "Highway Gate 4"
    assert settings.max_fps == 15
    assert settings.whatsapp_target == "919999999999"
    assert settings.resolved_device() == "cpu"


def test_max_fps_above_20_is_rejected() -> None:
    settings = Settings(max_fps=25)
    errors = settings.validate()
    assert any("MAX_FPS" in err for err in errors)
    with pytest.raises(ValueError):
        settings.require_valid()


def test_invalid_device_and_threshold_fail_validation() -> None:
    settings = Settings(device="tpu", accident_threshold=1.5, detector_imgsz=64)
    errors = settings.validate()
    assert len(errors) >= 3


def test_cuda_fallback_to_cpu_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cpu"


def test_inspect_hardware_reports_cpu_and_torch() -> None:
    hw = inspect_hardware()
    assert hw["cpu_count"] >= 1
    assert hw["torch_available"] is True


def test_indian_phone_number_normalization() -> None:
    assert normalize_whatsapp_target("9591152862") == "919591152862"
    assert normalize_whatsapp_target("+91 95911-52862") == "919591152862"
    assert format_international_phone("9591152862") == "+919591152862"
