"""Tests for root main.py CLI parsing, check mode, and headless handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import main as cli_main
from ai_engine.display import DisplayStatus


def test_main_check_outputs_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main.main(["--check"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["max_fps"] <= 20
    assert "hardware" in out
    assert "display" in out


def test_main_video_mode_invokes_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vid = tmp_path / "road.mp4"
    vid.write_bytes(b"video")
    monkeypatch.setattr(
        cli_main,
        "check_gui_available",
        lambda probe_window=True: DisplayStatus(available=True, backend="QT5", reason="ok"),
    )
    called: dict[str, object] = {}

    def fake_runner(settings, selected, headless, max_frames):
        called["endpoint"] = selected.spec.endpoint
        called["headless"] = headless
        called["max_frames"] = max_frames
        called["test_mode"] = settings.test_mode
        return 0

    rc = cli_main.main(["--video", str(vid), "--max-frames", "10", "--test-mode"], runner=fake_runner)
    assert rc == 0
    assert Path(str(called["endpoint"])) == vid.resolve()
    assert called["headless"] is False
    assert called["max_frames"] == 10
    assert called["test_mode"] is True


def test_main_rejects_headless_missing_gui_with_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vid = tmp_path / "road.mp4"
    vid.write_bytes(b"video")
    monkeypatch.setattr(
        cli_main,
        "check_gui_available",
        lambda probe_window=True: DisplayStatus(
            available=False,
            backend="NONE",
            reason="No display",
            install_hint="Install libgl1",
        ),
    )
    rc = cli_main.main(["--video", str(vid)])
    assert rc == 3
    err = capsys.readouterr().err
    assert "Install libgl1" in err


def test_main_scenario_cli_flags_load_real_demo_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_main,
        "check_gui_available",
        lambda probe_window=True: DisplayStatus(available=True, backend="QT5", reason="ok"),
    )
    seen: list[tuple[str, str, bool]] = []

    def fake_runner(settings, selected, headless, max_frames):
        seen.append((selected.scenario_spec.key, selected.evaluation_mode.value, selected.scenario_spec.is_real))
        return 0

    assert cli_main.main(["--scenario", "low", "--eval-mode", "ai", "--headless"], runner=fake_runner) == 0
    assert cli_main.main(["--scenario", "high", "--headless"], runner=fake_runner) == 0
    assert seen == [("low", "ai", True), ("high", "judge", False)]
