"""Tests for interactive input menu, file picker fallback, and display checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_engine.camera import SourceKind
from ai_engine.cli_menu import MENU_BANNER, prompt_input_source
from ai_engine.display import check_gui_available


def test_menu_option_1_webcam_default() -> None:
    answers = iter(["1", ""])
    printed: list[str] = []
    sel = prompt_input_source(
        default_camera_source="0",
        input_fn=lambda _: next(answers),
        print_fn=printed.append,
    )
    assert MENU_BANNER in printed[0]
    assert sel.spec.kind == SourceKind.WEBCAM
    assert sel.spec.endpoint == 0


def test_menu_option_1_rtsp() -> None:
    answers = iter(["1", "rtsp://192.168.1.25:554/stream1"])
    sel = prompt_input_source(
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
    )
    assert sel.spec.kind == SourceKind.RTSP
    assert sel.spec.endpoint == "rtsp://192.168.1.25:554/stream1"


def test_menu_option_2_file_picker_fallback_to_terminal_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    vid = tmp_path / "incident.mp4"
    vid.write_bytes(b"mp4-content")

    answers = iter(["9", "2", "y", str(vid)])
    messages: list[str] = []
    sel = prompt_input_source(
        input_fn=lambda _: next(answers),
        print_fn=messages.append,
        picker_fn=lambda: None,
        enable_gui_picker=True,
    )
    assert sel.spec.kind == SourceKind.VIDEO_FILE
    assert Path(str(sel.spec.endpoint)) == vid.resolve()
    assert any("falling back" in m.lower() for m in messages)


def test_headless_display_detection_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    status = check_gui_available(probe_window=False)
    assert status.available is False
    assert "sudo apt" in status.install_hint
