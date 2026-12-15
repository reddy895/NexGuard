"""Tests for interactive Judge Demo menu (options 1-6), file picker fallback, and display checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_engine.camera import SourceKind
from ai_engine.cli_menu import MENU_BANNER, MenuExitRequested, prompt_input_source
from ai_engine.demo_scenarios import EvaluationMode
from ai_engine.display import check_gui_available


def _write_temp_demo_metadata(demo_dir: Path) -> Path:
    demo_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("low_accident.mp4", "moderate_accident.mp4", "high_accident.mp4"):
        (demo_dir / fname).write_bytes(b"demo-mp4")
    meta = {
        "scenarios": {
            "low": {"scenario_id": "DEMO-LOW-01", "key": "low", "title": "LOW ACCIDENT", "video_path": "low_accident.mp4", "expected_severity": "LOW", "expected_severity_level": 1, "event_interval_sec": [3.0, 5.0]},
            "moderate": {"scenario_id": "DEMO-MOD-02", "key": "moderate", "title": "MODERATE ACCIDENT", "video_path": "moderate_accident.mp4", "expected_severity": "MODERATE", "expected_severity_level": 2, "event_interval_sec": [3.0, 5.0]},
            "high": {"scenario_id": "DEMO-HIGH-03", "key": "high", "title": "HIGH ACCIDENT", "video_path": "high_accident.mp4", "expected_severity": "HIGH", "expected_severity_level": 3, "event_interval_sec": [2.8, 5.2]},
        }
    }
    meta_path = demo_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta_path


def test_menu_options_1_2_3_load_builtin_scenarios_without_path_prompt(tmp_path: Path) -> None:
    meta_path = _write_temp_demo_metadata(tmp_path / "demo_videos")
    for choice, exp_key, exp_sev in (("1", "low", "LOW"), ("2", "moderate", "MODERATE"), ("3", "high", "HIGH")):
        answers = iter([choice])
        printed: list[str] = []
        sel = prompt_input_source(
            input_fn=lambda _: next(answers),
            print_fn=printed.append,
            metadata_path=meta_path,
        )
        assert MENU_BANNER in printed[0]
        assert sel.spec.kind == SourceKind.VIDEO_FILE
        assert sel.scenario_spec is not None
        assert sel.scenario_spec.key == exp_key
        assert sel.scenario_spec.expected_severity == exp_sev
        assert sel.evaluation_mode == EvaluationMode.JUDGE_SCENARIO


def test_real_menu_options_point_to_expected_demo_videos() -> None:
    assert "LOW — Minor Collision" in MENU_BANNER
    assert "MODERATE — Road Collision" in MENU_BANNER
    assert "HIGH — Multi-Vehicle Road Accident" in MENU_BANNER

    expected = {
        "1": ("low", "low_accident.mp4"),
        "2": ("moderate", "moderate_accident.mp4"),
        "3": ("high", "high_multi_vehicle_accident.mp4"),
    }
    for choice, (exp_key, exp_filename) in expected.items():
        answers = iter([choice])
        sel = prompt_input_source(input_fn=lambda _: next(answers), print_fn=lambda _: None)
        assert sel.scenario_spec is not None
        assert sel.scenario_spec.key == exp_key
        assert sel.scenario_spec.video_path.name == exp_filename
        assert sel.scenario_spec.video_path.exists()


def test_menu_option_4_live_webcam_and_rtsp() -> None:
    answers = iter(["4", ""])
    sel = prompt_input_source(default_camera_source="0", input_fn=lambda _: next(answers), print_fn=lambda _: None)
    assert sel.spec.kind == SourceKind.WEBCAM
    assert sel.spec.endpoint == 0
    assert sel.evaluation_mode == EvaluationMode.AI_EVALUATION

    answers2 = iter(["4", "rtsp://192.168.1.25:554/stream1"])
    sel2 = prompt_input_source(input_fn=lambda _: next(answers2), print_fn=lambda _: None)
    assert sel2.spec.kind == SourceKind.RTSP


def test_menu_option_5_file_picker_fallback_to_terminal_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    vid = tmp_path / "incident.mp4"
    vid.write_bytes(b"mp4-content")

    answers = iter(["9", "5", "y", str(vid)])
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


def test_menu_option_6_exit_raises_clean_exit() -> None:
    answers = iter(["6"])
    with pytest.raises(MenuExitRequested):
        prompt_input_source(input_fn=lambda _: next(answers), print_fn=lambda _: None)


def test_headless_display_detection_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    status = check_gui_available(probe_window=False)
    assert status.available is False
    assert "sudo apt" in status.install_hint
