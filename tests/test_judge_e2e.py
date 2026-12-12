"""End-to-end verification tests for all three Judge Demo scenarios against live Node IPC."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, get_scenario_by_key
from ai_engine.inference import InferenceEngine

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models/weights/yolov8n.pt"
SPATIAL = ROOT / "models/accident_spatial.pt"
TEMPORAL = ROOT / "models/accident_temporal.pt"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(
    not (WEIGHTS.exists() and SPATIAL.exists() and TEMPORAL.exists()),
    reason="Trained model checkpoints missing",
)
def test_judge_demo_three_scenarios_end_to_end_with_node_dispatcher(tmp_path: Path) -> None:
    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    wa_session = tmp_path / "wa_session"
    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "judge-e2e-key",
        "WHATSAPP_SESSION_DIR": str(wa_session),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
        "WHATSAPP_TARGET": "9591152862",
        "WHATSAPP_DEMO_ALLOW_LIVE": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        import requests

        up = False
        for _ in range(40):
            try:
                if requests.get(f"{ipc_url}/health", timeout=0.4).status_code == 200:
                    up = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        assert up, "Node.js IPC server did not start cleanly"

        st_dir = tmp_path / "storage"
        for idx, key in enumerate(("low", "moderate", "high"), start=1):
            scen = get_scenario_by_key(key, DEFAULT_METADATA_PATH)
            settings = Settings(
                camera_id="CAM-JUDGE",
                camera_location="Judge Demo Track",
                max_fps=20,
                device="cpu",
                storage_dir=st_dir,
                incidents_dir=st_dir / "incidents",
                snapshots_dir=st_dir / "snapshots",
                logs_dir=st_dir / "logs",
                whatsapp_ipc_url=ipc_url,
                whatsapp_api_key="judge-e2e-key",
                whatsapp_target="919591152862",
                whatsapp_production_dispatch=True,
                test_mode=False,
            )
            bridge = AlertBridge(settings=settings)
            eng = InferenceEngine(
                settings=settings,
                source=str(scen.video_path),
                headless=True,
                realtime_playback=True,
                max_frames=None,  # run full realistic CCTV clip through AI/fallback & playback cleanly
                detector=None,
                analyzer=None,
                alert_bridge=bridge,
                scenario_spec=scen,
                evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
            )
            assert eng.run() == 0
            bridge.process_once(retry_pending=False)
            stats = eng.summary()
            assert stats.avg_fps <= 20.5
            assert stats.playback_fps >= 20.0
            assert eng.incidents_confirmed == 1
            incidents = bridge.store.list_all()
            assert len(incidents) == idx
            latest_inc = incidents[-1]
            assert latest_inc.severity in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
            assert latest_inc.is_demo_scenario is True
            assert latest_inc.dispatch_status == "simulated"
            assert Path(latest_inc.snapshot_path).exists()

        ledger = json.loads((wa_session / "dispatch_ledger.json").read_text(encoding="utf-8"))
        assert len(ledger) == 3
        for rec in ledger.values():
            assert rec["dispatch_status"] == "DEMO_SAFE"
            assert rec["is_demo_scenario"] is True
            assert rec["has_image"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.mark.skipif(
    not ((ROOT / "data/samples/traffic.mp4").exists() and WEIGHTS.exists() and SPATIAL.exists() and TEMPORAL.exists()),
    reason="Sample normal traffic video or trained models missing",
)
def test_normal_traffic_footage_produces_zero_false_positives_and_replay_preserves_incidents(tmp_path: Path) -> None:
    traffic_vid = ROOT / "data/samples/traffic.mp4"
    settings = Settings(
        camera_id="CAM-FP-CHECK",
        camera_location="Normal Highway",
        max_fps=20,
        device="cpu",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )
    eng = InferenceEngine(
        settings=settings,
        source=str(traffic_vid),
        headless=True,
        realtime_playback=False,
        max_frames=90,
    )
    assert eng.run() == 0
    assert eng.incidents_confirmed == 0
    assert eng.incident_manager.history == []

    # Verify demo replay request preserves existing incidents without creating duplicates
    scen = get_scenario_by_key("low", DEFAULT_METADATA_PATH)
    eng2 = InferenceEngine(
        settings=settings,
        source=str(scen.video_path),
        headless=True,
        realtime_playback=False,
        max_frames=250,  # crosses real 11foot8 collision (~6.3s @ 29.97 FPS)
        scenario_spec=scen,
        evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
    )
    assert eng2.run() == 0
    assert eng2.incidents_confirmed == 1
    eng2._video_completed = True
    eng2._request_replay()
    assert eng2._video_completed is False
    assert eng2._pending_replay is True
    assert len(eng2.incident_manager.history) == 1
