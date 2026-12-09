import dataclasses
from pathlib import Path

import numpy as np

from ai_engine.accident_analysis.pipeline import FrameAnalysis
from ai_engine.accident_analysis.verifier import VerificationResult
from ai_engine.config import load_settings
from ai_engine.evidence import EvidenceWriter
from ai_engine.incident import IncidentIdGenerator
from ai_engine.inference.engine import InferenceEngine


class FakeCamera:
    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0
        self.ended = False
        self.opened = False

    def open(self):
        self.opened = True
        return True

    def read(self):
        if self.index >= len(self.frames):
            self.ended = True
            self.opened = False
            return None
        frame = self.frames[self.index]
        self.index += 1
        return frame

    def close(self):
        self.opened = False

    def status(self):
        return {"opened": self.opened, "ended": self.ended, "frames_read": self.index}


class FakeDetector:
    loaded = True
    last_error = None

    def load(self):
        self.loaded = True

    def detect(self, frame):
        return []

    def status(self):
        return {"loaded": True}


class FakePipeline:
    def __init__(self, confirmed=True):
        self.confirmed = confirmed
        self.calls = 0

    def process(self, frame, timestamp):
        self.calls += 1
        verification = VerificationResult(
            confirmed=self.confirmed and self.calls == 1,
            score=0.91,
            temporal_probability=0.93,
            spatial_probability=0.9,
            kinematic_score=0.6,
            motion_state="possible_collision",
            consecutive_confirmations=3,
            reason="persistent_evidence" if self.confirmed else "below_threshold",
        )
        return FrameAnalysis(
            timestamp=timestamp,
            detections=1,
            tracks=[],
            spatial_probability=0.9,
            temporal_probability=0.93,
            kinematic_score=0.6,
            motion_state="possible_collision",
            verification=verification,
            inference_ms=5.0,
        )

    def status(self):
        return {"frames_processed": self.calls}


class FakeBackend:
    def __init__(self):
        self.submitted = []

    def submit_incident(self, incident, snapshot_path):
        self.submitted.append((incident, snapshot_path))
        return {"ok": True, "attempts": 1, "status_code": 201}


def settings_for(tmp_path):
    settings = load_settings(env_file="/nonexistent/.env")
    return dataclasses.replace(
        settings,
        api_key="test-key",
        storage_dir=tmp_path / "storage",
        evidence_dir=tmp_path / "storage" / "incidents",
        max_fps=20,
        dry_run=True,
        spatial_model=tmp_path / "missing_spatial.pt",
        temporal_model=tmp_path / "missing_temporal.pt",
    )


def test_engine_confirms_and_dispatches_dry_run(tmp_path):
    camera = FakeCamera([np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(3)])
    backend = FakeBackend()
    engine = InferenceEngine(
        settings_for(tmp_path),
        camera=camera,
        detector=FakeDetector(),
        pipeline=FakePipeline(confirmed=True),
        evidence=EvidenceWriter(tmp_path / "storage" / "incidents"),
        backend_client=backend,
        id_generator=IncidentIdGenerator(tmp_path / "storage" / "counter.json"),
        status_file=tmp_path / "storage" / "logs" / "status.json",
    )
    summary = engine.run_forever(max_frames=3)
    assert summary["metrics"]["frames_processed"] == 3
    assert len(backend.submitted) == 1
    incident, snapshot = backend.submitted[0]
    assert incident.incident_id == "NG-00001"
    assert Path(snapshot).exists()
    assert summary["dry_run"] is True
    assert summary["metrics"]["dispatch_ok"] == 1
    assert (tmp_path / "storage" / "logs" / "status.json").exists()


def test_engine_degraded_status_without_models(tmp_path):
    settings = settings_for(tmp_path)
    engine = InferenceEngine(
        settings,
        camera=FakeCamera([np.zeros((48, 64, 3), dtype=np.uint8)]),
        detector=FakeDetector(),
        evidence=EvidenceWriter(tmp_path / "storage" / "incidents"),
        backend_client=FakeBackend(),
        id_generator=IncidentIdGenerator(tmp_path / "storage" / "counter.json"),
    )
    engine.setup()
    status = engine.status()
    assert status["models"]["detection_ready"] is False
    assert status["models"]["errors"]
    assert status["models"]["temporal"] == {"loaded": False}
