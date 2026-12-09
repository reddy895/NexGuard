"""Main local inference loop: camera → tracking → accident verification → alert."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ai_engine.accident_analysis.pipeline import AccidentPipeline
from ai_engine.accident_analysis.spatial_classifier import (
    ModelUnavailableError,
    SpatialAccidentClassifier,
)
from ai_engine.accident_analysis.temporal_classifier import TemporalAccidentClassifier
from ai_engine.accident_analysis.verifier import AccidentVerifier
from ai_engine.camera.source import CameraError, VideoSource
from ai_engine.config import Settings
from ai_engine.detection.detector import DetectorError, DetectorUnavailableError, VehicleDetector
from ai_engine.evidence import EvidenceError, EvidenceWriter
from ai_engine.incident import IncidentIdGenerator, build_incident
from ai_engine.inference.client import BackendClient
from ai_engine.inference.fps import FpsLimiter, RollingAverage, RollingFps
from ai_engine.tracking.tracker import MultiObjectTracker

logger = logging.getLogger(__name__)


class InferenceEngine:
    def __init__(
        self,
        settings: Settings,
        camera: VideoSource | None = None,
        detector: VehicleDetector | None = None,
        pipeline: AccidentPipeline | None = None,
        evidence: EvidenceWriter | None = None,
        backend_client: BackendClient | None = None,
        id_generator: IncidentIdGenerator | None = None,
        status_file: str | Path | None = None,
    ) -> None:
        self.settings = settings
        self.camera = camera or VideoSource(
            settings.camera_endpoint,
            width=settings.frame_width,
            height=settings.frame_height,
            fps=settings.max_fps,
            reconnect_seconds=settings.reconnect_seconds,
            loop_file=not str(settings.camera_source).lower().startswith(("rtsp://", "http://", "https://"))
            and not str(settings.camera_source).isdigit(),
        )
        self.detector = detector or VehicleDetector(
            weights=settings.detector_weights,
            device=settings.detector_resolved_device(),
            confidence=settings.detector_confidence,
            iou=settings.detector_iou,
            imgsz=settings.detector_imgsz,
            classes=settings.detector_classes,
        )
        self.pipeline = pipeline
        self.evidence = evidence or EvidenceWriter(settings.evidence_dir)
        self.backend_client = backend_client or BackendClient(
            base_url=settings.backend_url,
            api_key=settings.api_key,
            timeout=settings.dispatch_timeout,
            retries=settings.dispatch_retries,
        )
        self.id_generator = id_generator or IncidentIdGenerator(settings.storage_dir / "incident_counter.json")
        self.status_file = Path(status_file) if status_file else settings.storage_dir / "logs" / "status.json"
        self.limiter = FpsLimiter(settings.max_fps)
        self.fps = RollingFps(window=60)
        self.latency = RollingAverage(window=60)

        self.spatial: SpatialAccidentClassifier | None = None
        self.temporal: TemporalAccidentClassifier | None = None
        self.model_errors: list[str] = []
        self.frames_processed = 0
        self.incidents_confirmed = 0
        self.dispatch_ok = 0
        self.dispatch_failed = 0
        self.detector_errors = 0
        self.last_error: str | None = None
        self.last_frame_at: float | None = None
        self.started_at: float | None = None
        self.running = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def setup(self) -> None:
        self.settings.require_valid()
        self.detector.load()
        try:
            self.spatial = SpatialAccidentClassifier(
                self.settings.spatial_model,
                device=self.settings.resolved_device(),
                threshold=self.settings.accident_threshold,
            )
        except ModelUnavailableError as exc:
            self.model_errors.append(f"spatial: {exc}")
            self.spatial = None
        if self.spatial is not None and self.settings.temporal_model.exists():
            try:
                self.temporal = TemporalAccidentClassifier(
                    self.spatial,
                    self.settings.temporal_model,
                    device=self.settings.resolved_device(),
                    threshold=self.settings.accident_threshold,
                    window=self.settings.temporal_window,
                )
            except ModelUnavailableError as exc:
                self.model_errors.append(f"temporal: {exc}")
                self.temporal = None
        elif self.spatial is not None:
            self.model_errors.append(f"temporal checkpoint missing: {self.settings.temporal_model}")

        if self.pipeline is None:
            verifier = AccidentVerifier(
                threshold=self.settings.accident_threshold,
                confirm_frames=self.settings.confirm_frames,
                cooldown_seconds=self.settings.alert_cooldown,
            )
            self.pipeline = AccidentPipeline(
                detector=self.detector,
                tracker=MultiObjectTracker(max_age=30),
                spatial=self.spatial,
                temporal=self.temporal,
                verifier=verifier,
                decel_threshold=self.settings.decel_threshold,
                embedding_window=self.settings.temporal_window,
            )
        logger.info(
            "engine setup: device=%s detector=%s spatial=%s temporal=%s",
            self.settings.resolved_device(),
            self.detector.loaded,
            self.spatial is not None,
            self.temporal is not None,
        )
        for error in self.model_errors:
            logger.error("model unavailable: %s", error)

    def start(self) -> None:
        self.run_forever()

    def start_background(self) -> threading.Thread:
        if self._thread and self._thread.is_alive():
            raise RuntimeError("engine is already running")
        self._thread = threading.Thread(target=self.run_forever, name="nexguard-engine", daemon=True)
        self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop.set()
        self.camera.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def run_forever(self, max_frames: int | None = None) -> dict:
        if self.pipeline is None:
            self.setup()
        self.running = True
        self.started_at = time.time()
        self._stop.clear()
        logger.info("opening camera %r", self.settings.camera_source)
        if not self.camera.open():
            self.running = False
            raise CameraError(self.camera.last_error or "failed to open camera")

        frame_history: deque[np.ndarray] = deque(maxlen=4)
        last_status_write = 0.0
        try:
            while not self._stop.is_set():
                if max_frames is not None and self.frames_processed >= max_frames:
                    break
                self.limiter.wait()
                frame = self.camera.read()
                if frame is None:
                    if self.camera.ended:
                        logger.info("camera stream ended")
                        break
                    self.last_error = self.camera.last_error or "no frame"
                    time.sleep(min(1.0, self.settings.reconnect_seconds))
                    continue
                timestamp = time.monotonic()
                try:
                    analysis = self.pipeline.process(frame, timestamp)
                except DetectorError as exc:
                    self.detector_errors += 1
                    self.last_error = str(exc)
                    logger.warning("detector error: %s", exc)
                    continue
                self.frames_processed += 1
                self.fps.record(timestamp)
                self.latency.record(analysis.inference_ms)
                frame_history.append(frame)
                self.last_frame_at = time.time()

                if analysis.verification.confirmed:
                    self._handle_confirmed(analysis, frame, list(frame_history))

                if self.frames_processed % 30 == 0:
                    logger.info(
                        "frames=%s fps=%.2f latency=%.1fms tracks=%s score=%.3f state=%s",
                        self.frames_processed,
                        self.fps.fps(),
                        self.latency.mean(),
                        len(analysis.tracks),
                        analysis.verification.score,
                        analysis.motion_state,
                    )
                now = time.monotonic()
                if now - last_status_write >= 2.0:
                    self.write_status()
                    last_status_write = now
        finally:
            self.running = False
            self.camera.close()
            self.write_status()
            logger.info(
                "engine stopped: frames=%s incidents=%s dispatch_ok=%s dispatch_failed=%s",
                self.frames_processed,
                self.incidents_confirmed,
                self.dispatch_ok,
                self.dispatch_failed,
            )
        return self.status()

    def _handle_confirmed(self, analysis, frame: np.ndarray, supporting_frames: list[np.ndarray]) -> None:
        incident_id = self.id_generator.next_id()
        incident = build_incident(
            incident_id=incident_id,
            camera_id=self.settings.camera_id,
            location=self.settings.camera_location,
            confidence=analysis.verification.score,
            spatial_score=analysis.spatial_probability,
            temporal_score=analysis.temporal_probability,
            kinematic_score=analysis.kinematic_score,
            motion_state=analysis.motion_state,
            source="ai_engine",
            detections=analysis.tracks[:10],
            notes=f"verified after persistent evidence ({analysis.verification.reason})",
        )
        self.incidents_confirmed += 1
        try:
            evidence = self.evidence.write(incident, frame, supporting_frames)
        except EvidenceError as exc:
            self.last_error = str(exc)
            logger.error("evidence write failed for %s: %s", incident_id, exc)
            return
        logger.warning(
            "ACCIDENT CONFIRMED id=%s score=%.3f camera=%s state=%s snapshot=%s",
            incident_id,
            incident.confidence,
            incident.camera_id,
            incident.motion_state,
            evidence["snapshot_path"],
        )
        result = self.backend_client.submit_incident(incident, evidence["snapshot_path"])
        if result.get("ok"):
            self.dispatch_ok += 1
            logger.info("incident %s stored by backend (attempts=%s)", incident_id, result.get("attempts"))
        else:
            self.dispatch_failed += 1
            self.last_error = result.get("error") or "backend dispatch failed"
            logger.error("incident %s backend dispatch failed: %s", incident_id, result)
        self.write_status()

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "camera": self.camera.status(),
            "detector": self.detector.status(),
            "models": {
                "spatial": self.spatial.status() if self.spatial else {"loaded": False},
                "temporal": self.temporal.status() if self.temporal else {"loaded": False},
                "errors": self.model_errors,
                "detection_ready": self.spatial is not None,
            },
            "pipeline": self.pipeline.status() if self.pipeline else None,
            "metrics": {
                "frames_processed": self.frames_processed,
                "fps": round(self.fps.fps(), 2),
                "mean_latency_ms": round(self.latency.mean(), 2),
                "detector_errors": self.detector_errors,
                "incidents_confirmed": self.incidents_confirmed,
                "dispatch_ok": self.dispatch_ok,
                "dispatch_failed": self.dispatch_failed,
            },
            "limits": {
                "max_fps": self.settings.max_fps,
                "accident_threshold": self.settings.accident_threshold,
                "confirm_frames": self.settings.confirm_frames,
            },
            "dry_run": self.settings.dry_run,
            "last_error": self.last_error,
            "started_at": self.started_at,
            "last_frame_at": self.last_frame_at,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def write_status(self) -> None:
        try:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.status_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.status(), indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.status_file)
        except Exception as exc:
            logger.debug("could not write status file: %s", exc)
