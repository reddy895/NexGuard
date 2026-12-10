"""Real-time AI surveillance inference engine with persistent incidents, damage assessment, and 20-FPS cap."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.camera import BoundedFrameBuffer, VideoSource
from ai_engine.config import Settings, format_international_phone
from ai_engine.damage_assessor import DamageAssessor
from ai_engine.detector import VehicleDetector
from ai_engine.display import WindowController
from ai_engine.incident_manager import IncidentLifecycleState, IncidentManager, ManagedIncident
from ai_engine.overlay import OverlayState, render_surveillance_overlay
from ai_engine.performance import FpsLimiter, RollingFps, RollingLatency, get_gpu_memory_mb
from ai_engine.tracker import ByteTracker, TrackState, assess_kinematics, select_accident_involved_tracks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurveillanceSummary:
    frames_processed: int
    frames_skipped: int
    dropped_frames: int
    avg_fps: float
    avg_latency_ms: float
    incidents_confirmed: int
    last_incident_id: str | None


class InferenceEngine:
    """Orchestrates capture, YOLO detection, ByteTrack, persistent incidents, damage assessment, and alerts."""

    WINDOW_NAME = "NexGuard AI Surveillance"

    def __init__(
        self,
        settings: Settings,
        source: str | int | None = None,
        headless: bool = False,
        realtime_playback: bool = True,
        max_frames: int | None = None,
        start_fullscreen: bool = False,
        camera: VideoSource | None = None,
        detector: VehicleDetector | None = None,
        tracker: ByteTracker | None = None,
        analyzer: AccidentAnalyzer | None = None,
        damage_assessor: DamageAssessor | None = None,
        incident_manager: IncidentManager | None = None,
        alert_bridge: Any = None,
        on_incident: Callable[[dict[str, Any]], str | None] | None = None,
        whatsapp_status_fn: Callable[[], str] | None = None,
    ) -> None:
        self.settings = settings
        self.source_arg = source if source is not None else settings.camera_source
        self.headless = headless
        self.realtime_playback = realtime_playback
        self.max_frames = max_frames

        self.camera = camera or VideoSource(
            self.source_arg,
            width=settings.frame_width,
            height=settings.frame_height,
            reconnect_seconds=settings.reconnect_seconds,
        )
        self.detector = detector or VehicleDetector(
            weights=settings.detector_weights,
            device=settings.resolved_device(),
            confidence=settings.detector_confidence,
            iou=settings.detector_iou,
            imgsz=settings.detector_imgsz,
            classes=settings.detector_classes,
        )
        self.tracker = tracker or ByteTracker()
        self.analyzer = analyzer or AccidentAnalyzer(
            spatial_model_path=settings.spatial_model_path,
            temporal_model_path=settings.temporal_model_path,
            device=settings.resolved_device(),
            threshold=settings.accident_threshold,
            temporal_window=settings.temporal_window,
            confirm_frames=settings.confirm_frames,
            cooldown_seconds=settings.alert_cooldown_seconds,
        )
        self.damage_assessor = damage_assessor or DamageAssessor(
            model_path=settings.damage_model_path,
            device=settings.resolved_device(),
            assess_interval_frames=settings.damage_assess_interval_frames,
        )
        self.incident_manager = incident_manager or IncidentManager(
            incident_cooldown_seconds=settings.alert_cooldown_seconds,
        )
        self.window = WindowController(self.WINDOW_NAME, start_fullscreen=start_fullscreen)
        self.alert_bridge = alert_bridge
        self._on_incident = on_incident
        self._whatsapp_status_fn = whatsapp_status_fn

        self.limiter = FpsLimiter(settings.max_fps)
        self.fps_meter = RollingFps(window=30)
        self.latency_meter = RollingLatency(window=30)

        self.frames_processed = 0
        self.frames_skipped = 0
        self.incidents_confirmed = 0
        self.active_incident_id: str | None = None
        self._paused = False
        self._stop_event = threading.Event()
        self._buffer: BoundedFrameBuffer | None = None
        self._reader_thread: threading.Thread | None = None
        self._snapshot_notice: str | None = None
        self._snapshot_notice_until: float = 0.0
        self._last_rendered_frame: np.ndarray | None = None
        self._last_tracks: list[TrackState] = []
        self._last_decision: AccidentDecision | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._last_suspected_tracks: set[int] = set()

    def setup(self) -> None:
        self.settings.require_valid()
        self.settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.settings.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.detector.load()
        self.analyzer.load()
        self.damage_assessor.load()
        self.camera.open()
        logger.info(
            "InferenceEngine ready (device=%s, max_fps=%d, source=%s, damage_model=%s, gpu_mem=%s)",
            self.settings.resolved_device(),
            self.settings.max_fps,
            self.camera.spec.display_name,
            self.damage_assessor.is_model_available,
            get_gpu_memory_mb(),
        )

    def _start_live_reader(self) -> None:
        self._buffer = BoundedFrameBuffer(maxsize=4)

        def _reader() -> None:
            assert self._buffer is not None
            while not self._stop_event.is_set():
                if self._paused:
                    time.sleep(0.03)
                    continue
                try:
                    ok, frame = self.camera.read()
                except Exception as exc:
                    logger.warning("Live capture read error: %s", exc)
                    time.sleep(min(self.settings.reconnect_seconds, 2.0))
                    continue
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                self._buffer.push(frame)

        self._reader_thread = threading.Thread(target=_reader, name="nexguard-capture", daemon=True)
        self._reader_thread.start()

    def _save_snapshot(self, frame: np.ndarray, prefix: str) -> Path:
        self.settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = self.settings.snapshots_dir / f"{prefix}_{stamp}.jpg"
        cv2.imwrite(str(out_path), frame)
        return out_path

    def _get_whatsapp_status(self) -> str:
        target_disp = format_international_phone(self.settings.whatsapp_target)
        if self.settings.test_mode:
            return f"TEST MODE ({target_disp})" if target_disp else "TEST MODE"
        if self._whatsapp_status_fn is not None:
            return self._whatsapp_status_fn()
        if self.alert_bridge is not None:
            label = self.alert_bridge.whatsapp_status_label()
            return f"{label} ({target_disp})" if target_disp and label == "CONNECTED" else label
        return "DISCONNECTED"

    def _overlay_state(self, paused: bool = False) -> OverlayState:
        primary = self.incident_manager.primary_active_incident()
        if primary is not None:
            if primary.alert_dispatched:
                disp = "ALERT_DISPATCHED"
            elif primary.alert_pending:
                disp = "ALERT_PENDING"
            else:
                disp = primary.state.value
        elif self.incident_manager.history:
            last_h = self.incident_manager.history[-1]
            disp = "ALERT_DISPATCHED" if last_h.alert_dispatched else "ALERT_PENDING"
        else:
            disp = "IDLE"

        return OverlayState(
            camera_id=self.settings.camera_id,
            camera_location=self.settings.camera_location,
            processing_fps=self.fps_meter.fps,
            avg_latency_ms=self.latency_meter.avg_ms,
            source_fps=self.camera.source_fps,
            whatsapp_status=self._get_whatsapp_status(),
            lifecycle_state=self.incident_manager.current_state(),
            involved_tracks=self.incident_manager.active_involved_track_map(),
            suspected_tracks=self._last_suspected_tracks,
            primary_incident=primary,
            dispatch_status=disp,
            paused=paused,
            fullscreen=self.window.fullscreen,
            snapshot_notice=self._snapshot_notice,
        )

    def _assess_incident_damage(
        self,
        frame: np.ndarray,
        tracks: list[TrackState],
        inc: ManagedIncident,
        force: bool = False,
    ) -> None:
        by_id = {t.track_id: t for t in tracks}
        best_result = None
        severity_rank = {
            "Severe visible damage": 5,
            "Major visible damage": 4,
            "Minor visible damage": 3,
            "No visible damage": 2,
            "Uncertain damage": 1,
            "UNKNOWN": 0,
        }
        for tid in sorted(inc.active_track_ids):
            tr = by_id.get(tid)
            if tr is None:
                continue
            res = self.damage_assessor.assess_crop(
                frame,
                tr.bbox,
                track_id=tid,
                frame_index=self.frames_processed,
                force=force,
            )
            if best_result is None or severity_rank.get(res.assessment, 0) > severity_rank.get(best_result.assessment, 0):
                best_result = res
        if best_result is not None:
            self.incident_manager.update_damage(
                inc.incident_id,
                assessment=best_result.assessment,
                overlay_status=best_result.overlay_status,
            )

    def _sync_bridge_statuses(self) -> None:
        if self.alert_bridge is None:
            return
        for inc in self.incident_manager.active_incidents:
            status = self.alert_bridge.get_dispatch_status(inc.incident_id)
            if status is not None:
                self.incident_manager.sync_dispatch_status(inc.incident_id, status)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[TrackState], AccidentDecision]:
        t0 = time.monotonic()
        detections = self.detector.detect(frame)
        tracks = self.tracker.update(detections, frame.shape)
        kinematics = assess_kinematics(tracks, frame.shape)
        decision = self.analyzer.analyze(frame, kinematics, vehicle_count=len(tracks))
        self.frames_processed += 1

        # 1. Update persistent incident lifecycle with active/retained tracks
        self.incident_manager.set_potential(decision.accident_status == "SUSPECTED")
        cleared = self.incident_manager.step_tracks(self.tracker.retained_track_ids())
        for c_inc in cleared:
            for tid in c_inc.involved_track_ids:
                self.damage_assessor.clear_track(tid)

        # 2. Register newly confirmed collision or update existing active incident
        self._last_suspected_tracks = (
            set(decision.suspected_track_ids) if decision.accident_status == "SUSPECTED" else set()
        )
        new_incident: ManagedIncident | None = None
        if decision.accident_status == "CONFIRMED" and tracks:
            involved = select_accident_involved_tracks(tracks, kinematics, frame.shape)
            if involved:
                fh, fw = frame.shape[:2]
                by_id = {t.track_id: t for t in tracks}
                centers = [by_id[tid].center for tid in involved if tid in by_id]
                centroid = (
                    (sum(c[0] for c in centers) / len(centers) / max(fw, 1), sum(c[1] for c in centers) / len(centers) / max(fh, 1))
                    if centers
                    else None
                )
                inc, is_new = self.incident_manager.register_confirmation(
                    involved_track_ids=involved,
                    confidence=decision.combined_confidence,
                    centroid=centroid,
                )
                if is_new:
                    new_incident = inc
                    self.active_incident_id = inc.incident_id
                    self._assess_incident_damage(frame, tracks, inc, force=True)

        # 3. Assess damage on ongoing active accident tracks (throttled per track_id)
        for inc in self.incident_manager.active_incidents:
            if inc is not new_incident:
                self._assess_incident_damage(frame, tracks, inc, force=False)

        self._sync_bridge_statuses()
        self.latency_meter.add((time.monotonic() - t0) * 1000.0)

        now_mono = time.monotonic()
        if self._snapshot_notice and now_mono > self._snapshot_notice_until:
            self._snapshot_notice = None

        rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

        # 4. Immediate snapshot & WhatsApp dispatch on newly confirmed incident
        if new_incident is not None:
            self._dispatch_new_incident(rendered, new_incident, decision)
            # Refresh HUD/red box if official incident ID changed (e.g. from IncidentStore)
            rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

        if self.incident_manager.primary_active_incident() is None:
            self.active_incident_id = None

        return rendered, tracks, decision

    def _dispatch_new_incident(
        self,
        annotated_frame: np.ndarray,
        inc: ManagedIncident,
        decision: AccidentDecision,
    ) -> None:
        self.incidents_confirmed += 1
        snap_path = self._save_snapshot(annotated_frame, prefix=f"{self.settings.camera_id}_incident")
        payload = {
            "camera_id": self.settings.camera_id,
            "camera_location": self.settings.camera_location,
            "confidence": inc.confidence,
            "spatial_prob": decision.spatial_prob,
            "temporal_prob": decision.temporal_prob,
            "kinematic_score": decision.kinematic_score,
            "motion_state": decision.motion_state,
            "involved_track_ids": sorted(inc.involved_track_ids),
            "damage_assessment": inc.damage_assessment,
            "snapshot_path": str(snap_path),
            "timestamp": inc.created_at,
        }
        if self.alert_bridge is not None:
            record = self.alert_bridge.submit_incident(payload)
            self.incident_manager.reassign_incident_id(inc.incident_id, record.incident_id)
            self.incident_manager.mark_alert_queued(record.incident_id, str(snap_path))
            self.active_incident_id = record.incident_id
        elif self._on_incident is not None:
            official_id = self._on_incident(payload)
            if official_id:
                self.incident_manager.reassign_incident_id(inc.incident_id, official_id)
                self.active_incident_id = official_id
            self.incident_manager.mark_alert_queued(self.active_incident_id or inc.incident_id, str(snap_path))
        else:
            self.incident_manager.mark_alert_queued(inc.incident_id, str(snap_path))

        logger.warning(
            "Accident CONFIRMED (incident=%s, tracks=%s, confidence=%.2f, damage=%s, snapshot=%s)",
            self.active_incident_id or inc.incident_id,
            inc.formatted_track_ids(),
            inc.confidence,
            inc.damage_assessment,
            snap_path,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._buffer is not None:
            self._buffer.close()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self.camera.release()
        if not self.headless:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass

    def handle_key(self, key_code: int) -> bool:
        """Handle F (fullscreen), Q (quit), P (pause), S (snapshot), R (reset). Returns False to quit."""
        if key_code < 0:
            return True
        ch = chr(key_code & 0xFF).lower()
        if ch == "q":
            self._stop_event.set()
            return False
        if ch == "f":
            fs = self.window.toggle_fullscreen()
            self._snapshot_notice = "Fullscreen ON" if fs else "Windowed mode"
            self._snapshot_notice_until = time.monotonic() + 2.0
            logger.info("Display switched to %s", "fullscreen" if fs else "windowed")
        elif ch == "p":
            self._paused = not self._paused
            logger.info("Surveillance %s by user", "paused" if self._paused else "resumed")
        elif ch == "s":
            target = self._last_rendered_frame if self._last_rendered_frame is not None else self._last_raw_frame
            if target is not None:
                snap = self._save_snapshot(target, prefix=f"{self.settings.camera_id}_manual")
                self._snapshot_notice = f"Snapshot saved: {snap.name}"
                self._snapshot_notice_until = time.monotonic() + 3.0
                logger.info("Manual snapshot saved to %s", snap)
        elif ch == "r":
            self.tracker.reset()
            self.analyzer.reset()
            self.damage_assessor.reset()
            self.incident_manager.reset()
            self.active_incident_id = None
            self._snapshot_notice = "Incident tracking reset"
            self._snapshot_notice_until = time.monotonic() + 2.5
            logger.info("Incident tracking reset by user")
        return True

    def _window_closed(self) -> bool:
        if self.headless:
            return False
        try:
            return cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except Exception:
            return False

    def run(self) -> int:
        """Run the surveillance loop with maximized/fullscreen OpenCV window or headless mode."""
        self.setup()
        is_live = self.camera.spec.is_live
        if is_live:
            self._start_live_reader()

        if not self.headless:
            self.window.open()

        try:
            while not self._stop_event.is_set():
                if self.max_frames is not None and self.frames_processed >= self.max_frames:
                    break

                if self._paused:
                    if not self.headless and self._last_raw_frame is not None and self._last_decision is not None:
                        paused_frame = render_surveillance_overlay(
                            self._last_raw_frame,
                            self._last_tracks,
                            self._last_decision,
                            self._overlay_state(paused=True),
                        )
                        cv2.imshow(self.WINDOW_NAME, self.window.render_frame(paused_frame))
                        key = cv2.waitKey(40)
                        if not self.handle_key(key) or self._window_closed():
                            break
                    else:
                        time.sleep(0.05)
                    continue

                if is_live and self._buffer is not None:
                    item = self._buffer.pop_latest(timeout=0.1)
                    if item is None:
                        if not self.headless:
                            key = cv2.waitKey(10)
                            if not self.handle_key(key) or self._window_closed():
                                break
                        continue
                    _, frame = item
                else:
                    ok, frame = self._read_uploaded_frame()
                    if not ok or frame is None:
                        logger.info("End of video stream reached (%d frames processed)", self.frames_processed)
                        break

                tick = self.limiter.pace()
                self.fps_meter.tick(tick)
                rendered, tracks, decision = self.process_frame(frame)
                self._last_raw_frame = frame
                self._last_tracks = tracks
                self._last_decision = decision
                self._last_rendered_frame = rendered

                if not self.headless:
                    cv2.imshow(self.WINDOW_NAME, self.window.render_frame(rendered))
                    key = cv2.waitKey(1)
                    if not self.handle_key(key) or self._window_closed():
                        break
        finally:
            self.stop()

        stats = self.summary()
        logger.info(
            "Surveillance session ended (frames=%d, dropped=%d, avg_fps=%.2f, incidents=%d)",
            stats.frames_processed,
            stats.dropped_frames,
            stats.avg_fps,
            stats.incidents_confirmed,
        )
        return 0

    def _read_uploaded_frame(self) -> tuple[bool, np.ndarray | None]:
        """Read next frame from uploaded video, skipping frames when source FPS exceeds cap."""
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return False, None
        src_fps = self.camera.source_fps
        if self.realtime_playback and src_fps > float(self.settings.max_fps) * 1.25:
            stride = max(1, int(round(src_fps / float(self.settings.max_fps))))
            for _ in range(stride - 1):
                ok_next, next_frame = self.camera.read()
                if not ok_next or next_frame is None:
                    break
                frame = next_frame
                self.frames_skipped += 1
        return True, frame

    def summary(self) -> SurveillanceSummary:
        dropped = self._buffer.dropped_frames if self._buffer is not None else 0
        last_id = self.incident_manager.history[-1].incident_id if self.incident_manager.history else self.active_incident_id
        return SurveillanceSummary(
            frames_processed=self.frames_processed,
            frames_skipped=self.frames_skipped,
            dropped_frames=dropped,
            avg_fps=round(self.fps_meter.fps, 2),
            avg_latency_ms=round(self.latency_meter.avg_ms, 2),
            incidents_confirmed=self.incidents_confirmed,
            last_incident_id=last_id,
        )
