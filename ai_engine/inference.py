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
from ai_engine.demo_scenarios import EvaluationMode, GroundTruthEvaluator, ScenarioSpec
from ai_engine.detector import VehicleDetector
from ai_engine.display import WindowController
from ai_engine.incident_manager import IncidentLifecycleState, IncidentManager, ManagedIncident
from ai_engine.overlay import OverlayState, render_surveillance_overlay
from ai_engine.performance import FpsLimiter, RollingFps, RollingLatency, get_gpu_memory_mb
from ai_engine.severity import SeverityAssessment, SeverityClassifier
from ai_engine.tracker import ByteTracker, KinematicAssessment, TrackState, assess_kinematics, select_accident_involved_tracks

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
    playback_fps: float = 0.0
    avg_delay_ms: float = 0.0
    queue_size: int = 0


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
        severity_classifier: SeverityClassifier | None = None,
        incident_manager: IncidentManager | None = None,
        alert_bridge: Any = None,
        on_incident: Callable[[dict[str, Any]], str | None] | None = None,
        whatsapp_status_fn: Callable[[], str] | None = None,
        scenario_spec: ScenarioSpec | None = None,
        evaluation_mode: EvaluationMode = EvaluationMode.AI_EVALUATION,
    ) -> None:
        self.settings = settings
        self.source_arg = source if source is not None else settings.camera_source
        self.headless = headless
        self.realtime_playback = realtime_playback
        self.max_frames = max_frames
        self.scenario_spec = scenario_spec
        self.evaluation_mode = evaluation_mode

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
            tracking_low_confidence=0.15,
            iou=settings.detector_iou,
            imgsz=settings.detector_imgsz,
            classes=settings.detector_classes,
        )
        self.tracker = tracker or ByteTracker(
            high_thresh=max(0.35, settings.detector_confidence),
            low_thresh=0.15,
        )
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
        self.severity_classifier = severity_classifier or SeverityClassifier()
        self.incident_manager = incident_manager or IncidentManager(
            incident_cooldown_seconds=settings.alert_cooldown_seconds,
        )
        self.window = WindowController(self.WINDOW_NAME, start_fullscreen=start_fullscreen)
        self.alert_bridge = alert_bridge
        self._on_incident = on_incident
        self._whatsapp_status_fn = whatsapp_status_fn

        self.limiter = FpsLimiter(settings.max_fps)
        self.fps_meter = RollingFps(window=30)
        self.playback_fps_meter = RollingFps(window=30)
        self.latency_meter = RollingLatency(window=30)
        self.delay_meter = RollingLatency(window=30)

        self.frames_processed = 0
        self.frames_skipped = 0
        self.incidents_confirmed = 0
        self.active_incident_id: str | None = None
        self.next_action: str = "quit"
        self._paused = False
        self._video_completed = False
        self._stop_event = threading.Event()
        self._capture_eof = threading.Event()
        self._state_lock = threading.RLock()
        self._seek_lock = threading.Lock()
        self._pending_seek_delta: float | None = None
        self._pending_replay = False
        self._display_buffer: BoundedFrameBuffer | None = None
        self._ai_buffer: BoundedFrameBuffer | None = None
        self._reader_thread: threading.Thread | None = None
        self._ai_thread: threading.Thread | None = None
        self._playback_anchor_mono: float | None = None
        self._playback_anchor_frames: int = 0
        self._snapshot_notice: str | None = None
        self._snapshot_notice_until: float = 0.0
        self._last_rendered_frame: np.ndarray | None = None
        self._last_tracks: list[TrackState] = []
        self._last_decision: AccidentDecision | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._last_suspected_tracks: set[int] = set()
        self._last_ai_severity: SeverityAssessment | None = None
        self._track_evidence: dict[int, dict[str, Any]] = {}
        self._last_collision_track_ids: tuple[int, ...] = ()
        self.gt_evaluator: GroundTruthEvaluator | None = (
            GroundTruthEvaluator(scenario_spec, evaluation_mode) if scenario_spec is not None else None
        )

    def setup(self) -> None:
        self.settings.require_valid()
        self.settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.settings.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.detector.load()
        if hasattr(self.detector, "warmup"):
            self.detector.warmup()
        self.analyzer.load()
        self.damage_assessor.load()
        self.camera.open()
        logger.info(
            "InferenceEngine ready (device=%s, max_fps=%d, source=%s, source_fps=%.2f, damage_model=%s, gpu_mem=%s)",
            self.settings.resolved_device(),
            self.settings.max_fps,
            self.camera.spec.display_name,
            self.camera.source_fps,
            self.damage_assessor.is_model_available,
            get_gpu_memory_mb(),
        )

    def _start_pipeline_threads(self, async_ai: bool) -> None:
        self._capture_eof.clear()
        is_live = self.camera.spec.is_live
        self._display_buffer = BoundedFrameBuffer(maxsize=2 if is_live else 12)
        self._ai_buffer = BoundedFrameBuffer(maxsize=2 if is_live else 1) if async_ai else None

        def _capture_loop() -> None:
            assert self._display_buffer is not None
            frame_seq = 0
            while not self._stop_event.is_set():
                replay_req = False
                seek_req: float | None = None
                with self._seek_lock:
                    if self._pending_replay:
                        replay_req = True
                        self._pending_replay = False
                    elif self._pending_seek_delta is not None:
                        seek_req = self._pending_seek_delta
                        self._pending_seek_delta = None

                if replay_req and not is_live:
                    self.camera.seek_frame(0)
                    self._display_buffer.clear()
                    if self._ai_buffer is not None:
                        self._ai_buffer.clear()
                    self._capture_eof.clear()
                elif seek_req is not None and not is_live:
                    self.camera.seek_delta_seconds(seek_req)
                    self._display_buffer.clear()
                    if self._ai_buffer is not None:
                        self._ai_buffer.clear()
                    self._capture_eof.clear()

                if self._paused or self._capture_eof.is_set():
                    time.sleep(0.02)
                    continue

                try:
                    ok, frame = self.camera.read()
                except Exception as exc:
                    logger.warning("Capture read error: %s", exc)
                    time.sleep(min(self.settings.reconnect_seconds, 1.5))
                    continue

                if not ok or frame is None:
                    if not is_live:
                        self._capture_eof.set()
                    else:
                        time.sleep(0.02)
                    continue

                frame_seq += 1
                ts = time.monotonic()
                payload = (self.camera.current_frame_index or frame_seq, ts, frame)
                if is_live:
                    self._display_buffer.push(payload, timestamp=ts)
                    if self._ai_buffer is not None:
                        self._ai_buffer.push(payload, timestamp=ts)
                else:
                    while not self._stop_event.is_set():
                        with self._seek_lock:
                            if self._pending_replay or self._pending_seek_delta is not None:
                                break
                        if self._display_buffer.push_blocking(payload, timestamp=ts, timeout=0.05):
                            break

        def _ai_loop() -> None:
            assert self._ai_buffer is not None
            while not self._stop_event.is_set():
                if self.max_frames is not None and self.frames_processed >= self.max_frames:
                    break
                if self._paused:
                    time.sleep(0.03)
                    continue
                item = self._ai_buffer.pop_latest(timeout=0.05)
                if item is None:
                    continue
                _, payload = item
                frame_idx, captured_at, ai_frame = payload
                self.delay_meter.add((time.monotonic() - captured_at) * 1000.0)
                tick = self.limiter.pace()
                self.fps_meter.tick(tick)
                ai_ts = (
                    float(frame_idx) / max(self.camera.source_fps or 30.0, 1.0)
                    if not is_live
                    else None
                )
                try:
                    self.process_frame(ai_frame, timestamp_sec=ai_ts)
                except Exception as exc:
                    logger.error("Async AI worker error (continuing playback): %s", exc)
                if self.max_frames is not None and self.frames_processed >= self.max_frames:
                    self._stop_event.set()
                    break

        self._reader_thread = threading.Thread(target=_capture_loop, name="nexguard-capture", daemon=True)
        self._reader_thread.start()
        if async_ai:
            self._ai_thread = threading.Thread(target=_ai_loop, name="nexguard-ai", daemon=True)
            self._ai_thread.start()

    def _save_snapshot(self, frame: np.ndarray, prefix: str) -> Path:
        self.settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = self.settings.snapshots_dir / f"{prefix}_{stamp}.jpg"
        cv2.imwrite(str(out_path), frame)
        return out_path

    def _get_whatsapp_status(self) -> str:
        primary = self.incident_manager.primary_active_incident()
        active_sev = (
            primary.severity
            if primary is not None
            else (
                self.incident_manager.history[-1].severity
                if self.incident_manager.history
                else (self.scenario_spec.expected_severity if self.scenario_spec is not None else None)
            )
        )
        routed = self.settings.target_for_severity(active_sev) if active_sev else None
        target_disp = format_international_phone(routed) if routed else ""
        if self.settings.test_mode:
            return f"TEST MODE ({target_disp})" if target_disp else "TEST MODE"
        if self._whatsapp_status_fn is not None:
            return self._whatsapp_status_fn()
        if self.alert_bridge is not None:
            label = self.alert_bridge.whatsapp_status_label()
            return f"{label} ({target_disp})" if target_disp and label == "CONNECTED" else label
        return "DISCONNECTED"

    def _progress_label(self) -> str:
        if self.camera.spec.is_live or self.camera.total_frames <= 0:
            return ""
        fps = self.camera.source_fps if self.camera.source_fps > 0 else 25.0
        cur_s = float(self.camera.current_frame_index) / fps
        tot_s = float(self.camera.total_frames) / fps
        return f"{cur_s:.1f}s/{tot_s:.1f}s"

    def _overlay_state(self, paused: bool = False) -> OverlayState:
        with self._state_lock:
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

            dropped = 0
            q_size = 0
            if self._ai_buffer is not None:
                dropped += self._ai_buffer.dropped_frames
                q_size += len(self._ai_buffer)
            if self._display_buffer is not None:
                dropped += self._display_buffer.dropped_frames
                q_size += len(self._display_buffer)

            return OverlayState(
                camera_id=self.settings.camera_id,
                camera_location=self.settings.camera_location,
                processing_fps=self.fps_meter.fps,
                avg_latency_ms=self.latency_meter.avg_ms,
                source_fps=self.camera.source_fps,
                whatsapp_status=self._get_whatsapp_status(),
                lifecycle_state=self.incident_manager.current_state(),
                involved_tracks=self.incident_manager.active_involved_track_map(),
                suspected_tracks=set(self._last_suspected_tracks),
                primary_incident=primary,
                dispatch_status=disp,
                paused=paused,
                fullscreen=self.window.fullscreen,
                snapshot_notice=self._snapshot_notice,
                playback_fps=self.playback_fps_meter.fps or self.camera.source_fps,
                frame_delay_ms=self.delay_meter.avg_ms,
                dropped_frames=dropped,
                queue_size=q_size,
                is_video_upload=not self.camera.spec.is_live,
                video_completed=self._video_completed,
                progress_text=self._progress_label(),
                evaluation_mode=self.evaluation_mode.value,
                scenario_label=self.scenario_spec.title if self.scenario_spec is not None else None,
                expected_severity=self.scenario_spec.expected_severity if self.scenario_spec is not None else None,
                ai_prediction_status=self._last_decision.accident_status if self._last_decision is not None else "NONE",
                ai_prediction_severity=self._last_ai_severity.level.value if self._last_ai_severity is not None else "UNKNOWN",
                ai_confidence=self._last_decision.combined_confidence if self._last_decision is not None else 0.0,
                agreement_status=self.gt_evaluator.latest.agreement_status if self.gt_evaluator is not None else None,
                demo_involved_count=(
                    len(primary.involved_track_ids) if primary is not None else len(self.incident_manager.active_involved_track_map())
                )
                if self.scenario_spec is not None
                else None,
            )

    def _assess_incident_damage(
        self,
        frame: np.ndarray,
        tracks: list[TrackState],
        inc: ManagedIncident,
        force: bool = False,
    ):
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
                damage_confidence=best_result.confidence,
            )
        return best_result

    def _evaluate_incident_severity(
        self,
        inc: ManagedIncident,
        tracks: list[TrackState],
        kinematics: KinematicAssessment,
        decision: AccidentDecision,
        damage_result: Any = None,
    ) -> str | None:
        by_id = {t.track_id: t for t in tracks}
        involved_objs = [by_id[tid] for tid in sorted(inc.involved_track_ids) if tid in by_id]
        inc.peak_kinematic_score = max(inc.peak_kinematic_score, float(kinematics.collision_score), float(decision.kinematic_score))
        inc.peak_deceleration = max(inc.peak_deceleration, max((t.deceleration for t in involved_objs), default=0.0))
        inc.peak_heading_deg = max(inc.peak_heading_deg, max((t.heading_change_deg for t in involved_objs), default=0.0))
        cur_roll = sum(
            1
            for t in involved_objs
            if t.aspect_change >= self.severity_classifier.config.rollover_aspect_thresh
            and t.heading_change_deg >= self.severity_classifier.config.rollover_heading_thresh_deg
        )
        inc.peak_rollover_count = max(inc.peak_rollover_count, cur_roll)

        sev = self.severity_classifier.classify(
            accident_status="CONFIRMED",
            accident_confidence=max(inc.confidence, decision.combined_confidence),
            spatial_prob=decision.spatial_prob,
            temporal_prob=decision.temporal_prob,
            kinematics=kinematics,
            involved_tracks=involved_objs,
            damage_result=damage_result,
            damage_assessment_override=inc.damage_assessment,
            peak_kinematic_score=inc.peak_kinematic_score,
            peak_deceleration_override=inc.peak_deceleration,
            peak_heading_override=inc.peak_heading_deg,
            peak_rollover_count=inc.peak_rollover_count,
        )
        return self.incident_manager.update_severity(inc.incident_id, sev)

    def _sync_bridge_statuses(self) -> None:
        if self.alert_bridge is None:
            return
        for inc in self.incident_manager.active_incidents:
            status = self.alert_bridge.get_dispatch_status(inc.incident_id)
            if status is not None:
                self.incident_manager.sync_dispatch_status(inc.incident_id, status)

    def _record_track_evidence(
        self,
        tracks: list[TrackState],
        kinematics: KinematicAssessment,
        decision: AccidentDecision,
        timestamp_sec: float,
    ) -> None:
        collided = set(decision.involved_track_ids) | set(kinematics.involved_track_ids)
        suspected = set(decision.suspected_track_ids) | set(kinematics.suspected_track_ids)
        if collided:
            self._last_collision_track_ids = tuple(sorted(collided))
        for t in tracks:
            entry = self._track_evidence.get(t.track_id)
            spd = max(float(t.speed), float(t.prev_speed))
            bw = max(0.0, t.bbox[2] - t.bbox[0])
            bh = max(0.0, t.bbox[3] - t.bbox[1])
            if entry is None:
                self._track_evidence[t.track_id] = {
                    "track_id": t.track_id,
                    "class_name": t.class_name,
                    "bbox": t.bbox,
                    "hits": int(t.hits),
                    "frames_seen": 1,
                    "area_sum": float(bw * bh),
                    "avg_area": float(bw * bh),
                    "max_area": float(bw * bh),
                    "max_speed": spd,
                    "last_speed": float(t.speed),
                    "max_decel": float(t.deceleration),
                    "max_heading": float(t.heading_change_deg),
                    "max_aspect": float(t.aspect_change),
                    "ever_collided": t.track_id in collided,
                    "ever_suspected": t.track_id in suspected,
                    "last_seen_ts": float(timestamp_sec),
                }
            else:
                entry["class_name"] = t.class_name
                entry["bbox"] = t.bbox
                entry["hits"] = max(int(entry["hits"]), int(t.hits))
                entry["frames_seen"] = int(entry["frames_seen"]) + 1
                entry["area_sum"] = float(entry["area_sum"]) + float(bw * bh)
                entry["avg_area"] = float(entry["area_sum"]) / max(1, int(entry["frames_seen"]))
                entry["max_area"] = max(float(entry["max_area"]), float(bw * bh))
                entry["max_speed"] = max(float(entry["max_speed"]), spd)
                entry["last_speed"] = float(t.speed)
                entry["max_decel"] = max(float(entry["max_decel"]), float(t.deceleration))
                entry["max_heading"] = max(float(entry["max_heading"]), float(t.heading_change_deg))
                entry["max_aspect"] = max(float(entry["max_aspect"]), float(t.aspect_change))
                entry["ever_collided"] = bool(entry["ever_collided"] or (t.track_id in collided))
                entry["ever_suspected"] = bool(entry["ever_suspected"] or (t.track_id in suspected))
                entry["last_seen_ts"] = float(timestamp_sec)

    def _select_demo_involved_tracks(self) -> tuple[int, ...]:
        if self.scenario_spec is None:
            return ()
        if self.scenario_spec.known_involved_track_ids:
            return self.scenario_spec.known_involved_track_ids

        ev_list = list(self._track_evidence.values())
        if not ev_list:
            return self._last_collision_track_ids

        start_ts = max(0.0, float(self.scenario_spec.event_start_timestamp) - 1.5)
        recent = [e for e in ev_list if float(e["last_seen_ts"]) >= start_ts] or ev_list
        cat = str(self.scenario_spec.accident_category or "").lower()

        if any(tok in cat for tok in ("truck", "clearance", "rollover")):
            collided_heavy = [
                tid
                for tid in self._last_collision_track_ids
                if tid in self._track_evidence
                and str(self._track_evidence[tid]["class_name"]).lower() in {"truck", "bus"}
                and float(self._track_evidence[tid]["max_area"]) >= 6000.0
            ]
            if collided_heavy:
                return tuple(sorted(collided_heavy))
            heavy_movers = [
                e
                for e in recent
                if str(e["class_name"]).lower() in {"truck", "bus"}
                and int(e["hits"]) >= 3
                and float(e["max_area"]) >= 6000.0
                and float(e["max_speed"]) >= 0.0025
            ]
            if heavy_movers:
                heavy_movers.sort(
                    key=lambda e: (
                        bool(e["ever_collided"]),
                        bool(e["ever_suspected"]),
                        float(e["max_area"]),
                        float(e["max_decel"]),
                        float(e["max_speed"]),
                    ),
                    reverse=True,
                )
                return (int(heavy_movers[0]["track_id"]),)

        if self._last_collision_track_ids:
            fg_collided = [
                tid
                for tid in self._last_collision_track_ids
                if tid in self._track_evidence
                and int(self._track_evidence[tid]["frames_seen"]) >= 10
                and float(self._track_evidence[tid]["avg_area"]) >= 12000.0
            ]
            if fg_collided:
                return tuple(sorted(fg_collided))

        if any(tok in cat for tok in ("multi", "rear_end", "collision")):
            from ai_engine.detector import compute_iou
            best_pair: tuple[float, tuple[int, int]] | None = None
            candidates = [
                e for e in recent if int(e["frames_seen"]) >= 10 and float(e["avg_area"]) >= 12000.0
            ]
            if len(candidates) < 2:
                candidates = [
                    e for e in recent if int(e["hits"]) >= 5 and float(e["avg_area"]) >= 6000.0
                ]
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    a, b = candidates[i], candidates[j]
                    if max(float(a["max_speed"]), float(b["max_speed"])) < 0.004:
                        continue
                    iou = compute_iou(a["bbox"], b["bbox"])
                    ax, ay = (a["bbox"][0] + a["bbox"][2]) * 0.5, (a["bbox"][1] + a["bbox"][3]) * 0.5
                    bx, by = (b["bbox"][0] + b["bbox"][2]) * 0.5, (b["bbox"][1] + b["bbox"][3]) * 0.5
                    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                    decel_bonus = 10.0 * (min(0.03, float(a["max_decel"])) + min(0.03, float(b["max_decel"])))
                    area_bonus = 0.35 * min(1.0, (float(a["avg_area"]) + float(b["avg_area"])) / 90000.0)
                    pair_score = iou * 4.0 + max(0.0, 1.0 - dist / 450.0) + decel_bonus + area_bonus
                    if iou > 0.0 or dist <= 320.0:
                        pair = tuple(sorted((int(a["track_id"]), int(b["track_id"]))))
                        if best_pair is None or pair_score > best_pair[0]:
                            best_pair = (pair_score, pair)
            if best_pair is not None:
                return best_pair[1]

        movers = [
            e
            for e in recent
            if int(e["hits"]) >= 5
            and float(e["avg_area"]) >= 6000.0
            and (bool(e["ever_collided"]) or bool(e["ever_suspected"]) or float(e["max_speed"]) >= 0.003)
        ]
        if movers:
            movers.sort(
                key=lambda e: (
                    bool(e["ever_collided"]),
                    bool(e["ever_suspected"]),
                    min(0.03, float(e["max_decel"])),
                    float(e["max_area"]),
                    float(e["max_speed"]),
                ),
                reverse=True,
            )
            limit = 2 if any(tok in cat for tok in ("multi", "rear_end", "collision")) else 1
            return tuple(sorted(int(e["track_id"]) for e in movers[:limit]))
        return ()

    def _maybe_trigger_judge_demo(self, frame: np.ndarray, timestamp_sec: float) -> None:
        """Trigger deterministic Judge Scenario incident workflow at scenario interval onset.

        Strictly never modifies AI detector/analyzer predictions.
        """
        if self.gt_evaluator is None or self.scenario_spec is None:
            return
        with self._state_lock:
            if self.gt_evaluator.ai_confirmed_ever or self.incident_manager.history:
                return
            if not self.gt_evaluator.should_trigger_demo_workflow(timestamp_sec):
                return
            ai_status = self._last_decision.accident_status if self._last_decision is not None else "NONE"
            ai_conf = self._last_decision.combined_confidence if self._last_decision is not None else 0.0
            ai_sev = self._last_ai_severity.level.value if self._last_ai_severity is not None else "UNKNOWN"
            agreement = self.gt_evaluator.latest.agreement_status
            involved_ids = self._select_demo_involved_tracks()
            inc, is_new = self.incident_manager.register_judge_scenario_incident(
                scenario_id=self.scenario_spec.scenario_id,
                expected_severity=self.scenario_spec.expected_severity,
                expected_severity_level=self.scenario_spec.expected_severity_level,
                involved_track_ids=involved_ids,
                ai_confidence=ai_conf,
                ai_prediction_severity=ai_sev,
                prediction_agreement=agreement,
            )
            if is_new:
                self.active_incident_id = inc.incident_id
                dec = self._last_decision or AccidentDecision(0.0, 0.0, 0.0, ai_conf, "NORMAL", ai_status, False, 0, ())
                rendered = render_surveillance_overlay(frame, list(self._last_tracks), dec, self._overlay_state(paused=self._paused))
                self._dispatch_new_incident(rendered, inc, dec)

    def process_frame(self, frame: np.ndarray, timestamp_sec: float | None = None) -> tuple[np.ndarray, list[TrackState], AccidentDecision]:
        t0 = time.monotonic()
        detections = self.detector.detect(frame)
        with self._state_lock:
            tracks = self.tracker.update(detections, frame.shape)
            kinematics = assess_kinematics(tracks, frame.shape)
            decision = self.analyzer.analyze(
                frame,
                kinematics,
                vehicle_count=len(tracks),
                now=timestamp_sec,
            )
            self.frames_processed += 1

            # Always record independent AI severity prediction strictly from actual model outputs
            by_id = {t.track_id: t for t in tracks}
            ai_involved = [by_id[tid] for tid in decision.involved_track_ids if tid in by_id]
            self._last_ai_severity = self.severity_classifier.classify(
                accident_status=decision.accident_status,
                accident_confidence=decision.combined_confidence,
                spatial_prob=decision.spatial_prob,
                temporal_prob=decision.temporal_prob,
                kinematics=kinematics,
                involved_tracks=ai_involved,
            )
            ts_val = timestamp_sec if timestamp_sec is not None else self.camera.current_timestamp_sec
            self._record_track_evidence(tracks, kinematics, decision, ts_val)
            if self.gt_evaluator is not None:
                self.gt_evaluator.observe(
                    timestamp_sec=ts_val,
                    ai_status=decision.accident_status,
                    ai_severity=self._last_ai_severity.level.value,
                    ai_confidence=decision.combined_confidence,
                )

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
                involved = decision.involved_track_ids or select_accident_involved_tracks(
                    tracks, kinematics, frame.shape
                )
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
                        dmg_res = self._assess_incident_damage(frame, tracks, inc, force=True)
                        self._evaluate_incident_severity(inc, tracks, kinematics, decision, dmg_res)

            # 3. Assess damage & check severity upgrades on ongoing active accident tracks
            escalations: list[tuple[ManagedIncident, str]] = []
            for inc in self.incident_manager.active_incidents:
                if inc.is_demo_scenario and (
                    inc.demo_fallback_locked
                    or inc.damage_assessment == "UNKNOWN (demo fallback)"
                    or self.gt_evaluator is None
                    or not self.gt_evaluator.ai_confirmed_ever
                ):
                    continue
                if inc is not new_incident:
                    dmg_res = self._assess_incident_damage(frame, tracks, inc, force=False)
                    prev_sev = self._evaluate_incident_severity(inc, tracks, kinematics, decision, dmg_res)
                    if prev_sev is not None:
                        escalations.append((inc, prev_sev))

            self._sync_bridge_statuses()
            self.latency_meter.add((time.monotonic() - t0) * 1000.0)

            now_mono = time.monotonic()
            if self._snapshot_notice and now_mono > self._snapshot_notice_until:
                self._snapshot_notice = None

            self._last_raw_frame = frame
            self._last_tracks = list(tracks)
            self._last_decision = decision
            rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

            # 4. Immediate snapshot & non-blocking WhatsApp dispatch on newly confirmed incident or escalation
            if new_incident is not None:
                if self.gt_evaluator is not None and self.scenario_spec is not None:
                    self.incident_manager.annotate_demo_comparison(
                        new_incident.incident_id,
                        scenario_id=self.scenario_spec.scenario_id,
                        human_reviewed_severity=self.scenario_spec.human_reviewed_severity,
                        ai_prediction_severity=new_incident.severity,
                        ai_confidence=new_incident.confidence,
                        prediction_agreement=self.gt_evaluator.latest.agreement_status,
                    )
                self._dispatch_new_incident(rendered, new_incident, decision)
                rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

            for esc_inc, prev_sev in escalations:
                self._dispatch_escalation(rendered, esc_inc, decision, previous_severity=prev_sev)
                rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

            if self.gt_evaluator is not None and new_incident is None:
                self._maybe_trigger_judge_demo(frame, ts_val)
                rendered = render_surveillance_overlay(frame, tracks, decision, self._overlay_state(paused=self._paused))

            self._last_rendered_frame = rendered
            if self.incident_manager.primary_active_incident() is None:
                self.active_incident_id = None

            return rendered, tracks, decision

    def _render_latest_state(self, frame: np.ndarray) -> np.ndarray:
        """Render the display frame cleanly using latest published tracks/decision without waiting on AI."""
        with self._state_lock:
            now_mono = time.monotonic()
            if self._snapshot_notice and now_mono > self._snapshot_notice_until:
                self._snapshot_notice = None
            self._sync_bridge_statuses()
            tracks = list(self._last_tracks)
            decision = self._last_decision or AccidentDecision(
                spatial_prob=0.0,
                temporal_prob=0.0,
                kinematic_score=0.0,
                combined_confidence=0.0,
                motion_state="NORMAL",
                accident_status="NORMAL",
                confirmed_now=False,
                consecutive_hits=0,
                involved_track_ids=(),
            )
            state = self._overlay_state(paused=self._paused)
        rendered = render_surveillance_overlay(frame, tracks, decision, state)
        self._last_raw_frame = frame
        self._last_rendered_frame = rendered
        return rendered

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
            "damage_confidence": inc.damage_confidence,
            "severity": inc.severity,
            "severity_level": inc.severity_level,
            "severity_confidence": inc.severity_confidence,
            "recommended_action": inc.recommended_action,
            "is_demo_scenario": inc.is_demo_scenario,
            "scenario_id": inc.scenario_id,
            "human_reviewed_label": self.scenario_spec.human_reviewed_severity if self.scenario_spec is not None else None,
            "ai_prediction_severity": inc.ai_prediction_severity or inc.severity,
            "prediction_agreement": inc.prediction_agreement,
            "source_license": self.scenario_spec.source_license if self.scenario_spec is not None else None,
            "footage_type": self.scenario_spec.footage_type if self.scenario_spec is not None else "REAL",
            "snapshot_path": str(snap_path),
            "timestamp": inc.created_at,
        }
        if self.alert_bridge is not None:
            record = self.alert_bridge.submit_incident(payload)
            self.incident_manager.reassign_incident_id(inc.incident_id, record.incident_id)
            self.incident_manager.mark_alert_queued(record.incident_id, str(snap_path), severity=inc.severity)
            self.active_incident_id = record.incident_id
        elif self._on_incident is not None:
            official_id = self._on_incident(payload)
            if official_id:
                self.incident_manager.reassign_incident_id(inc.incident_id, official_id)
                self.active_incident_id = official_id
            self.incident_manager.mark_alert_queued(self.active_incident_id or inc.incident_id, str(snap_path), severity=inc.severity)
        else:
            self.incident_manager.mark_alert_queued(inc.incident_id, str(snap_path), severity=inc.severity)

        logger.warning(
            "Accident CONFIRMED (incident=%s, severity=%s, tracks=%s, confidence=%.2f, sev_conf=%.2f, damage=%s, snapshot=%s)",
            self.active_incident_id or inc.incident_id,
            inc.severity_display,
            inc.formatted_track_ids(),
            inc.confidence,
            inc.severity_confidence,
            inc.damage_assessment,
            snap_path,
        )

    def _dispatch_escalation(
        self,
        annotated_frame: np.ndarray,
        inc: ManagedIncident,
        decision: AccidentDecision,
        previous_severity: str,
    ) -> None:
        snap_path = self._save_snapshot(annotated_frame, prefix=f"{self.settings.camera_id}_{inc.incident_id}_esc")
        payload = {
            "incident_id": inc.incident_id,
            "camera_id": self.settings.camera_id,
            "camera_location": self.settings.camera_location,
            "confidence": inc.confidence,
            "spatial_prob": decision.spatial_prob,
            "temporal_prob": decision.temporal_prob,
            "kinematic_score": decision.kinematic_score,
            "motion_state": decision.motion_state,
            "involved_track_ids": sorted(inc.involved_track_ids),
            "damage_assessment": inc.damage_assessment,
            "damage_confidence": inc.damage_confidence,
            "severity": inc.severity,
            "severity_level": inc.severity_level,
            "severity_confidence": inc.severity_confidence,
            "recommended_action": inc.recommended_action,
            "previous_severity": previous_severity,
            "is_escalation": True,
            "dispatch_key": f"{inc.incident_id}:ESCALATION:{inc.severity}",
            "snapshot_path": str(snap_path),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.alert_bridge is not None:
            self.alert_bridge.submit_escalation(inc.incident_id, payload)
        elif self._on_incident is not None:
            self._on_incident(payload)
        logger.warning(
            "Incident SEVERITY ESCALATED (%s: %s -> %s, sev_conf=%.2f, damage=%s, snapshot=%s)",
            inc.incident_id,
            previous_severity,
            inc.severity,
            inc.severity_confidence,
            inc.damage_assessment,
            snap_path,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._display_buffer is not None:
            self._display_buffer.close()
        if self._ai_buffer is not None:
            self._ai_buffer.close()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        if self._ai_thread is not None and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=2.0)
        self.camera.release()
        if not self.headless:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:
                pass

    def _request_seek(self, delta_seconds: float) -> None:
        if self.camera.spec.is_live:
            return
        with self._seek_lock:
            self._pending_seek_delta = (self._pending_seek_delta or 0.0) + float(delta_seconds)
        self._video_completed = False
        self._playback_anchor_mono = None
        dir_label = f"+{delta_seconds:.0f}s" if delta_seconds > 0 else f"{delta_seconds:.0f}s"
        self._snapshot_notice = f"Seek {dir_label}"
        self._snapshot_notice_until = time.monotonic() + 1.5

    def _request_replay(self) -> None:
        if self.camera.spec.is_live:
            return
        with self._seek_lock:
            self._pending_replay = True
        self._video_completed = False
        self._paused = False
        self._playback_anchor_mono = None
        self._snapshot_notice = "Replaying video (saved incidents preserved)"
        self._snapshot_notice_until = time.monotonic() + 2.5

    def handle_key(self, key_code: int) -> bool:
        """Handle SPACE/P (pause), F (fullscreen), Q (quit), LEFT/RIGHT (seek), S (snapshot), R (reset/replay)."""
        if key_code < 0:
            return True
        if key_code in {65361, 2424832, 81} and key_code != ord("Q"):
            self._request_seek(-5.0)
            return True
        if key_code in {65363, 2555904, 83} and key_code != ord("S"):
            self._request_seek(5.0)
            return True
        ch = chr(key_code & 0xFF).lower()
        if ch == "q":
            self.next_action = "quit"
            self._stop_event.set()
            return False
        if ch == "n" and self._video_completed:
            self.next_action = "select_new"
            self._stop_event.set()
            return False
        if ch == "f":
            fs = self.window.toggle_fullscreen()
            self._snapshot_notice = "Fullscreen ON" if fs else "Windowed mode"
            self._snapshot_notice_until = time.monotonic() + 2.0
            logger.info("Display switched to %s", "fullscreen" if fs else "windowed")
        elif ch in {"p", " "}:
            if not self._video_completed:
                self._paused = not self._paused
                self._playback_anchor_mono = None
                logger.info("Surveillance %s by user", "paused" if self._paused else "resumed")
        elif ch in {",", "["}:
            self._request_seek(-5.0)
        elif ch in {".", "]"}:
            self._request_seek(5.0)
        elif ch == "s":
            target = self._last_rendered_frame if self._last_rendered_frame is not None else self._last_raw_frame
            if target is not None:
                snap = self._save_snapshot(target, prefix=f"{self.settings.camera_id}_manual")
                self._snapshot_notice = f"Snapshot saved: {snap.name}"
                self._snapshot_notice_until = time.monotonic() + 3.0
                logger.info("Manual snapshot saved to %s", snap)
        elif ch == "r":
            if self._video_completed and not self.camera.spec.is_live:
                self._request_replay()
            else:
                with self._state_lock:
                    self.tracker.reset()
                    self.analyzer.reset()
                    self.damage_assessor.reset()
                    self.incident_manager.reset()
                    self.active_incident_id = None
                    self._last_suspected_tracks = set()
                    self._track_evidence.clear()
                    self._last_collision_track_ids = ()
                self._snapshot_notice = "Incident tracking reset"
                self._snapshot_notice_until = time.monotonic() + 2.5
                logger.info("Incident tracking reset by user")
        return True

    @staticmethod
    def _poll_key(delay_ms: int) -> int:
        # Honor test monkeypatches on cv2.waitKey while using waitKeyEx for desktop arrow keys.
        if getattr(cv2.waitKey, "__module__", "cv2") != "cv2" or not hasattr(cv2, "waitKeyEx"):
            return int(cv2.waitKey(delay_ms))
        return int(cv2.waitKeyEx(delay_ms))

    def _window_closed(self) -> bool:
        if self.headless:
            return False
        try:
            return cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except Exception:
            return False

    def _pace_uploaded_playback(self, target_fps: float) -> None:
        if target_fps <= 0.5 or not self.realtime_playback:
            return
        now = time.monotonic()
        if self._playback_anchor_mono is None:
            self._playback_anchor_mono = now
            self._playback_anchor_frames = 0
            return
        self._playback_anchor_frames += 1
        target_ts = self._playback_anchor_mono + (float(self._playback_anchor_frames) / target_fps)
        remaining = target_ts - now
        if remaining > 0.0:
            time.sleep(min(remaining, 0.25))
        elif remaining < -0.5:
            # Re-anchor after pause/lag instead of fast-forwarding uncontrollably
            self._playback_anchor_mono = time.monotonic()
            self._playback_anchor_frames = 0

    def run(self) -> int:
        """Run decoupled capture, bounded buffer, async AI (<=20 FPS), and smooth OpenCV playback."""
        self.setup()
        is_live = self.camera.spec.is_live
        async_ai = is_live or self.realtime_playback
        self._start_pipeline_threads(async_ai=async_ai)

        if not self.headless:
            subtitle = self.scenario_spec.title if self.scenario_spec is not None else None
            self.window.open(subtitle=subtitle)

        target_playback_fps = self.camera.source_fps if self.camera.source_fps > 0.5 else float(self.settings.max_fps)

        try:
            while not self._stop_event.is_set():
                if self.max_frames is not None and self.frames_processed >= self.max_frames:
                    break

                if self._video_completed:
                    if self.headless:
                        break
                    if self._last_raw_frame is not None:
                        completed_frame = self._render_latest_state(self._last_raw_frame)
                        cv2.imshow(self.WINDOW_NAME, self.window.render_frame(completed_frame))
                        key = self._poll_key(40)
                        if not self.handle_key(key) or self._window_closed():
                            break
                    else:
                        time.sleep(0.04)
                    continue

                if self._paused:
                    if not self.headless and self._last_raw_frame is not None:
                        paused_frame = self._render_latest_state(self._last_raw_frame)
                        cv2.imshow(self.WINDOW_NAME, self.window.render_frame(paused_frame))
                        key = self._poll_key(40)
                        if not self.handle_key(key) or self._window_closed():
                            break
                    else:
                        time.sleep(0.05)
                    continue

                assert self._display_buffer is not None
                item = (
                    self._display_buffer.pop_latest(timeout=0.05)
                    if is_live
                    else self._display_buffer.pop(timeout=0.05)
                )
                if item is None:
                    if not is_live and self._capture_eof.is_set() and len(self._display_buffer) == 0:
                        # Allow async AI worker a moment to finish in-flight frame / max_frames on short clips
                        if async_ai and self._ai_buffer is not None:
                            deadline = time.monotonic() + (0.6 if (self.headless and self.max_frames) else 0.15)
                            while time.monotonic() < deadline and not self._stop_event.is_set():
                                if self.max_frames is not None and self.frames_processed >= self.max_frames:
                                    break
                                if len(self._ai_buffer) == 0 and self.max_frames is None:
                                    break
                                time.sleep(0.02)
                        if self.headless or (self.max_frames is not None and self.frames_processed >= self.max_frames):
                            logger.info("End of video stream reached (%d frames processed)", self.frames_processed)
                            break
                        self._video_completed = True
                        logger.info("Video playback completed (frames_processed=%d)", self.frames_processed)
                        continue
                    if not self.headless:
                        key = self._poll_key(10)
                        if not self.handle_key(key) or self._window_closed():
                            break
                    continue

                _, payload = item
                frame_idx, captured_at, frame = payload
                ts_sec = float(frame_idx) / max(self.camera.source_fps or 30.0, 1.0)

                if async_ai:
                    if not is_live:
                        self._pace_uploaded_playback(target_playback_fps)
                        if self._ai_buffer is not None:
                            self._ai_buffer.push((frame_idx, time.monotonic(), frame), timestamp=captured_at)
                        self._maybe_trigger_judge_demo(frame, ts_sec)
                    else:
                        self.delay_meter.add((time.monotonic() - captured_at) * 1000.0)
                    self.playback_fps_meter.tick()
                    rendered = self._render_latest_state(frame)
                else:
                    # Deterministic non-dropping sequential analysis (--fast / scripted scenarios)
                    tick = self.limiter.pace()
                    self.fps_meter.tick(tick)
                    self.playback_fps_meter.tick(tick)
                    rendered, _, _ = self.process_frame(frame, timestamp_sec=ts_sec)

                if not self.headless:
                    cv2.imshow(self.WINDOW_NAME, self.window.render_frame(rendered))
                    key = self._poll_key(1)
                    if not self.handle_key(key) or self._window_closed():
                        break
        finally:
            self.stop()

        stats = self.summary()
        logger.info(
            "Surveillance session ended (frames=%d, dropped=%d, ai_fps=%.2f, playback_fps=%.2f, incidents=%d)",
            stats.frames_processed,
            stats.dropped_frames,
            stats.avg_fps,
            stats.playback_fps,
            stats.incidents_confirmed,
        )
        return 0

    def summary(self) -> SurveillanceSummary:
        dropped = 0
        q_size = 0
        if self._ai_buffer is not None:
            dropped += self._ai_buffer.dropped_frames
            q_size += len(self._ai_buffer)
        if self._display_buffer is not None:
            dropped += self._display_buffer.dropped_frames
            q_size += len(self._display_buffer)
        last_id = self.incident_manager.history[-1].incident_id if self.incident_manager.history else self.active_incident_id
        return SurveillanceSummary(
            frames_processed=self.frames_processed,
            frames_skipped=self.frames_skipped,
            dropped_frames=dropped,
            avg_fps=round(self.fps_meter.fps, 2),
            avg_latency_ms=round(self.latency_meter.avg_ms, 2),
            incidents_confirmed=self.incidents_confirmed,
            last_incident_id=last_id,
            playback_fps=round(self.playback_fps_meter.fps, 2),
            avg_delay_ms=round(self.delay_meter.avg_ms, 2),
            queue_size=q_size,
        )
