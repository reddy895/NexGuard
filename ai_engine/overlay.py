"""OpenCV live surveillance overlay renderer with 3-state (Normal/Suspected/Confirmed) HUD."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentDecision
from ai_engine.incident_manager import IncidentLifecycleState, ManagedIncident
from ai_engine.tracker import TrackState


@dataclass(frozen=True)
class OverlayState:
    camera_id: str
    camera_location: str
    processing_fps: float
    avg_latency_ms: float
    source_fps: float
    whatsapp_status: str
    lifecycle_state: IncidentLifecycleState = IncidentLifecycleState.NORMAL
    involved_tracks: dict[int, ManagedIncident] = field(default_factory=dict)
    suspected_tracks: set[int] = field(default_factory=set)
    primary_incident: ManagedIncident | None = None
    dispatch_status: str = "IDLE"
    paused: bool = False
    fullscreen: bool = False
    snapshot_notice: str | None = None
    playback_fps: float = 0.0
    frame_delay_ms: float = 0.0
    dropped_frames: int = 0
    queue_size: int = 0
    is_video_upload: bool = False
    video_completed: bool = False
    progress_text: str = ""
    evaluation_mode: str = "ai"
    scenario_label: str | None = None
    expected_severity: str | None = None
    ai_prediction_status: str = "NONE"
    ai_prediction_severity: str = "UNKNOWN"
    ai_confidence: float = 0.0
    agreement_status: str | None = None
    demo_involved_count: int | None = None


SEVERITY_BGR_COLORS: dict[str, tuple[int, int, int]] = {
    "LOW": (60, 220, 80),        # Green
    "MODERATE": (0, 230, 255),   # Yellow
    "HIGH": (0, 140, 255),       # Orange
    "CRITICAL": (0, 0, 255),     # Red
    "SUSPECTED": (165, 170, 180),
    "UNKNOWN": (165, 170, 180),  # Grey
}


def severity_bgr_color(level: str | None) -> tuple[int, int, int]:
    return SEVERITY_BGR_COLORS.get(str(level or "UNKNOWN").upper(), SEVERITY_BGR_COLORS["UNKNOWN"])


def _draw_accident_vehicle(canvas: np.ndarray, tr: TrackState, inc: ManagedIncident) -> None:
    h, w = canvas.shape[:2]
    x1 = max(0, min(w - 1, int(round(tr.bbox[0]))))
    y1 = max(0, min(h - 1, int(round(tr.bbox[1]))))
    x2 = max(0, min(w - 1, int(round(tr.bbox[2]))))
    y2 = max(0, min(h - 1, int(round(tr.bbox[3]))))

    red = (0, 0, 255)
    dark_red = (0, 0, 175)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), red, 3)

    corner = max(10, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * corner, cy), red, 4)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * corner), red, 4)

    dmg_text = (
        f"DETECTED ({inc.damage_assessment})"
        if inc.damage_overlay_status == "DETECTED"
        else ("NONE" if inc.damage_overlay_status == "NONE" else "UNDER REVIEW")
    )
    badge_lines = [
        "ACCIDENT INVOLVED",
        f"TRACK ID: {tr.track_id:02d}",
        f"INCIDENT: {inc.incident_id}",
        f"SEVERITY: {inc.severity_display}",
        f"DAMAGE: {dmg_text}",
        f"CONFIDENCE: {int(round(inc.confidence * 100))}%",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    line_h = 16
    max_tw = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in badge_lines)
    box_w = max_tw + 12
    box_h = len(badge_lines) * line_h + 8

    bx1 = max(2, min(w - box_w - 2, x1))
    by1 = y1 - box_h - 4 if (y1 - box_h - 4) >= 4 else min(h - box_h - 4, y2 + 4)

    cv2.rectangle(canvas, (bx1, by1), (bx1 + box_w, by1 + box_h), dark_red, -1)
    cv2.rectangle(canvas, (bx1, by1), (bx1 + box_w, by1 + box_h), red, 1)

    for idx, line in enumerate(badge_lines):
        cv2.putText(canvas, line, (bx1 + 6, by1 + 15 + idx * line_h), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_suspected_vehicle(canvas: np.ndarray, tr: TrackState, confidence: float) -> None:
    h, w = canvas.shape[:2]
    x1 = max(0, min(w - 1, int(round(tr.bbox[0]))))
    y1 = max(0, min(h - 1, int(round(tr.bbox[1]))))
    x2 = max(0, min(w - 1, int(round(tr.bbox[2]))))
    y2 = max(0, min(h - 1, int(round(tr.bbox[3]))))

    amber = (0, 200, 255)  # BGR amber/yellow
    cv2.rectangle(canvas, (x1, y1), (x2, y2), amber, 2)
    label = f"SUSPECTED ID:{tr.track_id:02d} {tr.class_name.upper()} {int(round(confidence * 100))}%"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    ty = max(th + 8, y1)
    cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), amber, -1)
    cv2.putText(canvas, label, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 15, 15), 1, cv2.LINE_AA)


def render_surveillance_overlay(
    frame: np.ndarray,
    tracks: list[TrackState],
    decision: AccidentDecision,
    state: OverlayState,
) -> np.ndarray:
    """Draw 3-state vehicle boxes (Green=Normal, Amber=Suspected, Red=Confirmed) and minimal HUD."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    normal_tracks: list[TrackState] = []
    suspected_tracks: list[TrackState] = []
    involved_tracks: list[tuple[TrackState, ManagedIncident]] = []

    for tr in tracks:
        inc = state.involved_tracks.get(tr.track_id)
        if inc is not None:
            involved_tracks.append((tr, inc))
        elif tr.track_id in state.suspected_tracks:
            suspected_tracks.append(tr)
        else:
            normal_tracks.append(tr)

    # 1. Green normal vehicles
    for tr in normal_tracks:
        x1 = max(0, min(w - 1, int(round(tr.bbox[0]))))
        y1 = max(0, min(h - 1, int(round(tr.bbox[1]))))
        x2 = max(0, min(w - 1, int(round(tr.bbox[2]))))
        y2 = max(0, min(h - 1, int(round(tr.bbox[3]))))
        green = (0, 220, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), green, 2)
        label = f"ID:{tr.track_id:02d} {tr.class_name.upper()} {int(round(tr.confidence * 100))}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), green, -1)
        cv2.putText(canvas, label, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 15, 15), 1, cv2.LINE_AA)

    # 2. Amber suspected vehicles
    for tr in suspected_tracks:
        _draw_suspected_vehicle(canvas, tr, decision.combined_confidence)

    # 3. Red confirmed accident vehicles
    for tr, inc in involved_tracks:
        _draw_accident_vehicle(canvas, tr, inc)

    # Highlight judge scenario workflow zone when demo triggers without synthetic YOLO boxes
    if state.primary_incident is not None and state.primary_incident.is_demo_scenario and not involved_tracks:
        inc = state.primary_incident
        rx1, ry1 = int(w * 0.45), int(h * 0.42)
        rx2, ry2 = int(w * 0.72), int(h * 0.69)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (0, 0, 255), 3)
        tag = f"DEMO WORKFLOW TARGET | {inc.incident_id} | {inc.severity_display} (AI: {state.ai_prediction_status})"
        cv2.rectangle(canvas, (rx1, max(38, ry1 - 24)), (min(w - 10, rx1 + len(tag) * 8 + 14), ry1), (0, 0, 175), -1)
        cv2.putText(canvas, tag, (rx1 + 6, max(54, ry1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # 4. Minimal translucent HUD card (top-left, ROI blend to avoid full-frame copy)
    lc = state.lifecycle_state
    is_alert = lc in {
        IncidentLifecycleState.ACCIDENT_CONFIRMED,
        IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING,
        IncidentLifecycleState.ALERT_PENDING,
        IncidentLifecycleState.ALERT_DISPATCHED,
    }
    cam_status = "PAUSED" if state.paused else "ACTIVE"
    wa_ok = "CONNECTED" in state.whatsapp_status or "TEST MODE" in state.whatsapp_status
    wa_color = (
        (80, 240, 140)
        if wa_ok
        else (
            (0, 200, 255)
            if state.whatsapp_status in {"AUTHENTICATED", "INITIALIZING", "QR_REQUIRED"}
            else (0, 90, 255)
        )
    )

    inc_label = state.primary_incident.incident_id if state.primary_incident is not None else "NONE"
    sev_key = state.primary_incident.severity if state.primary_incident is not None else ("SUSPECTED" if suspected_tracks else "UNKNOWN")
    sev_disp = state.primary_incident.severity_display if state.primary_incident is not None else ("SUSPECTED" if suspected_tracks else "NONE")
    sev_conf = int(round((state.primary_incident.severity_confidence if state.primary_incident is not None else 0.0) * 100))
    dmg_disp = state.primary_incident.damage_assessment if state.primary_incident is not None else "NONE"
    sev_color = severity_bgr_color(sev_key)

    acc_status_label = "CONFIRMED" if (is_alert or involved_tracks) else ("SUSPECTED" if suspected_tracks else "NORMAL")
    playback_val = state.playback_fps if state.playback_fps > 0.0 else state.source_fps

    if state.is_video_upload:
        v_status = "COMPLETED" if state.video_completed else ("PAUSED" if state.paused else "PLAYING")
        pos_suffix = f" ({state.progress_text})" if state.progress_text else ""
        header_line = f"CAMERA: VIDEO-UPLOAD ({state.camera_id}) | VIDEO STATUS: {v_status}{pos_suffix}"
    else:
        header_line = f"CAMERA: {state.camera_id} ({cam_status}) | {state.camera_location}"

    sev_line = (
        f"SEVERITY: {sev_disp} (CONF: {sev_conf}%) | DAMAGE: {dmg_disp}"
        if state.primary_incident is not None
        else f"SEVERITY: {sev_disp} | DAMAGE: {dmg_disp}"
    )

    if state.scenario_label is not None:
        mode_tag = "JUDGE DEMO" if state.evaluation_mode == "judge" else "AI EVALUATION"
        agr = state.agreement_status or "MONITORING"
        agr_color = (
            (80, 240, 140)
            if agr == "MATCH"
            else ((0, 220, 255) if agr == "PARTIAL_MATCH" else ((0, 140, 255) if agr == "DISAGREEMENT" else (180, 185, 195)))
        )
        inv_cnt = state.demo_involved_count if state.demo_involved_count is not None else len(involved_tracks)
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"NEXGUARD AI SURVEILLANCE | MODE: {mode_tag} | SCENARIO: {state.scenario_label}", (245, 248, 252)),
            (header_line, (215, 222, 230)),
            (
                f"ACCIDENT STATUS: {acc_status_label} | INCIDENT: {inc_label} | DISPATCH: {state.dispatch_status}",
                (0, 110, 255) if is_alert else ((0, 200, 255) if suspected_tracks else (180, 220, 200)),
            ),
            (sev_line, sev_color),
            (
                f"AI PREDICTION: {state.ai_prediction_status} / {state.ai_prediction_severity} (CONF: {int(round(state.ai_confidence * 100))}%) | TRACKED: {len(tracks)} | INVOLVED: {inv_cnt}",
                (225, 230, 235),
            ),
            (
                f"EXPECTED SCENARIO LABEL: {state.expected_severity or state.scenario_label} | STATUS: {agr}",
                agr_color,
            ),
            (
                f"INFERENCE FPS: {state.processing_fps:.1f} | PLAYBACK FPS: {playback_val:.1f} | WHATSAPP: {state.whatsapp_status}",
                wa_color if wa_ok or state.whatsapp_status else (215, 220, 225),
            ),
            (
                f"LATENCY: {state.avg_latency_ms:.1f}ms | DELAY: {state.frame_delay_ms:.1f}ms | DROPPED: {state.dropped_frames} | Q: {state.queue_size}",
                (205, 210, 220),
            ),
        ]
    else:
        lines = [
            (header_line, (235, 235, 235)),
            (
                f"ACCIDENT STATUS: {acc_status_label} | INCIDENT: {inc_label} | DISPATCH: {state.dispatch_status}",
                (0, 110, 255) if is_alert else ((0, 200, 255) if suspected_tracks else (180, 220, 200)),
            ),
            (sev_line, sev_color),
            (
                f"TRACKED VEHICLES: {len(tracks)} | NORMAL: {len(normal_tracks)} | SUSPECTED: {len(suspected_tracks)} | CONFIRMED: {len(involved_tracks)}",
                (225, 230, 235),
            ),
            (
                f"AI FPS: {state.processing_fps:.1f} | PLAYBACK FPS: {playback_val:.1f} | WHATSAPP: {state.whatsapp_status}",
                wa_color if wa_ok or state.whatsapp_status else (215, 220, 225),
            ),
            (
                f"LATENCY: {state.avg_latency_ms:.1f}ms | DELAY: {state.frame_delay_ms:.1f}ms | DROPPED: {state.dropped_frames} | Q: {state.queue_size}",
                (205, 210, 220),
            ),
        ]

    panel_w = min(w - 20, 820)
    panel_h = 16 + len(lines) * 22
    if panel_w > 40 and panel_h > 20 and (10 + panel_h) <= h and (10 + panel_w) <= w:
        roi = canvas[10 : 10 + panel_h, 10 : 10 + panel_w]
        bg_patch = np.full_like(roi, (16, 20, 26))
        cv2.addWeighted(bg_patch, 0.72, roi, 0.28, 0, dst=roi)
        cv2.rectangle(canvas, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 255) if is_alert else (70, 90, 110), 2)

    for idx, (text, clr) in enumerate(lines):
        cv2.putText(canvas, text, (20, 30 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, clr, 1, cv2.LINE_AA)

    if state.snapshot_notice:
        cv2.putText(
            canvas,
            state.snapshot_notice,
            (18, panel_h + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (80, 240, 140),
            2,
            cv2.LINE_AA,
        )

    if state.video_completed:
        banner = "VIDEO COMPLETED - Press [R] Replay  [N] New Video  [Q] Quit"
        (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        bx = max(12, (w - bw) // 2 - 16)
        by = max(panel_h + 50, h // 2 - 26)
        cv2.rectangle(canvas, (bx, by), (min(w - 12, bx + bw + 32), min(h - 36, by + bh + 28)), (18, 24, 34), -1)
        cv2.rectangle(canvas, (bx, by), (min(w - 12, bx + bw + 32), min(h - 36, by + bh + 28)), (80, 240, 140), 2)
        cv2.putText(canvas, banner, (bx + 16, min(h - 42, by + bh + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 245, 250), 2, cv2.LINE_AA)

    fs_label = "Windowed" if state.fullscreen else "Fullscreen"
    cv2.rectangle(canvas, (0, h - 30), (w, h), (15, 18, 24), -1)
    controls_text = (
        f"[SPACE/P] Pause   [F] {fs_label}   [<-/->] Seek   [S] Snapshot   [R] Reset   [Q] Quit"
        if state.is_video_upload
        else f"[SPACE/P] Pause   [F] {fs_label}   [S] Snapshot   [R] Reset   [Q] Quit"
    )
    cv2.putText(
        canvas,
        controls_text,
        (14, max(20, h - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas
