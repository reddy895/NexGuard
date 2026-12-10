"""OpenCV live surveillance overlay renderer with RED accident highlighting."""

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
    primary_incident: ManagedIncident | None = None
    paused: bool = False
    fullscreen: bool = False
    snapshot_notice: str | None = None


def _draw_accident_vehicle(canvas: np.ndarray, tr: TrackState, inc: ManagedIncident) -> None:
    h, w = canvas.shape[:2]
    x1 = max(0, min(w - 1, int(round(tr.bbox[0]))))
    y1 = max(0, min(h - 1, int(round(tr.bbox[1]))))
    x2 = max(0, min(w - 1, int(round(tr.bbox[2]))))
    y2 = max(0, min(h - 1, int(round(tr.bbox[3]))))

    red = (0, 0, 255)
    dark_red = (0, 0, 175)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), red, 3)

    # Corner accents for clear visual separation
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
        ty = by1 + 15 + idx * line_h
        cv2.putText(canvas, line, (bx1 + 6, ty), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render_surveillance_overlay(
    frame: np.ndarray,
    tracks: list[TrackState],
    decision: AccidentDecision,
    state: OverlayState,
) -> np.ndarray:
    """Draw tracked vehicle boxes (RED for involved vehicles), minimal HUD, and key controls."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Render normal vehicles first, then accident-involved vehicles on top in RED
    normal_tracks: list[TrackState] = []
    involved_tracks: list[tuple[TrackState, ManagedIncident]] = []
    for tr in tracks:
        inc = state.involved_tracks.get(tr.track_id)
        if inc is not None:
            involved_tracks.append((tr, inc))
        else:
            normal_tracks.append(tr)

    for tr in normal_tracks:
        x1 = max(0, min(w - 1, int(round(tr.bbox[0]))))
        y1 = max(0, min(h - 1, int(round(tr.bbox[1]))))
        x2 = max(0, min(w - 1, int(round(tr.bbox[2]))))
        y2 = max(0, min(h - 1, int(round(tr.bbox[3]))))
        color = (0, 220, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{tr.track_id:02d} {tr.class_name.upper()} {int(round(tr.confidence * 100))}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(canvas, label, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 15, 15), 1, cv2.LINE_AA)

    for tr, inc in involved_tracks:
        _draw_accident_vehicle(canvas, tr, inc)

    # 2. Minimal translucent HUD card (top-left)
    lc = state.lifecycle_state
    is_alert = lc in {
        IncidentLifecycleState.ACCIDENT_CONFIRMED,
        IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING,
        IncidentLifecycleState.ALERT_PENDING,
        IncidentLifecycleState.ALERT_DISPATCHED,
    }
    state_color = (
        (0, 80, 255)
        if is_alert
        else ((0, 200, 255) if lc == IncidentLifecycleState.POTENTIAL_ACCIDENT else (80, 240, 140))
    )
    status_label = f"{lc.value} (PAUSED)" if state.paused else lc.value

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"CAM: {state.camera_id} | {state.camera_location}", (235, 235, 235)),
        (f"STATE: {status_label}", (0, 180, 255) if state.paused else state_color),
        (
            f"TRACKS: {len(tracks)} ({decision.motion_state}) | FPS: {state.processing_fps:.1f} | LAT: {state.avg_latency_ms:.1f}ms",
            (220, 225, 230),
        ),
        (f"WHATSAPP: {state.whatsapp_status}", (80, 240, 140) if "CONNECTED" in state.whatsapp_status else (0, 180, 255)),
    ]
    if state.primary_incident is not None:
        inc = state.primary_incident
        lines.insert(
            2,
            (
                f"INCIDENT: {inc.incident_id} | TRACKS: {inc.formatted_track_ids()} | CONF: {int(round(inc.confidence * 100))}%",
                (0, 215, 255),
            ),
        )

    panel_w = min(w - 20, 560)
    panel_h = 16 + len(lines) * 22
    overlay_bg = canvas.copy()
    cv2.rectangle(overlay_bg, (10, 10), (10 + panel_w, 10 + panel_h), (16, 20, 26), -1)
    cv2.addWeighted(overlay_bg, 0.72, canvas, 0.28, 0, canvas)
    cv2.rectangle(canvas, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 255) if is_alert else (70, 90, 110), 2)

    for idx, (text, clr) in enumerate(lines):
        cv2.putText(canvas, text, (20, 30 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, clr, 1, cv2.LINE_AA)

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

    # 3. Minimal keyboard controls footer
    fs_label = "Windowed" if state.fullscreen else "Fullscreen"
    cv2.rectangle(canvas, (0, h - 30), (w, h), (15, 18, 24), -1)
    cv2.putText(
        canvas,
        f"[F] {fs_label}   [P] Pause   [S] Snapshot   [R] Reset   [Q] Quit",
        (14, max(20, h - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas
