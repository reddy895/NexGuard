"""OpenCV live surveillance overlay renderer for NexGuard 2.0."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentDecision
from ai_engine.tracker import TrackState


@dataclass(frozen=True)
class OverlayState:
    camera_id: str
    camera_location: str
    processing_fps: float
    source_fps: float
    whatsapp_status: str
    paused: bool = False
    incident_id: str | None = None
    snapshot_notice: str | None = None


def render_surveillance_overlay(
    frame: np.ndarray,
    tracks: list[TrackState],
    decision: AccidentDecision,
    state: OverlayState,
) -> np.ndarray:
    """Draw tracked vehicle boxes, IDs, accident HUD, and keyboard hints onto frame copy."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    involved = set(decision.involved_track_ids)
    # 1. Vehicle bounding boxes + unique track IDs + classes
    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        is_involved = tr.track_id in involved and decision.accident_status != "NONE"
        color = (0, 0, 255) if is_involved else (0, 220, 120)
        thickness = 3 if is_involved else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"ID:{tr.track_id} {tr.class_name.upper()} {int(round(tr.confidence * 100))}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(canvas, label, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    # 2. Translucent status panel (top-left)
    is_confirmed = decision.accident_status == "CONFIRMED"
    is_suspected = decision.accident_status == "SUSPECTED"
    system_status = "PAUSED" if state.paused else ("ALERT" if is_confirmed else "MONITORING")

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"CAMERA: {state.camera_id} | {state.camera_location}", (235, 235, 235)),
        (f"SYSTEM STATUS: {system_status}", (0, 180, 255) if state.paused else ((0, 80, 255) if is_confirmed else (80, 240, 140))),
        (
            f"ACCIDENT STATUS: {decision.accident_status}",
            (0, 60, 255) if is_confirmed else ((0, 200, 255) if is_suspected else (220, 240, 220)),
        ),
        (f"CONFIDENCE: {int(round(decision.combined_confidence * 100))}%", (255, 255, 255)),
        (f"TRACKING VEHICLES: {len(tracks)} ({decision.motion_state})", (220, 220, 220)),
        (
            f"PROCESSING FPS: {state.processing_fps:.1f}"
            + (f" (SRC {state.source_fps:.1f})" if state.source_fps > 0 else ""),
            (220, 220, 220),
        ),
        (f"WHATSAPP: {state.whatsapp_status}", (80, 240, 140) if "CONNECTED" in state.whatsapp_status else (0, 180, 255)),
    ]
    if state.incident_id:
        lines.insert(3, (f"INCIDENT ID: {state.incident_id}", (0, 215, 255)))

    panel_w = min(w - 20, 480)
    panel_h = 18 + len(lines) * 24
    overlay_bg = canvas.copy()
    cv2.rectangle(overlay_bg, (10, 10), (10 + panel_w, 10 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay_bg, 0.72, canvas, 0.28, 0, canvas)

    border_color = (0, 0, 255) if is_confirmed else (70, 90, 110)
    cv2.rectangle(canvas, (10, 10), (10 + panel_w, 10 + panel_h), border_color, 2)

    for idx, (text, clr) in enumerate(lines):
        y = 32 + idx * 24
        cv2.putText(canvas, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, clr, 1, cv2.LINE_AA)

    if state.snapshot_notice:
        cv2.putText(
            canvas,
            state.snapshot_notice,
            (18, panel_h + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (80, 240, 140),
            2,
            cv2.LINE_AA,
        )

    # 3. Controls footer
    footer_y = max(30, h - 14)
    cv2.rectangle(canvas, (0, h - 34), (w, h), (15, 18, 24), -1)
    cv2.putText(
        canvas,
        "[Q] Quit   [P] Pause/Resume   [S] Save Snapshot   [R] Reset Incident",
        (14, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas
