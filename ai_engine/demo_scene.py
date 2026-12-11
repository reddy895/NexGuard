"""Shared procedural highway CCTV background, lighting, and watermark fixture for demo videos."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEMO_WIDTH = 1280
DEMO_HEIGHT = 720
DEMO_FPS = 30.0
DEMO_FRAMES = 300  # 10.0 seconds at 30 FPS


@dataclass(frozen=True)
class HighwayGeometry:
    """Consistent 3-lane highway overpass geometry across all demo scenarios."""

    width: int = DEMO_WIDTH
    height: int = DEMO_HEIGHT
    road_top: int = 165
    road_bottom: int = 615
    lane_centers_y: tuple[int, int, int] = (240, 390, 540)


def build_highway_background(geometry: HighwayGeometry | None = None, seed: int = 42) -> np.ndarray:
    """Generate a deterministic, textured 1280x720 3-lane highway CCTV backdrop."""
    geo = geometry or HighwayGeometry()
    w, h = geo.width, geo.height
    rng = np.random.default_rng(seed)

    # Sky/verge gradient backdrop
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[: geo.road_top, :] = (52, 62, 54)
    frame[geo.road_bottom :, :] = (46, 56, 48)

    # Textured asphalt roadway
    asphalt = np.full((geo.road_bottom - geo.road_top, w, 3), (58, 60, 64), dtype=np.int16)
    noise = rng.integers(-8, 9, size=(geo.road_bottom - geo.road_top, w, 1), dtype=np.int16)
    asphalt = np.clip(asphalt + noise, 36, 90).astype(np.uint8)
    frame[geo.road_top : geo.road_bottom, :] = asphalt

    # Subtle overcast sunlit vignette toward center
    y_grid = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x_grid = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vignette = 1.0 - 0.14 * (x_grid * x_grid + y_grid * y_grid)
    frame = np.clip(frame.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)

    # Shoulder barriers & solid yellow/white edge markings
    cv2.rectangle(frame, (0, geo.road_top - 14), (w, geo.road_top), (125, 130, 136), -1)
    cv2.rectangle(frame, (0, geo.road_bottom), (w, geo.road_bottom + 14), (125, 130, 136), -1)
    cv2.line(frame, (0, geo.road_top + 6), (w, geo.road_top + 6), (200, 215, 225), 3)
    cv2.line(frame, (0, geo.road_bottom - 6), (w, geo.road_bottom - 6), (60, 195, 240), 3)

    # Dashed lane dividers between lanes 1/2 and 2/3
    for lane_y in (315, 465):
        for x in range(10, w, 72):
            cv2.line(frame, (x, lane_y), (min(w - 1, x + 38), lane_y), (218, 222, 226), 3)

    return frame


def stamp_cctv_header(frame: np.ndarray, scenario_label: str, frame_idx: int, fps: float = DEMO_FPS) -> None:
    """Stamp consistent synthetic CCTV designation bar onto a video frame in-place."""
    t_sec = float(frame_idx) / max(fps, 1.0)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (18, 22, 26), -1)
    text = f"CAM-DEMO | SYNTHETIC DEMO FOOTAGE | {scenario_label} | T+{t_sec:05.2f}s | F:{frame_idx:03d}"
    cv2.putText(frame, text, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 226, 232), 1, cv2.LINE_AA)
