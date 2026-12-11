"""Procedural OpenCV vehicle sprite renderer and scenario trajectories for NexGuard Judge Demo."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ai_engine.demo_scene import DEMO_FPS, DEMO_FRAMES, DEMO_HEIGHT, DEMO_WIDTH, build_highway_background, stamp_cctv_header


@dataclass
class VehicleActor:
    """Simulated road vehicle state at a given frame."""

    actor_id: int
    x: float
    y: float
    length: float
    width: float
    angle_deg: float
    body_bgr: tuple[int, int, int]
    braking: bool = False
    hazard_on: bool = False
    damage_level: int = 0  # 0=none, 1=minor, 2=moderate, 3=severe
    rolled_over: bool = False


def draw_vehicle(canvas: np.ndarray, actor: VehicleActor, frame_idx: int) -> None:
    """Render an oriented shaded vehicle sprite with lights, damage scuffs, or rollover cues."""
    cx, cy = int(round(actor.x)), int(round(actor.y))
    L, W = actor.length, actor.width
    rad = math.radians(actor.angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    def _rot_pts(local_pts: list[tuple[float, float]]) -> np.ndarray:
        pts = []
        for lx, ly in local_pts:
            rx = cx + lx * cos_a - ly * sin_a
            ry = cy + lx * sin_a + ly * cos_a
            pts.append((int(round(rx)), int(round(ry))))
        return np.array(pts, dtype=np.int32)

    hl, hw = L * 0.5, (W * 0.34 if actor.rolled_over else W * 0.5)

    # Drop shadow underneath chassis
    shadow = _rot_pts([(-hl + 5, -hw + 6), (hl + 5, -hw + 6), (hl + 5, hw + 6), (-hl + 5, hw + 6)])
    cv2.fillPoly(canvas, [shadow], (26, 28, 30))

    # Tires along corners
    for wx, wy in ((-hl * 0.65, -hw - 2), (hl * 0.65, -hw - 2), (-hl * 0.65, hw + 2), (hl * 0.65, hw + 2)):
        tire = _rot_pts([(wx - 9, wy - 3), (wx + 9, wy - 3), (wx + 9, wy + 3), (wx - 9, wy + 3)])
        cv2.fillPoly(canvas, [tire], (20, 20, 22))

    # Main vehicle chassis (flipped/darker tone if rolled_over)
    body_color = tuple(max(30, int(c * 0.72)) for c in actor.body_bgr) if actor.rolled_over else actor.body_bgr
    chassis = _rot_pts([(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)])
    cv2.fillPoly(canvas, [chassis], body_color)
    cv2.polylines(canvas, [chassis], True, (22, 24, 28), 2, cv2.LINE_AA)

    if actor.rolled_over:
        # Expose dark undercarriage frame cross-members to depict overturned vehicle cleanly
        axle1 = _rot_pts([(-hl * 0.55, -hw * 0.85), (-hl * 0.55, hw * 0.85)])
        axle2 = _rot_pts([(hl * 0.55, -hw * 0.85), (hl * 0.55, hw * 0.85)])
        cv2.line(canvas, tuple(axle1[0]), tuple(axle1[1]), (90, 95, 102), 5)
        cv2.line(canvas, tuple(axle2[0]), tuple(axle2[1]), (90, 95, 102), 5)
    else:
        # Windshield & cabin roof
        cabin = _rot_pts([(-hl * 0.35, -hw * 0.78), (hl * 0.42, -hw * 0.78), (hl * 0.42, hw * 0.78), (-hl * 0.35, hw * 0.78)])
        cv2.fillPoly(canvas, [cabin], (45, 52, 60))
        roof_color = tuple(min(255, int(c * 1.15)) for c in body_color)
        roof = _rot_pts([(-hl * 0.25, -hw * 0.68), (hl * 0.16, -hw * 0.68), (hl * 0.16, hw * 0.68), (-hl * 0.25, hw * 0.68)])
        cv2.fillPoly(canvas, [roof], roof_color)

    # Headlights & brake / hazard lights
    for side in (-hw * 0.65, hw * 0.65):
        hx, hy = int(round(cx + (hl - 2) * cos_a - side * sin_a)), int(round(cy + (hl - 2) * sin_a + side * cos_a))
        cv2.circle(canvas, (hx, hy), 4, (215, 248, 255), -1)
        tx, ty = int(round(cx - (hl - 2) * cos_a - side * sin_a)), int(round(cy - (hl - 2) * sin_a + side * cos_a))
        blink_on = (frame_idx // 8) % 2 == 0
        if actor.hazard_on and blink_on:
            cv2.circle(canvas, (tx, ty), 5, (0, 165, 255), -1)
            cv2.circle(canvas, (hx, hy), 5, (0, 165, 255), -1)
        elif actor.braking:
            cv2.circle(canvas, (tx, ty), 4, (0, 0, 255), -1)

    # Visible damage marks on hood / bumper
    if actor.damage_level >= 1:
        dx = int(round(cx + (hl * 0.78) * cos_a))
        dy = int(round(cy + (hl * 0.78) * sin_a))
        cv2.circle(canvas, (dx, dy), 7 + actor.damage_level * 3, (35, 35, 42), -1)
    if actor.damage_level >= 2:
        crumple = _rot_pts([(hl * 0.65, -hw * 0.7), (hl * 0.92, -hw * 0.35), (hl * 0.85, hw * 0.55), (hl * 0.60, hw * 0.65)])
        cv2.fillPoly(canvas, [crumple], (42, 46, 54))
    if actor.damage_level >= 3:
        # Hazard smoke / scorch halo around severely damaged impact zone
        cv2.circle(canvas, (cx + int(hl * 0.4 * cos_a), cy + int(hl * 0.4 * sin_a)), 24, (90, 94, 102), 2)


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def _render_scenario_frames(scenario_key: str, num_frames: int = DEMO_FRAMES) -> list[np.ndarray]:
    bg = build_highway_background(seed={"low": 11, "moderate": 22, "high": 33}.get(scenario_key, 42))
    frames: list[np.ndarray] = []

    for f in range(num_frames):
        canvas = bg.copy()
        t = float(f) / DEMO_FPS
        actors: list[VehicleActor] = []

        # Passing background lane traffic in Lane 1 (always smooth normal flow)
        pass_x = ((f * 7.5 + 140) % (DEMO_WIDTH + 240)) - 120
        actors.append(VehicleActor(10, pass_x, 240, 108, 48, 0.0, (185, 145, 70)))

        if scenario_key == "low":
            # Minor rear-end contact around t=3.6s (f=108), cars stop gently with minor bumper scuff
            if t < 3.6:
                lead_x = 580.0 + t * 55.0
                if t >= 2.8:
                    lead_x -= (t - 2.8) * 40.0
                trail_x = 340.0 + t * 105.0
                actors.append(VehicleActor(1, lead_x, 390.0, 112, 50, 0.0, (210, 210, 215), braking=(t >= 2.8)))
                actors.append(VehicleActor(2, trail_x, 390.0, 110, 48, 0.0, (65, 130, 215), braking=(t >= 3.3)))
            else:
                dt = min(1.2, t - 3.6)
                slide = _smoothstep(dt / 1.2) * 26.0
                actors.append(VehicleActor(1, 746.0 + slide, 390.0, 112, 50, 2.0, (210, 210, 215), braking=True, hazard_on=True, damage_level=1))
                actors.append(VehicleActor(2, 628.0 + slide * 0.7, 392.0, 110, 48, -3.0, (65, 130, 215), braking=True, hazard_on=True, damage_level=1))

        elif scenario_key == "moderate":
            # Two-vehicle lane-merge oblique collision around t=3.4s (f=102)
            if t < 3.4:
                c1_x = 220.0 + t * 145.0
                c2_x = 300.0 + t * 120.0
                c2_y = 535.0 - _smoothstep(max(0.0, t - 1.5) / 1.9) * 125.0
                c2_ang = -24.0 if 1.6 <= t <= 3.4 else 0.0
                actors.append(VehicleActor(1, c1_x, 390.0, 116, 52, 0.0, (195, 70, 55), braking=(t >= 3.0)))
                actors.append(VehicleActor(2, c2_x, c2_y, 112, 50, c2_ang, (220, 200, 75), braking=(t >= 3.1)))
            else:
                dt = min(1.6, t - 3.4)
                k = _smoothstep(dt / 1.6)
                # Skid marks after impact
                cv2.line(canvas, (710, 395), (int(710 + k * 90), int(395 - k * 35)), (38, 38, 40), 4)
                cv2.line(canvas, (705, 420), (int(705 + k * 75), int(420 + k * 48)), (38, 38, 40), 4)
                actors.append(VehicleActor(1, 713.0 + k * 92.0, 390.0 - k * 38.0, 116, 52, -28.0 * k, (195, 70, 55), braking=True, hazard_on=True, damage_level=2))
                actors.append(VehicleActor(2, 708.0 + k * 70.0, 410.0 + k * 54.0, 112, 50, 36.0 * k, (220, 200, 75), braking=True, hazard_on=True, damage_level=2))

        else:  # high
            # 3-vehicle severe broadside collision & rollover at t=3.2s (f=96)
            if t < 3.2:
                v1_x = 180.0 + t * 170.0
                v2_x = 340.0 + t * 115.0
                v3_y = 590.0 - _smoothstep(max(0.0, t - 1.2) / 2.0) * 190.0
                v3_ang = -72.0 if t >= 1.3 else 0.0
                actors.append(VehicleActor(1, v1_x, 388.0, 120, 54, 0.0, (50, 155, 225)))
                actors.append(VehicleActor(2, v2_x, 405.0, 114, 50, 0.0, (225, 225, 225)))
                actors.append(VehicleActor(3, 715.0, v3_y, 122, 56, v3_ang, (70, 75, 195)))
            else:
                dt = min(1.8, t - 3.2)
                k = _smoothstep(dt / 1.8)
                # Debris fragments & skid marks
                cv2.line(canvas, (710, 385), (int(710 + k * 140), int(385 - k * 70)), (32, 32, 34), 5)
                cv2.line(canvas, (720, 415), (int(720 + k * 115), int(415 + k * 75)), (32, 32, 34), 5)
                for off_x, off_y in ((24, -36), (-18, 44), (58, 18), (92, -22), (40, 62)):
                    cv2.rectangle(canvas, (int(730 + off_x * k), int(400 + off_y * k)), (int(738 + off_x * k), int(407 + off_y * k)), (55, 58, 64), -1)

                actors.append(VehicleActor(1, 724.0 + k * 135.0, 388.0 - k * 66.0, 120, 54, -90.0 * k, (50, 155, 225), hazard_on=True, damage_level=3, rolled_over=(dt >= 0.45)))
                actors.append(VehicleActor(2, 708.0 + k * 95.0, 408.0 + k * 70.0, 114, 50, 48.0 * k, (225, 225, 225), braking=True, hazard_on=True, damage_level=3))
                actors.append(VehicleActor(3, 720.0 + k * 45.0, 400.0 - k * 24.0, 122, 56, -110.0 * k, (70, 75, 195), braking=True, hazard_on=True, damage_level=3))

        # Background steady traffic in Lane 3 away from accident zone after 6s
        if scenario_key == "low":
            lane3_x = ((f * 6.0 + 300) % (DEMO_WIDTH + 240)) - 120
            actors.append(VehicleActor(11, lane3_x, 540, 130, 56, 0.0, (95, 165, 105)))

        for actor in actors:
            draw_vehicle(canvas, actor, f)

        stamp_cctv_header(canvas, f"{scenario_key.upper()} SCENARIO", f, fps=DEMO_FPS)
        frames.append(canvas)

    return frames


def generate_demo_video(scenario_key: str, output_path: str | Path, num_frames: int = DEMO_FRAMES) -> Path:
    """Render one demo scenario MP4 cleanly and verify readability."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = _render_scenario_frames(scenario_key, num_frames=num_frames)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, DEMO_FPS, (DEMO_WIDTH, DEMO_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out}")
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()
    return out


def build_demo_metadata(output_dir: str | Path = "demo_videos") -> dict[str, Any]:
    """Build canonical metadata.json structure covering all three synthetic scenarios."""
    return {
        "version": "1.0",
        "camera_viewpoint": "Overpass 3-lane highway CCTV (1280x720, 30.0 FPS)",
        "note": "Synthetic OpenCV procedural demo assets for workflow demonstration. Do not claim real-world model accuracy from synthetic videos alone.",
        "scenarios": {
            "low": {
                "scenario_id": "DEMO-LOW-01",
                "key": "low",
                "title": "LOW ACCIDENT",
                "video_path": "low_accident.mp4",
                "expected_severity": "LOW",
                "expected_severity_level": 1,
                "event_interval_sec": [3.2, 5.2],
                "known_involved_track_ids": [1, 2],
                "expected_collision_event": "Minor rear-end impact at low closing speed with limited bumper scuff cues.",
                "footage_type": "synthetic",
                "source": "NexGuard OpenCV procedural generator (scripts/generate_demo_videos.py)",
                "license": "Project internal synthetic demo asset (MIT/NexGuard)",
                "resolution": [DEMO_WIDTH, DEMO_HEIGHT],
                "fps": DEMO_FPS,
                "frame_count": DEMO_FRAMES,
                "description": "Synthetic minor two-vehicle contact; vehicles halt gently with hazard lights while outer lanes flow.",
            },
            "moderate": {
                "scenario_id": "DEMO-MOD-02",
                "key": "moderate",
                "title": "MODERATE ACCIDENT",
                "video_path": "moderate_accident.mp4",
                "expected_severity": "MODERATE",
                "expected_severity_level": 2,
                "event_interval_sec": [3.0, 5.2],
                "known_involved_track_ids": [1, 2],
                "expected_collision_event": "Oblique two-vehicle lane-merge collision with post-impact deflection, skid marks, and visible damage cues.",
                "footage_type": "synthetic",
                "source": "NexGuard OpenCV procedural generator (scripts/generate_demo_videos.py)",
                "license": "Project internal synthetic demo asset (MIT/NexGuard)",
                "resolution": [DEMO_WIDTH, DEMO_HEIGHT],
                "fps": DEMO_FPS,
                "frame_count": DEMO_FRAMES,
                "description": "Synthetic two-vehicle lane-merge collision with clear post-impact movement and deformation cues.",
            },
            "high": {
                "scenario_id": "DEMO-HIGH-03",
                "key": "high",
                "title": "HIGH ACCIDENT",
                "video_path": "high_accident.mp4",
                "expected_severity": "HIGH",
                "expected_severity_level": 3,
                "event_interval_sec": [2.8, 5.4],
                "known_involved_track_ids": [1, 2, 3],
                "expected_collision_event": "Three-vehicle high-energy collision with overturned vehicle rollover orientation shift and scattered debris.",
                "footage_type": "synthetic",
                "source": "NexGuard OpenCV procedural generator (scripts/generate_demo_videos.py)",
                "license": "Project internal synthetic demo asset (MIT/NexGuard)",
                "resolution": [DEMO_WIDTH, DEMO_HEIGHT],
                "fps": DEMO_FPS,
                "frame_count": DEMO_FRAMES,
                "description": "Synthetic severe three-vehicle collision with rollover, skid trajectories, and major damage cues.",
            },
        },
    }


def generate_all_demo_assets(output_dir: str | Path = "demo_videos", num_frames: int = DEMO_FRAMES) -> Path:
    """Generate low_accident.mp4, moderate_accident.mp4, high_accident.mp4, and metadata.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, fname in (("low", "low_accident.mp4"), ("moderate", "moderate_accident.mp4"), ("high", "high_accident.mp4")):
        generate_demo_video(key, out_dir / fname, num_frames=num_frames)
    meta = build_demo_metadata(out_dir)
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path
