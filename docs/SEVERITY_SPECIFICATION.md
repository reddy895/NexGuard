# NexGuard 2.0 — Severity Classification Criteria & Thresholds

## Overview

`ai_engine/severity.py` (`SeverityClassifier`) evaluates confirmed traffic incidents cleanly without relying solely on YOLO object detection confidence and without fabricating medical injury, trapped-occupant, or fatality claims from CCTV video.

## Independent Confidence Signals

| Confidence Metric | Source | Notes |
| --- | --- | --- |
| `accident_confidence` | `AccidentDecision.combined_confidence` | Weighted MobileNetV3 Spatial + Attention-GRU Temporal + ByteTrack Kinematics |
| `damage_confidence` | `DamageAssessor` (`models/vehicle_damage.pt`) | `0.0` when no damage model checkpoint is available (`UNKNOWN`) |
| `severity_confidence` | `SeverityClassifier` | Agreement and signal completeness across available impact/kinematic/damage cues |

## Weighted Criteria (`SeverityConfig`)

When `accident_status == "CONFIRMED"`, normalized sub-scores in `[0.0, 1.0]` are combined over observed signals:

1. **Collision Evidence (`w_collision = 0.30`)**: `0.55 * (0.55 * temporal_prob + 0.45 * spatial_prob) + 0.45 * kinematics.collision_score`
2. **Kinematic Impact (`w_kinematic = 0.25`)**: Peak involved-vehicle deceleration (`deceleration / 0.035`), heading change (`heading_change_deg / 90.0`), and post-impact halt / anomaly bonus (`+0.18`).
3. **Vehicle Involvement (`w_involvement = 0.15`)**: `1` vehicle = `0.25`, `2` vehicles = `0.65`, `3+` vehicles = `1.00`.
4. **Visible Damage (`w_damage = 0.20`)**:
   - `No visible damage` = `0.10`
   - `Minor visible damage` = `0.35`
   - `Major visible damage` = `0.72`
   - `Severe visible damage` = `1.00`
   - `UNKNOWN` / `Uncertain damage` = omitted from weighted average (not fabricated), lowering `severity_confidence`.
5. **Rollover Indicators (`w_rollover = 0.10`)**: Triggered when tracked vehicle shows sustained aspect-ratio distortion (`>= 0.60`) combined with large heading rotation (`>= 40.0 deg`).

## Decision Thresholds & Escalation Rules

| Level | Code | Primary Thresholds & Escalation Rules | HUD Color |
| --- | --- | --- | --- |
| Level 4 | `CRITICAL` | `weighted_score >= 0.78`, OR `rollover_count >= 2` (`collision >= 0.65`), OR `>= 3` vehicles with rollover / `Severe visible damage` / `kinematic >= 0.72`, OR rollover + `Severe visible damage` | Red |
| Level 3 | `HIGH` | `weighted_score >= 0.60`, OR `Severe visible damage` + strong kinematics, OR confirmed single rollover | Orange |
| Level 2 | `MODERATE` | `weighted_score >= 0.42`, OR `Major visible damage`, OR multi-vehicle impact (`collision >= 0.62`, `kinematic >= 0.45`) | Yellow |
| Level 1 | `LOW` | Confirmed collision with `weighted_score < 0.42` and minor impact evidence | Green |
| Unconfirmed | `SUSPECTED` / `UNKNOWN` | Unconfirmed single-frame/partial cues or insufficient corroborating crash evidence | Grey |

## Escalation & Priority Dispatch Policy

- **Queue Priority**: `CRITICAL` (1) -> `HIGH` (2) -> `MODERATE` (3) -> `LOW` (4) in both Python `AlertBridge` (`PriorityQueue`) and Node.js `EmergencyDispatcher`.
- **Single-Shot Escalation**: If an active confirmed incident upgrades upward (e.g., `MODERATE -> CRITICAL`), one idempotent escalation dispatch keyed by `<incident_id>:ESCALATION:<NEW_LEVEL>` is queued and sent, preventing infinite duplicate alerts.

