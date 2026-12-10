"""ByteTrack-inspired two-stage multi-object tracker and vehicle kinematics analyzer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from ai_engine.detector import Detection, compute_iou


@dataclass
class TrackState:
    """Tracked vehicle state with smoothed velocity and deceleration history."""

    track_id: int
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.0
    prev_speed: float = 0.0
    deceleration: float = 0.0
    speed_history: deque[float] = field(default_factory=lambda: deque(maxlen=16))

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    def predicted_bbox(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + self.vx, y1 + self.vy, x2 + self.vx, y2 + self.vy)


@dataclass(frozen=True)
class KinematicAssessment:
    """Per-frame traffic behavior and collision cue summary across tracked vehicles."""

    motion_state: str  # NORMAL | CONGESTION_OR_STOP | SUDDEN_BRAKING | COLLISION_CUE
    collision_score: float  # [0, 1]
    braking_detected: bool
    congestion_detected: bool
    involved_track_ids: tuple[int, ...]


class ByteTracker:
    """Two-stage (high/low confidence) ByteTrack-style vehicle tracker."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        iou_threshold: float = 0.25,
        max_age: int = 35,
        max_center_dist_norm: float = 0.14,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_center_dist_norm = max_center_dist_norm
        self._next_id = 1
        self.tracks: list[TrackState] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        track_indices: list[int],
        detections: list[Detection],
        frame_diag: float,
        allow_distance_fallback: bool = True,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or not detections:
            return [], list(track_indices), list(range(len(detections)))

        candidates: list[tuple[float, int, int]] = []
        for t_idx in track_indices:
            pred_box = self.tracks[t_idx].predicted_bbox()
            pcx = (pred_box[0] + pred_box[2]) * 0.5
            pcy = (pred_box[1] + pred_box[3]) * 0.5
            for d_idx, det in enumerate(detections):
                iou = compute_iou(pred_box, det.bbox)
                dcx, dcy = det.center
                norm_dist = math.hypot(dcx - pcx, dcy - pcy) / max(frame_diag, 1.0)
                if iou >= self.iou_threshold:
                    score = iou + max(0.0, 0.2 - norm_dist)
                    candidates.append((score, t_idx, d_idx))
                elif allow_distance_fallback and norm_dist <= self.max_center_dist_norm:
                    score = max(0.01, 0.25 - norm_dist)
                    candidates.append((score, t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        matches: list[tuple[int, int]] = []

        for _, t_idx, d_idx in candidates:
            if t_idx in matched_t or d_idx in matched_d:
                continue
            matched_t.add(t_idx)
            matched_d.add(d_idx)
            matches.append((t_idx, d_idx))

        unmatched_t = [t for t in track_indices if t not in matched_t]
        unmatched_d = [d for d in range(len(detections)) if d not in matched_d]
        return matches, unmatched_t, unmatched_d

    def _update_track(self, track: TrackState, det: Detection, frame_diag: float) -> None:
        old_cx, old_cy = track.center
        new_cx, new_cy = det.center
        dt_steps = max(1, track.time_since_update + 1)
        inst_vx = (new_cx - old_cx) / dt_steps
        inst_vy = (new_cy - old_cy) / dt_steps

        alpha = 0.55
        track.vx = alpha * inst_vx + (1.0 - alpha) * track.vx
        track.vy = alpha * inst_vy + (1.0 - alpha) * track.vy
        norm_speed = math.hypot(track.vx, track.vy) / max(frame_diag, 1.0)

        track.prev_speed = track.speed
        track.speed = norm_speed
        track.deceleration = max(0.0, track.prev_speed - track.speed)
        track.speed_history.append(norm_speed)

        track.bbox = det.bbox
        track.confidence = det.confidence
        track.class_id = det.class_id
        track.class_name = det.class_name
        track.hits += 1
        track.age += 1
        track.time_since_update = 0

    def update(self, detections: list[Detection], frame_shape: tuple[int, ...]) -> list[TrackState]:
        h, w = frame_shape[:2]
        frame_diag = math.hypot(float(w), float(h))

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        all_track_indices = list(range(len(self.tracks)))
        # Stage 1: match existing tracks against high-confidence detections
        matches1, unmatched_t1, unmatched_high = self._associate(
            all_track_indices, high_dets, frame_diag, allow_distance_fallback=True
        )
        for t_idx, d_idx in matches1:
            self._update_track(self.tracks[t_idx], high_dets[d_idx], frame_diag)

        # Stage 2: recover occluded tracks using low-confidence detections via strict IoU
        matches2, unmatched_t2, _ = self._associate(
            unmatched_t1, low_dets, frame_diag, allow_distance_fallback=False
        )
        for t_idx, d_idx in matches2:
            self._update_track(self.tracks[t_idx], low_dets[d_idx], frame_diag)

        # Stage 3: lost-track recovery for established tracks (hits >= 2) against remaining high detections
        unmatched_t3 = list(unmatched_t2)
        if unmatched_t2 and unmatched_high:
            lost_candidates = [t_idx for t_idx in unmatched_t2 if self.tracks[t_idx].hits >= 2]
            rem_high_dets = [high_dets[d_idx] for d_idx in unmatched_high]
            orig_dist = self.max_center_dist_norm
            self.max_center_dist_norm = orig_dist * 1.45
            matches3, _, rem_sub_d = self._associate(
                lost_candidates, rem_high_dets, frame_diag, allow_distance_fallback=True
            )
            self.max_center_dist_norm = orig_dist
            recovered_t = set()
            for t_idx, sub_d in matches3:
                orig_d = unmatched_high[sub_d]
                self._update_track(self.tracks[t_idx], high_dets[orig_d], frame_diag)
                recovered_t.add(t_idx)
            unmatched_t3 = [t_idx for t_idx in unmatched_t2 if t_idx not in recovered_t]
            unmatched_high = [unmatched_high[sub_d] for sub_d in rem_sub_d]

        for t_idx in unmatched_t3:
            tr = self.tracks[t_idx]
            tr.age += 1
            tr.time_since_update += 1

        # Initialize new tracks for unmatched high-confidence detections
        for d_idx in unmatched_high:
            det = high_dets[d_idx]
            self.tracks.append(
                TrackState(
                    track_id=self._next_id,
                    bbox=det.bbox,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                )
            )
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [t for t in self.tracks if t.time_since_update == 0]

    def retained_track_ids(self) -> set[int]:
        """Return all track IDs currently retained (visible or temporarily occluded)."""
        return {t.track_id for t in self.tracks}


def select_accident_involved_tracks(
    tracks: list[TrackState],
    kinematics: KinematicAssessment,
    frame_shape: tuple[int, ...],
) -> tuple[int, ...]:
    """Identify only the vehicles directly involved in the collision event."""
    if kinematics.involved_track_ids:
        return tuple(sorted(set(kinematics.involved_track_ids)))
    if not tracks:
        return ()
    if len(tracks) == 1:
        return (tracks[0].track_id,)

    h, w = frame_shape[:2]
    diag = max(math.hypot(float(w), float(h)), 1.0)
    best_pair: tuple[float, tuple[int, ...]] | None = None
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            iou = compute_iou(a.bbox, b.bbox)
            dist = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) / diag
            if iou >= 0.04 or dist <= 0.14:
                score = iou * 2.0 + max(0.0, 1.0 - dist / 0.14)
                pair = tuple(sorted((a.track_id, b.track_id)))
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, pair)
    if best_pair is not None:
        return best_pair[1]
    # Fallback: single vehicle with highest sudden deceleration (never mark all unrelated cars)
    slowed = max(tracks, key=lambda t: (t.deceleration, -t.speed))
    return (slowed.track_id,)


def assess_kinematics(
    tracks: list[TrackState],
    frame_shape: tuple[int, ...],
    decel_thresh: float = 0.007,
    proximity_norm_thresh: float = 0.11,
    overlap_iou_thresh: float = 0.06,
) -> KinematicAssessment:
    """Distinguish normal traffic, congestion, sudden braking, and collision cues."""
    if not tracks:
        return KinematicAssessment(
            motion_state="NORMAL",
            collision_score=0.0,
            braking_detected=False,
            congestion_detected=False,
            involved_track_ids=(),
        )

    h, w = frame_shape[:2]
    diag = max(math.hypot(float(w), float(h)), 1.0)

    stopped_or_slow = sum(1 for t in tracks if t.speed < 0.0025)
    congestion = len(tracks) >= 3 and (stopped_or_slow / len(tracks)) >= 0.7

    braking_tracks = [
        t for t in tracks if len(t.speed_history) >= 3 and t.deceleration >= decel_thresh and t.prev_speed >= 0.008
    ]
    braking = len(braking_tracks) > 0

    best_pair_score = 0.0
    involved: set[int] = set()
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            iou = compute_iou(a.bbox, b.bbox)
            dist = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) / diag
            if iou < overlap_iou_thresh and dist > proximity_norm_thresh:
                continue

            # Require dynamic interaction: either rapid deceleration or sharp opposing/converging motion
            max_decel = max(a.deceleration, b.deceleration)
            rel_vx = a.vx - b.vx
            rel_vy = a.vy - b.vy
            rel_speed = math.hypot(rel_vx, rel_vy) / diag
            has_kinetic_shock = (max_decel >= decel_thresh * 0.7) or (
                iou >= 0.12 and rel_speed >= 0.006 and max(a.prev_speed, b.prev_speed) >= 0.006
            )
            if has_kinetic_shock:
                prox_term = max(iou * 2.5, max(0.0, 1.0 - dist / proximity_norm_thresh))
                shock_term = min(1.0, (max_decel / max(decel_thresh, 1e-6)) * 0.6 + rel_speed * 25.0)
                pair_score = min(1.0, 0.5 * prox_term + 0.5 * shock_term)
                if pair_score > best_pair_score:
                    best_pair_score = pair_score
                involved.add(a.track_id)
                involved.add(b.track_id)

    if best_pair_score >= 0.45:
        state = "COLLISION_CUE"
    elif braking:
        state = "SUDDEN_BRAKING"
    elif congestion:
        state = "CONGESTION_OR_STOP"
    else:
        state = "NORMAL"

    return KinematicAssessment(
        motion_state=state,
        collision_score=round(best_pair_score, 4),
        braking_detected=braking,
        congestion_detected=congestion,
        involved_track_ids=tuple(sorted(involved)),
    )

