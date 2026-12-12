"""Explainable multi-signal accident severity classification engine.

Levels:
- LEVEL 1 — LOW: Minor collision evidence, limited visible damage, no strong major impact indicators.
- LEVEL 2 — MODERATE: Significant collision evidence, noticeable visible damage, multi-vehicle involvement.
- LEVEL 3 — HIGH: Major collision evidence, severe visible damage, rollover or major crash indicators.
- LEVEL 4 — CRITICAL: Strong severe multi-vehicle collision, rollover/severe impact indicators, or multi-rollover.
- UNKNOWN / SUSPECTED: Insufficient or unconfirmed evidence (never fabricates severity or human injuries).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ai_engine.damage_assessor import DamageResult
from ai_engine.tracker import KinematicAssessment, TrackState


class SeverityLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    SUSPECTED = "SUSPECTED"
    UNKNOWN = "UNKNOWN"


SEVERITY_LEVEL_NUMBERS: dict[SeverityLevel, int] = {
    SeverityLevel.UNKNOWN: 0,
    SeverityLevel.SUSPECTED: 0,
    SeverityLevel.LOW: 1,
    SeverityLevel.MODERATE: 2,
    SeverityLevel.HIGH: 3,
    SeverityLevel.CRITICAL: 4,
}

SEVERITY_DISPATCH_PRIORITY: dict[str, int] = {
    "CRITICAL": 1,
    "HIGH": 2,
    "MODERATE": 3,
    "LOW": 4,
    "UNKNOWN": 5,
    "SUSPECTED": 6,
}

SEVERITY_DISPLAY_LABELS: dict[SeverityLevel, str] = {
    SeverityLevel.LOW: "LEVEL 1 — LOW",
    SeverityLevel.MODERATE: "LEVEL 2 — MODERATE",
    SeverityLevel.HIGH: "LEVEL 3 — HIGH",
    SeverityLevel.CRITICAL: "LEVEL 4 — CRITICAL",
    SeverityLevel.SUSPECTED: "SUSPECTED",
    SeverityLevel.UNKNOWN: "UNKNOWN",
}

RECOMMENDED_ACTIONS: dict[SeverityLevel, str] = {
    SeverityLevel.LOW: "Verify minor collision on CCTV feed and monitor traffic clearance.",
    SeverityLevel.MODERATE: "Verify incident on live feed and dispatch traffic response unit.",
    SeverityLevel.HIGH: "Prioritize immediate CCTV verification and dispatch emergency response units.",
    SeverityLevel.CRITICAL: "CRITICAL PRIORITY: Verify multi-vehicle/severe collision immediately and dispatch emergency services.",
    SeverityLevel.SUSPECTED: "Inspect live feed to verify suspected traffic anomaly before dispatching.",
    SeverityLevel.UNKNOWN: "Inspect live feed and evidence snapshot immediately to assess collision details.",
}

DAMAGE_SEVERITY_SCORES: dict[str, float | None] = {
    "No visible damage": 0.10,
    "Minor visible damage": 0.35,
    "Major visible damage": 0.72,
    "Severe visible damage": 1.00,
    "Uncertain damage": None,
    "UNKNOWN": None,
}


def severity_rank(level: str | SeverityLevel | None) -> int:
    if level is None:
        return 0
    try:
        enum_val = level if isinstance(level, SeverityLevel) else SeverityLevel(str(level).upper())
    except ValueError:
        return 0
    return SEVERITY_LEVEL_NUMBERS.get(enum_val, 0)


def severity_priority(level: str | SeverityLevel | None) -> int:
    key = level.value if isinstance(level, SeverityLevel) else str(level or "UNKNOWN").upper()
    return SEVERITY_DISPATCH_PRIORITY.get(key, 5)


def format_severity_label(level: str | SeverityLevel | None) -> str:
    try:
        enum_val = level if isinstance(level, SeverityLevel) else SeverityLevel(str(level or "UNKNOWN").upper())
    except ValueError:
        return "UNKNOWN"
    return SEVERITY_DISPLAY_LABELS.get(enum_val, "UNKNOWN")


@dataclass(frozen=True)
class SeverityConfig:
    """Configurable weights and decision thresholds for explainable severity classification.

    Criteria & Thresholds:
    - Weights: collision_evidence=0.30, kinematic_impact=0.25, involvement=0.15, damage=0.20, rollover=0.10
    - Weighted score thresholds on confirmed collisions:
      * CRITICAL >= 0.78 (or >=3 vehicles + rollover/severe impact, or >=2 rollovers)
      * HIGH     >= 0.60 (or severe visible damage + strong crash kinematics, or confirmed rollover)
      * MODERATE >= 0.42 (or major visible damage / multi-vehicle impact)
      * LOW      <  0.42 (when sufficient collision evidence is present)
    - Minimum confirmation evidence: accident_confidence >= 0.50 or kinematic_impact >= 0.25;
      otherwise classified honestly as UNKNOWN (never fabricated).
    """

    w_collision: float = 0.30
    w_kinematic: float = 0.25
    w_involvement: float = 0.15
    w_damage: float = 0.20
    w_rollover: float = 0.10

    critical_threshold: float = 0.78
    high_threshold: float = 0.60
    moderate_threshold: float = 0.42

    min_evidence_confidence: float = 0.50
    min_evidence_kinematic: float = 0.20
    rollover_aspect_thresh: float = 0.60
    rollover_heading_thresh_deg: float = 40.0


@dataclass(frozen=True)
class SeverityAssessment:
    """Structured severity decision with independent accident, damage, and severity confidences."""

    level: SeverityLevel
    level_number: int
    display_label: str
    severity_score: float
    severity_confidence: float
    accident_confidence: float
    damage_confidence: float
    damage_assessment: str
    involved_count: int
    rollover_count: int
    rollover_detected: bool
    recommended_action: str
    factors: dict[str, Any] = field(default_factory=dict)

    def confidence_breakdown(self) -> dict[str, float]:
        """Return strictly separated accident, damage, and severity confidences."""
        return {
            "accident_confidence": self.accident_confidence,
            "damage_confidence": self.damage_confidence,
            "severity_confidence": self.severity_confidence,
        }

    def is_determined(self) -> bool:
        return self.level not in {SeverityLevel.UNKNOWN, SeverityLevel.SUSPECTED}


class SeverityClassifier:
    """Classifies confirmed accidents into Levels 1-4 (LOW..CRITICAL) or UNKNOWN/SUSPECTED."""

    def __init__(self, config: SeverityConfig | None = None) -> None:
        self.config = config or SeverityConfig()

    def classify(
        self,
        *,
        accident_status: str,
        accident_confidence: float,
        spatial_prob: float,
        temporal_prob: float,
        kinematics: KinematicAssessment,
        involved_tracks: list[TrackState],
        damage_result: DamageResult | None = None,
        damage_assessment_override: str | None = None,
        peak_kinematic_score: float = 0.0,
        peak_deceleration_override: float = 0.0,
        peak_heading_override: float = 0.0,
        peak_rollover_count: int = 0,
    ) -> SeverityAssessment:
        acc_conf = max(0.0, min(1.0, float(accident_confidence)))
        dmg_label = (
            damage_assessment_override
            if damage_assessment_override
            else (damage_result.assessment if damage_result is not None else "UNKNOWN")
        )
        dmg_conf = (
            max(0.0, min(1.0, float(damage_result.confidence)))
            if (damage_result is not None and dmg_label not in {"UNKNOWN", "Uncertain damage"})
            else 0.0
        )

        # 1. Never fabricate severity for unconfirmed events or from YOLO box confidence alone.
        status_upper = str(accident_status or "NONE").upper()
        if status_upper == "SUSPECTED":
            return SeverityAssessment(
                level=SeverityLevel.SUSPECTED,
                level_number=0,
                display_label=SEVERITY_DISPLAY_LABELS[SeverityLevel.SUSPECTED],
                severity_score=0.0,
                severity_confidence=round(min(0.65, acc_conf * 0.7), 4),
                accident_confidence=round(acc_conf, 4),
                damage_confidence=round(dmg_conf, 4),
                damage_assessment=dmg_label,
                involved_count=len(involved_tracks),
                rollover_count=0,
                rollover_detected=False,
                recommended_action=RECOMMENDED_ACTIONS[SeverityLevel.SUSPECTED],
                factors={"reason": "unconfirmed_single_or_partial_frames"},
            )

        if status_upper != "CONFIRMED":
            return SeverityAssessment(
                level=SeverityLevel.UNKNOWN,
                level_number=0,
                display_label=SEVERITY_DISPLAY_LABELS[SeverityLevel.UNKNOWN],
                severity_score=0.0,
                severity_confidence=0.0,
                accident_confidence=round(acc_conf, 4),
                damage_confidence=round(dmg_conf, 4),
                damage_assessment=dmg_label,
                involved_count=len(involved_tracks),
                rollover_count=0,
                rollover_detected=False,
                recommended_action=RECOMMENDED_ACTIONS[SeverityLevel.UNKNOWN],
                factors={"reason": "not_confirmed"},
            )

        # 2. Independent feature sub-scores (note: YOLO detection confidence is NOT used).
        eff_kin_score = max(float(kinematics.collision_score), float(peak_kinematic_score))
        visual_prob = max(0.0, min(1.0, 0.55 * float(temporal_prob) + 0.45 * float(spatial_prob)))
        collision_score = max(
            0.0,
            min(1.0, 0.55 * visual_prob + 0.45 * eff_kin_score),
        )

        peak_decel = max(float(peak_deceleration_override), max((t.deceleration for t in involved_tracks), default=0.0))
        peak_heading = max(float(peak_heading_override), max((t.heading_change_deg for t in involved_tracks), default=0.0))
        post_impact_stopped = any(t.prev_speed >= 0.015 and t.speed <= 0.004 for t in involved_tracks)
        decel_term = min(1.0, peak_decel / 0.035)
        heading_term = min(1.0, peak_heading / 90.0)
        stop_bonus = 0.18 if (post_impact_stopped or kinematics.has_post_impact_anomaly) else 0.0
        kinematic_impact = max(
            eff_kin_score,
            min(1.0, 0.50 * decel_term + 0.32 * heading_term + stop_bonus),
        )

        involved_count = max(len(involved_tracks), len(kinematics.involved_track_ids))
        if involved_count >= 3:
            involvement_score = 1.0
        elif involved_count == 2:
            involvement_score = 0.65
        elif involved_count == 1:
            involvement_score = 0.25
        else:
            involvement_score = 0.0

        current_rollover_count = sum(
            1
            for t in involved_tracks
            if t.aspect_change >= self.config.rollover_aspect_thresh
            and t.heading_change_deg >= self.config.rollover_heading_thresh_deg
        )
        rollover_count = max(int(peak_rollover_count), current_rollover_count)
        rollover_detected = rollover_count > 0
        if rollover_count >= 2:
            rollover_score = 1.0
        elif rollover_count == 1:
            rollover_score = 0.80
        else:
            max_ar = max((t.aspect_change for t in involved_tracks), default=0.0)
            rollover_score = min(0.45, max_ar * 0.5) if peak_heading >= 25.0 else 0.0

        damage_score = DAMAGE_SEVERITY_SCORES.get(dmg_label)

        # Insufficient corroborating evidence guard
        if acc_conf < self.config.min_evidence_confidence and kinematic_impact < self.config.min_evidence_kinematic and damage_score is None:
            return SeverityAssessment(
                level=SeverityLevel.UNKNOWN,
                level_number=0,
                display_label=SEVERITY_DISPLAY_LABELS[SeverityLevel.UNKNOWN],
                severity_score=round(collision_score, 4),
                severity_confidence=round(min(0.40, acc_conf * 0.5), 4),
                accident_confidence=round(acc_conf, 4),
                damage_confidence=round(dmg_conf, 4),
                damage_assessment=dmg_label,
                involved_count=involved_count,
                rollover_count=rollover_count,
                rollover_detected=rollover_detected,
                recommended_action=RECOMMENDED_ACTIONS[SeverityLevel.UNKNOWN],
                factors={"reason": "insufficient_evidence"},
            )

        # 3. Weighted score across observed signals (re-normalize cleanly if damage is UNKNOWN).
        terms: list[tuple[float, float]] = [
            (self.config.w_collision, collision_score),
            (self.config.w_kinematic, kinematic_impact),
            (self.config.w_involvement, involvement_score),
            (self.config.w_rollover, rollover_score),
        ]
        if damage_score is not None:
            terms.append((self.config.w_damage, damage_score))

        total_w = sum(w for w, _ in terms)
        weighted_score = sum(w * v for w, v in terms) / max(total_w, 1e-6)
        weighted_score = max(0.0, min(1.0, weighted_score))

        # 4. Deterministic Level 1-4 mapping with physical crash escalation rules.
        has_severe_or_major_dmg = dmg_label in {"Major visible damage", "Severe visible damage"}
        if (
            (rollover_count >= 2 and collision_score >= 0.65)
            or (rollover_detected and dmg_label == "Severe visible damage" and collision_score >= 0.65)
            or (involved_count >= 3 and collision_score >= 0.72 and (rollover_detected or dmg_label == "Severe visible damage"))
            or (weighted_score >= self.config.critical_threshold and (rollover_detected or dmg_label == "Severe visible damage"))
        ):
            level = SeverityLevel.CRITICAL
        elif (
            (weighted_score >= self.config.high_threshold and (rollover_detected or has_severe_or_major_dmg or peak_heading >= 35.0 or (involved_count >= 3 and kinematic_impact >= 0.78)))
            or (dmg_label == "Severe visible damage" and collision_score >= 0.60 and kinematic_impact >= 0.40)
            or (rollover_detected and collision_score >= 0.60)
        ):
            level = SeverityLevel.HIGH
        elif (
            weighted_score >= self.config.moderate_threshold
            or (dmg_label == "Major visible damage" and collision_score >= 0.52)
            or (involved_count >= 2 and collision_score >= 0.62 and kinematic_impact >= 0.45)
        ):
            level = SeverityLevel.MODERATE
        else:
            level = SeverityLevel.LOW

        # 5. Independent severity confidence based on signal agreement & completeness.
        available_modalities = 3 + (1 if damage_score is not None else 0) + (1 if involved_count >= 1 else 0)
        completeness = available_modalities / 5.0
        signal_values = [v for _, v in terms]
        mean_val = sum(signal_values) / len(signal_values)
        spread = sum(abs(v - mean_val) for v in signal_values) / len(signal_values)
        agreement = max(0.0, 1.0 - 1.2 * spread)
        sev_conf = max(0.25, min(0.99, 0.45 * acc_conf + 0.30 * completeness + 0.25 * agreement))

        return SeverityAssessment(
            level=level,
            level_number=SEVERITY_LEVEL_NUMBERS[level],
            display_label=SEVERITY_DISPLAY_LABELS[level],
            severity_score=round(weighted_score, 4),
            severity_confidence=round(sev_conf, 4),
            accident_confidence=round(acc_conf, 4),
            damage_confidence=round(dmg_conf, 4),
            damage_assessment=dmg_label,
            involved_count=involved_count,
            rollover_count=rollover_count,
            rollover_detected=rollover_detected,
            recommended_action=RECOMMENDED_ACTIONS[level],
            factors={
                "collision_evidence_score": round(collision_score, 4),
                "kinematic_impact_score": round(kinematic_impact, 4),
                "vehicle_involvement_score": round(involvement_score, 4),
                "damage_evidence_score": round(damage_score, 4) if damage_score is not None else None,
                "rollover_indicator_score": round(rollover_score, 4),
                "peak_deceleration": round(peak_decel, 4),
                "peak_heading_change_deg": round(peak_heading, 2),
                "post_impact_stopped": post_impact_stopped,
            },
        )
