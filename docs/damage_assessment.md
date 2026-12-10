# NexGuard 2.0 — Vehicle Damage Assessment Investigation & Design

## Investigated Public Vehicle Damage Datasets

1. **Comprehensive Car Damage Detection (`SamWash94`, Kaggle)**
   - **License:** `CC0: Public Domain`
   - **Classes:** `F_Normal`, `F_Crushed`, `F_Breakage`, `R_Normal`, `R_Crushed`, `R_Breakage` (front/rear vehicle crop damage).
2. **Car Damage Severity Dataset (`prajwalbhamere`, Kaggle)**
   - **License:** Research / verify `CC BY-NC-SA 4.0` data card before commercial use.
   - **Classes:** Minor, Moderate, and Severe vehicle damage tiers.
3. **CarDD (Car Damage Detection)**
   - **Contents:** High-resolution damaged vehicle imagery with bounding boxes/segmentation across dent, scratch, crack, shatter, and lamp/tire damage.

## NexGuard 2.0 Pipeline & Truthfulness Policy

- **Model Architecture:** `VehicleDamageNet` (`training/damage_model.py`, MobileNetV3-Small 5-class head: `No visible damage`, `Minor visible damage`, `Major visible damage`, `Severe visible damage`, `Uncertain damage`).
- **Crop-Only Throttled Execution:** `DamageAssessor` (`ai_engine/damage_assessor.py`) runs **only** on crops of accident-involved vehicle tracks, cached per `track_id` every `DAMAGE_ASSESS_INTERVAL_FRAMES` (default `10` frames) so 20-FPS throughput is preserved.
- **No Fabricated Severity:** Because no vehicle-damage dataset is currently downloaded locally in `data/`, `models/vehicle_damage.pt` is not bundled by default. When no trained damage checkpoint exists, `DamageAssessor` honestly exposes `assessment = "UNKNOWN"` and renders `DAMAGE: UNDER REVIEW` on the vehicle overlay rather than guessing damage severity from bounding boxes.
