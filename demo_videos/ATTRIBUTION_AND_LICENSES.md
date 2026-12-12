# Realistic CCTV Demonstration Footage — Sources, Provenance & Licenses

All demonstration videos in `demo_videos/` are genuine, fixed roadside or intersection CCTV traffic surveillance clips obtained under open redistribution licenses. Zero cartoon vehicles, procedurally drawn sprites, or synthetic overlays are used.

| Demo Asset | Scenario | Source Dataset / File | Author / Attribution | License | Source Window | Extracted Specs | Output SHA-256 |
|---|---|---|---|---|---|---|---|
| `demo_videos/low_accident.mp4` | `CCTV-LOW-01` (LOW) | [Wikimedia Commons: `Boxtruck carnage on Friday the 13th at the 11foot8 bridge.webm`](https://commons.wikimedia.org/wiki/File:Boxtruck_carnage_on_Friday_the_13th_at_the_11foot8_bridge.webm) | `yovo68` / Jürgen Henn (11foot8.com) | `CC BY 3.0` | `0.0s – 15.0s` (Cam 1 fixed angle) | `1280x720`, `29.97 FPS`, `450` frames (`15.015s`) | `facad42a7ec51196d8dde3f3cd52206ab19b0d080cd0e8a71bff395f388e3893` |
| `demo_videos/moderate_accident.mp4` | `CCTV-MOD-02` (MODERATE) | [Wikimedia Commons: `Jilin Tonghua car rear-end collision accident, 2025-03-11.webm`](https://commons.wikimedia.org/wiki/File:Jilin_Tonghua_car_rear-end_collision_accident,_2025-03-11.webm) | Public domain CCTV traffic surveillance | `Public domain` | `0.0s – 27.0s` | `1280x720`, `24.0 FPS`, `648` frames (`27.0s`) | `859d5527570f31494cfbfea35fb66ddee997b25f5f9c6afdbfa5d3494cdc7dbf` |
| `demo_videos/high_accident.mp4` | `CCTV-HIGH-03` (HIGH) | [Wikimedia Commons: `Truck overturned in Yinchuan, 2025-03-02.webm`](https://commons.wikimedia.org/wiki/File:Truck_overturned_in_Yinchuan,_2025-03-02.webm) | Public domain CCTV traffic surveillance | `Public domain` | `41.0s – 63.0s` | `1280x720`, `25.0 FPS`, `550` frames (`22.0s`) | `905a449e35ced2b96ba8a018abd25638c0987b633378ebe80efacaaa7ed6fd0d` |

## Human Review Notes

- **LOW (`CCTV-LOW-01`)**: Single-vehicle box truck strikes low clearance overpass beam around `5.0s–9.5s` while surrounding intersection cars continue normally. Minor structural roof damage, zero multi-vehicle pileup, zero rollover.
- **MODERATE (`CCTV-MOD-02`)**: Fixed Hikvision roadside CCTV (`1280x720`) showing urban rear-end collision chain (`3.8s–11.0s`, plus secondary post-impact contact/congestion around `23s–26s`). Two to three passenger cars involved with clear impact deflection, no rollover.
- **HIGH (`CCTV-HIGH-03`)**: Fixed highway CCTV (`1280x720`) showing heavy semi-truck trailer rollover and bulk cargo spill across roadway lanes (`5.5s–14.0s` relative to clip start), forcing nearby vehicles to evade/stop.

## Reproducibility

```bash
python scripts/fetch_real_datasets.py --source wikimedia --out demo_videos/raw
python scripts/prepare_demo_clips.py --scenario all --raw-dir demo_videos/raw --out-dir demo_videos
```
