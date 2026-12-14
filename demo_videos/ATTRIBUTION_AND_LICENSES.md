# Demonstration Footage — Reclassification, Provenance & Licenses

`demo_videos/low_accident.mp4` and `demo_videos/moderate_accident.mp4` are genuine, fixed roadside CCTV traffic surveillance clips obtained from Wikimedia Commons under public domain dedication.  
`demo_videos/high_accident.mp4` is **fictional synthetic demonstration footage** composited from static elevated-CCTV plates for non-graphic safety/injury scenario demonstration (not real CCTV evidence).

| Demo Asset | Scenario | Source Dataset / Origin | License / Designation | Source Window | Output Specs | Output SHA-256 |
|---|---|---|---|---|---|---|
| `demo_videos/low_accident.mp4` | `CCTV-LOW-01` (`LOW`) | [Wikimedia Commons: `Jilin Tonghua car rear-end collision accident, 2025-03-11.webm`](https://commons.wikimedia.org/wiki/File:Jilin_Tonghua_car_rear-end_collision_accident,_2025-03-11.webm) | `Public domain` (`REAL`) | `0.0s – 27.0s` | `1280x720`, `24.0 FPS`, `648` frames (`27.0s`) | `859d5527570f31494cfbfea35fb66ddee997b25f5f9c6afdbfa5d3494cdc7dbf` |
| `demo_videos/moderate_accident.mp4` | `CCTV-MOD-02` (`MODERATE`) | [Wikimedia Commons: `Truck overturned in Yinchuan, 2025-03-02.webm`](https://commons.wikimedia.org/wiki/File:Truck_overturned_in_Yinchuan,_2025-03-02.webm) | `Public domain` (`REAL`) | `41.0s – 63.0s` | `1280x720`, `25.0 FPS`, `550` frames (`22.0s`) | `905a449e35ced2b96ba8a018abd25638c0987b633378ebe80efacaaa7ed6fd0d` |
| `demo_videos/high_accident.mp4` | `SYNTH-HIGH-03` (`HIGH`) | NexGuard Fictional Synthetic CCTV Compositor | `SYNTHETIC` (Fictional Demo Only) | `0.0s – 18.0s` | `1280x720`, `25.0 FPS`, `450` frames (`18.0s`) | `c91d3e4128b82deb112d5782ff821ff232f7e171a9b38ee8999d2aba34d669b4` |

## Scenario Descriptions

- **LOW (`CCTV-LOW-01`, previous MODERATE clip)**: Minor rear-end collision with limited visible damage, no apparent injuries, and vehicles remaining visible post-impact (`3.8s–9.0s`).
- **MODERATE (`CCTV-MOD-02`, previous HIGH clip)**: Significant heavy-truck collision/rollover (`5.5s–11.0s`) with visible damage and substantial post-impact movement.
- **HIGH (`SYNTH-HIGH-03`, new synthetic clip)**: Fictional synthetic fixed-CCTV intersection crash (`4.2s–9.5s`) involving an SUV, sedan, and motorcycle where people visibly fall onto the roadside shoulder (non-graphic, no blood/gore), vehicles remain visible for tracking, surrounding vehicles halt, and bystanders crouch to assist.
