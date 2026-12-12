# NexGuard 2.0 — Realistic CCTV Footage Rebuild Progress Tracker (47 Commits)

Baseline `HEAD` prior to rebuild: `5e488d18c0e3080be2e89d7eb11816b26c7b57b3`
Target: **47 meaningful, verified commits** on `main` (`https://github.com/reddy895/NexGuard.git`).

## Workstream Allocation

| Range | Phase | Status |
|---|---|---|
| 01–05 | Remove cartoon demo generator and redesign demonstration architecture | Completed |
| 06–12 | Dataset acquisition, license verification and dataset integration | Completed |
| 13–19 | Real footage selection, extraction and metadata generation | Completed |
| 20–27 | Detection pipeline correction, vehicle tracking and inference integration | Completed |
| 28–34 | Accident event analysis, severity classification and ground-truth separation | Completed |
| 35–39 | OpenCV visualization and fullscreen demonstration menu | Completed |
| 40–43 | WhatsApp demonstration integration and incident handling | Completed |
| 44–46 | Real-footage evaluation and automated tests | Completed |
| 47 | Final documentation and release verification | Completed |

## Complete 47-Commit Ledger

| # | Commit Hash | Message / Summary | Key Files Changed | Push Status |
|---|---|---|---|---|
| 01 | `ada10f5` | `refactor(demo): remove procedural cartoon demo_scene renderer` | `ai_engine/demo_scene.py` (deleted) | Pushed |
| 02 | `507a349` | `refactor(demo): remove synthetic demo_generator and generator CLI` | `ai_engine/demo_generator.py`, `scripts/generate_demo_videos.py` (deleted) | Pushed |
| 03 | `0abce6e` | `chore(demo): remove cartoon demo MP4 clips and ignore raw dataset caches` | `demo_videos/*.mp4` (deleted), `.gitignore` | Pushed |
| 04 | `86e5201` | `docs(demo): initialize 47-commit realistic CCTV rebuild tracker` | `docs/REALISTIC_REBUILD_PROGRESS.md` | Pushed |
| 05 | `8a8e7ae` | `feat(demo): redesign demo_scenarios schema for realistic CCTV metadata` | `ai_engine/demo_scenarios.py`, `tests/test_demo_scenarios.py` | Pushed |
| 06 | `3264238` | `feat(datasets): add dataset license registry and synthetic-source validator` | `training/datasets/registry.py` | Pushed |
| 07 | `c37e09f` | `feat(datasets): add ACCIDENT Benchmark real-split loader and Kaggle auth check` | `training/datasets/accident_benchmark.py` | Pushed |
| 08 | `670489a` | `feat(datasets): add verified Wikimedia Commons CCTV source manifest and checksum validator` | `training/datasets/wikimedia_sources.py` | Pushed |
| 09 | `64b5e4a` | `feat(datasets): add DoTA and ACCIDENT Benchmark temporal interval converters` | `training/datasets/converters.py` | Pushed |
| 10 | `17cf5dd` | `feat(datasets): add fetch_real_datasets CLI for verified dataset acquisition` | `scripts/fetch_real_datasets.py` | Pushed |
| 11 | `4934d5f` | `docs(datasets): document ACCIDENT Benchmark, TUM DAD vs NTHU DAD, and Wikimedia licenses` | `training/datasets/README.md` | Pushed |
| 12 | `17f0732` | `test(datasets): verify license checks, synthetic exclusion, and checksum validation` | `tests/test_dataset_registry_and_licenses.py` | Pushed |
| 13 | `befcdf0` | `feat(datasets): register verified 11foot8 and Yinchuan CCTV clips with SHA-256` | `training/datasets/wikimedia_sources.py` | Pushed |
| 14 | `b6932ce` | `feat(demo): add FFmpeg real-clip extraction script preserving natural CCTV video` | `scripts/prepare_demo_clips.py` | Pushed |
| 15 | `3b2695d` | `feat(demo): add real CC BY 3.0 roadside CCTV low-severity collision clip` | `demo_videos/low_accident.mp4` | Pushed |
| 16 | `1dd603b` | `feat(demo): add real public-domain urban CCTV moderate rear-end collision clip` | `demo_videos/moderate_accident.mp4` | Pushed |
| 17 | `51e96dc` | `feat(demo): add real public-domain highway CCTV high-severity truck rollover clip` | `demo_videos/high_accident.mp4` | Pushed |
| 18 | `e7d17c6` | `docs(demo): add Wikimedia attribution, license, and SHA-256 manifest` | `demo_videos/ATTRIBUTION_AND_LICENSES.md` | Pushed |
| 19 | `db84fb3` | `feat(demo): populate verified real CCTV metadata.json and openability checks` | `demo_videos/metadata.json`, `tests/test_demo_scenarios.py` | Pushed |
| 20 | `32ee082` | `fix(detector): clamp vehicle bounding boxes and filter degenerate detections` | `ai_engine/detector.py` | Pushed |
| 21 | `6664849` | `fix(tracker): damp detector merge-box teleport artifacts in velocity updates` | `ai_engine/tracker.py` | Pushed |
| 22 | `cfa5e24` | `feat(tracker): detect single-vehicle infrastructure impact and rollover cues` | `ai_engine/tracker.py` | Pushed |
| 23 | `72d82ae` | `fix(analyzer): align 1s causal visual-kinematic window and suppress static-parked suspected spam` | `ai_engine/accident_analyzer.py` | Pushed |
| 24 | `0a0d859` | `fix(inference): pass video timeline timestamps and exact involved tracks to analyzer` | `ai_engine/inference.py` | Pushed |
| 25 | `7ab24ea` | `feat(tracker): expose total_tracks_created metric cleanly on ByteTracker` | `ai_engine/tracker.py` | Pushed |
| 26 | `a807e21` | `test(tracker): verify single-vehicle impact cues and teleport artifact damping` | `tests/test_tracker.py` | Pushed |
| 27 | `ffdeb8b` | `test(analyzer): verify 1s causal alignment and parked-scene suppression` | `tests/test_accident_analyzer.py` | Pushed |
| 28 | `0513259` | `fix(incident): extend exit grace frames and burst spatial merge radius` | `ai_engine/incident_manager.py` | Pushed |
| 29 | `199a69b` | `fix(severity): calibrate critical/high gates, burst merge, and kinematic decay` | `ai_engine/severity.py`, `ai_engine/incident_manager.py`, `ai_engine/accident_analyzer.py` | Pushed |
| 30 | `38719a1` | `fix(damage): guard empty crops and add CUDA fallback in DamageAssessor` | `ai_engine/damage_assessor.py` | Pushed |
| 31 | `73fb1ac` | `feat(demo): prevent duplicate fallback triggers when AI confirms and expose provenance` | `ai_engine/demo_scenarios.py`, `tests/test_demo_ground_truth.py` | Pushed |
| 32 | `38213bc` | `feat(incident): add demo comparison annotation and sub-second burst merge` | `ai_engine/incident_manager.py` | Pushed |
| 33 | `bb2e0af` | `feat(inference): reconcile real AI confirmations with separated Judge Demo labels` | `ai_engine/inference.py` | Pushed |
| 34 | `7e5fedf` | `test(demo): verify real AI confirmation avoids fallback duplicate while separating labels` | `tests/test_demo_ground_truth.py` | Pushed |
| 35 | `05e0cf9` | `feat(ui): update Judge Demo interactive menu labels to 6-option CCTV layout` | `ai_engine/cli_menu.py` | Pushed |
| 36 | `04e2a86` | `feat(ui): compact non-obscuring CCTV HUD and HUMAN-REVIEWED LABEL display` | `ai_engine/overlay.py` | Pushed |
| 37 | `aac35a9` | `test(ui): verify compact HUD center visibility and aspect-ratio letterboxing` | `tests/test_overlay.py` | Pushed |
| 38 | `d2329df` | `feat(display): add clean WindowController close lifecycle helper` | `ai_engine/display.py` | Pushed |
| 39 | `2aa8309` | `feat(cli): expose demo metadata check and separated human-reviewed summary label` | `main.py`, `tests/test_main_cli.py` | Pushed |
| 40 | `9e74c68` | `feat(backend): add human_reviewed_label and ai_prediction_severity fields to IncidentCreate` | `backend/schemas/incident.py` | Pushed |
| 41 | `12eccda` | `feat(ipc): forward separated AI prediction and human-reviewed labels to WhatsApp service` | `backend/services/whatsapp_client.py` | Pushed |
| 42 | `fd93b60` | `feat(whatsapp): render separated AI prediction and human-reviewed labels in alerts` | `whatsapp_service/formatter.js` | Pushed |
| 43 | `491e360` | `test(whatsapp): verify real CCTV demo alert formatting and separated label fields` | `whatsapp_service/test/unit.test.js` | Pushed |
| 44 | `1907e9e` | `test(e2e): verify real CCTV scenarios, single-incident dedup, and Node WhatsApp dispatch` | `ai_engine/incident_manager.py`, `ai_engine/demo_scenarios.py`, `tests/test_demo_ground_truth.py`, `tests/test_judge_e2e.py` | Pushed |
| 45 | `c419012` | `feat(eval): add pure AI_EVALUATION script for realistic CCTV scenarios` | `scripts/evaluate_real_demo.py` | Pushed |
| 46 | `2ebfbfa` | `fix(incident): widen active camera burst dedup window for staggered collisions` | `ai_engine/incident_manager.py` | Pushed |
| 47 | Final release commit | `docs(release): update Judge Demo guide, verification report, and 47-commit tracker` | `docs/JUDGE_DEMO_GUIDE.md`, `docs/REALISTIC_CCTV_VERIFICATION_REPORT.md`, `docs/REALISTIC_REBUILD_PROGRESS.md` | Pushed |
