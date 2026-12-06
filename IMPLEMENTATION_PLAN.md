# Implementation Plan

## Current repository status

**Final source-release verification (supersedes the phase snapshots below):** Four checkpoint hashes matched. The frontend production build and Tauri release compilation passed. The project environment ran all eight tests (3.95 s); all three demo requests through the real FastAPI prediction route returned HTTP 200 with SSD300/CPU (0, 1, 0 boxes; PARSeq predicted X5 on the second image). No dataset evaluation, Docker test or retraining was performed. A local 772,018,502-byte NSIS installer exists, but its sidecar did not pass the readiness probe. Installed lifecycle and clean-machine offline inference are not verified. The packaging recipe embeds restricted local weights: distribute source only.

- Research notebooks, evaluation CSVs, methodology documentation, and sample images are preserved.
- The four expected checkpoints exist locally and were SHA-256 verified on 2026-12-06:
  - `yolov8_best.pt`: `DC138489240D342DDB70A897D02E2503FAED71DA40E736489B48CEA525D8E5D2` (6,477,674 bytes)
  - `fasterrcnn_plate_best.pth`: `B4446907F0F39C3F6FB4C2E532183CF5D509CF915D7CDE7E41B28E8E677A99F5` (165,731,943 bytes)
  - `ssd300_plate_best.pth`: `3AA1112FE05D60E6B79087B59C1A3B45D9C8964DBB7065FB8A3F3A64B1BB62E6` (189,861,067 bytes)
  - `parseq-bb5792a6.pt`: `BB5792A68E367476ABCA029CBF8699ABC805F3D3DC7E57AAE45C8EC4F7B7CD00` (95,392,675 bytes)
- The existing `.venv` is Python 3.13.15 with PyTorch 2.15.0+cpu, TorchVision 0.29.2, Ultralytics 8.4.228, FastAPI 0.141.1, and pytest 9.1.1.
- Node 24.21.0, Git 2.55.0, WebView2 158.0.4370.45, and MSVC Build Tools 2026 are available. Rust/Cargo and Docker are not installed.
- No existing application source implementation was present under `src/`.

## Technical architecture

- `backend/inference`: standardized detector and OCR interfaces, lazy model registry, image pipeline.
- `backend/api`: FastAPI application with localhost defaults, validation, health/model/system/predict endpoints.
- `app/frontend`: React + TypeScript + Vite desktop-style UI.
- `app/desktop`: Tauri configuration and sidecar integration notes.
- `scripts`: checkpoint verification and setup/resource utilities.
- `tests`: unit/API tests that do not require loading large models, plus optional real-inference tests.

## Phases

| Phase | Status | Notes |
|---|---|---|
| 0. Audit and plan | Complete | Repository, notebooks, tools, checkpoints, hashes inspected. |
| 1. Organization/dependencies | Complete | Application structure and project-local setup script added. |
| 2. Checkpoint management | Complete | Registry/verifier implemented; all four local hashes pass. |
| 3. Inference engine | Complete with detector findings | Ultralytics RGB→BGR boundary fixed; detector contracts audited against notebooks; offline PARSeq runtime dependency installed. |
| 4. FastAPI | Complete | Endpoints and validation tests implemented; 6 tests pass. |
| 5. React frontend | Complete | Recognition, comparison, settings, about, persistence, JSON/CSV export, live status, and warning/error states. |
| 6. Tauri | In progress | Tauri v2 shell/config and backend sidecar lifecycle manager added; Rust/Cargo are installed, but Cargo registry access is unavailable so compilation/launch is unverified. |
| 7. Docker | Complete (unverified) | CPU Dockerfile/compose prepared; Docker unavailable on PATH. |
| 8. E2E/benchmark | In progress | Positive SSD300→crop→PARSeq path verified; repeated CPU benchmark recorded; YOLO/Faster R-CNN sample compatibility unresolved. |
| 9. Documentation/CI | Pending | Rewrite docs after features stabilize. |
| 10. Windows installer | Pending | Requires Rust/Tauri toolchain and installer validation. |

## Known issues and decisions

- The local PARSeq file is the official pretrained `parseq-bb5792a6.pt` replacement, not the lost UFPR fine-tuned checkpoint. The application must label it accordingly and must not reuse historical fine-tuned accuracy claims as current performance.
- Detection investigation 2026-12-06: notebooks use RGB `to_tensor` for TorchVision, class `1` for plates, native image coordinates, and YOLO `imgsz=640`, `conf=0.25`, `iou=0.5`. The API’s RGB ndarray→Ultralytics BGR boundary is now corrected in `backend/inference/detectors.py`.
- Raw scores on all three demo images: YOLOv8 remained below 0.022 after the color-order correction; Faster R-CNN returned no postprocessed boxes; SSD300 returned one strong candidate on `vehicle_02.png` (box `[445.34, 203.95, 474.42, 215.60]`, score `0.8424`) and mostly constant ~`0.1008` low-confidence candidates elsewhere. No threshold was lowered and no architecture was changed to force detections.
- Verified positive end-to-end path on `examples/demo/vehicle_02.png`: SSD300 found one plate at `0.8424`, crop generated, offline replacement PARSeq returned `X5`; detection `6268.1 ms`, OCR `2725.3 ms`, total `9008.2 ms` on CPU. OCR confidence is unavailable from the public PARSeq decode API.
- Added reproducible raw-score diagnostic at `scripts/investigate_detection.py` and repeated benchmark at `scripts/benchmark_inference.py`.
- No verified public download URL/checksum is configured for custom detector checkpoints. The verifier reports them as local-only; no invented download endpoint will be used.
- `strhub`/official PARSeq source is an optional runtime dependency. Inference reports a precise model-unavailable error if it is not installed rather than silently substituting another OCR model.
- Final Windows installer verification is currently blocked by unavailable Cargo registry access and Docker; WebView2, MSVC, Rust, and Cargo are available.
- YOLOv8 and Faster R-CNN still have no above-threshold detections on the three bundled demo images after contract audit. This is a checkpoint/sample compatibility blocker, not evidence that lowering thresholds is appropriate. More representative UFPR test images or original checkpoint provenance are needed before claiming all three detectors work in the application.

## Testing results

- Initial checkpoint file existence and SHA-256 checks: passed.
- `pytest -q tests`: 6 passed in 1.93s.
- Frontend `npm run build`: passed with Vite 8.4.1.
- Real CPU detector smoke test on `examples/demo/vehicle_01.png`: YOLOv8 5004.4 ms, Faster R-CNN 3021.2 ms, SSD300 2571.9 ms; zero detections on this sample.
- Real offline PARSeq smoke test: official source/checkpoint loaded and returned `X5` on the detected `vehicle_02.png` crop; calibrated OCR confidence is unavailable from the public decode API.
- Repeated CPU benchmark across all three demo images (3 warm runs/image): YOLOv8 load `2603.9 ms`, cold `805.6 ms/image`, warm `57.2 ms/image`; Faster R-CNN load `579.4 ms`, cold `2868.4 ms/image`, warm `2987.2 ms/image`; SSD300 load `2042.6 ms`, cold `380.4 ms/image`, warm `381.8 ms/image`. RSS was collected in one sequential process and is provisional because PyTorch allocator reuse contaminates cross-model deltas.
- Backend started on `127.0.0.1:8000`; health and model endpoints passed.
- Browser upload test passed after fixing CORS for Vite port 5173; comparison page ran all three detectors and displayed measured times.
- Frontend build after UI expansion passed with Vite 8.4.1.
- `npm.cmd run build` after persistence/export/status/warning changes: passed with Vite 8.4.1.
- `pytest -q tests`: 8 passed in 1.41s after current changes.
- Offline behavior is implemented through vendored PARSeq source and local checkpoints; no runtime model download is performed.
- Earlier `npm run tauri -- info` was recorded before the current Rust installation was visible; the current `npm.cmd run tauri -- info` detects Rust/Cargo. Compilation remains blocked by Cargo registry access.
- `npm.cmd run build` in `app/frontend`: passed with Vite 8.4.1 after evaluator/package changes.
- `npm.cmd run tauri -- info`: passed; Rust 1.100.1, Cargo 1.100.1, WebView2 158.0.4370.45, and MSVC Build Tools 2026 detected.
- `cargo check` / `npm.cmd run tauri -- build`: Cargo dependencies downloaded successfully after approved network access, but Tauri build stops because the required `binaries\\alpr-backend-x86_64-pc-windows-msvc.exe` sidecar is absent. The sidecar could not be produced because the project `.venv` base interpreter is inaccessible. No desktop launch or installer claim is made.
- UFPR evaluation: not run; no original dataset or prepared `images/test` + `labels/test` directory exists in the repository.
- Earlier Python verification was blocked by interpreter access; the final source-release run above succeeded.
- Added a 10 MiB upload limit while retaining localhost-only binding and explicit Vite/Tauri CORS origins.
- Backend health/model endpoints responded at `http://127.0.0.1:8000` (already-running process); frontend served successfully at `http://127.0.0.1:5173/` after restarting Vite with `--bypass-lock`.
- Automatic Tauri backend startup/shutdown and offline packaged inference remain unverified because the sidecar was not built. The development backend process was not restarted by the broken `.venv`.

## Resume instructions

Continue from the first phase marked In progress or Pending. Update this file after each phase with commands, results, limitations, and actual benchmark values.
