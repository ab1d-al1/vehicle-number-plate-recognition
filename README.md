# ALPR Studio · Vehicle Number Plate Recognition

ALPR Studio is a local image-analysis application for detecting vehicle plates and reading their text. Compare three detectors on the same image, inspect boxes and plate crops, and export predictions as JSON or CSV. The React interface and FastAPI service run on your computer. No training dataset is needed for inference.

**Start with the source application below.** Inference requires compatible local checkpoints; the custom detector weights are not distributed here. The Windows desktop build is experimental, not a verified standalone release.

## From image to result

```mermaid
flowchart LR
    I[Input image] --> S{Select detector}
    S --> Y[YOLOv8]
    S --> F[Faster R-CNN]
    S --> D[SSD300]
    Y --> B[Detect plates]
    F --> B
    D --> B
    B --> C[Box and crop each plate] --> O[PARSeq OCR] --> T[Recognized text] --> R[Display or export]
    B -->|No boxes| R
```

**Architecture:** React + TypeScript frontend → localhost FastAPI backend → inference engine → local model checkpoints. The engine loads models on demand. Detection confidence describes the box, not the accuracy of the text; the application does not report a calibrated OCR confidence.

## Run locally on Windows

From PowerShell, with Git, Python and Node.js installed (tested with Python 3.13 and Node 24):

```powershell
git clone --recurse-submodules https://github.com/ab1d-al1/vehicle-number-plate-recognition.git
cd vehicle-number-plate-recognition
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an existing clone, run `git submodule update --init --recursive` to obtain the pinned PARSeq architecture. For inference, place trusted checkpoints at the paths in the [model registry](configs/models.yaml), then verify their hashes and start the backend:

```powershell
.\.venv\Scripts\python.exe scripts/verify_models.py
.\.venv\Scripts\python.exe -m backend.main --host 127.0.0.1 --port 8000
```

Open [API documentation](http://127.0.0.1:8000/docs), or start the UI in a second terminal from the repository root:

```powershell
cd app/frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open [ALPR Studio](http://127.0.0.1:5173). CPU is the default; CUDA requires a compatible PyTorch installation and GPU. See [desktop build and launch](docs/windows-installation.md) for the experimental Tauri shell.

## Try the three demo vehicles

In **Recognition**, upload [vehicle 01](examples/demo/vehicle_01.png), [vehicle 02](examples/demo/vehicle_02.png), or [vehicle 03](examples/demo/vehicle_03.png). Select **SSD300**, **CPU** and threshold **0.50**, then run recognition. Vehicle 02 illustrates the crop-to-OCR path; vehicles 01 and 03 illustrate valid empty results. Use **Model Comparison** to run the three detectors sequentially.

See the [three-image API walkthrough and measured outputs](examples/README.md). These examples demonstrate behavior, not accuracy.

## Repository guide

| Location | Contents |
|---|---|
| [app](app) | React/Vite frontend and Tauri desktop shell |
| [backend](backend) | HTTP API, detector adapters and PARSeq inference |
| [configs](configs) · [scripts](scripts) | Model paths, checksums, verification and packaging tools |
| [tests](tests) · [examples](examples) | Automated checks and sample inputs |
| [notebooks](notebooks) · [results](results) | Original research and historical measurements |
| [docs](docs) | Architecture, benchmarks, development and troubleshooting |

## Research background · historical results

UFPR-ALPR is an **external research dataset**, needed only to reproduce training or evaluation. It is not included or required to use the application. The original 100-image detector evaluation reported:

| Historical metric | YOLOv8 | Faster R-CNN | SSD300 |
|---|---:|---:|---:|
| F1 | 96.52% | 86.58% | 68.26% |
| AP@0.50 | 96.92% | 99.92% | 55.16% |
| End-to-end exact match | 73% | 75% | 46% |

The original fine-tuned OCR model achieved 1,377/1,800 exact matches on ground-truth crops. That checkpoint was lost. The application uses the official pretrained PARSeq replacement; those accuracy figures **do not apply to it**. See [full detector metrics](results/model_comparison.csv), [OCR metrics](results/parseq_ocr_results.csv), [methodology](docs/methodology.md) and [application benchmarks](docs/benchmark.md).

## Limitations, attribution and responsible use

YOLOv8 and Faster R-CNN ran but returned no above-threshold boxes on the three demos. A returned string is a prediction, not a verified vehicle identity. Docker is optional and untested; this release did not retrain models or evaluate the external dataset.

Thanks to [UFPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/), [PARSeq](https://github.com/baudm/parseq), Ultralytics and the PyTorch/TorchVision maintainers. Respect the [dataset agreement](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/license-agreement/) and upstream licenses. PARSeq source carries Apache-2.0 and third-party notices; PyTorch/TorchVision use BSD-style licenses; Ultralytics has AGPL-3.0 or commercial licensing. Source licenses do not establish redistribution rights for these trained checkpoints. No permission to redistribute weights is asserted here.

Use only authorized images, keep the service on localhost, and review results before acting on them. For changes, see [Contributing](CONTRIBUTING.md).
