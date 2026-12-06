from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.inference.detectors import TorchVisionDetector, YOLODetector


def checkpoint_summary(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck
    if isinstance(ck, dict):
        for key in ("model_state", "model_state_dict", "state_dict"):
            if key in ck and isinstance(ck[key], dict):
                state = ck[key]
                break
    return {
        "type": type(ck).__name__,
        "top_level_keys": list(ck.keys())[:20] if isinstance(ck, dict) else [],
        "state_key_count": len(state) if isinstance(state, dict) else None,
        "first_state_keys": list(state.keys())[:12] if isinstance(state, dict) else [],
    }


def raw_torchvision(detector: TorchVisionDetector, image: Image.Image) -> dict:
    detector.ensure_loaded()
    from torchvision.transforms.functional import to_tensor

    with torch.inference_mode():
        output = detector.model([to_tensor(image).to(detector.device)])[0]
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    boxes = output["boxes"].detach().cpu().numpy()
    return {
        "count": int(len(scores)),
        "top": [
            {"label": int(l), "score": float(s), "box": [float(v) for v in b]}
            for l, s, b in zip(labels[:20], scores[:20], boxes[:20])
        ],
        "plate_count_ge_0": int(((labels == 1) & (scores >= 0)).sum()),
        "plate_count_ge_025": int(((labels == 1) & (scores >= 0.25)).sum()),
        "plate_count_ge_050": int(((labels == 1) & (scores >= 0.50)).sum()),
    }


def main() -> None:
    images = sorted((ROOT / "examples" / "demo").glob("*"))
    output: dict = {"torch": torch.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu", "checkpoints": {}, "images": {}}
    for path in [
        ROOT / "weights/detectors/yolov8_best.pt",
        ROOT / "weights/detectors/fasterrcnn_plate_best.pth",
        ROOT / "weights/detectors/ssd300_plate_best.pth",
    ]:
        output["checkpoints"][path.name] = checkpoint_summary(path)

    for image_path in images:
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            continue
        image_result = {"size": list(image.size), "detectors": {}}
        for name, detector in [
            ("fasterrcnn", TorchVisionDetector(ROOT / "weights/detectors/fasterrcnn_plate_best.pth", "cpu", "fasterrcnn")),
            ("ssd300", TorchVisionDetector(ROOT / "weights/detectors/ssd300_plate_best.pth", "cpu", "ssd300")),
        ]:
            started = time.perf_counter()
            try:
                raw = raw_torchvision(detector, image)
                raw["load_plus_inference_ms"] = (time.perf_counter() - started) * 1000
                image_result["detectors"][name] = raw
            except Exception as exc:
                image_result["detectors"][name] = {"error": repr(exc)}
        yolo = YOLODetector(ROOT / "weights/detectors/yolov8_best.pt", "cpu")
        try:
            yolo.ensure_loaded()
            rgb = np.asarray(image)
            bgr = rgb[:, :, ::-1].copy()
            result = yolo.model.predict(source=bgr, imgsz=640, conf=0.0, iou=0.5, device="cpu", verbose=False)[0]
            image_result["detectors"]["yolov8"] = {
                "top": [
                    {"class": int(c), "score": float(s), "box": [float(v) for v in b]}
                    for b, s, c in zip(result.boxes.xyxy[:20], result.boxes.conf[:20], result.boxes.cls[:20])
                ],
                "count": int(len(result.boxes)),
            }
        except Exception as exc:
            image_result["detectors"]["yolov8"] = {"error": repr(exc)}
        output["images"][image_path.name] = image_result

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
