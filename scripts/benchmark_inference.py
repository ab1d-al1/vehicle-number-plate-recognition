from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.inference.detectors import TorchVisionDetector, YOLODetector


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def main() -> None:
    image_paths = sorted((ROOT / "examples" / "demo").glob("*.png"))
    rows = []
    for name, cls, checkpoint, kind in [
        ("yolov8", YOLODetector, ROOT / "weights/detectors/yolov8_best.pt", None),
        ("fasterrcnn", TorchVisionDetector, ROOT / "weights/detectors/fasterrcnn_plate_best.pth", "fasterrcnn"),
        ("ssd300", TorchVisionDetector, ROOT / "weights/detectors/ssd300_plate_best.pth", "ssd300"),
    ]:
        detector = cls(checkpoint, "cpu") if kind is None else cls(checkpoint, "cpu", kind)
        before = rss_mb()
        started = time.perf_counter(); detector.ensure_loaded(); load_ms = (time.perf_counter() - started) * 1000
        after_load = rss_mb()
        cold = []; warm = []
        for path in image_paths:
            image = Image.open(path).convert("RGB")
            started = time.perf_counter(); detector.predict(image, 0.25 if name == "yolov8" else 0.5); cold.append((time.perf_counter() - started) * 1000)
            samples = []
            for _ in range(3):
                started = time.perf_counter(); detector.predict(image, 0.25 if name == "yolov8" else 0.5); samples.append((time.perf_counter() - started) * 1000)
            warm.extend(samples)
        rows.append({
            "detector": name, "images": len(image_paths), "cold_mean_ms": sum(cold) / len(cold),
            "warm_mean_ms": sum(warm) / len(warm), "warm_runs": len(warm),
            "model_load_ms": load_ms, "rss_before_mb": before, "rss_after_load_mb": after_load,
            "rss_delta_mb": after_load - before,
        })
        del detector
    print(json.dumps({"python": sys.version, "torch": __import__("torch").__version__, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
