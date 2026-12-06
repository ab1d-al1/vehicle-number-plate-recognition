"""Evaluate the local detector checkpoints and replacement PARSeq on UFPR-ALPR.

The dataset is intentionally not downloaded by this script.  Point
``--dataset-dir`` at a local copy of the prepared UFPR test data.  The
preferred layout is either::

    DATASET/yolo_dataset/images/test/*.png
    DATASET/yolo_dataset/labels/test/*.txt

or::

    DATASET/images/test/*.png
    DATASET/labels/test/*.txt

The image split must have YOLO ground-truth boxes for detector metrics.  The
original UFPR annotation tree (``training``, ``validation``, ``testing``)
may be anywhere below DATASET and is indexed by image stem for ``plate:`` OCR
text annotations.  Missing matches are reported and never counted as correct.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DETECTORS = ("yolov8", "fasterrcnn", "ssd300")


@dataclass
class Sample:
    image: Path
    boxes: list[list[float]]
    text: str | None


def normalize_plate(value: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def annotation_texts(dataset_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in dataset_dir.rglob("*.txt"):
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip().lower().startswith("plate:"):
                    result.setdefault(path.stem, line.split(":", 1)[1].strip().upper())
                    break
        except OSError:
            continue
    return result


def locate_split(dataset_dir: Path, split: str) -> tuple[Path, Path]:
    names = [split]
    if split == "test":
        names += ["testing"]
    image_candidates = []
    for base in (dataset_dir, dataset_dir / "yolo_dataset"):
        for name in names:
            image_candidates += [(base / "images" / name, base / "labels" / name)]
    for image_dir, label_dir in image_candidates:
        if image_dir.is_dir():
            return image_dir, label_dir
    searched = ", ".join(str(x[0]) for x in image_candidates)
    raise FileNotFoundError(f"No image split found. Searched: {searched}")


def read_yolo_boxes(label_path: Path, width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            cls, xc, yc, bw, bh = map(float, fields[:5])
        except ValueError:
            continue
        # The original evaluation notebook uses class 0 in YOLO labels.
        if int(cls) != 0:
            continue
        box = [max(0.0, (xc - bw / 2) * width), max(0.0, (yc - bh / 2) * height),
               min(float(width), (xc + bw / 2) * width), min(float(height), (yc + bh / 2) * height)]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def samples(dataset_dir: Path, split: str, limit: int | None) -> list[Sample]:
    image_dir, label_dir = locate_split(dataset_dir, split)
    texts = annotation_texts(dataset_dir)
    paths = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if limit is not None:
        paths = paths[:limit]
    result = []
    for path in paths:
        with Image.open(path) as opened:
            width, height = opened.size
        label_path = label_dir / f"{path.stem}.txt"
        result.append(Sample(path, read_yolo_boxes(label_path, width, height), texts.get(path.stem)))
    return result


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def match_counts(predictions: list[dict[str, Any]], truth: list[list[float]]) -> tuple[int, int, int]:
    used: set[int] = set()
    tp = fp = 0
    for prediction in sorted(predictions, key=lambda item: item["score"], reverse=True):
        overlaps = [(iou(prediction["box"], target), index) for index, target in enumerate(truth) if index not in used]
        if overlaps and max(overlaps)[0] >= 0.5:
            used.add(max(overlaps)[1])
            tp += 1
        else:
            fp += 1
    return tp, fp, len(truth) - len(used)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Local UFPR-ALPR or prepared yolo_dataset directory")
    parser.add_argument("--split", default="test", choices=("test", "validation", "val"))
    parser.add_argument("--limit", type=int, default=None, help="Optional deterministic prefix limit for a smoke run")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ufpr_evaluation")
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
    args = parser.parse_args()

    from backend.inference.ocr import ParseqOCR
    from backend.inference.registry import ModelRegistry

    items = samples(args.dataset_dir.resolve(), args.split, args.limit)
    if not items:
        raise RuntimeError("The selected split contains no supported images")
    if not any(item.boxes for item in items):
        raise RuntimeError("No YOLO ground-truth boxes matched the selected images; refusing to report detection accuracy")

    registry = ModelRegistry(ROOT)
    output_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"dataset_dir": str(args.dataset_dir.resolve()), "split": args.split, "images": len(items), "iou_threshold": 0.5, "models": {}}
    for detector_name in args.detectors:
        detector = registry.get(detector_name, "cpu")
        tp = fp = fn = 0
        for item in items:
            with Image.open(item.image).convert("RGB") as image:
                started = time.perf_counter()
                predictions = detector.predict(image, registry.models[detector_name]["confidence_threshold"])
                elapsed = (time.perf_counter() - started) * 1000
                a, b, c = match_counts(predictions, item.boxes)
                tp, fp, fn = tp + a, fp + b, fn + c
                best = max(predictions, key=lambda row: row["score"], default=None)
                output_rows.append({"image": str(item.image), "detector": detector_name, "ground_truth_plate": item.text,
                                    "prediction_count": len(predictions), "best_box": best["box"] if best else None,
                                    "best_detection_confidence": best["score"] if best else None, "inference_ms": elapsed})
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        summary["models"][detector_name] = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
                                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

    # OCR-only evaluation uses ground-truth crops and the replacement checkpoint.
    ocr = ParseqOCR(ROOT / registry.models["parseq"]["checkpoint"], "cpu")
    ocr_rows = []
    for item in items:
        if not item.text or not item.boxes:
            continue
        with Image.open(item.image).convert("RGB") as image:
            for index, box in enumerate(item.boxes):
                x1, y1, x2, y2 = map(int, box)
                crop = image.crop((x1, y1, x2, y2))
                predicted, _ = ocr.recognize(crop)
                actual = normalize_plate(item.text)
                ocr_rows.append({"image": str(item.image), "box_index": index, "actual": actual,
                                 "predicted": normalize_plate(predicted), "exact_match": normalize_plate(predicted) == actual})
    summary["ocr_replacement_parseq"] = {"checkpoint": str(ROOT / registry.models["parseq"]["checkpoint"]),
                                         "annotated_crops": len(ocr_rows),
                                         "exact_matches": sum(row["exact_match"] for row in ocr_rows),
                                         "exact_match_accuracy": (sum(row["exact_match"] for row in ocr_rows) / len(ocr_rows)) if ocr_rows else None}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "detector_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_rows[0].keys()); writer.writeheader(); writer.writerows(output_rows)
    with (args.output_dir / "parseq_ground_truth_crops.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["image", "box_index", "actual", "predicted", "exact_match"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(ocr_rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
