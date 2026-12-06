from __future__ import annotations
import time
from pathlib import Path
from .registry import ModelRegistry
from .types import Detection, Prediction
from .utils import crop_box, image_to_data_url

class InferenceEngine:
    def __init__(self, root: Path | None = None):
        self.root=Path(root or Path(__file__).resolve().parents[2])
        self.registry=ModelRegistry(self.root)

    def predict(self, image, detector: str="yolov8", device: str="cpu", threshold: float | None=None) -> Prediction:
        if detector not in ("yolov8","fasterrcnn","ssd300"): raise ValueError("detector must be yolov8, fasterrcnn, or ssd300")
        device = "cuda" if device == "cuda" else "cpu"
        if device == "cuda":
            import torch
            if not torch.cuda.is_available(): device = "cpu"
        config=self.registry.models[detector]
        threshold=float(threshold if threshold is not None else config["confidence_threshold"])
        model=self.registry.get(detector,device)
        started=time.perf_counter(); raw=model.predict(image,threshold); detection_ms=(time.perf_counter()-started)*1000
        detections=[]; ocr_ms=0.0
        ocr=None
        try:
            ocr=self.registry.get("parseq",device)
        except Exception as exc:
            ocr = None
            warnings = [f"PARSeq unavailable: {exc}"]
        else:
            warnings = []
        for item in raw:
            d=Detection(box=[float(x) for x in item["box"]], detection_confidence=float(item["score"]))
            crop=crop_box(image,d.box)
            d.crop_base64=image_to_data_url(crop)
            if ocr is not None:
                try:
                    t=time.perf_counter(); d.text,d.ocr_confidence=ocr.recognize(crop); ocr_ms+=(time.perf_counter()-t)*1000
                except Exception as exc:
                    d.text=None
                    warnings.append(f"PARSeq recognition failed: {exc}")
            detections.append(d)
        return Prediction(detector=detector,device=device,image_width=image.width,image_height=image.height,detections=detections,
                          detection_ms=detection_ms,ocr_ms=ocr_ms,total_ms=(time.perf_counter()-started)*1000,
                          warnings=warnings)
