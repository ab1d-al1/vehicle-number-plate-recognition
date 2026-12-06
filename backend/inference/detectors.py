from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

class Detector(ABC):
    name: str
    def __init__(self, checkpoint: Path, device: str):
        self.checkpoint, self.device = checkpoint, device
        self.model: Any = None

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def predict(self, image: Any, threshold: float) -> list[dict[str, Any]]: ...

    def ensure_loaded(self) -> None:
        if self.model is None:
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")
            self.load()

class YOLODetector(Detector):
    name = "yolov8"
    def load(self) -> None:
        from ultralytics import YOLO
        self.model = YOLO(str(self.checkpoint))

    def predict(self, image: Any, threshold: float) -> list[dict[str, Any]]:
        self.ensure_loaded()
        # The research notebooks pass cv2.imread() arrays to Ultralytics.
        # Ultralytics treats ndarray sources as BGR and converts them during
        # preprocessing.  The API stores images as RGB PIL objects, so convert
        # back to BGR at this boundary to preserve the trained model contract.
        rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
        bgr = rgb[:, :, ::-1].copy() if rgb.ndim == 3 and rgb.shape[2] == 3 else rgb
        result = self.model.predict(source=bgr, imgsz=640, conf=threshold, iou=0.5,
                                    device=0 if self.device == "cuda" else "cpu", verbose=False)[0]
        if result.boxes is None: return []
        output = []
        for box, score, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
            if int(cls.item()) == 0:
                output.append({"box": box.detach().cpu().tolist(), "score": float(score.item())})
        return output

class TorchVisionDetector(Detector):
    def __init__(self, checkpoint: Path, device: str, kind: str):
        super().__init__(checkpoint, device); self.kind = kind

    def load(self) -> None:
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, ssd300_vgg16
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        if self.kind == "fasterrcnn":
            self.model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
            n = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = FastRCNNPredictor(n, 2)
        else:
            # The notebook trained with ImageNet VGG16 features. The local
            # checkpoint contains those learned feature weights, so keep the
            # constructor offline-safe and avoid a redundant 528 MB download.
            self.model = ssd300_vgg16(
                weights=None,
                weights_backbone=None,
                num_classes=2,
            )
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def predict(self, image: Any, threshold: float) -> list[dict[str, Any]]:
        self.ensure_loaded()
        import torch
        from torchvision.transforms.functional import to_tensor
        output = self.model([to_tensor(image).to(self.device)])[0]
        results = []
        for box, score, label in zip(output["boxes"], output["scores"], output["labels"]):
            if int(label.item()) == 1 and float(score.item()) >= threshold:
                results.append({"box": box.detach().cpu().tolist(), "score": float(score.item())})
        return results
