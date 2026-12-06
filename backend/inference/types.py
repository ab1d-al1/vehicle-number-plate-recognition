from dataclasses import dataclass, field
from typing import Any

@dataclass
class Detection:
    box: list[float]
    detection_confidence: float
    label: str = "license_plate"
    text: str | None = None
    ocr_confidence: float | None = None
    crop_base64: str | None = None

@dataclass
class Prediction:
    detector: str
    device: str
    image_width: int
    image_height: int
    detections: list[Detection] = field(default_factory=list)
    detection_ms: float = 0.0
    ocr_ms: float = 0.0
    total_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def plate_count(self) -> int:
        return len(self.detections)
