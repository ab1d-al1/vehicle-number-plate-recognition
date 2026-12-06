from pydantic import BaseModel, Field
from typing import Optional

class DetectionResponse(BaseModel):
    box: list[float]
    detection_confidence: float
    label: str
    text: Optional[str] = None
    ocr_confidence: Optional[float] = None
    crop_base64: Optional[str] = None

class PredictionResponse(BaseModel):
    detector: str
    device: str
    image_width: int
    image_height: int
    plate_count: int
    detections: list[DetectionResponse]
    detection_ms: float
    ocr_ms: float
    total_ms: float
    warnings: list[str] = Field(default_factory=list)
