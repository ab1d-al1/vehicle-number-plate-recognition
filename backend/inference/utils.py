import base64
import io
import re
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}

def decode_image(data: bytes, max_bytes: int = 15 * 1024 * 1024) -> Image.Image:
    if not data or len(data) > max_bytes:
        raise ValueError(f"Image must be non-empty and no larger than {max_bytes} bytes")
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded data is not a supported image") from exc
    if image.format and image.format not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported image format: {image.format}")
    if image.width < 2 or image.height < 2:
        raise ValueError("Image dimensions are too small")
    return image

def crop_box(image: Image.Image, box: list[float]) -> Image.Image:
    w, h = image.size
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid detection bounding box")
    return image.crop((x1, y1, x2, y2))

def normalize_plate(text: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())

def image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
