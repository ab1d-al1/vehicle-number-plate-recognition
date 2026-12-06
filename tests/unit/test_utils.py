from PIL import Image
import io
import pytest
from backend.inference.utils import decode_image, crop_box, normalize_plate

def image_bytes():
    b=io.BytesIO(); Image.new("RGB",(20,10),(255,255,255)).save(b,"PNG"); return b.getvalue()

def test_decode_and_crop():
    image=decode_image(image_bytes()); assert image.size==(20,10); assert crop_box(image,[2,2,10,8]).size==(8,6)
def test_invalid_image():
    with pytest.raises(ValueError): decode_image(b"not an image")
def test_normalize(): assert normalize_plate(" ab-12 cd ")=="AB12CD"
