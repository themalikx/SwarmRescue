"""Cut a high-quality crop (with surrounding context) around a detection."""

from __future__ import annotations

import io

from PIL import Image

from .synthetic import Box


def crop_with_context(image: Image.Image, box: Box, context: float = 2.5, min_side: int = 96) -> Image.Image:
    cx, cy = box.center
    side = max(min_side, int(max(box.x1 - box.x0, box.y1 - box.y0) * context))
    x0 = int(max(0, min(image.width - side, cx - side / 2)))
    y0 = int(max(0, min(image.height - side, cy - side / 2)))
    return image.crop((x0, y0, x0 + side, y0 + side))


def jpeg_bytes(image: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def compress_like_stream(image: Image.Image, width: int = 640, quality: int = 25) -> tuple[Image.Image, int]:
    """Downscale and heavily JPEG-compress a frame, as a live video stream would.
    Returns the degraded frame (at original size) and its size in bytes."""
    small = image.resize((width, int(image.height * width / image.width)), Image.BILINEAR)
    data = jpeg_bytes(small, quality)
    degraded = Image.open(io.BytesIO(data)).resize(image.size, Image.BILINEAR)
    return degraded, len(data)
