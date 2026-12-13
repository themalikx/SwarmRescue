"""A map picture of the search area, stitched from OpenStreetMap tiles (cached on disk).

Tiles (c) OpenStreetMap contributors, ODbL. The map must show that credit.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from . import net
from .frame import GeoFrame

TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ATTRIBUTION = "Map (c) OpenStreetMap contributors"
EARTH_M = 40_075_016.7


def _tile_xy(lat: float, lon: float, z: int) -> tuple[float, float]:
    """Fractional tile coordinates (Web Mercator)."""
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def pick_zoom(lat: float, extent_m: float, tiles_across: float = 5.0) -> int:
    tile_m = EARTH_M * math.cos(math.radians(lat))
    return int(min(17, max(10, round(math.log2(tile_m * tiles_across / extent_m)))))


def _tile(z: int, x: int, y: int) -> Image.Image:
    url = TILE_URL.format(z=z, x=x, y=y)
    body = net.cached_bytes("tiles", f"{z}/{x}/{y}", ".png", lambda: net.get(url, min_gap_s=0.1).content)
    return Image.open(io.BytesIO(body)).convert("RGB")


def basemap(frame: GeoFrame, extent_m: float, px: int = 900) -> np.ndarray:
    """RGB image (px x px) of the grid square, north up. Raises on network errors."""
    south, west, north, east = frame.bbox(extent_m)
    z = pick_zoom((south + north) / 2, extent_m)
    x0, y0 = _tile_xy(north, west, z)
    x1, y1 = _tile_xy(south, east, z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 64:
        raise ValueError("area too large for the tile budget")
    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            canvas.paste(_tile(z, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    box = tuple(round(v) for v in ((x0 - tx0) * 256, (y0 - ty0) * 256, (x1 - tx0) * 256, (y1 - ty0) * 256))
    return np.asarray(canvas.crop(box).resize((px, px), Image.LANCZOS))
