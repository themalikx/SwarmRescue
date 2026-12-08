"""Tiled (sliced) inference helpers: cut an image into overlapping tiles and
merge the boxes found in each tile back into full-image coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int


def make_tiles(width: int, height: int, tile: int = 640, overlap: float = 0.2) -> list[Tile]:
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(1, width - tile) + 1, step)) or [0]
    ys = list(range(0, max(1, height - tile) + 1, step)) or [0]
    if xs[-1] + tile < width:
        xs.append(width - tile)
    if ys[-1] + tile < height:
        ys.append(height - tile)
    return [Tile(x, y, min(x + tile, width), min(y + tile, height)) for y in ys for x in xs]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.4) -> list[int]:
    """Non-maximum suppression: drop boxes that duplicate a higher-scoring one (tile overlaps)."""
    keep: list[int] = []
    for i in np.argsort(scores)[::-1]:
        if all(iou(boxes[i], boxes[k]) < thr for k in keep):
            keep.append(int(i))
    return keep
