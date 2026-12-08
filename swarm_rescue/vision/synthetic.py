"""Placeholder aerial images (until a real dataset such as HERIDAL is added).

Draws a forest-floor texture, tree crowns, a few decoys (rocks, logs) and any
people in the cell, and returns the ground-truth boxes. Images are small
(800 x 600) to keep the simulator fast; the detectors use the Camera model for
realistic pixel sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RENDER_W, RENDER_H = 800, 600


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = "person"

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


@dataclass
class Frame:
    image: Image.Image
    people: list[Box] = field(default_factory=list)
    decoys: list[Box] = field(default_factory=list)
    canopy: float = 0.0


def render_cell(seed: int, canopy: float, people_xy: list[tuple[float, float]],
                person_px: float = 10.0, trail: bool = False, stream: bool = False) -> Frame:
    """people_xy are positions inside the image as fractions (0..1, 0..1)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (RENDER_H // 8, RENDER_W // 8, 3))
    ground = np.array([62, 78, 44]) + base * np.array([10, 12, 8])
    img = Image.fromarray(np.clip(ground, 0, 255).astype(np.uint8)).resize((RENDER_W, RENDER_H), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    if trail:
        y = rng.uniform(0.2, 0.8) * RENDER_H
        d.line([(0, y), (RENDER_W, y + rng.uniform(-80, 80))], fill=(140, 120, 90), width=14)
    if stream:
        x = rng.uniform(0.2, 0.8) * RENDER_W
        d.line([(x, 0), (x + rng.uniform(-100, 100), RENDER_H)], fill=(60, 90, 120), width=18)

    frame = Frame(img, canopy=canopy)
    s = max(3.0, person_px)
    for fx, fy in people_xy:
        cx, cy = fx * RENDER_W, fy * RENDER_H
        color = tuple(int(v) for v in rng.choice([[200, 40, 40], [230, 150, 30], [40, 60, 160], [220, 220, 210]]))
        d.ellipse([cx - s * 0.6, cy - s, cx + s * 0.6, cy + s], fill=color)          # body seen from above
        d.ellipse([cx - s * 0.3, cy - s * 1.3, cx + s * 0.3, cy - s * 0.7], fill=(225, 190, 160))   # head
        frame.people.append(Box(cx - s * 0.7, cy - s * 1.4, cx + s * 0.7, cy + s * 1.1))
    for _ in range(int(rng.integers(1, 5))):                                          # rocks and logs
        cx, cy = rng.uniform(20, RENDER_W - 20), rng.uniform(20, RENDER_H - 20)
        w = rng.uniform(s * 0.8, s * 2.5)
        d.ellipse([cx - w, cy - w * 0.5, cx + w, cy + w * 0.5], fill=(118, 112, 104))
        frame.decoys.append(Box(cx - w, cy - w * 0.5, cx + w, cy + w * 0.5, "decoy"))

    crowns = int(canopy * 160)                                                        # trees drawn last: they hide people
    for _ in range(crowns):
        cx, cy, r = rng.uniform(0, RENDER_W), rng.uniform(0, RENDER_H), rng.uniform(18, 46)
        g = int(rng.integers(55, 95))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, g, 30))
    frame.image = img.filter(ImageFilter.GaussianBlur(0.6))
    return frame
