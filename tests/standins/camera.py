"""Drawn images and a calibrated sensor model in place of the HERIDAL photos and YOLO (tests only)."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from swarm_rescue.vision.camera import Camera
from swarm_rescue.vision.detector import Detection
from swarm_rescue.vision.frame import Box, Frame

RENDER_W, RENDER_H = 800, 600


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


def capture(world, drone, cell, camera: Camera, visit: int = 1) -> tuple[Frame, list]:
    """Render what the camera sees over `cell`, with people placed where victims are.
    Each visit gives a new frame (other angle, light and moment), so a second look is a new chance."""
    cx, cy = world.cell_center(cell)
    swath = camera.swath_m(drone.altitude)
    victims = world.victims_in_cell(cell)
    xy = [(0.5 + (v.x - cx) / swath, 0.5 + (v.y - cy) / (swath * 0.75)) for v in victims]
    r, c = cell
    frame = render_cell(seed=world.seed * 100003 + r * 1000 + c + 7919 * (visit - 1), canopy=float(world.canopy[cell]),
                        people_xy=xy, person_px=6 + 4 * (60 / drone.altitude),
                        trail=bool(world.trails[cell]), stream=bool(world.streams[cell]))
    return frame, victims


class DrawnScene:
    name = "drawn test images"

    def capture(self, world, drone, cell, camera, visit):
        return capture(world, drone, cell, camera, visit)


def _logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class SimulatedDetector:
    """Sensor model. `input_width_px` is the width the model sees the person at:
    the full camera width when tiling, or e.g. 640 when the frame is resized."""
    name: str = "simulated-yolo-nano-tiled"
    camera: Camera = Camera()
    altitude_m: float = 60.0
    input_width_px: int | None = None     # None = full resolution (tiled)
    compression_penalty: float = 0.0      # 0 for raw frames; >0 for streamed video
    model_strength: float = 0.0           # bigger model: shifts the curve (e.g. +0.8)
    false_alarm_rate: float = 0.12        # expected false detections per frame
    threshold: float = 0.25
    seed: int = 0

    def p_detect(self, canopy: float) -> float:
        px = self.camera.person_px(self.altitude_m, self.input_width_px)
        # Assumed curve (replace with measured recall once real images exist): about 97% for a
        # person in the open, about 35% under full canopy, falling steeply below ~10 px. The pixel
        # benefit levels off at ~20 px: flying lower adds pixels but does not remove tree cover.
        x = (min(0.25 * (px - 12), 2.0) + self.model_strength - 4.5 * canopy
             - 2.5 * self.compression_penalty + 1.5)
        return _logistic(x)

    def detect(self, frame: Frame) -> list[Detection]:
        # stable per-frame seed (Python's hash() changes between runs, crc32 does not)
        rng = np.random.default_rng(self.seed + zlib.crc32(frame.image.tobytes()[::97]))
        out: list[Detection] = []
        p = self.p_detect(frame.canopy)
        for i, b in enumerate(frame.people):
            if rng.random() < p:
                out.append(Detection(b, float(np.clip(rng.normal(0.35 + 0.55 * p, 0.12), 0.05, 0.99)), i))
        fa = self.false_alarm_rate * (1 + self.compression_penalty)
        for _ in range(rng.poisson(fa)):
            src = frame.decoys[rng.integers(len(frame.decoys))] if frame.decoys else Box(10, 10, 30, 30, "noise")
            out.append(Detection(src, float(np.clip(rng.normal(0.35, 0.12), 0.05, 0.9)), None))
        return [d for d in out if d.score >= self.threshold]
