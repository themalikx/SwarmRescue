"""Person detectors behind one interface.

* SimulatedDetector - a calibrated sensor model used until real images exist.
  Detection probability falls when the person is small in pixels, when trees
  cover them, and when the frame was compressed for streaming.
* YoloDetector - real tiled YOLO inference with ultralytics (optional install).

Both return Detection objects in the coordinates of the rendered frame.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .camera import Camera
from .synthetic import RENDER_W, Box, Frame
from .tiling import make_tiles, nms


@dataclass
class Detection:
    box: Box
    score: float
    truth: int | None = None      # index into frame.people, None for a false alarm (evaluation only)


class Detector(Protocol):
    name: str
    def detect(self, frame: Frame) -> list[Detection]: ...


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


class YoloDetector:
    """Real tiled YOLO (ultralytics). Install with: pip install -r requirements-yolo.txt"""

    def __init__(self, weights: str = "yolo11n.pt", tile: int = 640, overlap: float = 0.2,
                 threshold: float = 0.25, device: str | None = None):
        from ultralytics import YOLO   # imported lazily: optional dependency
        self.model = YOLO(weights)
        self.tile, self.overlap, self.threshold, self.device = tile, overlap, threshold, device
        self.name = f"yolo:{weights}:tiled{tile}"

    def detect(self, frame: Frame) -> list[Detection]:
        img = np.asarray(frame.image.convert("RGB"))
        h, w = img.shape[:2]
        boxes, scores = [], []
        for t in make_tiles(w, h, self.tile, self.overlap):
            res = self.model.predict(img[t.y0:t.y1, t.x0:t.x1], classes=[0], conf=self.threshold,
                                     verbose=False, device=self.device)[0]
            for (x0, y0, x1, y1), s in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                boxes.append([x0 + t.x0, y0 + t.y0, x1 + t.x0, y1 + t.y0])
                scores.append(s)
        if not boxes:
            return []
        b, s = np.array(boxes), np.array(scores)
        return [Detection(Box(*b[i]), float(s[i])) for i in nms(b, s)]


def make_detector(kind: str = "simulated", **kw) -> Detector:
    """kind: "simulated" (sensor model), "onnx" (exported YOLO via onnxruntime, no PyTorch: the
    HERIDAL fine-tuned model if present, else stock), "onnx-stock" (the stock COCO model),
    or "yolo" (ultralytics + PyTorch)."""
    if kind == "onnx":
        from .onnx_detector import OnnxYoloDetector
        return OnnxYoloDetector(**kw)
    if kind == "onnx-stock":
        from .onnx_detector import STOCK_MODEL, OnnxYoloDetector
        return OnnxYoloDetector(STOCK_MODEL, **kw)
    if kind == "yolo":
        return YoloDetector(**kw)
    return SimulatedDetector(**kw)


__all__ = ["Detection", "Detector", "SimulatedDetector", "YoloDetector", "make_detector", "RENDER_W"]
