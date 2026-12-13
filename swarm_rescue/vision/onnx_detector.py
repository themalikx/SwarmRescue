"""Run an exported YOLO model (ONNX) with onnxruntime: no PyTorch needed.

This is how the detector would run on a small onboard computer. Export once
on any machine with ultralytics installed:
    yolo export model=yolo11n.pt format=onnx imgsz=640 opset=12
and put the .onnx file in models/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .synthetic import Box, Frame

from .tiling import make_tiles, nms

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
STOCK_MODEL = MODELS_DIR / "yolo11n.onnx"                 # COCO weights, as released
FINETUNED_MODEL = MODELS_DIR / "heridal_yolo11n.onnx"     # scripts/train_yolo.py, trained on HERIDAL tiles


def default_model() -> Path:
    """The fine-tuned model when it has been trained, else the stock one (models are not in git)."""
    return FINETUNED_MODEL if FINETUNED_MODEL.exists() else STOCK_MODEL


def letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size (grey 114), as YOLO expects."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out, r, (left, top)


class OnnxYoloDetector:
    """YOLO (v8/11 ONNX export, output 1 x (4+classes) x N) on full frames or tiles."""

    def __init__(self, model_path: str | Path | None = None, threshold: float = 0.25,
                 tile: int | None = 640, overlap: float = 0.2, person_class: int = 0, input_size: int = 640):
        import onnxruntime as ort
        model_path = model_path or default_model()
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.threshold, self.tile, self.overlap = threshold, tile, overlap
        self.person_class, self.size = person_class, input_size
        self.name = f"onnx:{Path(model_path).name}:" + (f"tiled{tile}" if tile else "resized")

    def _infer(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lb, r, (left, top) = letterbox(img, self.size)
        x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0][0]          # (4+C, N)
        scores = out[4 + self.person_class]
        keep = scores >= self.threshold
        if not keep.any():
            return np.zeros((0, 4)), np.zeros(0)
        cx, cy, w, h = out[:4, keep]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
        return boxes, scores[keep]

    def detect_array(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Person boxes (x0, y0, x1, y1) and scores for an RGB image array."""
        h, w = img.shape[:2]
        if self.tile and max(h, w) > self.tile:
            parts_b, parts_s = [], []
            for t in make_tiles(w, h, self.tile, self.overlap):
                b, s = self._infer(img[t.y0:t.y1, t.x0:t.x1])
                if len(b):
                    b[:, [0, 2]] += t.x0
                    b[:, [1, 3]] += t.y0
                    parts_b.append(b)
                    parts_s.append(s)
            if not parts_b:
                return np.zeros((0, 4)), np.zeros(0)
            boxes, scores = np.concatenate(parts_b), np.concatenate(parts_s)
        else:
            boxes, scores = self._infer(img)
        if not len(boxes):
            return boxes, scores
        keep = nms(boxes, scores, 0.45)
        return boxes[keep], scores[keep]

    def detect(self, frame: Frame):
        from .detector import Detection
        boxes, scores = self.detect_array(np.asarray(frame.image.convert("RGB")))
        out = []
        for b, s in zip(boxes, scores):
            box = Box(*map(float, b))
            truth = None
            for i, p in enumerate(frame.people):        # ground truth for evaluation only
                if _iou(b, (p.x0, p.y0, p.x1, p.y1)) > 0.1:
                    truth = i
                    break
            out.append(Detection(box, float(s), truth))
        return out


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
