"""The onboard person detector: YOLO11n fine-tuned on HERIDAL aerial photos, run in tiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .frame import Box, Frame


@dataclass
class Detection:
    box: Box
    score: float
    truth: int | None = None      # index into frame.people, None for a false alarm (evaluation only)


class Detector(Protocol):
    name: str
    def detect(self, frame: Frame) -> list[Detection]: ...


def make_detector() -> Detector:
    from .onnx_detector import OnnxYoloDetector
    return OnnxYoloDetector()
