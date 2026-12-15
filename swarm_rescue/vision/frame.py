"""A camera frame and the boxes in it."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image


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
    people: list[Box] = field(default_factory=list)     # labelled people (for scoring only)
    decoys: list[Box] = field(default_factory=list)
    canopy: float = 0.0
