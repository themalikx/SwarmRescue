"""What a drone's camera sees when it images a map cell: real HERIDAL aerial photos.

A cell with a lost person shows a window cut around one labelled person, an empty cell shows a
window with no labelled people. The choice is fixed per cell and visit, so runs are repeatable,
and a second visit to a cell gives a different photo.

capture() returns (Frame, victims): the frame's people are listed in the same order as the
victims, which lets evaluation match detections to the real person.
"""

from __future__ import annotations

import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT
from ..sim.drone import Drone
from ..sim.world import Cell, World
from .camera import Camera
from .dataset import Sample, load_dataset
from .frame import Box, Frame

# Photos never used for training: all 101 test photos when they have been downloaded, otherwise the
# 12 that come with the project (a demo set, see data/README.md).
FULL_PHOTOS = PROJECT_ROOT / "data" / "heridal" / "testImages"
SAMPLE_PHOTOS = PROJECT_ROOT / "data" / "sample_images"
DEFAULT_PHOTOS = FULL_PHOTOS if FULL_PHOTOS.exists() else SAMPLE_PHOTOS


class Scene(Protocol):
    name: str
    def capture(self, world: World, drone: Drone, cell: Cell, camera: Camera, visit: int) -> tuple[Frame, list]: ...


def _inside(b, x0, y0, x1, y1, margin: float = 0.0) -> bool:
    return b[0] >= x0 + margin and b[1] >= y0 + margin and b[2] <= x1 - margin and b[3] <= y1 - margin


def _overlaps(b, x0, y0, x1, y1) -> bool:
    return not (b[2] <= x0 or b[0] >= x1 or b[3] <= y0 or b[1] >= y1)


class DatasetScene:
    def __init__(self, root: str | Path, window: tuple[int, int] = (1280, 960), limit: int | None = None,
                 cache_images: int = 12):
        self.root = Path(root)
        samples = load_dataset(self.root, limit=limit)
        if not samples:
            raise ValueError(f"No labelled images found under {self.root}")
        self.samples: list[Sample] = samples
        self.with_people = [s for s in samples if s.boxes]
        if not self.with_people:
            raise ValueError(f"No labelled people found under {self.root}")
        self.w, self.h = window
        self.name = f"photos:{self.root.name} ({len(samples)} images)"
        self._cache: OrderedDict[Path, Image.Image] = OrderedDict()
        self._cache_size = cache_images

    def _image(self, s: Sample) -> Image.Image:
        if s.image_path in self._cache:
            self._cache.move_to_end(s.image_path)
            return self._cache[s.image_path]
        img = Image.open(s.image_path).convert("RGB")
        self._cache[s.image_path] = img
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return img

    def _rng(self, world: World, cell: Cell, visit: int) -> np.random.Generator:
        key = f"{world.seed}:{cell[0]}:{cell[1]}:{visit}".encode()
        return np.random.default_rng(zlib.crc32(key))

    def _window_with_person(self, rng: np.random.Generator):
        """A window containing exactly one labelled person, at a random spot inside it."""
        for _ in range(60):
            s = self.with_people[int(rng.integers(len(self.with_people)))]
            b = s.boxes[int(rng.integers(len(s.boxes)))]
            img = self._image(s)
            W, H = img.size
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw >= self.w * 0.8 or bh >= self.h * 0.8:
                continue
            x0 = float(np.clip(rng.uniform(b[2] - self.w + 40, b[0] - 40), 0, max(0, W - self.w)))
            y0 = float(np.clip(rng.uniform(b[3] - self.h + 40, b[1] - 40), 0, max(0, H - self.h)))
            x1, y1 = x0 + self.w, y0 + self.h
            others = [o for o in s.boxes if o is not b and _overlaps(o, x0, y0, x1, y1)]
            if others or not _inside(b, x0, y0, x1, y1):
                continue
            return img, (int(x0), int(y0)), [b]
        # fall back: accept extra people in the window (listed after the victim)
        img = self._image(s)
        x0 = int(np.clip(b[0] - self.w / 2, 0, max(0, img.width - self.w)))
        y0 = int(np.clip(b[1] - self.h / 2, 0, max(0, img.height - self.h)))
        rest = [o for o in s.boxes if o is not b and _overlaps(o, x0, y0, x0 + self.w, y0 + self.h)]
        return img, (x0, y0), [b, *rest]

    def _window_without_people(self, rng: np.random.Generator):
        for _ in range(80):
            s = self.samples[int(rng.integers(len(self.samples)))]
            img = self._image(s)
            W, H = img.size
            x0 = int(rng.integers(0, max(1, W - self.w)))
            y0 = int(rng.integers(0, max(1, H - self.h)))
            if not any(_overlaps(b, x0 - 30, y0 - 30, x0 + self.w + 30, y0 + self.h + 30) for b in s.boxes):
                return img, (x0, y0), []
        raise RuntimeError("could not find a person-free window in the dataset")

    def capture(self, world, drone, cell, camera, visit):
        victims = world.victims_in_cell(cell)
        rng = self._rng(world, cell, visit)
        img, (x0, y0), boxes = (self._window_with_person(rng) if victims else self._window_without_people(rng))
        crop = img.crop((x0, y0, x0 + self.w, y0 + self.h))
        people = [Box(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0) for b in boxes]
        return Frame(crop, people=people, decoys=[], canopy=float(world.canopy[cell])), victims[:1]


def make_scene(images: str | Path | None = None) -> Scene:
    """The photos in a dataset folder (default: HERIDAL test photos, see DEFAULT_PHOTOS)."""
    return DatasetScene(images or DEFAULT_PHOTOS)
