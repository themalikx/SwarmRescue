"""Load aerial person-detection datasets (e.g. HERIDAL) from disk.

Supported annotation formats, found next to each image or in a sibling
`labels/` / `annotations/` folder with the same file stem:
* Pascal VOC XML (HERIDAL's format; objects named e.g. "human" or "person")
* YOLO txt ("class cx cy w h", normalised)

HERIDAL is not redistributed here. Download it from the authors' site and put it
under data/heridal/ (see data/README.md).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PERSON_NAMES = {"human", "person", "people", "pedestrian", "man", "woman"}


@dataclass
class Sample:
    image_path: Path
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)   # x0, y0, x1, y1 (pixels)

    def load(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")


def _voc(path: Path) -> list[tuple[float, float, float, float]]:
    out = []
    for obj in ET.parse(path).getroot().iter("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name and name not in PERSON_NAMES:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        out.append(tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def _yolo(path: Path, width: int, height: int, person_class: int) -> list[tuple[float, float, float, float]]:
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != person_class:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        out.append(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return out


def _find_label(img: Path, suffix: str) -> Path | None:
    for folder in (img.parent, img.parent / "labels", img.parent.parent / "labels",
                   img.parent / "annotations", img.parent.parent / "annotations"):
        p = folder / (img.stem + suffix)
        if p.exists():
            return p
    return None


def load_dataset(root: str | Path, limit: int | None = None, person_class: int = 0,
                 require_labels: bool = True) -> list[Sample]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found - see data/README.md for how to get the dataset")
    samples: list[Sample] = []
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        xml = _find_label(img, ".xml")
        txt = _find_label(img, ".txt")
        if xml:
            boxes = _voc(xml)
        elif txt:
            with Image.open(img) as im:
                boxes = _yolo(txt, im.width, im.height, person_class)
        elif require_labels:
            continue
        else:
            boxes = []
        samples.append(Sample(img, boxes))
        if limit and len(samples) >= limit:
            break
    return samples
