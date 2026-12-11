"""Cut HERIDAL training photos into 640 px tiles with YOLO labels, for fine-tuning.

The detector runs tiled at full resolution (see swarm_rescue/vision/tiling.py), so it is
trained on the same tiles: people stay about as many pixels wide as they are at run time.

* Uses only data/heridal/trainImages. About 10% of those photos (chosen by photo, not by tile,
  so no photo is in both) become the validation set. testImages is left untouched for the
  final evaluation.
* Keeps every tile that contains a person, plus a random sample of empty tiles so the model
  also learns what "nobody here" looks like.
* A box is kept in a tile if at least half of it lies inside; it is clipped to the tile.

Writes data/heridal_yolo/{images,labels}/{train,val}/ and data/heridal_yolo/data.yaml.

    python scripts/make_heridal_tiles.py
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarm_rescue.vision.dataset import load_dataset   # noqa: E402
from swarm_rescue.vision.tiling import make_tiles        # noqa: E402


def tile_boxes(boxes, t, min_inside: float = 0.5):
    """Boxes (pixels, full image) that fall in tile t, as YOLO lines in tile coordinates."""
    tw, th = t.x1 - t.x0, t.y1 - t.y0
    lines = []
    for x0, y0, x1, y1 in boxes:
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        cx0, cy0, cx1, cy1 = max(x0, t.x0), max(y0, t.y0), min(x1, t.x1), min(y1, t.y1)
        if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) / area < min_inside:
            continue
        cx0, cy0, cx1, cy1 = cx0 - t.x0, cy0 - t.y0, cx1 - t.x0, cy1 - t.y0
        lines.append(f"0 {(cx0 + cx1) / 2 / tw:.6f} {(cy0 + cy1) / 2 / th:.6f} "
                     f"{(cx1 - cx0) / tw:.6f} {(cy1 - cy0) / th:.6f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=ROOT / "data" / "heridal" / "trainImages")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "heridal_yolo")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--empty-ratio", type=float, default=0.5,
                    help="empty tiles kept per tile with a person")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    samples = load_dataset(args.images)
    rng.shuffle(samples)
    n_val = int(len(samples) * args.val_fraction)
    splits = {"val": samples[:n_val], "train": samples[n_val:]}

    for split in splits:
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, items in splits.items():
        pos = neg = people = 0
        empty: list[tuple] = []          # (sample index, tile) kept for sampling later
        for i, s in enumerate(items):
            img = s.load()
            w, h = img.size
            for j, t in enumerate(make_tiles(w, h, args.tile, args.overlap)):
                lines = tile_boxes(s.boxes, t)
                if not lines:
                    empty.append((i, j))
                    continue
                name = f"{s.image_path.stem}_{j:02d}"
                img.crop((t.x0, t.y0, t.x1, t.y1)).save(args.out / "images" / split / f"{name}.jpg", quality=95)
                (args.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
                pos += 1
                people += len(lines)
            if (i + 1) % 100 == 0:
                print(f"{split}: {i + 1}/{len(items)} photos, {pos} tiles with people")

        keep = rng.sample(empty, min(len(empty), int(pos * args.empty_ratio)))
        by_image: dict[int, list[int]] = {}
        for i, j in keep:
            by_image.setdefault(i, []).append(j)
        for i, js in by_image.items():
            s = items[i]
            img = s.load()
            tiles = make_tiles(*img.size, args.tile, args.overlap)
            for j in js:
                t = tiles[j]
                name = f"{s.image_path.stem}_{j:02d}"
                img.crop((t.x0, t.y0, t.x1, t.y1)).save(args.out / "images" / split / f"{name}.jpg", quality=95)
                (args.out / "labels" / split / f"{name}.txt").write_text("")
                neg += 1
        print(f"{split}: {len(items)} photos -> {pos} tiles with people ({people} boxes), {neg} empty tiles")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    print("wrote", args.out / "data.yaml")


if __name__ == "__main__":
    main()
