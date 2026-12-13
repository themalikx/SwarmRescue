"""Untrained baseline: how well does a stock YOLO find people in aerial images?

Compares two ways of running the same model on full-size drone images:
  * resized - the whole frame shrunk to 640 px (people become a few pixels)
  * tiled   - the frame cut into overlapping 640 px tiles at full resolution

    python scripts/yolo_baseline.py --images data/heridal/testImages --limit 20

Needs: pip install onnxruntime, and models/yolo11n.onnx (see models/README.md).
Writes eval/results/yolo_baseline/{results.csv, summary.md, example_*.jpg}.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import ImageDraw  # noqa: E402

from swarm_rescue.vision.dataset import load_dataset  # noqa: E402
from swarm_rescue.vision.onnx_detector import OnnxYoloDetector, _iou  # noqa: E402


def match(pred: np.ndarray, gt: list, iou_thr: float) -> tuple[int, int, int]:
    """Greedy matching. A prediction also counts if its centre falls inside a tiny ground-truth box,
    because IoU is unforgiving for objects only ~20 px wide."""
    used, tp = set(), 0
    for p in pred:
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        for j, g in enumerate(gt):
            if j in used:
                continue
            if _iou(p, g) >= iou_thr or (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]):
                used.add(j)
                tp += 1
                break
    return tp, len(pred) - tp, len(gt) - tp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "yolo11n.onnx")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "yolo_baseline")
    args = ap.parse_args()
    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}. See models/README.md.")

    samples = load_dataset(args.images, limit=args.limit)
    if not samples:
        sys.exit(f"No labelled images found under {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)
    modes = {"resized": OnnxYoloDetector(args.model, args.threshold, tile=None),
             "tiled": OnnxYoloDetector(args.model, args.threshold, tile=640)}
    rows = []
    for i, s in enumerate(samples):
        img = s.load()
        arr = np.asarray(img)
        widths = [g[2] - g[0] for g in s.boxes]
        for mode, det in modes.items():
            t0 = time.perf_counter()
            boxes, scores = det.detect_array(arr)
            ms = (time.perf_counter() - t0) * 1000
            tp, fp, fn = match(boxes, s.boxes, args.iou)
            rows.append({"image": s.image_path.name, "mode": mode, "people": len(s.boxes), "tp": tp, "fp": fp,
                         "fn": fn, "ms": round(ms), "median_person_width_px": float(np.median(widths)) if widths else None})
            if i < 3:
                im = img.copy()
                d = ImageDraw.Draw(im)
                for g in s.boxes:
                    d.rectangle([g[0] - 6, g[1] - 6, g[2] + 6, g[3] + 6], outline=(0, 230, 0), width=6)
                for b, sc in zip(boxes, scores):
                    d.rectangle(list(b), outline=(255, 40, 40), width=5)
                    d.text((b[0], b[1] - 14), f"{sc:.2f}", fill=(255, 40, 40))
                im.thumbnail((1600, 1600))
                im.save(args.out / f"example_{i}_{mode}.jpg", quality=85)
        print(f"{i + 1}/{len(samples)} {s.image_path.name}: " +
              "  ".join(f"{r['mode']} {r['tp']}/{r['people']} found, {r['fp']} false" for r in rows[-2:]), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "results.csv", index=False)
    g = df.groupby("mode")
    summary = pd.DataFrame({
        "images": g.size(),
        "recall": (g.tp.sum() / g.people.sum()).round(3),
        "precision": (g.tp.sum() / (g.tp.sum() + g.fp.sum()).clip(lower=1)).round(3),
        "false alarms per image": (g.fp.sum() / g.size()).round(2),
        "ms per image": g.ms.mean().round(0),
    })
    md = (f"# YOLO on aerial photos: resized vs tiled\n\nModel `{args.model.name}`, threshold {args.threshold}, "
          f"{len(samples)} images from `{args.images}`, median person width "
          f"{df.median_person_width_px.median():.0f} px.\n\n{summary.to_markdown()}\n\n"
          "Green boxes: ground truth. Red boxes: detections. See example_*.jpg.\n")
    (args.out / "summary.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
