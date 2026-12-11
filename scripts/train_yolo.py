"""Fine-tune YOLO11 nano on HERIDAL tiles and export it to ONNX for the project.

Needs the training extras (requirements-yolo.txt, with a CUDA build of PyTorch for a GPU)
and the tiles from scripts/make_heridal_tiles.py.

    python scripts/train_yolo.py                 # 60 epochs on GPU 0
    python scripts/train_yolo.py --epochs 5      # quick check that everything works

Writes the training run to runs/train/<name>/ and the exported detector to
models/heridal_yolo11n.onnx, which the project's ONNX detector loads directly
(one class, class 0 = person).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "heridal_yolo" / "data.yaml")
    ap.add_argument("--weights", default="yolo11n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2,
                    help="data-loading processes; each takes ~0.5 GB, and on Windows too many "
                         "exhaust memory (WinError 1114 loading shm.dll)")
    ap.add_argument("--name", default="heridal_yolo11n")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "heridal_yolo11n.onnx")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, patience=15, seed=0,
        project=str(ROOT / "runs" / "train"), name=args.name, exist_ok=True,
        flipud=0.5,            # seen from above, up and down mean nothing
        single_cls=True,
    )
    best = ROOT / "runs" / "train" / args.name / "weights" / "best.pt"
    onnx = Path(YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, opset=12))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, args.out)
    print("exported", args.out)


if __name__ == "__main__":
    main()
