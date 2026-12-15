# Models

The program uses one detector: `heridal_yolo11n.onnx`, YOLO11 nano trained on HERIDAL tiles (one
class, person), run through `onnxruntime`. It is in git, so the program runs right after a clone.
The starting weights (standard YOLO11n) are from Ultralytics under the AGPL-3.0 licence.

You only need the steps below to train it again (needs the dataset, see `data/README.md`, and `requirements-yolo.txt`):

```bash
python scripts/make_heridal_tiles.py   # data/heridal/trainImages -> data/heridal_yolo/
python scripts/train_yolo.py           # trains, then writes models/heridal_yolo11n.onnx
```
