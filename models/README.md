# Models

`yolo11n.onnx` is the stock YOLO11 nano detector exported to ONNX (640 px input), used as the
"onboard" detector through `onnxruntime`. It is not committed to git (10 MB, and the weights are
under Ultralytics' AGPL-3.0 licence).

To create it on any machine:

```bash
pip install ultralytics            # pulls in PyTorch
yolo export model=yolo11n.pt format=onnx imgsz=640 opset=12
move yolo11n.onnx models\          # macOS/Linux: mv yolo11n.onnx models/
```

## Fine-tuned model (the default real detector)

`heridal_yolo11n.onnx` is YOLO11 nano fine-tuned on HERIDAL tiles (one class, person). The
project uses it whenever it exists (`--detector onnx`), and falls back to `yolo11n.onnx` if not.
Also not in git. To create it (needs the dataset, see `data/README.md`, and `requirements-yolo.txt`):

```bash
python scripts/make_heridal_tiles.py   # data/heridal/trainImages -> data/heridal_yolo/
python scripts/train_yolo.py           # trains, then writes models/heridal_yolo11n.onnx
```
