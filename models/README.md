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

A fine-tuned model (trained on HERIDAL tiles) can be exported the same way and passed with
`--model models/your_model.onnx`.
