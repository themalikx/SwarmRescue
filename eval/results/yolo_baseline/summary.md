# Untrained YOLO baseline

Model `yolo11n.onnx`, threshold 0.25, 20 images from `data\heridal\testImages`, median person width 65 px.

| mode    |   images |   recall |   precision |   false alarms per image |   ms per image |
|:--------|---------:|---------:|------------:|-------------------------:|---------------:|
| resized |       20 |    0.046 |        1    |                     0    |            124 |
| tiled   |       20 |    0.308 |        0.69 |                     0.45 |           2572 |

Green boxes: ground truth. Red boxes: detections. See example_*.jpg.
