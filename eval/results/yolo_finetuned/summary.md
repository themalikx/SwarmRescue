# YOLO on aerial photos: resized vs tiled (fine-tuned on HERIDAL)

Model `heridal_yolo11n.onnx`, threshold 0.25, 101 images from `data\heridal\testImages`, median person width 56 px.

| mode    |   images |   recall |   precision |   false alarms per image |   ms per image |
|:--------|---------:|---------:|------------:|-------------------------:|---------------:|
| resized |      101 |    0.015 |       0.217 |                     0.18 |             84 |
| tiled   |      101 |    0.896 |       0.662 |                     1.52 |           1557 |

Green boxes: ground truth. Red boxes: detections. See example_*.jpg.
