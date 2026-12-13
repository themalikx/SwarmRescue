# YOLO on aerial photos: resized vs tiled (stock, untrained)

Model `yolo11n.onnx`, threshold 0.25, 101 images from `data\heridal\testImages`, median person width 56 px.

| mode    |   images |   recall |   precision |   false alarms per image |   ms per image |
|:--------|---------:|---------:|------------:|-------------------------:|---------------:|
| resized |      101 |    0.018 |       1     |                     0    |            102 |
| tiled   |      101 |    0.276 |       0.628 |                     0.54 |           2004 |

Green boxes: ground truth. Red boxes: detections. See example_*.jpg.
