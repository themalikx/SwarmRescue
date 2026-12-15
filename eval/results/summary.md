# Evaluation results

AI models on Lehmus: **Qwen3.8-Flash-Next-NVFP4 (agents), jwwqblcgkizlhxjjbkcp (vision)**. Detector: YOLO11n trained on HERIDAL, on the HERIDAL test photos (not used for training).

## Experiment A: edge vs stream

| config                         |   photos |   people |   recall |   false_alarms_per_photo |   kb_per_photo |   kb_per_minute |
|:-------------------------------|---------:|---------:|---------:|-------------------------:|---------------:|----------------:|
| edge (full photo on the drone) |      101 |      337 |    0.896 |                    1     |           48.5 |           465.4 |
| stream high (1280 px, q50)     |      101 |      337 |    0.258 |                    0.297 |          171.4 |          1645.4 |
| stream mid (960 px, q25)       |      101 |      337 |    0.22  |                    1.04  |           60.8 |           583.6 |
| stream low (640 px, q10)       |      101 |      337 |    0.05  |                    2.683 |           13.9 |           133.2 |

![](experiment_a.png)
