# Evaluation results

Model backend: **mock**. Detector: simulated sensor model on synthetic images (replace with real images and `--detector yolo` for measured recall).

## Experiment A: edge vs stream (60 m)

| config                        |   person_px |   recall |   false_alarms_per_frame |   kb_per_frame |   kb_per_minute |
|:------------------------------|------------:|---------:|-------------------------:|---------------:|----------------:|
| edge (tiled nano, full frame) |        23.8 |    0.882 |                    0.12  |           0.95 |             9.1 |
| stream high (1280 px, q50)    |         7.6 |    0.245 |                    0.167 |          40.28 |           386.7 |
| stream mid (960 px, q25)      |         5.7 |    0.073 |                    0.16  |          18.29 |           175.6 |
| stream low (640 px, q10)      |         3.8 |    0.009 |                    0.183 |           6.41 |            61.5 |

![](experiment_a.png)

## Experiment B: agent re-planning vs fixed grid plan

| arm    |   scenarios | found   |   median minutes to find | 25-75% range   |   mean coverage |   model calls (mean) |   VLM calls (mean) |   false approvals |   unsafe commands blocked |
|:-------|------------:|:--------|-------------------------:|:---------------|----------------:|---------------------:|-------------------:|------------------:|--------------------------:|
| agents |          30 | 70%     |                     13.2 | 7.1-120.0      |            0.51 |                  184 |                 44 |                 0 |                        22 |
| fixed  |          30 | 73%     |                     23   | 12.2-97.0      |            0.67 |                    0 |                 58 |                 0 |                         0 |

Not-found scenarios are counted as 120 min in the medians.

![](experiment_b.png)
