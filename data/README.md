# Data

## HERIDAL (aerial search-and-rescue images of people)

HERIDAL is not redistributed in this repository. Download it from the authors' page
(University of Split, FESB: "HERIDAL database") and unpack it so it looks like:

```
data/heridal/
  trainImages/   *.JPG + *.xml (Pascal VOC boxes)
  testImages/    *.JPG + *.xml
```

The loader (`swarm_rescue/vision/dataset.py`) also reads YOLO `.txt` labels, and finds labels
next to each image or in a sibling `labels/` or `annotations/` folder.

## Untrained baseline (plan step 4)

```bash
python scripts/yolo_baseline.py --images data/heridal/testImages --limit 20
```

compares stock YOLO on whole frames shrunk to 640 px against tiled inference at full resolution,
and writes `eval/results/yolo_baseline/`.

`data/heridal/` and other dataset folders are ignored by git.
