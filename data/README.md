# Data

## HERIDAL (aerial search-and-rescue images of people)

`sample_images/` holds 12 photos of the HERIDAL test set with their labels, so the program runs without a
download. They were chosen for a clear demo: the detector finds everyone in them with at most one false
alarm per photo. Do not use them to measure the detector; use the full test set for that. They are unchanged copies from
"HERIDAL dataset in keras-retinanet PASCAL VOC format" by Pasi Pyrrö
(https://doi.org/10.5281/zenodo.5662351, licence CC BY 3.0), which is a modified version of the HERIDAL
database of the University of Split, FESB.

The full set is not in this repository. Download it from the authors' page
(University of Split, FESB: "HERIDAL database") and unpack it so it looks like:

```
data/heridal/
  trainImages/   *.JPG + *.xml (Pascal VOC boxes)
  testImages/    *.JPG + *.xml
```

The loader (`swarm_rescue/vision/dataset.py`) also reads YOLO `.txt` labels, and finds labels
next to each image or in a sibling `labels/` or `annotations/` folder.

## Check the detector

```bash
python scripts/yolo_baseline.py --images data/heridal/testImages --limit 1000
```

compares the trained detector on whole frames shrunk to 640 px against tiled inference at full resolution,
and writes `eval/results/yolo_finetuned/`.

`data/heridal/` and other dataset folders are ignored by git.
