from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from swarm_rescue.vision.dataset import load_dataset

MODEL = Path(__file__).resolve().parent.parent / "models" / "yolo11n.onnx"


def test_loads_voc_and_yolo_labels(tmp_path):
    Image.new("RGB", (400, 300)).save(tmp_path / "a.jpg")
    (tmp_path / "a.xml").write_text(
        "<annotation><object><name>human</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
        "<xmax>30</xmax><ymax>60</ymax></bndbox></object><object><name>car</name><bndbox><xmin>1</xmin>"
        "<ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object></annotation>")
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (400, 300)).save(tmp_path / "b.jpg")
    (tmp_path / "labels" / "b.txt").write_text("0 0.5 0.5 0.1 0.2\n2 0.1 0.1 0.1 0.1\n")
    Image.new("RGB", (400, 300)).save(tmp_path / "unlabelled.jpg")
    s = {x.image_path.name: x for x in load_dataset(tmp_path)}
    assert set(s) == {"a.jpg", "b.jpg"}
    assert s["a.jpg"].boxes == [(10, 20, 30, 60)]
    assert np.allclose(s["b.jpg"].boxes[0], (180, 120, 220, 180))


def test_missing_dataset_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_dataset(tmp_path / "nope")


def test_default_model_is_fine_tuned_with_stock_fallback(tmp_path, monkeypatch):
    from swarm_rescue.vision import onnx_detector as od
    tuned, stock = tmp_path / "tuned.onnx", tmp_path / "stock.onnx"
    monkeypatch.setattr(od, "FINETUNED_MODEL", tuned)
    monkeypatch.setattr(od, "STOCK_MODEL", stock)
    assert od.default_model() == stock          # not trained yet (e.g. a fresh clone)
    tuned.write_bytes(b"")
    assert od.default_model() == tuned


@pytest.mark.skipif(not MODEL.exists(), reason="models/yolo11n.onnx not present (see models/README.md)")
def test_onnx_stock_kind_loads_the_stock_model():
    from swarm_rescue.vision.detector import make_detector
    assert make_detector("onnx-stock").model_path == MODEL


@pytest.mark.skipif(not MODEL.exists(), reason="models/yolo11n.onnx not present (see models/README.md)")
def test_onnx_detector_runs_tiled_and_resized():
    from swarm_rescue.vision.onnx_detector import OnnxYoloDetector
    img = np.full((1200, 1600, 3), 90, np.uint8)
    for tile in (None, 640):
        boxes, scores = OnnxYoloDetector(MODEL, tile=tile).detect_array(img)
        assert boxes.shape[1:] == (4,) and len(boxes) == len(scores)
