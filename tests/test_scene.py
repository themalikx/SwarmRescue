import numpy as np
import pytest
from PIL import Image

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.orchestrator import build_simulation
from swarm_rescue.sim.drone import Drone
from swarm_rescue.sim.world import World
from swarm_rescue.vision.camera import Camera
from swarm_rescue.vision.scene import DatasetScene, SyntheticScene, make_scene


@pytest.fixture
def tiny_dataset(tmp_path):
    """Three 2000x1500 'photos', each with one or two labelled people (Pascal VOC)."""
    rng = np.random.default_rng(0)
    for i, boxes in enumerate([[(400, 300, 440, 360)], [(1500, 1000, 1545, 1070), (300, 1200, 340, 1260)],
                               [(900, 700, 950, 760)]]):
        Image.fromarray(rng.integers(40, 120, (1500, 2000, 3), dtype=np.uint8)).save(tmp_path / f"p{i}.jpg")
        objs = "".join(f"<object><name>person</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
                       f"<ymax>{d}</ymax></bndbox></object>" for a, b, c, d in boxes)
        (tmp_path / f"p{i}.xml").write_text(f"<annotation>{objs}</annotation>")
    return tmp_path


def test_make_scene_defaults_to_drawn_images():
    assert isinstance(make_scene(None), SyntheticScene)


def test_victim_cell_shows_one_labelled_person_and_empty_cells_none(tiny_dataset):
    scene = DatasetScene(tiny_dataset, window=(640, 480))
    w = World(seed=4)
    v = w.victims[0]
    vc = w.cell_of(v.x, v.y)
    d = Drone(0, 0, 0, home=(0, 0))
    frame, victims = scene.capture(w, d, vc, Camera(), 1)
    assert frame.image.size == (640, 480) and len(frame.people) == 1 and victims == [v]
    p = frame.people[0]
    assert 0 <= p.x0 < p.x1 <= 640 and 0 <= p.y0 < p.y1 <= 480
    empty = next(c for c in [(0, 0), (0, 1), (1, 0)] if not w.victims_in_cell(c))
    frame2, victims2 = scene.capture(w, d, empty, Camera(), 1)
    assert frame2.people == [] and victims2 == []


def test_same_visit_same_photo_next_visit_new_photo(tiny_dataset):
    scene = DatasetScene(tiny_dataset, window=(640, 480))
    w, d = World(seed=4), Drone(0, 0, 0, home=(0, 0))
    a = scene.capture(w, d, (3, 3), Camera(), 1)[0].image.tobytes()
    b = scene.capture(w, d, (3, 3), Camera(), 1)[0].image.tobytes()
    c = scene.capture(w, d, (3, 3), Camera(), 2)[0].image.tobytes()
    assert a == b and a != c


def test_simulation_runs_on_real_photos(tiny_dataset):
    sim = build_simulation(Settings(mission=MissionSettings(seed=4, n_drones=2)), images=str(tiny_dataset))
    assert "photos" in sim.sensor.scene_name
    sim.api.scan_cells(0, [(r, c) for r in range(25, 28) for c in range(0, 4)])
    for _ in range(30):
        sim.step(5)
    assert sim.sensor.stats["frames"] >= 5
