from swarm_rescue.config import MissionSettings
from swarm_rescue.sim.simulator import Simulator
from swarm_rescue.sim.world import World
from swarm_rescue.vision.camera import Camera
from swarm_rescue.vision.crops import compress_like_stream, crop_with_context
from swarm_rescue.vision.detector import SimulatedDetector
from swarm_rescue.vision.onboard import make_onboard_sensor
from swarm_rescue.vision.synthetic import render_cell
from swarm_rescue.vision.tiling import make_tiles, nms
import numpy as np


def test_person_px_matches_plan_figure():
    cam = Camera()
    assert 22 < cam.person_px(60) < 26           # about 24 px at 60 m, full resolution
    assert cam.person_px(60, 640) < 5            # about 4 px if shrunk to 640


def test_tiles_cover_image():
    tiles = make_tiles(4000, 3000, 640, 0.2)
    assert tiles[0].x0 == 0 and max(t.x1 for t in tiles) == 4000 and max(t.y1 for t in tiles) == 3000
    assert 35 <= len(tiles) <= 50


def test_nms_removes_duplicates():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert sorted(nms(b, np.array([0.9, 0.8, 0.7]))) == [0, 2]


def test_render_and_crop():
    f = render_cell(1, canopy=0.2, people_xy=[(0.5, 0.5)], person_px=10)
    assert len(f.people) == 1
    c = crop_with_context(f.image, f.people[0])
    assert c.width == c.height >= 96


def test_tiling_beats_resizing_and_trees_hurt():
    tiled = SimulatedDetector()
    resized = SimulatedDetector(input_width_px=640, model_strength=0.8, compression_penalty=1.0)
    assert tiled.p_detect(0.0) > resized.p_detect(0.0)
    assert tiled.p_detect(0.0) > tiled.p_detect(0.9)


def test_stream_mode_sends_far_more_bytes():
    totals = {}
    for mode in ("onboard", "stream"):
        s = MissionSettings(seed=4, n_drones=2)
        w = World(seed=4)
        sim = Simulator(w, s, sensor=make_onboard_sensor(SimulatedDetector(), mode))
        cells = [(r, c) for r in range(20, 26) for c in range(0, 6)]
        sim.api.scan_cells(0, cells)
        for _ in range(60):
            sim.step(5)
        totals[mode] = sim.radio.total_bytes
    assert totals["stream"] > 5 * totals["onboard"]


def test_compression_shrinks_frame():
    f = render_cell(2, 0.1, [])
    degraded, n = compress_like_stream(f.image)
    assert degraded.size == f.image.size and n < 40_000
