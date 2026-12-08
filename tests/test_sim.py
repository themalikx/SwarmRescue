import numpy as np

from swarm_rescue.config import MissionSettings
from swarm_rescue.sim.drone import Status
from swarm_rescue.sim.probability import probability_map
from swarm_rescue.sim.radio import Packet, RadioLink
from swarm_rescue.sim.sectors import grid_sectors, lawnmower, partition_area
from swarm_rescue.sim.simulator import Simulator
from swarm_rescue.sim.world import World


def make(seed=3, **kw):
    s = MissionSettings(seed=seed, **kw)
    w = World(size=s.grid_size, cell_size=s.cell_size_m, seed=seed, n_victims=2)
    return w, Simulator(w, s)


def test_world_is_reproducible_and_victims_in_bounds():
    a, b = World(seed=11, n_victims=3), World(seed=11, n_victims=3)
    assert [(v.x, v.y) for v in a.victims] == [(v.x, v.y) for v in b.victims]
    for v in a.victims:
        assert 0 <= v.x < a.extent_m and 0 <= v.y < a.extent_m


def test_probability_map_sums_to_one_and_ignores_victims():
    w = World(seed=5)
    p = probability_map(w)
    assert np.isclose(p.sum(), 1.0)
    w.victims[0].x += 400          # moving the victim must not change the map
    assert np.allclose(p, probability_map(w))


def test_partition_gives_every_drone_a_sector():
    w = World(seed=2)
    sectors = partition_area(w, probability_map(w), 4)
    assert len(sectors) == 4 and all(sectors)
    assert len(set(sum(sectors, []))) == sum(len(s) for s in sectors)   # no overlap


def test_lawnmower_snakes():
    assert lawnmower([(0, 0), (0, 1), (1, 0), (1, 1)]) == [(0, 0), (0, 1), (1, 1), (1, 0)]


def test_grid_sectors_cover_everything():
    w = World(size=10)
    assert sum(len(s) for s in grid_sectors(w, 3)) == 100


def test_drones_search_cells_in_parallel():
    w, sim = make()
    sectors = partition_area(w, probability_map(w), sim.settings.n_drones)
    for i, cells in enumerate(sectors):
        assert sim.api.scan_cells(i, cells[:20]).approved
    for _ in range(80):
        sim.step(5)
    assert sim.searched.sum() > 40
    assert len({round(d.x) for d in sim.drones.values()}) > 1     # not all in one place


def test_battery_failsafe_brings_drone_home():
    w, sim = make(battery_minutes=4)
    far = [(r, c) for r in range(20, 30) for c in range(0, 15)]
    sim.drones[0].battery = 0.95
    assert sim.api.scan_cells(0, far[:3]).approved     # short route is approved
    sim.drones[0].waypoints.extend(w.cell_center(c) for c in far)   # autopilot keeps going
    kinds = []
    for _ in range(200):
        sim.step(5)
        kinds += [e.kind for e in sim.pop_events()]
    assert "low_battery" in kinds and "back_home" in kinds


def test_radio_counts_and_retries():
    r = RadioLink(loss_prob=1.0)
    assert not r.send(Packet(0, "crop", 5000))
    assert r.retry_queue and r.total_bytes == 5000
    r.loss_prob = 0.0
    r.retry(lambda d: True)
    assert len(r.drain()) == 1
