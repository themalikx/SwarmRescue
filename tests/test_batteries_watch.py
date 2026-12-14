import asyncio

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.approval import DashboardApprover
from swarm_rescue.mission.orchestrator import Mission
from swarm_rescue.sim.battery import BatteryBank
from swarm_rescue.sim.drone import Status
from swarm_rescue.sim.safety import FlightCommand
from swarm_rescue.sim.simulator import Simulator
from swarm_rescue.sim.world import World


# ------------------------------------------------------------------ batteries at the base
def test_bank_swaps_and_charges():
    b = BatteryBank(spares=1, chargers=1, charge_seconds=100)
    assert b.take() and not b.take()               # one spare only
    b.put(0.2)                                     # needs 80 s on the charger
    b.put(0.5)                                     # waits for the charger
    assert b.status()["charging"] == 1 and b.status()["queued"] == 1
    b.step(80)
    assert b.charged == 1 and b.status()["charging"] == 1 and b.status()["queued"] == 0
    assert b.take()


def test_unlimited_bank():
    b = BatteryBank(spares=-1)
    assert all(b.take() for _ in range(50))
    assert b.status()["charged"] == "unlimited"


def test_drone_waits_on_the_pad_without_a_charged_battery():
    s = MissionSettings(spare_batteries=0, chargers=1, charge_minutes=10)
    sim = Simulator(World(seed=1), s)
    d = sim.drones[0]
    d.x, d.y = d.home[0] + 200, d.home[1]
    d.battery = 0.3
    sim.api.return_home(0)
    for _ in range(60):
        sim.step(5)
        if d.status == Status.CHARGING:
            break
    assert d.status == Status.CHARGING and not d.swap_ready
    kinds = [e.kind for e in sim.pop_events()]
    assert "no_battery" in kinds
    # the flat battery charges (about 7 min from ~30%), then the swap takes 2 min
    for _ in range(int(12 * 60 / 5)):
        sim.step(5)
    assert d.status == Status.IDLE and d.battery == 1.0


def test_gate_refuses_a_hover_the_battery_cannot_afford():
    sim = Simulator(World(seed=1), MissionSettings())
    d = sim.drones[0]
    d.x, d.y, d.battery, d.status = 750, 750, 0.27, Status.FLYING
    v = sim.gate.check(FlightCommand(action="hover", drone_id=0, hover_seconds=120), sim.drones)
    assert not v.approved and "battery" in v.reason
    d.battery = 0.9
    assert sim.gate.check(FlightCommand(action="hover", drone_id=0, hover_seconds=120), sim.drones).approved


# ------------------------------------------------------------------ watching a pending sighting
def _until_pending(m: Mission):
    async def go():
        await m.start()
        while not m.state.pending_approvals() and not m.done:
            await m.tick()
    asyncio.run(go())
    return m.state.pending_approvals()


def test_a_drone_circles_over_a_pending_sighting_and_the_rest_keep_searching():
    m = Mission(Settings(mission=MissionSettings(seed=2, max_steps=1440, watch_while_waiting=True)), approver=DashboardApprover())
    pending = _until_pending(m)
    assert pending
    sid = pending[0]
    assert sid in m.state.watchers.values()
    watcher = next(d for d, s in m.state.watchers.items() if s == sid)
    t0 = m.sim.t
    flown_before = {d.did: d.distance_flown for d in m.sim.drones.values()}

    async def wait_a_while():
        while m.sim.t < t0 + 600:
            await m.tick()
    asyncio.run(wait_a_while())
    rec = m.state.sightings[sid]
    w = m.sim.drones[watcher]
    if watcher in m.state.watchers:                 # still on watch: over the spot
        assert abs(w.x - rec.s.x) < 10 and abs(w.y - rec.s.y) < 10
    others = [d for d in m.sim.drones.values() if d.did != watcher]
    assert any(d.distance_flown > flown_before[d.did] + 500 for d in others)   # the search goes on

    m.state.decide(sid, False)                      # dismissed: the watcher is released
    asyncio.run(m.tick())
    assert watcher not in m.state.watchers or m.state.watchers[watcher] != sid


def test_watch_is_handed_over_when_the_watcher_must_go_home():
    m = Mission(Settings(mission=MissionSettings(seed=2, max_steps=1440, watch_while_waiting=True)), approver=DashboardApprover())
    sid = _until_pending(m)[0]
    first = next(d for d, s in m.state.watchers.items() if s == sid)
    m.sim.api.return_home(first)                    # e.g. the battery failsafe
    asyncio.run(m.tick())
    assert first not in m.state.watchers
    kinds = [r["kind"] for r in m.state.log.rows]
    assert "watch_handover" in kinds


def test_several_sightings_can_wait_at_once_without_stopping_the_mission():
    s = Settings(mission=MissionSettings(seed=7, n_victims=3, max_steps=1440, watch_while_waiting=True))
    m = Mission(s, approver=DashboardApprover())     # nobody decides

    async def go():
        await m.start()
        for _ in range(240):
            await m.tick()
    asyncio.run(go())
    assert m.sim.t >= 240 * 30 or m.done
    assert len(m.state.watchers) <= s.mission.max_watchers
