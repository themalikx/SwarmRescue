"""Live mode: the drones keep flying while the vision model and the agents work."""

import asyncio

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.orchestrator import Mission, _merge_events


def _mission(seed=1):
    return Mission(Settings(mission=MissionSettings(seed=seed, n_drones=4, max_steps=1440)))


def test_drones_fly_while_the_commander_thinks():
    m = _mission()
    real = m._ask_commander
    during = []

    async def slow_commander(event):            # a slow model: 0.3 s per answer
        t0 = m.sim.t
        await asyncio.sleep(0.3)
        await real(event)
        during.append(m.sim.t - t0)
    m._ask_commander = slow_commander

    async def go():
        for _ in range(30):
            await m.live_tick(on_step=lambda: 0.02)
    asyncio.run(go())
    m.close()
    assert m.started and during
    assert max(during) > 0                       # mission time went on while the Commander worked
    assert m.sim.coverage > 0


def test_live_mission_finds_the_person_and_sends_messages():
    m = _mission(seed=1)

    async def go():
        for _ in range(1500):
            if m.done:
                break
            await m.live_tick(on_step=lambda: 0.003)   # paced, as in the dashboard
        while m._thinking is not None and not m._thinking.done():
            await asyncio.sleep(0.01)
    asyncio.run(go())
    m.close()
    kinds = [row["kind"] for row in m.state.log.rows]
    assert m.state.by_status("approved"), "the scripted team should approve the person"
    assert "broadcast" in kinds and "notify_team" in kinds
    assert all(r.vlm is not None for r in m.state.sightings.values() if r.status != "new")


def test_updates_made_while_the_agents_work_are_combined():
    a = {"t_minutes": 1.0, "idle_drones": [2], "approved": [5]}
    b = {"t_minutes": 1.5, "idle_drones": [1, 2], "low_battery": [3]}
    out = _merge_events(a, b)
    assert out == {"t_minutes": 1.5, "idle_drones": [1, 2], "approved": [5], "low_battery": [3]}
