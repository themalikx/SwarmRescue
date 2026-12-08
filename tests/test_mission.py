import asyncio

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.orchestrator import Mission


def run(seed):
    s = Settings(mission=MissionSettings(seed=seed, n_drones=4, max_steps=1440))
    m = Mission(s)
    return m, asyncio.run(m.run())


def test_full_mission_offline_finds_the_person():
    found = 0
    for seed in (1, 2, 3):
        m, r = run(seed)
        assert r.llm_calls > 5 and r.vlm_calls >= 1
        assert r.false_approvals == 0
        found += r.found_all
        if r.found_all:
            kinds = [row["kind"] for row in m.state.log.rows]
            assert "approval_requested" in kinds and "human_decision" in kinds
            assert "broadcast" in kinds and "notify_team" in kinds
    assert found >= 2


def test_comms_refuses_unapproved_sightings():
    m, _ = run(4)
    from swarm_rescue.agents.tools import comms_tools
    broadcast = comms_tools(m.state)[0]
    unapproved = [sid for sid, r in m.state.sightings.items() if r.status != "approved"]
    if unapproved:
        out = asyncio.run(broadcast.invoke(arguments={"sighting_id": unapproved[0], "text": "hi"}))
        assert "refused" in " ".join(c.text or "" for c in out)


def test_no_rejected_command_storms_and_few_model_calls():
    _, r = run(2)
    assert r.unsafe_blocked <= 5
    assert r.llm_calls < 400


def test_route_fits_battery():
    from swarm_rescue.agents.tools import fit_route_to_battery
    m, _ = run(5)
    from swarm_rescue.sim.drone import Status
    for other in m.sim.drones.values():
        other.status = Status.CHARGING          # keep separation out of this test
    d = m.sim.drones[0]
    d.x, d.y, d.battery, d.status = d.home[0], d.home[1], 0.3, Status.IDLE
    cells = [(r, c) for r in range(30) for c in range(30)]
    route = fit_route_to_battery(m.sim, d, cells)
    assert 0 < len(route) < 100
    assert m.sim.api.scan_cells(0, route, ordered=True).approved


def test_runs_are_reproducible():
    _, a = run(6)
    _, b = run(6)
    assert (a.t_end_min, a.sightings, a.llm_calls) == (b.t_end_min, b.sightings, b.llm_calls)


def test_drones_do_not_stay_idle_forever():
    """Regression: a drone whose re-plan was rejected used to stay idle for the rest of the mission."""
    _, r = run(10)
    assert r.found_all or r.coverage > 0.9


def test_second_pass_targets_likely_dense_cells():
    import numpy as np
    m, _ = run(1)
    from swarm_rescue.agents.tools import dispatcher_tools
    m.sim.searched[:] = True
    second = [t for t in dispatcher_tools(m.state) if t.name == "plan_second_pass"][0]
    asyncio.run(second.invoke(arguments={"fraction": 0.3}))
    reopened = ~m.sim.searched
    assert 0.25 < reopened.mean() < 0.35 and m.sim.pass_no == 2
    assert m.sim.world.canopy[reopened].mean() > m.sim.world.canopy.mean()
    assert len(m.state.sectors) == len(m.sim.drones)


def test_approval_while_paused_still_sends_messages():
    """Regression: approving while the mission was paused ended it before Comms ran."""
    from swarm_rescue.mission.approval import DashboardApprover
    s = Settings(mission=MissionSettings(seed=2, max_steps=1440))
    m = Mission(s, approver=DashboardApprover())

    async def go():
        await m.start()
        while not m.state.pending_approvals():
            await m.tick()
        sid = m.state.pending_approvals()[0]
        m.state.decide(sid, True)          # human approves between ticks
        while not m.done:
            await m.tick()

    asyncio.run(go())
    assert any(msg['to'] == 'ground team' for msg in m.state.messages)
