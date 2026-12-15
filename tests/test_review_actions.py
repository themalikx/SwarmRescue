"""Human review actions: drones keep searching while the human decides, a drone flies to an
approved spot, "look again" takes a fresh picture, and the human can end the mission."""

import asyncio

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.approval import DashboardApprover
from swarm_rescue.mission.orchestrator import Mission
from swarm_rescue.mission.relook import request_relook
from swarm_rescue.mission.watch import watcher_of


def _until_pending(seed=2, max_ticks=200, **settings):
    m = Mission(Settings(mission=MissionSettings(seed=seed, max_steps=1440, **settings)),
                approver=DashboardApprover())

    async def go():
        await m.start()
        for _ in range(max_ticks):
            await m.tick()
            if m.state.pending_approvals():
                return
    asyncio.run(go())
    assert m.state.pending_approvals(), "the test needs a sighting waiting for the human"
    return m


def _ticks(m, n):
    async def go():
        for _ in range(n):
            await m.tick()
    asyncio.run(go())


def test_drones_keep_searching_while_the_human_decides_and_one_flies_there_on_approval():
    m = _until_pending()
    sid = m.state.pending_approvals()[0]
    _ticks(m, 4)
    assert not m.state.watchers                          # nobody circles while waiting
    m.state.decide(sid, True)
    _ticks(m, 1)
    assert watcher_of(m.state, sid) is not None         # a marker drone is on its way
    kinds = [r["kind"] for r in m.state.log.rows]
    assert "marker_sent" in kinds and "broadcast" in kinds


def test_look_again_takes_a_fresh_picture_and_the_drone_goes_back_to_work():
    m = _until_pending()
    sid = m.state.pending_approvals()[0]
    note = request_relook(m.state, sid)
    assert "flying there" in note
    did = m.state.relooks[sid]["drone"]
    for _ in range(30):
        _ticks(m, 1)
        if m.state.relooks[sid]["status"] != "flying":
            break
    r = m.state.relooks[sid]
    assert r["status"] == "done", r["result"]
    assert "second look" in r["result"]
    _ticks(m, 3)
    assert m.sim.drones[did].status.value in ("flying", "returning", "charging")   # re-planned


def test_the_human_can_end_the_mission():
    m = _until_pending()
    assert m.end_reason is None
    m.end()
    assert m.done and m.end_reason == "ended by the human"
    assert all(d.status.value in ("returning", "charging", "landed") or (d.x, d.y) == tuple(d.home)
               for d in m.sim.drones.values())
    assert any(r["kind"] == "mission_ended" for r in m.state.log.rows)


def test_approving_ends_the_search_when_asked_after_the_messages_are_sent():
    m = _until_pending(end_on_approval=True)
    sid = m.state.pending_approvals()[0]
    assert not m.done
    m.state.decide(sid, True)
    assert not m.done                      # the approval has not reached the agents yet
    _ticks(m, 1)
    assert m.done and m.end_reason.startswith(f"you approved sighting #{sid}")
    kinds = [r["kind"] for r in m.state.log.rows]
    assert "broadcast" in kinds and "notify_team" in kinds
    r = m.result()
    assert r.found_all == (m.state.sightings[sid].s.truth_victim is not None)   # scored afterwards


def test_without_the_option_a_false_alarm_does_not_end_the_search():
    m = _until_pending(end_on_approval=False)
    false = [s for s in m.state.pending_approvals() if m.state.sightings[s].s.truth_victim is None]
    if not false:
        return                             # this seed's first request was the real person
    m.state.decide(false[0], True)
    _ticks(m, 2)
    assert not m.done


def _home(m, d):
    return d.distance_to(*d.home) < 1


def test_after_ending_the_drones_fly_back_to_base_and_the_result_stays_fixed():
    m = _until_pending()
    m.end()
    t_end = m.result().t_end_min
    assert not all(_home(m, d) for d in m.sim.drones.values())       # still out when it ends
    for _ in range(200):
        if not m.wind_down():
            break
    assert all(_home(m, d) for d in m.sim.drones.values())
    assert m.phase == "ended" and m.result().t_end_min == t_end


def test_after_an_approval_ends_the_search_the_marker_stays_and_the_rest_go_home():
    m = _until_pending(end_on_approval=True)
    sid = m.state.pending_approvals()[0]
    m.state.decide(sid, True)
    _ticks(m, 1)
    assert m.done
    marker = watcher_of(m.state, sid)
    for _ in range(200):
        if not m.wind_down():
            break
    others = [d for d in m.sim.drones.values() if d.did != marker]
    assert all(_home(m, d) for d in others)
    assert marker is None or m.sim.drones[marker].status.value != "returning"   # stays for the rescuers
