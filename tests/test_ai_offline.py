"""The AI server is away (e.g. the VPN is off): the drones go on, and the mission recovers or ends."""

import asyncio

import pytest

from swarm_rescue.config import LLMSettings, MissionSettings, Settings
from swarm_rescue.mission import ai_link
from swarm_rescue.mission.approval import DashboardApprover
from swarm_rescue.mission.orchestrator import Mission


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(ai_link, "RETRY_S", 0.05)
    monkeypatch.setattr(ai_link, "PROBE_EVERY_S", 0.05)


def _mission(**kw):
    m = Mission(Settings(mission=MissionSettings(seed=2, max_steps=1440, **kw)), approver=DashboardApprover())
    m.net = True

    async def reachable():
        return m.net
    m.ai_reachable = reachable
    real_run, real_check = m.team.commander.run, m.vlm.check

    async def run(*a, **k):
        if not m.net:
            await asyncio.sleep(60)              # a call through a closed VPN just hangs
        return await real_run(*a, **k)

    async def check(*a, **k):
        if not m.net:
            await asyncio.sleep(60)
        return await real_check(*a, **k)
    m.team.commander.run, m.vlm.check = run, check
    return m


def _go(m, until, live, n=3000):
    async def go():
        for _ in range(n):
            if until():
                return True
            await (m.live_tick if live else m.tick)(on_step=lambda: 0.001)
        return until()
    assert asyncio.run(go()), f"not reached: {m.ai_down} {m.end_reason}"


def _home(m):
    return all(d.distance_to(*d.home) < 1 for d in m.sim.drones.values())


@pytest.mark.parametrize("live", [True, False])
def test_drones_collect_photos_wait_at_base_and_go_on_when_the_ai_is_back(live):
    m = _mission()
    _go(m, lambda: m.started and m.sim.t > 120, live)
    m.net = False
    _go(m, lambda: m.ai_down is not None, live)
    cov, seen = m.sim.coverage, len(m.state.sightings)
    _go(m, lambda: _home(m), live)
    assert m.sim.coverage > cov and len(m.state.sightings) > seen       # they kept working
    t = m.sim.t
    _go(m, lambda: m.ai_down["waited"] > 0.3, live)
    waited = m.ai_down["waited"]
    _go(m, lambda: m.ai_down["waited"] > waited + 0.2, live)
    assert m.sim.t - t <= 60 and not m.done                             # the clock waits at the base
    m.net = True
    _go(m, lambda: m.ai_down is None and not _home(m) and not m.state.by_status("new"), live)
    m.close()


def test_started_without_the_vpn_the_mission_waits_and_then_starts():
    m = _mission()
    m.net = False
    _go(m, lambda: m.ai_down is not None, True)
    assert not m.started and _home(m) and m.sim.t <= 60
    m.net = True
    _go(m, lambda: m.started and not _home(m), True)
    assert sum(r["kind"] == "mission_start" for r in m.state.log.rows) == 1
    m.close()


def test_the_mission_ends_at_the_base_when_the_ai_stays_away(monkeypatch, tmp_path):
    monkeypatch.setattr(ai_link, "GIVE_UP_S", 0.5)
    m = _mission()
    m.images_dir = tmp_path
    _go(m, lambda: m.started and m.sim.t > 120, True)
    m.net = False
    _go(m, lambda: m.done, True)
    assert "VPN" in m.end_reason
    while m.wind_down():
        pass
    assert _home(m)
    assert len(list(tmp_path.glob("*.jpg"))) == len(m.state.sightings)  # unchecked photos are kept
    m.close()


def test_an_approval_still_reaches_the_rescuers_without_the_ai():
    m = _mission(end_on_approval=True)
    _go(m, lambda: bool(m.state.pending_approvals()), False)
    m.net = False
    sid = m.state.pending_approvals()[0]
    m.state.decide(sid, True)
    _go(m, lambda: m.done, False)
    assert sorted(x["to"] for x in m.state.messages) == ["ground team", "lost person"]
    m.close()


def test_other_errors_are_not_hidden():
    m = _mission()

    async def broken(*a, **k):
        raise KeyError("a bug")
    m.team.commander.run = broken
    with pytest.raises(KeyError):
        asyncio.run(m.tick())


def test_a_closed_port_counts_as_unreachable(monkeypatch):
    monkeypatch.setattr(ai_link, "getproxies", dict)
    llm = LLMSettings(base_url="http://127.0.0.1:9/v1", api_key="x")
    assert asyncio.run(ai_link.server_reachable(llm)) is False
    assert asyncio.run(ai_link.server_reachable(LLMSettings())) is True
