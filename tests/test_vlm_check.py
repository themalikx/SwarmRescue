"""Every sighting is checked by the vision model in code, and its image is saved for review."""

import asyncio
import json

from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.mission.approval import DashboardApprover
from swarm_rescue.mission.orchestrator import Mission


def _mission(tmp_path=None, seed=3):
    s = Settings(mission=MissionSettings(seed=seed, n_drones=4, max_steps=1440))
    return Mission(s, approver=DashboardApprover(), run_dir=tmp_path)


async def _ticks(m, n):
    await m.start()
    for _ in range(n):
        await m.tick()


def test_every_sighting_is_checked_even_if_the_agent_skips_it(tmp_path):
    # The Vision Analyst only ranks now; the checks happen in code before the agents hear of a sighting.
    m = _mission(tmp_path)
    asyncio.run(_ticks(m, 40))
    st = m.state
    assert st.sightings, "the test needs some sightings"
    assert all(r.vlm is not None for r in st.sightings.values())
    assert m.vlm.calls == len(st.sightings)
    # each checked image is saved with its verdict and the test label
    rows = [json.loads(x) for x in (tmp_path / "sightings" / "sightings.jsonl").read_text().splitlines()]
    assert {r["sighting_id"] for r in rows} == set(st.sightings)
    assert all((tmp_path / "sightings" / r["image"]).stat().st_size > 0 for r in rows)
    assert all("labelled_person_in_view" in r and "vlm_reason" in r for r in rows)


def test_a_failed_check_is_retried_and_does_not_stop_the_mission():
    m = _mission()
    real = m.vlm.check
    fails = {"n": 0}

    async def flaky(*a, **k):
        if fails["n"] < 2:
            fails["n"] += 1
            raise ConnectionError("vision model offline")
        return await real(*a, **k)
    m.vlm.check = flaky
    asyncio.run(_ticks(m, 40))
    kinds = [row["kind"] for row in m.state.log.rows]
    assert kinds.count("vlm_error") == 2
    assert all(r.vlm is not None for r in m.state.sightings.values())
