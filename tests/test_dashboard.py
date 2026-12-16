import time
from pathlib import Path

from streamlit.testing.v1 import AppTest


def offline_area():
    """A real-place area built from canned map data (no network in tests)."""
    import numpy as np

    from swarm_rescue.geo.area import build_area
    from swarm_rescue.geo.frame import GeoFrame
    from test_description_geo import _fake_osm
    f = GeoFrame.anchored(65.0, 25.5, 775, 775)
    return build_area((65.0, 25.5), osm=_fake_osm(f), elevation=np.full((30, 30), 120.0), with_basemap=False,
                      name="Test forest")


def test_dashboard_needs_a_place_before_a_mission():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60).run()
    assert not at.exception
    assert "runner" not in at.session_state
    assert any("last-seen point" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "New mission").disabled


def test_dashboard_renders_and_runs():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60)
    at.session_state["area_override"] = offline_area()
    at.session_state["area"] = {"last_seen": (65.0, 25.5), "base": None, "name": "Test forest",
                                "center": (65.0, 25.5), "zoom": 14}
    at.run()
    assert not at.exception
    next(b for b in at.button if b.label == "New mission").click().run()
    assert not at.exception
    runner = at.session_state.runner
    assert not at.selectbox or all(s.label != "Onboard detector" for s in at.selectbox)   # one real setup only
    assert runner.area.name == "Test forest" and runner.mission.sim.world.terrain is not None
    runner.speed = 50
    runner.paused = False
    deadline = time.time() + 40
    while time.time() < deadline and not runner.mission.state.pending_approvals() and not runner.mission.done:
        time.sleep(0.2)
    runner.paused = True
    time.sleep(1.5)
    at.run()
    assert not at.exception
    assert any("Searching" in m.value or "Paused" in m.value for m in at.markdown)   # status line
    assert any(m.label == "Agent model / call" for m in at.metric)
    drones = runner.snapshot["drones"]
    assert drones and all("lat" in d and "lon" in d for d in drones)     # live positions on the real map
    # any sighting's image can be opened from the "Ranked sightings" tab
    if runner.mission.state.sightings:
        viewer = next(s for s in at.selectbox if s.label == "View the image of sighting")
        viewer.set_value(viewer.options and int(str(viewer.options[-1]).split()[0])).run()
        assert not at.exception
        # live mode: the newest sighting may still be waiting for its vision check
        assert (any("Vision model" in m.value for m in at.markdown)
                or any("Not checked by the vision model yet" in c.value for c in at.caption))
    # a click is queued and applied by the mission thread, even while paused
    pending = runner.mission.state.pending_approvals()
    if pending:
        # the review card: numbered, with "Look again", which sends a drone for a new picture
        assert any(f"#{pending[0]}" in m.value for m in at.markdown)
        next(b for b in at.button if b.label == "Look again").click().run()
        assert not at.exception
        deadline = time.time() + 10
        while time.time() < deadline and pending[0] not in runner.mission.state.relooks:
            time.sleep(0.1)
        assert pending[0] in runner.mission.state.relooks
        runner.decide(pending[0], False)
        deadline = time.time() + 10
        while time.time() < deadline and runner.mission.state.pending_approvals():
            time.sleep(0.1)
        assert pending[0] not in runner.mission.state.pending_approvals()
    # the human ends the mission: drones go home and the banner says why it ended
    at.run()
    next(b for b in at.button if b.label == "Yes, end the mission").click().run()
    deadline = time.time() + 10
    while time.time() < deadline and not runner.mission.done:
        time.sleep(0.1)
    assert runner.mission.end_reason == "ended by the human (dashboard)"
    deadline = time.time() + 15      # the banner needs the mission thread to finish; slow when many tests run
    while True:
        at.run()
        assert not at.exception
        if any("Mission ended: ended by the human" in m.value for m in at.markdown) or time.time() > deadline:
            break
        time.sleep(0.5)
    assert any("Mission ended: ended by the human" in m.value for m in at.markdown)
    # a page refresh is a new session: it must reconnect to the same mission, not lose it
    fresh = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60).run()
    assert not fresh.exception
    assert fresh.session_state.runner is runner
    assert any("Mission ended: ended by the human" in m.value for m in fresh.markdown)
    runner.stop()
    # a stopped mission is not picked up again
    again = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60).run()
    assert "runner" not in again.session_state


def test_live_view_refreshes_itself():
    # AppTest does not run timed reruns, so check that the live view is still a timed fragment
    import re
    from pathlib import Path
    src = Path(__file__).resolve().parents[1].joinpath("dashboard.py").read_text(encoding="utf-8")
    assert re.search(r"@st\.fragment\(run_every=[\d.]+\)\ndef live\(", src)


def test_drones_fly_home_when_a_paused_mission_is_ended(tmp_path):
    from swarm_rescue.config import MissionSettings, Settings
    from swarm_rescue.ui.runner import MissionRunner
    r = MissionRunner(Settings(mission=MissionSettings(seed=2, max_steps=1440)), run_dir=tmp_path)
    r.speed, r.paused = 8, False
    drones = r.mission.sim.drones.values()
    end = time.time() + 60
    while time.time() < end and not any(d.distance_to(*d.home) > 200 for d in drones):
        time.sleep(0.1)
    r.paused = True                       # the user pauses, then ends the mission
    time.sleep(1)
    r.end_mission()
    end = time.time() + 60
    while time.time() < end and r.snapshot.get("phase") != "ended":
        time.sleep(0.1)
    r.stop()
    assert r.error is None and all(d.distance_to(*d.home) < 1 for d in drones)
