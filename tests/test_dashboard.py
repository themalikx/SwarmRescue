import time
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_and_runs():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60).run()
    assert not at.exception
    # the first mission may use the real detector on real photos (if trained); test the fast setup
    next(s for s in at.selectbox if s.label == "Onboard detector").set_value("Simulated (sensor model)").run()
    next(r for r in at.radio if r.label == "Camera images").set_value("Drawn (synthetic)").run()
    next(b for b in at.button if b.label == "New mission").click().run()
    assert not at.exception
    runner = at.session_state.runner
    assert runner.detector == "simulated" and runner.images_name == "synthetic"
    runner.speed = 50
    runner.paused = False
    deadline = time.time() + 40
    while time.time() < deadline and not runner.mission.state.pending_approvals() and not runner.mission.done:
        time.sleep(0.2)
    runner.paused = True
    time.sleep(1.5)
    at.run()
    assert not at.exception
    assert any(m.label == "Mission time" for m in at.metric)
    assert any(m.label == "Agent model: avg per call" for m in at.metric)
    # a click is queued and applied by the mission thread, even while paused
    pending = runner.mission.state.pending_approvals()
    if pending:
        runner.decide(pending[0], False)
        deadline = time.time() + 10
        while time.time() < deadline and runner.mission.state.pending_approvals():
            time.sleep(0.1)
        assert pending[0] not in runner.mission.state.pending_approvals()
    runner.stop()
