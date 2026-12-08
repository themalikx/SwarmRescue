import time
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_and_runs():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60).run()
    assert not at.exception
    runner = at.session_state.runner
    runner.speed = 50
    runner.paused = False
    deadline = time.time() + 40
    while time.time() < deadline and not runner.mission.state.pending_approvals() and not runner.mission.done:
        time.sleep(0.2)
    runner.paused = True
    at.run()
    assert not at.exception
    assert any(m.label == "Mission time" for m in at.metric)
    runner.stop()
