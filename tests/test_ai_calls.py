import asyncio
import json
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from swarm_rescue.config import LLMSettings, MissionSettings, Settings
from swarm_rescue.mission.ai_calls import KEEP, NO_ANSWER, AICallLog
from swarm_rescue.mission.orchestrator import Mission


def test_a_mission_records_agents_tools_and_photos(tmp_path):
    m = Mission(Settings(mission=MissionSettings(seed=2, max_steps=400)), run_dir=tmp_path)
    asyncio.run(m.run())
    rows = [json.loads(x) for x in (tmp_path / "ai_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == m.state.calls.total and all(r["status"] == "ok" for r in rows)
    assert {r["kind"] for r in rows} == {"ai", "tool", "photo"}
    assert {"commander", "dispatcher", "vision_analyst", "program"} <= {r["who"] for r in rows}
    assert any(r["what"] == "asks dispatcher" for r in rows)
    models = [r for r in rows if r["kind"] == "ai" and not r["what"].startswith("asks")]
    assert len(models) == m.state.llm_calls
    assert all(r["sent"] and r["answer"] for r in models)                  # also for agents that stream
    assert "INSTRUCTIONS" in models[0]["sent"] and "mission_start" in models[0]["sent"]
    plan = next(r for r in rows if r["what"] == "plan_search")
    assert json.loads(plan["sent"])["n_sectors"] and "sectors" in json.loads(plan["answer"])
    photos = [r for r in rows if r["kind"] == "photo"]
    assert len(photos) == m.vlm.calls and all(r["sighting_id"] is not None for r in photos)


def test_the_key_is_never_kept_and_only_the_newest_stay_in_memory(tmp_path):
    log = AICallLog(tmp_path / "c.jsonl", secret="sk-very-secret")
    for i in range(KEEP + 5):
        log.finish(log.start("ai", "comms", "model", f"{i} sk-very-secret", 60), error="bad key sk-very-secret")
    assert log.total == KEEP + 5 and len(log.view()) == KEEP and log.view()[0]["id"] == KEEP + 5
    assert "sk-very-secret" not in str(log.view()) + (tmp_path / "c.jsonl").read_text()


def test_calls_that_were_cut_off_do_not_stay_running():
    log = AICallLog()
    cid = log.start("ai", "commander", "model", "x", 0)
    photo = log.start("photo", "program", "checks photo", "x", 0)
    assert log.view()[1]["status"] == "running"
    log.close_agent_calls()
    log.finish(cid, "too late")
    by = {c["id"]: c for c in log.view()}
    assert by[cid]["error"] == NO_ANSWER and by[photo]["status"] == "running"


def test_a_failing_model_is_shown_as_failed(monkeypatch):
    from standins.model import MockChatClient
    m = Mission(Settings(llm=LLMSettings(), mission=MissionSettings(seed=2)))

    def broken(self, *a, **k):
        raise RuntimeError("server says no")
    monkeypatch.setattr(MockChatClient, "_contents", broken)
    try:
        asyncio.run(m.state and m._ask_commander({"mission_start": True}))
    except Exception:  # noqa: BLE001 - the mission handles it elsewhere
        pass
    assert m.state.calls.view()[0]["status"] == "failed" and "server says no" in m.state.calls.view()[0]["error"]


def test_the_tab_in_the_dashboard():
    from test_dashboard import offline_area
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard.py"), default_timeout=60)
    at.session_state["area_override"] = offline_area()
    at.session_state["area"] = {"last_seen": (65.0, 25.5), "base": None, "name": "T", "center": (65.0, 25.5), "zoom": 14}
    at.run()
    next(b for b in at.button if b.label == "New mission").click().run()
    r = at.session_state.runner
    r.speed, r.paused = 50, False
    end = time.time() + 40
    while time.time() < end and not r.mission.state.pending_approvals() and not r.mission.done:
        time.sleep(0.2)
    r.paused = True
    time.sleep(1)
    at.run()
    labels = {b.label for b in at.button}
    at.session_state["main_tab"] = "🤖 AI calls"
    at.session_state["calls_of"], at.session_state["open_call"] = id(r), r.mission.state.calls.view()[0]["id"]
    first = at.session_state["open_call"]
    at.run()
    assert not at.exception
    assert any("calls so far" in c.value for c in at.caption)
    assert any(m.value.startswith(f"**#{first} ·") for m in at.markdown) and at.code
    if "Approve" in labels:                       # the decision buttons (and their keys) are not there now
        assert "Approve" not in {b.label for b in at.button}
    r.mission.state.calls._calls.clear()           # the opened call has dropped off the list: still readable
    r.mission.state.calls.start("ai", "comms", "model", "x", 0)
    at.run()
    assert any(m.value.startswith(f"**#{first} ·") for m in at.markdown)
    at.toggle(key="call_errors").set_value(True).run()
    assert not at.exception and any("No calls match" in i.value for i in at.info)
    r.stop()
