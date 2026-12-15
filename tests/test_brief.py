"""The ground-team brief is built from facts; invented details from the AI are removed."""

import asyncio

from swarm_rescue.agents.brief import build_brief, check_broadcast, unsupported_details
from swarm_rescue.agents.tools import comms_tools
from swarm_rescue.config import MissionSettings, Settings
from swarm_rescue.llm.clients import VLMVerdict
from swarm_rescue.mission.approval import DashboardApprover
from swarm_rescue.mission.orchestrator import Mission


def _approved_mission():
    m = Mission(Settings(mission=MissionSettings(seed=2, max_steps=1440,
                                                 person_description="adult in dark clothes, may be lying down")),
                approver=DashboardApprover())

    async def go():
        await m.start()
        for _ in range(200):
            await m.tick()
            if m.state.pending_approvals():
                return
    asyncio.run(go())
    sid = m.state.pending_approvals()[0]
    rec = m.state.sightings[sid]
    rec.vlm = VLMVerdict(True, 0.7, "A person appearing to be lying down in dark clothing is visible.",
                         "test-vlm", "yes")
    m.state.decide(sid, True)
    return m, rec


def test_the_invented_details_from_the_real_test_are_caught():
    facts = '"A person appearing to be lying down in dark clothing is visible." dense forest'
    invented = "Person near the river bend, standing on a rocky bank, waving, bright orange jacket."
    assert set(unsupported_details(invented, facts)) >= {"river", "bend", "rocky", "bank", "standing",
                                                         "waving", "bright", "orange", "jacket"}
    assert unsupported_details("Person lying down in dark clothing.", facts) == []


def test_brief_has_the_facts_and_drops_an_invented_note():
    m, rec = _approved_mission()
    text, dropped = build_brief(m.state, rec, "Look for a man in an orange jacket near the river.")
    assert dropped and "orange" in dropped and "jacket" in dropped
    assert "orange" not in text and "Note:" not in text
    for part in (f"APPROVED SIGHTING #{rec.s.sid}", "Position:", "m from base", "Terrain at the spot:",
                 '"A person appearing to be lying down in dark clothing is visible."', "confidence 0.70",
                 "adult in dark clothes", "(matches: yes)", "Marker:"):
        assert part in text
    text, dropped = build_brief(m.state, rec, "Keep radio contact and approach slowly.")
    assert dropped is None and text.endswith("Note: Keep radio contact and approach slowly.")
    # advice about the team's own movement is fine (a note from the real Lehmus test)
    note = "Approach steadily and confirm the drone's marker holds on target before moving in."
    assert build_brief(m.state, rec, note)[1] is None


def test_comms_tools_send_only_checked_text():
    m, rec = _approved_mission()
    broadcast, notify = comms_tools(m.state)

    async def go():
        await broadcast.invoke(arguments={"sighting_id": rec.s.sid, "text": "Hello hiker in the red cap!"})
        await notify.invoke(arguments={"sighting_id": rec.s.sid, "note": "She is waving near the lake."})
    asyncio.run(go())
    sent = {x["to"]: x["text"] for x in m.state.messages}
    assert "red" not in sent["lost person"] and "stay where you are" in sent["lost person"]
    assert "waving" not in sent["ground team"] and "APPROVED SIGHTING" in sent["ground team"]
    rows = {r["kind"]: r for r in m.state.log.rows}
    assert rows["notify_team"]["note_dropped"] and rows["broadcast"]["changed"]
    _, changed = check_broadcast(m.state, rec, "Stay where you are, help is coming. Wave at the drone.")
    assert changed is None
