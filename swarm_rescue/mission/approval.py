"""How the human's decision reaches the mission.

* AutoApprover    - evaluation only: a perfect human who approves real people
* TerminalApprover - asks y/n in the terminal
* DashboardApprover - decisions arrive from the Streamlit dashboard (state.decide)
"""

from __future__ import annotations

from .state import MissionState


class AutoApprover:
    def __init__(self, delay_s: float = 60.0):
        self.delay = delay_s     # simulated human reaction time

    def poll(self, state: MissionState) -> None:
        for sid in state.pending_approvals():
            if state.t - state.approvals[sid]["requested_t"] >= self.delay:
                state.decide(sid, state.sightings[sid].s.truth_victim is not None, by="auto (evaluation)")


class TerminalApprover:
    def poll(self, state: MissionState) -> None:
        for sid in state.pending_approvals():
            rec = state.sightings[sid]
            print(f"\n=== APPROVAL NEEDED  t={state.t / 60:.1f} min ===")
            print(f"Sighting {sid}: {state.approvals[sid]['summary']}")
            print(f"Onboard score {rec.s.score:.2f}, vision model: {rec.vlm.person} ({rec.vlm.confidence:.2f}) - {rec.vlm.reason}")
            ans = input("Send rescuers and tell the person to stay? [y/n] ").strip().lower()
            state.decide(sid, ans.startswith("y"))


class DashboardApprover:
    def poll(self, state: MissionState) -> None:
        pass      # the dashboard calls state.decide() directly
