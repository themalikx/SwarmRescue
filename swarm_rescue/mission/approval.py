"""How the human's decision reaches the mission.

* AutoApprover      - evaluation only: a perfect human who approves real people
* DashboardApprover - decisions arrive from the Streamlit dashboard (state.decide); the
                      mission keeps running while any number of sightings wait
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


class DashboardApprover:
    def poll(self, state: MissionState) -> None:
        pass      # the dashboard calls state.decide() directly
