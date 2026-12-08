"""Fixed-plan baseline for experiment B: no agents, no re-planning.

The area is split into equal vertical strips, one per drone, flown in a
lawnmower pattern. When a drone comes back from a battery swap it simply
continues its own strip. If nobody is confirmed after the whole area is
searched, the whole grid is flown again (up to max_passes). Sightings go through the same vision check, ranking
and approval rule as the agent system, so only the planning differs.
"""

from __future__ import annotations

from ..agents.tools import APPROVAL_THRESHOLD, fit_route_to_battery, rank_all
from ..config import Settings
from ..llm.clients import VLMChecker
from ..sim.sectors import grid_sectors, lawnmower
from .approval import AutoApprover
from .orchestrator import MissionResult, build_simulation
from .state import MissionState


class FixedPlanMission:
    def __init__(self, settings: Settings, mode: str = "onboard", step_s: float = 5.0, steps_per_tick: int = 6):
        self.settings = settings
        self.sim = build_simulation(settings, mode)
        self.state = MissionState(self.sim)
        self.vlm = VLMChecker(settings.llm, seed=settings.mission.seed)
        self.approver = AutoApprover()
        self.step_s, self.steps_per_tick = step_s, steps_per_tick
        self.strips = {i: lawnmower(cells) for i, cells in enumerate(grid_sectors(self.sim.world, len(self.sim.drones)))}

    def _dispatch_idle(self) -> None:
        for did, d in self.sim.drones.items():
            if d.status.value != "idle":
                continue
            left = [c for c in self.strips[did] if not self.sim.searched[c]]
            route = fit_route_to_battery(self.sim, d, left) if left else []
            if route:
                self.sim.api.scan_cells(did, route, ordered=True)
            elif left:
                self.sim.api.return_home(did)

    async def _check_sightings(self) -> None:
        for rec in self.state.by_status("new"):
            rec.vlm = await self.vlm.check(rec.s.crop_jpeg, rec.s.truth_victim)
            rec.status = "checked"
        for rec in rank_all(self.state):
            if rec.status == "checked" and rec.vlm.person and rec.rank_score >= APPROVAL_THRESHOLD:
                self.state.request_approval(rec.s.sid, "fixed-plan rule")

    @property
    def done(self) -> bool:
        w = self.sim.world
        if all(v.found for v in w.victims) or self.sim.t >= self.settings.mission.max_steps * self.step_s:
            return True
        return self.sim.pass_complete and self.sim.pass_no >= self.settings.mission.max_passes

    async def run(self) -> MissionResult:
        while not self.done:
            if self.sim.pass_complete:          # fixed rule: fly the whole grid again
                self.sim.reopen([(r, c) for r in range(self.sim.world.size) for c in range(self.sim.world.size)])
            self._dispatch_idle()
            for _ in range(self.steps_per_tick):
                self.sim.step(self.step_s)
                self.sim.pop_events()
            self.state.ingest(self.sim.radio.drain())
            await self._check_sightings()
            self.approver.poll(self.state)
        st = self.state
        return MissionResult(
            found_all=all(v.found for v in self.sim.world.victims), t_end_min=round(self.sim.t / 60, 1),
            found_t_min={k: round(v / 60, 1) for k, v in st.found_t.items()}, coverage=round(self.sim.coverage, 3),
            sightings=len(st.sightings), approvals_requested=len(st.approvals),
            false_approvals=sum(1 for sid, a in st.approvals.items()
                                if a.get("decision") and st.sightings[sid].s.truth_victim is None),
            llm_calls=0, vlm_calls=self.vlm.calls, radio_kb=round(self.sim.radio.total_bytes / 1024, 1),
            unsafe_blocked=sum(1 for v in self.sim.gate.log if not v.approved))
