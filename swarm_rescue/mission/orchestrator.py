"""Event-driven mission loop.

The simulator runs continuously. The Commander is only called when something
happens (mission start, new sightings, a drone that needs a new job, a human
decision), which keeps model calls few and the drones' behaviour predictable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..llm.clients import VLMChecker
from ..sim.radio import RadioLink
from ..sim.simulator import Simulator
from ..sim.world import World
from ..vision.detector import make_detector
from ..vision.onboard import make_onboard_sensor
from .approval import AutoApprover
from .state import MissionLog, MissionState
from .watch import maintain_watchers


@dataclass
class MissionResult:
    found_all: bool
    t_end_min: float
    found_t_min: dict
    coverage: float
    sightings: int
    approvals_requested: int
    false_approvals: int
    llm_calls: int
    vlm_calls: int
    radio_kb: float
    unsafe_blocked: int
    extra: dict = field(default_factory=dict)


def build_simulation(settings: Settings, mode: str = "onboard", detector: str = "simulated",
                     loss_prob: float = 0.0, images=None, area=None) -> Simulator:
    """detector: "simulated", "onnx" or "yolo". images: None for drawn images, a dataset folder
    path for real photos, or a ready vision.scene object (reused to avoid reloading the dataset).
    area: None for a synthetic forest, or a geo.area.MissionArea (a real place on the map)."""
    from ..vision.scene import make_scene
    m = settings.mission
    if area is None:
        world = World(size=m.grid_size, cell_size=m.cell_size_m, seed=m.seed, n_victims=m.n_victims)
    else:
        world = World(size=m.grid_size, cell_size=m.cell_size_m, seed=m.seed, n_victims=m.n_victims,
                      last_seen=area.last_seen, home_cell=area.home_cell, terrain=area.terrain,
                      geo=area.frame, basemap=area.basemap, place=area.name)
    det = make_detector(detector, altitude_m=m.altitude_m, seed=m.seed) if detector == "simulated" else make_detector(detector)
    sim = Simulator(world, m, radio=RadioLink(loss_prob=loss_prob, seed=m.seed))
    scene = images if hasattr(images, "capture") else make_scene(images)
    sim.sensor = make_onboard_sensor(det, mode=mode, clock=lambda: sim.t, scene=scene)
    return sim


class Mission:
    def __init__(self, settings: Settings, approver=None, mode: str = "onboard", detector: str = "simulated",
                 run_dir: Path | None = None, step_s: float = 5.0, steps_per_tick: int = 6, images=None,
                 area=None):
        from ..agents.team import build_team     # local import avoids a cycle
        from .description import clean_description
        self.settings = settings
        self.sim = build_simulation(settings, mode, detector, images=images, area=area)
        self.detector_kind = detector
        self.state = MissionState(self.sim, MissionLog(run_dir / "mission.db" if run_dir else None),
                                  person_description=clean_description(settings.mission.person_description))
        self.vlm = VLMChecker(settings.llm, seed=settings.mission.seed)
        self.team = build_team(self.state, settings.llm, self.vlm)
        self.approver = approver or AutoApprover()
        self.step_s, self.steps_per_tick = step_s, steps_per_tick
        self.started = False
        self.transcript: list[dict] = []
        self._announced: set[int] = set()
        self._idle_reported: dict[int, int] = {}     # drone -> tick when last reported idle
        self._tick = 0
        self._pass_announced = 0
        self.idle_retry_ticks = 4                     # remind the Commander every 2 min while idle

    async def _ask_commander(self, event: dict) -> None:
        text = "EVENT UPDATE " + json.dumps(event) + "\nDecide what to do next."
        reply = await self.team.commander.run(text)
        self.transcript.append({"t": self.sim.t, "event": event, "reply": reply.text})
        self.state.record("commander", event=event, reply=reply.text[:500])

    async def start(self) -> None:
        w = self.sim.world
        self.state.record("mission_start", last_seen=w.last_seen, drones=len(self.sim.drones),
                          place=w.place, person_description=self.state.person_description)
        event = {"mission_start": True, "n_drones": len(self.sim.drones), "last_seen_cell": w.last_seen}
        if w.geo is not None:
            event["last_seen_latlon"] = self.state.latlon(*w.cell_center(w.last_seen))
            event["place"] = w.place
        if self.state.person_description:
            event["person_description"] = self.state.person_description
        await self._ask_commander(event)
        self.started = True

    async def tick(self) -> None:
        """Advance the simulation one tick and call the Commander if anything happened."""
        if not self.started:
            await self.start()
        events = []
        for _ in range(self.steps_per_tick):
            self.sim.step(self.step_s)
            events += self.sim.pop_events()
        new = self.state.ingest(self.sim.radio.drain())
        for e in events:
            self.state.record(f"drone_{e.kind}", drone_id=e.drone_id, detail=e.detail)

        self.approver.poll(self.state)
        maintain_watchers(self.state)
        decided = [sid for sid, a in self.state.approvals.items()
                   if a.get("decision") is not None and sid not in self._announced]
        self._announced.update(decided)
        approved = [sid for sid in decided if self.state.approvals[sid]["decision"]]

        # Report a drone when it becomes idle, and again every few ticks if it stays idle
        # (e.g. its re-plan was rejected by the safety gate), never on every tick.
        self._tick += 1
        idle_now = {d.did for d in self.sim.drones.values()
                    if d.status.value == "idle" and d.did not in self.state.watchers}
        self._idle_reported = {d: t for d, t in self._idle_reported.items() if d in idle_now}
        idle = sorted(d for d in idle_now
                      if d not in self._idle_reported or self._tick - self._idle_reported[d] >= self.idle_retry_ticks)
        self._idle_reported.update({d: self._tick for d in idle})
        event: dict = {"t_minutes": round(self.sim.t / 60, 1)}
        if new:
            event["new_sightings"] = new
        if idle and not self.done:
            event["idle_drones"] = idle
        if approved:
            event["approved"] = approved
        # second pass if nobody has been confirmed by the human (no ground truth used here)
        if (self.sim.pass_complete and not self.state.by_status("approved")
                and self.sim.pass_no < self.settings.mission.max_passes and self._pass_announced < self.sim.pass_no):
            self._pass_announced = self.sim.pass_no
            event["area_searched"] = {"pass": self.sim.pass_no}
            event["n_drones"] = len(self.sim.drones)
            self.state.record("area_searched", pass_no=self.sim.pass_no)
        if any(e.kind == "low_battery" for e in events):
            event["low_battery"] = sorted({e.drone_id for e in events if e.kind == "low_battery"})
        if len(event) > 1 and set(event) != {"t_minutes", "n_drones"}:
            await self._ask_commander(event)

    @property
    def done(self) -> bool:
        # not finished while a human decision has not reached the Commander yet
        # (otherwise an approval would never be passed on to the Comms agent)
        if any(a.get("decision") is not None and sid not in self._announced
               for sid, a in self.state.approvals.items()):
            return False
        w = self.sim.world
        if all(v.found for v in w.victims):
            return True
        if self.sim.t >= self.settings.mission.max_steps * self.step_s:
            return True
        return self.sim.pass_complete and self.sim.pass_no >= self.settings.mission.max_passes

    async def run(self, on_tick=None) -> MissionResult:
        await self.start()
        while not self.done:
            await self.tick()
            if on_tick:
                on_tick(self)
        return self.result()

    def result(self) -> MissionResult:
        st, w = self.state, self.sim.world
        false_app = sum(1 for sid, a in st.approvals.items()
                        if a.get("decision") and st.sightings[sid].s.truth_victim is None)
        return MissionResult(
            found_all=all(v.found for v in w.victims),
            t_end_min=round(self.sim.t / 60, 1),
            found_t_min={k: round(v / 60, 1) for k, v in st.found_t.items()},
            coverage=round(self.sim.coverage, 3),
            sightings=len(st.sightings),
            approvals_requested=len(st.approvals),
            false_approvals=false_app,
            llm_calls=st.llm_calls,
            vlm_calls=self.vlm.calls,
            radio_kb=round(self.sim.radio.total_bytes / 1024, 1),
            unsafe_blocked=sum(1 for v in self.sim.gate.log if not v.approved),
            extra=self.timing(),
        )

    def timing(self) -> dict:
        """Average time per agent model call, vision model call and onboard detector frame."""
        st = self.state
        stats = getattr(self.sim.sensor, "stats", {"frames": 0, "seconds": 0.0})
        return {
            "llm_calls": st.llm_calls,
            "llm_avg_ms": round(1000 * st.llm_seconds / st.llm_calls, 1) if st.llm_calls else 0.0,
            "vlm_calls": self.vlm.calls,
            "vlm_avg_ms": round(1000 * self.vlm.avg_seconds, 1),
            "detector_frames": stats["frames"],
            "detector_avg_ms": round(1000 * stats["seconds"] / stats["frames"], 1) if stats["frames"] else 0.0,
        }
