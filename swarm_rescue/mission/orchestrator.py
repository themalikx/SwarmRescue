"""Event-driven mission loop.

The simulator runs continuously. The Commander is only called when something
happens (mission start, new sightings, a drone that needs a new job, a human
decision), which keeps model calls few and the drones' behaviour predictable.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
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
from .vlm_check import check_new_sightings
from .relook import maintain_relooks
from .watch import maintain_watchers, start_watch, watcher_of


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
        self.images_dir = run_dir / "sightings" if run_dir else None   # checked images, for review
        self.step_s, self.steps_per_tick = step_s, steps_per_tick
        self.started = False
        self.transcript: list[dict] = []
        self._announced: set[int] = set()
        self._idle_reported: dict[int, int] = {}     # drone -> tick when last reported idle
        self._tick = 0
        self._pass_announced = 0
        self.idle_retry_ticks = 4                     # remind the Commander every 2 min while idle
        self.phase = "flying"     # what the mission is doing now: flying | vision | agents (for the dashboard)
        self.ended_by: str | None = None              # set when someone ends the mission early
        self._events: list = []                       # drone events since the last bookkeeping
        self._thinking = None     # live mode: the agents' work (a Future on their own thread)
        self._agent_loop: asyncio.AbstractEventLoop | None = None   # live mode: that thread's loop
        self._queued: dict | None = None              # live mode: what happened while they worked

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

    # ------------------------------------------------------------------ one tick, step by step
    async def tick(self, on_step=None) -> None:
        """Advance the simulation one tick, then check new sightings and call the Commander if
        anything happened. The mission clock waits for the models (repeatable; used by tests and
        evaluation). on_step: optional callback after every small simulation step; it may return
        seconds to wait (the dashboard uses it to redraw the map and pace the drones)."""
        if not self.started:
            self.phase = "agents"
            await self.start()
        self.phase = "flying"
        for _ in range(self.steps_per_tick):
            self._step()
            wait = on_step() if on_step else None
            if wait:
                time.sleep(wait)
        self._receive()
        # Every new sighting goes to the vision model here, in code (not left to an agent's choice).
        # Only checked sightings are passed on to the Commander; a failed check is retried next tick.
        if self.state.by_status("new"):
            self.phase = "vision"
        new = await self._check_sightings()
        event = self._bookkeeping()
        if new:
            event["new_sightings"] = new
        if self._worth_asking(event):
            self.phase = "agents"
            await self._ask_commander(event)
        self.phase = "flying"

    # ------------------------------------------------------------------ live: fly while the AI thinks
    async def live_tick(self, on_step=None) -> None:
        """Like tick(), but the drones keep flying while the vision model and the agents work.
        Their work runs on its own thread (so drawing the map or moving the drones never slows
        it down); whatever happens meanwhile is collected and sent in the next update, as soon as
        the agents are free. Slow models now cost mission time, like in real life.
        on_step may return seconds to wait between steps (pacing). Shared data is guarded by
        state.lock on both sides."""
        if self._thinking is None and not self.started:
            self._thinking = self._on_agent_thread(self.start())
        for _ in range(self.steps_per_tick):
            with self.state.lock:
                self._step()
            wait = on_step() if on_step else None
            await asyncio.sleep(wait or 0)
        with self.state.lock:
            self._receive()
            self._queued = _merge_events(self._queued, self._bookkeeping())
        if self._thinking is not None and self._thinking.done():
            task, self._thinking = self._thinking, None
            task.result()                            # re-raise an error from the agents' work
        if self._thinking is None and self.started:
            event, self._queued = self._queued, None
            self._thinking = self._on_agent_thread(self._think(event or {}))

    def _on_agent_thread(self, coro):
        """Run the agents' work on their own thread and event loop (started on first use)."""
        if self._agent_loop is None:
            self._agent_loop = asyncio.new_event_loop()
            threading.Thread(target=self._agent_loop.run_forever, daemon=True, name="agents").start()
        return asyncio.run_coroutine_threadsafe(self._run_thinking(coro), self._agent_loop)

    def close(self) -> None:
        """Stop the agents' thread (live mode)."""
        loop, self._agent_loop = self._agent_loop, None
        if loop is None:
            return

        async def cancel_all() -> None:      # finish unfinished agent work cleanly, then stop
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            asyncio.run_coroutine_threadsafe(cancel_all(), loop).result(timeout=5)
        except Exception:  # noqa: BLE001 - closing anyway
            pass
        loop.call_soon_threadsafe(loop.stop)

    async def _run_thinking(self, coro) -> None:
        try:
            await coro
        finally:
            self.phase = "flying"

    async def _think(self, event: dict) -> None:
        """The slow part of a live tick: vision checks, then the Commander."""
        if self.state.by_status("new"):
            self.phase = "vision"
        new = await self._check_sightings()
        if new:
            event["new_sightings"] = new
        if event.get("idle_drones"):                  # drop drones that got a job meanwhile
            with self.state.lock:
                idle = [d for d in event["idle_drones"] if self.sim.drones[d].status.value == "idle"
                        and d not in self.state.watchers]
            if idle:
                event["idle_drones"] = idle
            else:
                event.pop("idle_drones")
        event["t_minutes"] = round(self.sim.t / 60, 1)
        if self._worth_asking(event):
            self.phase = "agents"
            await self._ask_commander(event)

    # ------------------------------------------------------------------ shared parts
    def _step(self) -> None:
        self.sim.step(self.step_s)
        self._events += self.sim.pop_events()

    def _receive(self) -> None:
        """Take in what the drones radioed during the steps."""
        self.state.ingest(self.sim.radio.drain())
        for e in self._events:
            self.state.record(f"drone_{e.kind}", drone_id=e.drone_id, detail=e.detail)

    async def _check_sightings(self) -> list[int]:
        new = await check_new_sightings(self.state, self.vlm, self.images_dir)
        if new:
            from ..agents.tools import rank_all      # local import avoids a cycle
            with self.state.lock:
                rank_all(self.state)
        return new

    def _bookkeeping(self) -> dict:
        """Human decisions, watch drones, idle drones and passes: the event for the Commander
        (without new sightings, which are added once the vision model has checked them)."""
        events, self._events = self._events, []
        self.approver.poll(self.state)
        maintain_watchers(self.state)
        maintain_relooks(self.state)
        decided = [sid for sid, a in self.state.approvals.items()
                   if a.get("decision") is not None and sid not in self._announced]
        self._announced.update(decided)
        approved = [sid for sid in decided if self.state.approvals[sid]["decision"]]
        for sid in approved:          # a drone flies to the approved spot: marker + loudspeaker
            if watcher_of(self.state, sid) is None:
                self.state.record("marker_sent", sighting_id=sid, result=start_watch(self.state, sid))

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
        if idle and not self._finished():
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
        return event

    @staticmethod
    def _worth_asking(event: dict) -> bool:
        return len(event) > 1 and set(event) != {"t_minutes", "n_drones"}

    def end(self, by: str = "the human", keep_markers: bool = False) -> None:
        """Stop the mission now: every flying drone returns to base, nothing more is sent.
        keep_markers: drones circling over an approved spot stay there for the rescuers."""
        if self.ended_by is not None:
            return
        with self.state.lock:
            self.ended_by = by
            for d in self.sim.drones.values():
                if keep_markers and d.did in self.state.watchers:
                    continue
                if d.status.value in ("flying", "hovering", "idle") and (d.x, d.y) != tuple(d.home):
                    self.sim.api.return_home(d.did)
            self.state.record("mission_ended", by=by)

    def _approvals_complete(self) -> bool:
        """End-on-approval: the human approved as many sightings as there are lost people,
        and every approval has reached the agents (so the messages were sent)."""
        if not self.settings.mission.end_on_approval:
            return False
        return len(self.state.by_status("approved")) >= len(self.sim.world.victims)

    @property
    def end_reason(self) -> str | None:
        """Why the mission is over (None while it runs)."""
        if not self.done:
            return None
        if self.ended_by is not None:
            return f"ended by {self.ended_by}"
        if self._approvals_complete():
            ids = ", ".join(f"#{r.s.sid}" for r in self.state.by_status("approved"))
            return f"you approved sighting {ids}; the rescuers take over"
        w = self.sim.world
        if all(v.found for v in w.victims):
            return "the lost person was found and approved"
        if self.sim.t >= self.settings.mission.max_steps * self.step_s:
            return "time limit reached"
        return f"the area was searched {self.sim.pass_no} times and nobody was confirmed"

    @property
    def done(self) -> bool:
        if self.ended_by is not None:
            return True
        # not finished while a human decision has not reached the Commander yet
        # (otherwise an approval would never be passed on to the Comms agent)
        if any(a.get("decision") is not None and sid not in self._announced
               for sid, a in self.state.approvals.items()):
            return False
        # live mode: not finished while the agents are still working or an approval waits for them
        if self._thinking is not None and not self._thinking.done():
            return False
        if self._queued and self._queued.get("approved"):
            return False
        if self._approvals_complete():
            return True
        return self._finished()

    def _finished(self) -> bool:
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


def _merge_events(a: dict | None, b: dict) -> dict:
    """Combine two Commander updates (live mode: things that happened while the agents worked)."""
    if not a:
        return b
    out = {**a, **b}
    for k in ("idle_drones", "approved", "low_battery"):
        if k in a or k in b:
            out[k] = sorted(set(a.get(k, [])) | set(b.get(k, [])))
    return out
