"""Runs a Mission in a background thread for the Streamlit dashboard.

The page never waits for the mission: after every step the mission thread
builds a *snapshot* (the map as a PNG plus plain lists and numbers) and the page
only shows the latest one. The human's Approve / Dismiss clicks are queued and
applied before the next step. This keeps the page responsive even when a step
takes seconds (real YOLO on real photos, or a slow remote model).
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
from dataclasses import asdict

import matplotlib.pyplot as plt

from ..config import Settings
from ..mission.approval import DashboardApprover
from ..mission.orchestrator import Mission
from ..mission.relook import request_relook
from ..mission.watch import watcher_of
from .map_view import draw_map


class MissionRunner:
    def __init__(self, settings: Settings, run_dir=None, images=None, area=None,
                 live: bool = True):
        self.mission = Mission(settings, approver=DashboardApprover(), run_dir=run_dir,
                               images=images, area=area)
        self.area = area
        self.detector = self.mission.sim.sensor.detector_name
        self.images_name = self.mission.sim.sensor.scene_name
        self.speed = 2.0               # steps per second (upper bound)
        # drones keep flying while the AI thinks (False: the mission clock waits for the models).
        # Fixed per mission: the model clients stay on one thread for the whole mission.
        self.live = live
        self.paused = True
        self.show_truth = False
        self.error: str | None = None
        self.snapshot: dict = {}
        self.step_seconds = 0.0        # how long the last step took
        self._decisions: list[tuple[int, bool]] = []
        self._actions: list[tuple[str, int | None]] = []     # look again / end, applied by the mission thread
        self.notes: dict[int, str] = {}                       # sighting id -> last "look again" answer
        self.show_prob = False         # map layers
        self.show_dismissed = False
        self.show_routes = True
        self._minimaps: dict[int, bytes] = {}
        self.decided: set[int] = set()   # sighting ids the human has clicked (shown at once)
        self._refresh = True
        self._stop = False
        self._last_snapshot = 0.0
        self.min_redraw_s = 0.4        # redraw the map at most this often while the drones move
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ called by the page
    def decide(self, sid: int, approved: bool) -> None:
        self.decided.add(sid)
        self._decisions.append((sid, approved))
        self._refresh = True

    def look_again(self, sid: int) -> None:
        """Ask for a fresh picture of a sighting (a drone flies there)."""
        self._actions.append(("look_again", sid))
        self._refresh = True

    def end_mission(self) -> None:
        """Stop the mission: all drones return to base."""
        self._actions.append(("end", None))
        self._refresh = True

    def refresh(self) -> None:
        self._refresh = True

    def stop(self) -> None:
        self._stop = True

    @property
    def stopped(self) -> bool:
        return self._stop

    # ------------------------------------------------------------ mission thread
    def _loop(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            while not self._stop:
                t0 = time.perf_counter()
                while self._decisions:
                    sid, ok = self._decisions.pop(0)
                    self.mission.state.decide(sid, ok, by="human (dashboard)")
                    self._refresh = True
                while self._actions:
                    kind, sid = self._actions.pop(0)
                    with self.mission.state.lock:
                        if kind == "look_again":
                            self.notes[sid] = request_relook(self.mission.state, sid)
                        elif kind == "end":
                            self.mission.end("the human (dashboard)")
                    self._refresh = True
                stepped = False
                if not self.paused and not self.mission.done:
                    run = self.mission.live_tick if self.live else self.mission.tick
                    loop.run_until_complete(run(on_step=self._paced(t0)))
                    self.step_seconds = time.perf_counter() - t0
                    stepped = True
                elif self.mission.done and self.mission.wind_down():     # also when the mission was paused
                    self.step_seconds = time.perf_counter() - t0
                    stepped = True              # drones flying back to base after the end
                if stepped or self._refresh:
                    self._refresh = False
                    self.snapshot = self._build_snapshot()
                wait = (1.0 / max(self.speed, 0.1)) - (time.perf_counter() - t0) if stepped else 0.1
                # keep the event loop turning, so the agents' background work (live mode) goes on
                # even while paused, and a model call already sent does not time out
                loop.run_until_complete(asyncio.sleep(max(0.02, wait)))
        except Exception as e:   # noqa: BLE001 - shown in the dashboard
            self.error = repr(e)
            self.snapshot = self._build_snapshot()
        finally:
            self.mission.close()
            loop.close()

    def _paced(self, t0: float):
        """Called after each small simulation step inside a tick: spreads the tick's steps over
        the time one tick may take at the chosen speed, and redraws the map now and then,
        so the drones are seen moving instead of jumping."""
        n = self.mission.steps_per_tick
        state = {"i": 0}

        def on_step() -> None:
            state["i"] += 1
            due = t0 + state["i"] / (max(self.speed, 0.1) * n)
            if time.perf_counter() - self._last_snapshot >= self.min_redraw_s:
                self.snapshot = self._build_snapshot()
            return max(0.0, due - time.perf_counter())   # the mission waits this long
        return on_step

    def _build_snapshot(self) -> dict:
        with self.mission.state.lock:      # the agents may be changing the state on their thread
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        self._last_snapshot = time.perf_counter()
        m = self.mission
        st = m.state
        fig = draw_map(st, show_truth=self.show_truth, figsize=(7, 7), show_prob=self.show_prob,
                       show_dismissed=self.show_dismissed, show_routes=self.show_routes)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        w = m.sim.world
        pending = []
        for sid in st.pending_approvals():
            rec = st.sightings[sid]
            pending.append({"sid": sid, "summary": st.approvals[sid]["summary"], "crop": rec.s.crop_jpeg,
                            "score": rec.s.score, "drone": rec.s.drone_id, "x": rec.s.x, "y": rec.s.y,
                            "rank": rec.rank_score, "requested_t": st.approvals[sid]["requested_t"],
                            "watcher": watcher_of(st, sid), "latlon": st.latlon(rec.s.x, rec.s.y),
                            "match": rec.vlm.match if rec.vlm else None,
                            "vlm": (rec.vlm.person, rec.vlm.confidence, rec.vlm.reason) if rec.vlm else None,
                            "minimap": self._minimap(sid, rec.s.x, rec.s.y),
                            "relook": self._relook_view(sid)})
        pending.sort(key=lambda p: -p["rank"])          # most convincing first
        decided = [{"sighting_id": sid, "decision": "approved" if a["decision"] else "dismissed",
                    "waited_min": round((a.get("decided_t", st.t) - a["requested_t"]) / 60, 1),
                    "by": a.get("by", "")}
                   for sid, a in st.approvals.items() if a.get("decision") is not None]
        return {
            "status": "finished" if m.done else ("paused" if self.paused else "running"),
            "t_min": st.t / 60, "coverage": m.sim.coverage, "n_sightings": len(st.sightings),
            "llm_calls": st.llm_calls, "found": sum(v.found for v in w.victims), "victims": len(w.victims),
            "timing": m.timing(), "step_s": self.step_seconds,
            "map_png": buf.getvalue(),
            "pending": pending,
            "decided": decided[-10:],
            "bank": m.sim.bank.status(),
            "place": w.place,
            "messages": list(reversed(st.messages[-8:])),
            "ranked": sorted((r.public() for r in st.sightings.values()), key=lambda r: -r["rank_score"]),
            "crops": {sid: r.s.crop_jpeg for sid, r in st.sightings.items()},
            # test-data label (evaluation only): shown in the dashboard when "show true position" is on
            "labelled": ({sid: r.s.truth_victim is not None for sid, r in st.sightings.items()}
                         if self.show_truth else {}),
            "drones": [{**d, **st.latlon(d["x_m"], d["y_m"])} for d in st.drone_status()],
            "phase": m.phase,
            "end_reason": m.end_reason,
            "ai_down": dict(m.ai_down) if m.ai_down and not m.done else None,
            "unchecked": len(st.by_status("new")),
            "summary": self._summary() if m.done else None,
            "waiting": len(st.pending_approvals()),
            "transcript": list(m.transcript[-15:]),
            "gate_checked": len(m.sim.gate.log),
            "gate_rejected": [{"drone": v.command.drone_id if v.command else None,
                               "action": v.command.action if v.command else None, "reason": v.reason}
                              for v in m.sim.gate.log if not v.approved][-20:],
        }

    def _relook_view(self, sid: int) -> dict | None:
        """What the card shows about "look again": status text and the new picture(s)."""
        st = self.mission.state
        r = st.relooks.get(sid)
        if r is None:
            return None
        crops = [st.sightings[n].s.crop_jpeg for n in r["new_sids"] if n in st.sightings]
        return {"status": r["status"], "result": r["result"], "crops": crops, "new_sids": list(r["new_sids"])}

    def _minimap(self, sid: int, x: float, y: float, half_m: float = 200.0) -> bytes | None:
        """A small piece of the map around a sighting (about 400 m across), with a red ring."""
        if sid in self._minimaps:
            return self._minimaps[sid]
        w = self.mission.sim.world
        if w.basemap is None:
            return None
        from PIL import Image, ImageDraw
        img = Image.fromarray(w.basemap)
        k = img.width / w.extent_m                      # pixels per metre
        box = (int((x - half_m) * k), int((y - half_m) * k), int((x + half_m) * k), int((y + half_m) * k))
        crop = img.crop(box).resize((240, 240))
        d = ImageDraw.Draw(crop)
        d.ellipse((108, 108, 132, 132), outline=(220, 30, 30), width=3)
        d.line((120, 100, 120, 140), fill=(220, 30, 30), width=1)
        d.line((100, 120, 140, 120), fill=(220, 30, 30), width=1)
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        self._minimaps[sid] = buf.getvalue()
        return self._minimaps[sid]

    def _summary(self) -> dict:
        r = self.mission.result()
        return {"reason": self.mission.end_reason, "t_min": r.t_end_min, "coverage": r.coverage,
                "sightings": r.sightings, "approvals": r.approvals_requested,
                "approved": len(self.mission.state.by_status("approved")),
                "false_approvals": r.false_approvals, "found": r.found_all,
                "found_t_min": r.found_t_min, "llm_calls": r.llm_calls, "vlm_calls": r.vlm_calls}

    def result(self) -> dict:
        return asdict(self.mission.result())
