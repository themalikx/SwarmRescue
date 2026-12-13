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
from ..mission.watch import watcher_of
from .map_view import draw_map


class MissionRunner:
    def __init__(self, settings: Settings, run_dir=None, detector: str = "simulated", images=None, area=None):
        self.mission = Mission(settings, approver=DashboardApprover(), run_dir=run_dir,
                               detector=detector, images=images, area=area)
        self.area = area
        self.detector = detector
        self.images_name = getattr(self.mission.sim.sensor, "scene_name", "synthetic")
        self.speed = 2.0               # steps per second (upper bound)
        self.paused = True
        self.show_truth = False
        self.error: str | None = None
        self.snapshot: dict = {}
        self.step_seconds = 0.0        # how long the last step took
        self._decisions: list[tuple[int, bool]] = []
        self.decided: set[int] = set()   # sighting ids the human has clicked (shown at once)
        self._refresh = True
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ called by the page
    def decide(self, sid: int, approved: bool) -> None:
        self.decided.add(sid)
        self._decisions.append((sid, approved))
        self._refresh = True

    def refresh(self) -> None:
        self._refresh = True

    def stop(self) -> None:
        self._stop = True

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
                stepped = False
                if not self.paused and not self.mission.done:
                    loop.run_until_complete(self.mission.tick())
                    self.step_seconds = time.perf_counter() - t0
                    stepped = True
                if stepped or self._refresh:
                    self._refresh = False
                    self.snapshot = self._build_snapshot()
                wait = (1.0 / max(self.speed, 0.1)) - (time.perf_counter() - t0) if stepped else 0.1
                time.sleep(max(0.02, wait))
        except Exception as e:   # noqa: BLE001 - shown in the dashboard
            self.error = repr(e)
            self.snapshot = self._build_snapshot()
        finally:
            loop.close()

    def _build_snapshot(self) -> dict:
        m = self.mission
        st = m.state
        fig = draw_map(st, show_truth=self.show_truth, figsize=(7, 7))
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
                            "vlm": (rec.vlm.person, rec.vlm.confidence, rec.vlm.reason) if rec.vlm else None})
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
            "drones": st.drone_status(),
            "transcript": list(m.transcript[-15:]),
            "gate_checked": len(m.sim.gate.log),
            "gate_rejected": [{"drone": v.command.drone_id if v.command else None,
                               "action": v.command.action if v.command else None, "reason": v.reason}
                              for v in m.sim.gate.log if not v.approved][-20:],
        }

    def result(self) -> dict:
        return asdict(self.mission.result())
