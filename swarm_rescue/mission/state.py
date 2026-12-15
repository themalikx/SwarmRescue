"""Shared mission state: the single source of truth every agent reads.

Holds sightings and their checks, approval requests and decisions, messages
sent, and a mission log (kept in memory and written to SQLite).
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..llm.clients import VLMVerdict
from ..sim.simulator import Simulator
from ..sim.world import Cell
from ..vision.onboard import Sighting
from .ai_calls import AICallLog


@dataclass
class SightingRecord:
    s: Sighting
    received_t: float
    status: str = "new"          # new -> checked -> awaiting_human -> approved | dismissed
    vlm: VLMVerdict | None = None
    rank_score: float = 0.0
    cluster: int = -1
    vlm_attempts: int = 0        # times the vision model was asked (a failed call is retried)

    def public(self) -> dict:
        """What agents and the dashboard see (no ground truth)."""
        d = {"sighting_id": self.s.sid, "drone_id": self.s.drone_id, "cell": list(self.s.cell),
             "x_m": round(self.s.x), "y_m": round(self.s.y), "onboard_score": round(self.s.score, 2),
             "status": self.status, "rank_score": round(self.rank_score, 2), "cluster": self.cluster}
        if self.vlm:
            d["vlm"] = {"person": self.vlm.person, "confidence": round(self.vlm.confidence, 2), "reason": self.vlm.reason}
            if self.vlm.match:
                d["vlm"]["matches_description"] = self.vlm.match
        return d


class MissionLog:
    def __init__(self, db_path: Path | None):
        self.rows: list[dict] = []
        self.db = None
        self._lock = threading.Lock()   # tools may run in parallel worker threads
        if db_path:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(db_path), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS log (t REAL, wall REAL, kind TEXT, data TEXT)")

    def add(self, t: float, kind: str, data: dict) -> None:
        row = {"t": round(t, 1), "kind": kind, **data}
        with self._lock:
            self.rows.append(row)
            if self.db:
                self.db.execute("INSERT INTO log VALUES (?,?,?,?)",
                                (float(t), time.time(), kind, json.dumps(data, default=str)))
                self.db.commit()


@dataclass
class MissionState:
    sim: Simulator
    log: MissionLog = field(default_factory=lambda: MissionLog(None))
    calls: AICallLog = field(default_factory=AICallLog)            # every AI call, for the dashboard
    sightings: dict[int, SightingRecord] = field(default_factory=dict)
    approvals: dict[int, dict] = field(default_factory=dict)       # sid -> {summary, requested_t, decision}
    messages: list[dict] = field(default_factory=list)
    prob: np.ndarray | None = None
    sectors: list[list[Cell]] = field(default_factory=list)
    drone_sector: dict[int, int] = field(default_factory=dict)
    found_t: dict[int, float] = field(default_factory=dict)       # victim id -> time confirmed
    llm_calls: int = 0
    llm_seconds: float = 0.0      # total time spent waiting for the agents' model
    person_description: str = ""  # from the search team; data for the vision model, never instructions
    watchers: dict[int, int] = field(default_factory=dict)        # drone id -> sighting it circles over
    watchers_extra: dict[int, set] = field(default_factory=dict)  # drone id -> other sightings at that spot
    relooks: dict[int, dict] = field(default_factory=dict)        # sighting id -> "look again" request
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def t(self) -> float:
        return self.sim.t

    def record(self, kind: str, **data: Any) -> None:
        self.log.add(self.t, kind, data)

    # ---------------------------------------------------------- sightings
    def ingest(self, packets) -> list[int]:
        new = []
        for p in packets:
            if p.kind == "detection" and isinstance(p.payload, Sighting):
                rec = SightingRecord(p.payload, self.t)
                self.sightings[p.payload.sid] = rec
                new.append(p.payload.sid)
        if new:
            self.record("sightings_received", ids=new)
        return new

    def by_status(self, *statuses: str) -> list[SightingRecord]:
        with self.lock:              # the agents may work on another thread (live mode)
            return [r for r in self.sightings.values() if r.status in statuses]

    # ---------------------------------------------------------- approvals
    def request_approval(self, sid: int, summary: str) -> str:
        with self.lock:
            rec = self.sightings.get(sid)
            if rec is None:
                return f"no sighting {sid}"
            if rec.status in ("awaiting_human", "approved", "dismissed"):
                return f"sighting {sid} already {rec.status}"
            if rec.vlm is None:
                return f"sighting {sid} has not been checked by the Vision Analyst yet"
            rec.status = "awaiting_human"
            self.approvals[sid] = {"summary": summary, "requested_t": self.t, "decision": None}
            self.record("approval_requested", sighting_id=sid, summary=summary)
            return f"approval requested for sighting {sid}; the human will decide"

    def decide(self, sid: int, approved: bool, by: str = "human") -> None:
        """Called by the human (dashboard) or by the evaluation's auto-approver."""
        with self.lock:
            rec = self.sightings[sid]
            a = self.approvals.setdefault(sid, {"summary": "", "requested_t": self.t})
            a.update(decision=approved, decided_t=self.t, by=by)
            rec.status = "approved" if approved else "dismissed"
            self.record("human_decision", sighting_id=sid, approved=approved, by=by)
            if approved and rec.s.truth_victim is not None:
                self.found_t.setdefault(rec.s.truth_victim, self.t)
                self.sim.world.victims[rec.s.truth_victim].found = True

    def pending_approvals(self) -> list[int]:
        with self.lock:
            return [sid for sid, a in self.approvals.items() if a.get("decision") is None]

    # ---------------------------------------------------------- status
    def drone_status(self) -> list[dict]:
        out = []
        for d in self.sim.drones.values():
            status = d.status.value
            if status == "charging" and not d.swap_ready:
                status = "waiting_for_battery"
            elif d.did in self.watchers:
                status = f"watching sighting {self.watchers[d.did]}"
            out.append({"drone_id": d.did, "status": status, "battery": round(d.battery, 2),
                        "x_m": round(d.x), "y_m": round(d.y), "sector": self.drone_sector.get(d.did),
                        "cells_left": len(self.sim.remaining_cells(d.did)), "link_ok": d.link_ok})
        return out

    def sector_summary(self) -> list[dict]:
        out = []
        for i, cells in enumerate(self.sectors):
            left = [c for c in cells if not self.sim.searched[c]]
            mass = float(sum(self.prob[c] for c in left)) if self.prob is not None else 0.0
            flown_by = [d for d, s in self.drone_sector.items()
                        if s == i and self.sim.drones[d].status.value in ("flying", "hovering")]
            out.append({"sector": i, "cells_left": len(left), "probability_left": round(mass, 3), "flown_by": flown_by})
        return out

    def summary(self) -> dict:
        return {
            "t_minutes": round(self.t / 60, 1),
            "coverage": round(self.sim.coverage, 3),
            "drones": self.drone_status(),
            "sightings": {k: len(self.by_status(k)) for k in ("new", "checked", "awaiting_human", "approved", "dismissed")},
            "pending_approvals": self.pending_approvals(),
            "approved_locations": [{"sighting_id": r.s.sid, "x_m": round(r.s.x), "y_m": round(r.s.y),
                                    **self.latlon(r.s.x, r.s.y)} for r in self.by_status("approved")],
            "batteries_at_base": self.sim.bank.status(),
        }

    def latlon(self, x: float, y: float) -> dict:
        """{"lat": .., "lon": ..} when the mission is placed on a real map, else {}."""
        geo = getattr(self.sim.world, "geo", None)
        if geo is None:
            return {}
        lat, lon = geo.to_latlon(x, y)
        return {"lat": round(lat, 6), "lon": round(lon, 6)}


def distance_from_home(state: MissionState, x: float, y: float) -> tuple[float, float]:
    hx, hy = state.sim.world.home
    return math.hypot(x - hx, y - hy), (math.degrees(math.atan2(x - hx, hy - y)) + 360) % 360
