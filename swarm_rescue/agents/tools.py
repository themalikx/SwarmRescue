"""Function tools for each agent. Every tool works on the shared MissionState.

Tools return JSON strings so the language model can read them.
"""

from __future__ import annotations

import functools
import json
import math

import numpy as np
from agent_framework import tool
from sklearn.cluster import DBSCAN

from ..llm.clients import VLMChecker
from ..sim.probability import probability_map
from ..sim.sectors import partition_area
from ..sim.world import Cell
from ..mission.description import match_bonus
from ..mission.state import MissionState, distance_from_home
from ..mission.vlm_check import check_sighting
from .brief import STANDARD_BROADCAST, build_brief, check_broadcast
from ..mission.watch import start_watch, watcher_of


def _locked(state: MissionState):
    """Agent Framework may run parallel tool calls in worker threads; serialise access to the
    shared mission state (and the simulator behind it)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with state.lock:
                return fn(*args, **kwargs)
        return wrapper
    return deco


def _j(obj) -> str:
    return json.dumps(obj, default=str)


def fit_route_to_battery(sim, d, cells: list[Cell]) -> list[Cell]:
    """Longest prefix of the lawnmower route (started from the nearest end) that leaves the
    safety reserve after flying it and returning home. Mirrors the SafetyGate's battery rule."""
    from ..sim.sectors import lawnmower
    path = lawnmower(cells)
    if not path:
        return []
    pts = [sim.world.cell_center(c) for c in path]
    if math.dist((d.x, d.y), pts[-1]) < math.dist((d.x, d.y), pts[0]):
        path, pts = path[::-1], pts[::-1]
    budget = (d.battery - sim.settings.battery_reserve - 0.03) * d.battery_seconds * d.speed   # metres
    used, prev, keep = 0.0, (d.x, d.y), 0
    for p in pts:
        used += math.dist(prev, p)
        if used + math.dist(p, d.home) > budget:
            break
        prev, keep = p, keep + 1
    return path[:keep]


def dispatcher_tools(state: MissionState) -> list:
    sim = state.sim

    @tool
    @_locked(state)
    def plan_search(n_sectors: int) -> str:
        """Build the probability map from the last-seen point and terrain, then split the most likely
        area into n_sectors sectors (one per drone). Returns a summary of each sector."""
        n_sectors = max(1, min(int(n_sectors), len(sim.drones)))
        state.prob = probability_map(sim.world)
        state.sectors = partition_area(sim.world, state.prob, n_sectors, seed=sim.settings.seed)
        state.record("plan_search", n_sectors=n_sectors)
        return _j({"last_seen_cell": sim.world.last_seen, "sectors": state.sector_summary()})

    def _assign(drone_id: int, sector: int) -> str:
        if not state.sectors:
            return _j({"approved": False, "reason": "call plan_search first"})
        if not 0 <= sector < len(state.sectors):
            return _j({"approved": False, "reason": f"no sector {sector}"})
        cells = [c for c in state.sectors[sector] if not sim.searched[c]]
        return _fly(drone_id, cells, sector)

    @tool
    @_locked(state)
    def assign_sector(drone_id: int, sector: int) -> str:
        """Send a drone to search the unsearched cells of a sector (lawnmower pattern).
        The command passes the safety gate; the result says whether it was approved and why."""
        return _assign(int(drone_id), int(sector))

    def _fly(drone_id: int, cells: list[Cell], sector: int | None) -> str:
        d = sim.drones.get(drone_id)
        if d is None:
            return _j({"approved": False, "reason": f"no drone {drone_id}"})
        if d.status.value in ("charging", "returning"):
            return _j({"approved": False, "reason": f"drone {drone_id} is {d.status.value}"})
        if not cells:
            return _j({"approved": False, "reason": "nothing left to search there"})
        # Planning (not safety): keep only as much of the route as this battery can fly,
        # nearest cells first, so the safety gate sees a route it can accept.
        cells = fit_route_to_battery(sim, d, cells)
        if not cells:
            v = sim.api.return_home(drone_id)
            state.record("flight_command", drone_id=drone_id, sector=sector, cells=0,
                         approved=v.approved, reason="battery too low for any route: sent home to swap")
            return _j({"drone_id": drone_id, "approved": False,
                       "reason": "battery too low for any route; drone sent home to swap battery"})
        v = sim.api.scan_cells(drone_id, cells, ordered=True)
        if v.approved and sector is not None:
            state.drone_sector[drone_id] = sector
        state.record("flight_command", drone_id=drone_id, sector=sector, cells=len(cells),
                     approved=v.approved, reason=v.reason)
        return _j({"drone_id": drone_id, "sector": sector, "cells": len(cells),
                   "approved": v.approved, "reason": v.reason})

    @tool
    @_locked(state)
    def reassign_drone(drone_id: int) -> str:
        """Re-plan one drone: send it to the sector with the most unsearched probability that no other
        drone is flying. If every sector is busy, it takes the far half of the busiest one."""
        if not state.sectors:
            return _j({"approved": False, "reason": "call plan_search first"})
        summary = state.sector_summary()
        free = [s for s in summary if s["cells_left"] and not [d for d in s["flown_by"] if d != drone_id]]
        if free:
            best = max(free, key=lambda s: s["probability_left"])
            return _assign(int(drone_id), best["sector"])
        busy = max(summary, key=lambda s: s["probability_left"])
        if not busy["cells_left"]:
            # Planned area done: widen the search with a compact block around the most probable
            # unsearched cell that no other drone is already heading to.
            taken = {c for o in sim.drones if o != drone_id for c in sim.remaining_cells(o)}
            left = [tuple(map(int, c)) for c in np.argwhere(~sim.searched) if tuple(map(int, c)) not in taken]
            if not left:
                return _j({"approved": False, "reason": "whole area searched"})
            anchor = max(left, key=lambda c: state.prob[c])
            block = sorted(left, key=lambda c: (c[0] - anchor[0]) ** 2 + (c[1] - anchor[1]) ** 2)[:80]
            return _fly(drone_id, block, None)
        cells = [c for c in state.sectors[busy["sector"]] if not sim.searched[c]]
        return _fly(drone_id, cells[len(cells) // 2:], busy["sector"])

    @tool
    @_locked(state)
    def plan_second_pass(fraction: float = 0.35) -> str:
        """After the whole area has been searched once without a confirmed find: choose the cells
        most worth a second look (likely AND densely forested, where people are easily missed),
        open them for searching again and split them into one sector per drone."""
        if state.prob is None:
            state.prob = probability_map(sim.world)
        fraction = float(min(max(fraction, 0.1), 0.6))
        score = state.prob * (0.3 + sim.world.canopy)
        n_cells = int(score.size * fraction)
        flat = np.argsort(score, axis=None)[::-1][:n_cells]
        cells = [tuple(int(v) for v in np.unravel_index(i, score.shape)) for i in flat]
        sim.reopen(cells)
        mask = np.zeros_like(score)
        for c in cells:
            mask[c] = score[c]
        state.sectors = partition_area(sim.world, mask / mask.sum(), len(sim.drones), coverage=0.9999,
                                       seed=sim.settings.seed + sim.pass_no)
        state.drone_sector.clear()
        state.record("plan_second_pass", cells=len(cells), pass_no=sim.pass_no)
        return _j({"pass": sim.pass_no, "cells_to_search_again": len(cells), "sectors": state.sector_summary()})

    @tool
    @_locked(state)
    def get_drone_status() -> str:
        """Position, battery, status and remaining cells for every drone, plus sector progress."""
        return _j({"drones": state.drone_status(), "sectors": state.sector_summary()})

    return [plan_search, assign_sector, reassign_drone, plan_second_pass, get_drone_status]


def rank_all(state: MissionState) -> list:
    """Score every checked sighting (onboard score + vision verdict + repeat sightings of the same
    spot, merged with DBSCAN at 40 m, + a small bonus when it matches the person's description).
    Returns them best first. Nothing is removed, and a mismatch never lowers the score."""
    recs = [r for r in state.sightings.values() if r.vlm is not None]
    if not recs:
        return []
    xy = np.array([[r.s.x, r.s.y] for r in recs])
    labels = DBSCAN(eps=40, min_samples=1).fit(xy).labels_
    counts = {lab: int((labels == lab).sum()) for lab in set(labels)}
    for r, lab in zip(recs, labels):
        v = r.vlm
        p_person = v.confidence if v.person else 1 - v.confidence
        r.cluster = int(lab)
        r.rank_score = min(1.0, 0.35 * r.s.score + 0.65 * p_person + 0.05 * (counts[lab] - 1)
                           + (match_bonus(v.match) if v.person else 0.0))
    return sorted(recs, key=lambda r: -r.rank_score)


APPROVAL_THRESHOLD = 0.6


def vision_tools(state: MissionState, vlm: VLMChecker) -> list:
    @tool
    @_locked(state)
    def list_new_sightings() -> str:
        """Onboard detections that have not been checked yet."""
        return _j([r.public() for r in state.by_status("new")])

    @tool
    async def verify_with_vlm(sighting_id: int) -> str:
        """Ask the vision-language model about this sighting's crop. The mission already checks
        every new sighting in code, so this is only needed if one is still unchecked."""
        rec = state.sightings.get(int(sighting_id))
        if rec is None:
            return _j({"error": f"no sighting {sighting_id}"})
        await check_sighting(state, vlm, rec)
        return _j(rec.public())

    @tool
    @_locked(state)
    def rank_sightings() -> str:
        """Merge sightings of the same spot (DBSCAN, 40 m) and rank all checked sightings, most
        convincing first. Nothing is deleted; low-ranked sightings stay visible to the human."""
        return _j({"ranked": [r.public() for r in rank_all(state) if r.status in ("checked", "awaiting_human")][:10]})

    return [list_new_sightings, verify_with_vlm, rank_sightings]


def commander_tools(state: MissionState) -> list:
    @tool
    @_locked(state)
    def get_mission_status() -> str:
        """Overall mission picture: time, coverage, drones, sighting counts and pending approvals."""
        return _j(state.summary())

    @tool
    @_locked(state)
    def request_human_approval(sighting_id: int, summary: str) -> str:
        """Ask the human incident commander to approve a sighting before anyone is told to act on it.
        The drones keep searching while the human decides; if approved, a drone flies to the spot."""
        out = state.request_approval(int(sighting_id), summary)
        if out.startswith("approval requested"):
            if state.sim.settings.watch_while_waiting:
                out += "; " + start_watch(state, int(sighting_id))
            else:
                out += "; the drones keep searching, and a drone flies to the spot if the human approves"
        return out

    return [get_mission_status, request_human_approval]


def _approved(state: MissionState, sid: int):
    rec = state.sightings.get(int(sid))
    return rec if rec is not None and rec.status == "approved" else None


def send_broadcast(state: MissionState, sid: int, text: str) -> str:
    """Play a checked message to the lost person (approved sightings only)."""
    rec = _approved(state, sid)
    if rec is None:
        return "refused: this sighting has not been approved by the human"
    did = watcher_of(state, rec.s.sid)
    if did is None:
        via = f"drone {rec.s.drone_id}"
    else:
        d = state.sim.drones[did]
        there = math.dist((d.x, d.y), (rec.s.x, rec.s.y)) <= 60
        via = f"drone {did} ({'circling overhead' if there else 'flying to the spot, plays it on arrival'})"
    text, changed = check_broadcast(state, rec, text)
    state.messages.append({"t": state.t, "to": "lost person", "via": via, "sighting_id": rec.s.sid, "text": text})
    state.record("broadcast", sighting_id=rec.s.sid, text=text, via=via, changed=changed)
    return f"broadcast via {via}" + (f" ({changed})" if changed else "")


def send_brief(state: MissionState, sid: int, note: str = "") -> str:
    """Send the rescue team the brief, written from facts (approved sightings only)."""
    rec = _approved(state, sid)
    if rec is None:
        return "refused: this sighting has not been approved by the human"
    msg, dropped = build_brief(state, rec, note)
    state.messages.append({"t": state.t, "to": "ground team", "via": "radio", "sighting_id": rec.s.sid, "text": msg})
    state.record("notify_team", sighting_id=rec.s.sid, text=msg, note=note, note_dropped=dropped)
    dist, bearing = distance_from_home(state, rec.s.x, rec.s.y)
    return (f"ground team notified: {dist:.0f} m from base, bearing {bearing:.0f} deg"
            + (f" ({dropped})" if dropped else ""))


def send_without_ai(state: MissionState, sid: int) -> None:
    """The human approved a sighting while the AI is away: code sends the standard message and
    the fact-based brief, so the rescue does not wait for a model. Skips what was already sent."""
    sent = {m["to"] for m in state.messages if m["sighting_id"] == sid}
    if "lost person" not in sent:
        send_broadcast(state, sid, STANDARD_BROADCAST)
    if "ground team" not in sent:
        send_brief(state, sid)


def comms_tools(state: MissionState) -> list:
    @tool
    @_locked(state)
    def broadcast_message(sighting_id: int, text: str) -> str:
        """Play a short, calm message to the lost person through the drone at the approved spot.
        Do not describe the person or the place: anything not in the mission's facts is replaced
        by the standard message."""
        return send_broadcast(state, sighting_id, text)

    @tool
    @_locked(state)
    def notify_ground_team(sighting_id: int, note: str = "") -> str:
        """Send the ground rescue team the brief for an approved sighting. The system writes the facts
        itself (position, terrain, what the vision model saw, the description, the marker drone).
        `note`: at most one short sentence of practical advice; it must not describe the person or the
        place, or it is removed."""
        return send_brief(state, sighting_id, note)

    return [broadcast_message, notify_ground_team]
