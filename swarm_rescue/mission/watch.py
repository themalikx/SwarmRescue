"""Watch drones: one drone circles over a spot as a marker and loudspeaker.

By default a drone is sent when the human approves a sighting (the other drones
keep searching while the human decides). With MissionSettings.watch_while_waiting
a drone circles over a sighting already while it waits for the human, which keeps
the person in view but takes that drone off the search. The other drones
keep searching. Every move still goes through the safety gate, and the
autopilot's battery failsafe ends a watch like any other flight.

Lifecycle (driven by the orchestrator every tick, see `maintain_watchers`):
  start_watch -> goto the spot -> hover 120 s, again and again while pending
  dismissed            -> released (becomes idle and gets new search work)
  approved             -> stays overhead as a marker for the ground team
  low battery / no gate -> released
"""

from __future__ import annotations

import math

from ..sim.drone import Status
from .state import MissionState

HOVER_S = 120.0          # the safety gate's longest single hover
SHARE_RADIUS_M = 60.0    # one watcher covers nearby sightings of the same spot
ARRIVED_M = 5.0


def _budget_ok(state: MissionState, d, x: float, y: float) -> bool:
    """Battery for the trip there, one hover, and the trip home, above the reserve."""
    need = (math.dist((d.x, d.y), (x, y)) / d.speed + HOVER_S + d.seconds_to_home_from(x, y)) / d.battery_seconds
    return d.battery - need >= state.sim.settings.battery_reserve + 0.02


def start_watch(state: MissionState, sid: int) -> str:
    """Send the nearest suitable drone to circle over a sighting. Returns a short note."""
    sim = state.sim
    rec = state.sightings.get(sid)
    if rec is None:
        return "no such sighting"
    x, y = rec.s.x, rec.s.y
    for did, other in state.watchers.items():
        o = state.sightings.get(other)
        if o is not None and math.dist((o.s.x, o.s.y), (x, y)) <= SHARE_RADIUS_M:
            state.watchers_extra.setdefault(did, set()).add(sid)
            return f"drone {did} is already circling over this spot"
    if len(state.watchers) >= sim.settings.max_watchers:
        return "no drone sent to circle over it (watch limit reached); the others keep searching"
    candidates = [d for d in sim.drones.values()
                  if d.did not in state.watchers and d.link_ok
                  and d.status in (Status.FLYING, Status.IDLE, Status.HOVERING)
                  and math.dist((d.x, d.y), d.home) > 1          # not on the pad
                  and _budget_ok(state, d, x, y)]
    for d in sorted(candidates, key=lambda d: math.dist((d.x, d.y), (x, y))):
        v = sim.api.goto(d.did, x, y)
        if v.approved:
            state.watchers[d.did] = sid
            state.drone_sector.pop(d.did, None)          # its sector is free for the others
            sim.api.assigned_cells[d.did] = []
            state.record("watch_start", drone_id=d.did, sighting_id=sid)
            return f"drone {d.did} will circle over it while you decide"
    return "no drone could be spared to circle over it (battery or spacing); the others keep searching"


def _release(state: MissionState, did: int, why: str) -> None:
    sid = state.watchers.pop(did)
    state.watchers_extra.pop(did, None)
    d = state.sim.drones[did]
    if d.status == Status.HOVERING:
        d.hover_left = 0.0                    # becomes idle next step and is re-planned
    state.record("watch_end", drone_id=did, sighting_id=sid, reason=why)


def _hand_over(state: MissionState, sids: set, decisions: list) -> None:
    """A watcher had to leave: another drone takes over if the sighting is still waiting."""
    for s, dec in zip(sids, decisions):
        if dec is None and watcher_of(state, s) is None:
            note = start_watch(state, s)
            state.record("watch_handover", sighting_id=s, result=note)


def maintain_watchers(state: MissionState) -> None:
    sim = state.sim
    for did, sid in list(state.watchers.items()):
        d = sim.drones[did]
        sids = {sid, *state.watchers_extra.get(did, set())}
        decisions = [state.approvals.get(s, {}).get("decision") for s in sids]
        if d.status in (Status.RETURNING, Status.CHARGING, Status.LANDED):
            _release(state, did, "battery: went home")
            _hand_over(state, sids, decisions)
            continue
        if all(dec is False for dec in decisions):
            _release(state, did, "dismissed by the human")
            continue
        # pending, or approved (then it stays overhead as a marker for the ground team)
        rec = state.sightings[sid]
        if d.status == Status.IDLE:
            if math.dist((d.x, d.y), (rec.s.x, rec.s.y)) <= ARRIVED_M:
                v = sim.api.hover(did, HOVER_S)
            else:
                v = sim.api.goto(did, rec.s.x, rec.s.y)
            if not v.approved:
                if "battery" in v.reason:
                    sim.api.return_home(did)          # done here: swap the battery
                    _release(state, did, "battery: going home")
                else:
                    _release(state, did, f"safety gate: {v.reason}")
                _hand_over(state, sids, decisions)


def watcher_of(state: MissionState, sid: int) -> int | None:
    for did, s in state.watchers.items():
        if s == sid or sid in state.watchers_extra.get(did, set()):
            return did
    return None
