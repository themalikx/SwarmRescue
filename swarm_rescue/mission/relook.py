""""Look again": the human asks for a fresh picture of a sighting.

The nearest drone that can spare the battery flies to the spot, takes a new
photo there (each visit to a square gives a different picture), sends any
detection like a normal sighting, and then goes back to searching (it becomes
idle and the Dispatcher gives it new cells). Every move passes the safety gate.
"""

from __future__ import annotations

import math

from ..sim.drone import Status
from .state import MissionState
from .watch import ARRIVED_M


def request_relook(state: MissionState, sid: int) -> str:
    """Send a drone for a second picture of sighting `sid`. Returns a short note."""
    sim = state.sim
    rec = state.sightings.get(sid)
    if rec is None:
        return "no such sighting"
    current = state.relooks.get(sid)
    if current and current["status"] == "flying":
        return f"drone {current['drone']} is already on its way"
    busy = set(state.watchers) | {r["drone"] for r in state.relooks.values() if r["status"] == "flying"}
    x, y = rec.s.x, rec.s.y
    why: list[str] = []
    for d in sorted(sim.drones.values(), key=lambda d: math.dist((d.x, d.y), (x, y))):
        if d.did in busy:
            why.append(f"drone {d.did} is busy over another spot")
        elif not d.link_ok:
            why.append(f"drone {d.did} has no radio link")
        elif d.status not in (Status.FLYING, Status.IDLE, Status.HOVERING) or math.dist((d.x, d.y), d.home) <= 1:
            why.append(f"drone {d.did} is {d.status.value}")
        elif not _photo_budget_ok(state, d, x, y):
            why.append(f"drone {d.did} has too little battery ({d.battery:.0%})")
        else:
            v = sim.api.goto(d.did, x, y)
            if not v.approved:
                why.append(f"drone {d.did}: safety gate ({v.reason})")
                continue
            state.drone_sector.pop(d.did, None)          # its cells are re-planned when it is done
            sim.api.assigned_cells[d.did] = []
            state.relooks[sid] = {"drone": d.did, "status": "flying", "asked_t": state.t,
                                  "result": f"drone {d.did} is flying there for a new picture", "new_sids": []}
            state.record("look_again", sighting_id=sid, drone_id=d.did)
            return f"drone {d.did} is flying there for a new picture"
    result = "no drone could go right now: " + "; ".join(why) + ". Try again in a minute."
    state.relooks[sid] = {"drone": None, "status": "failed", "asked_t": state.t, "new_sids": [], "result": result}
    state.record("look_again_failed", sighting_id=sid, reason=result)
    return result


def _photo_budget_ok(state: MissionState, d, x: float, y: float) -> bool:
    """Battery for the trip there, a few seconds for the photo, and the trip home, above the reserve."""
    need = (math.dist((d.x, d.y), (x, y)) / d.speed + 10 + d.seconds_to_home_from(x, y)) / d.battery_seconds
    return d.battery - need >= state.sim.settings.battery_reserve + 0.02


def maintain_relooks(state: MissionState) -> None:
    """Take the picture when the drone has arrived; give up if it had to go home."""
    sim = state.sim
    for sid, r in state.relooks.items():
        if r["status"] != "flying":
            continue
        d = sim.drones[r["drone"]]
        rec = state.sightings[sid]
        if d.status in (Status.RETURNING, Status.CHARGING, Status.LANDED):
            r.update(status="failed", result=f"drone {d.did} had to go home (battery) before the picture")
            continue
        if d.status != Status.IDLE or math.dist((d.x, d.y), (rec.s.x, rec.s.y)) > ARRIVED_M:
            continue
        cell = sim.world.cell_of(rec.s.x, rec.s.y)
        new = []
        for pkt in sim.sensor(d, cell, sim.world):       # a new photo of the same square
            if pkt.kind == "detection" and pkt.payload is not None and hasattr(pkt.payload, "sid"):
                new.append(pkt.payload.sid)
            sim.radio.send(pkt, d.link_ok)
        r["new_sids"] = new
        r["status"] = "done"
        r["done_t"] = state.t
        r["result"] = (f"second look by drone {d.did}: a person was detected again (sighting {', '.join(map(str, new))})"
                       if new else f"second look by drone {d.did}: nothing detected this time")
        state.record("look_again_done", sighting_id=sid, drone_id=d.did, new_sightings=new)
