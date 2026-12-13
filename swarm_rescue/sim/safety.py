"""Deterministic safety gate. Every flight command passes here before it runs.

This is plain code on purpose: safety rules must give the same answer every
time and cannot be talked out of their limits by a language model.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import Point, Polygon

ALLOWED_ACTIONS = ("goto", "scan_cells", "hover", "return_home", "land")


class FlightCommand(BaseModel):
    """The only shape a flight command can have. Unknown actions are rejected by pydantic."""
    action: Literal["goto", "scan_cells", "hover", "return_home", "land"]
    drone_id: int
    waypoints: list[tuple[float, float]] = Field(default_factory=list)   # metres
    altitude: float | None = None
    hover_seconds: float = 0.0


class Verdict(BaseModel):
    approved: bool
    reason: str
    command: FlightCommand | None = None


class SafetyGate:
    def __init__(self, geofence: Polygon, min_separation_m: float = 30.0,
                 max_altitude_m: float = 120.0, battery_reserve: float = 0.2):
        self.geofence = geofence
        self.min_separation = min_separation_m
        self.max_altitude = max_altitude_m
        self.reserve = battery_reserve
        self.log: list[Verdict] = []

    @classmethod
    def for_square(cls, side_m: float, **kw) -> "SafetyGate":
        return cls(Polygon([(0, 0), (side_m, 0), (side_m, side_m), (0, side_m)]), **kw)

    def _decide(self, approved: bool, reason: str, cmd: FlightCommand | None) -> Verdict:
        v = Verdict(approved=approved, reason=reason, command=cmd)
        self.log.append(v)
        return v

    def check(self, cmd: FlightCommand, drones: dict) -> Verdict:
        """`drones` maps drone_id -> Drone (sim.drone.Drone or anything with the same fields)."""
        d = drones.get(cmd.drone_id)
        if d is None:
            return self._decide(False, f"unknown drone {cmd.drone_id}", cmd)

        if cmd.altitude is not None and not (10 <= cmd.altitude <= self.max_altitude):
            return self._decide(False, f"altitude {cmd.altitude:.0f} m outside 10-{self.max_altitude:.0f} m", cmd)

        if cmd.action in ("return_home", "land"):
            return self._decide(True, "always allowed", cmd)
        if cmd.action == "hover":
            if cmd.hover_seconds > 120:
                return self._decide(False, "hover longer than 120 s", cmd)
            needed = (cmd.hover_seconds + d.seconds_to_home_from(d.x, d.y)) / d.battery_seconds
            if d.battery - needed < self.reserve:
                return self._decide(False, f"battery {d.battery:.0%} too low to hover {cmd.hover_seconds:.0f} s "
                                           f"and keep the {self.reserve:.0%} reserve", cmd)
            return self._decide(True, "ok", cmd)

        if not cmd.waypoints:
            return self._decide(False, "no waypoints", cmd)
        fence = self.geofence.buffer(1e-6)
        for wx, wy in cmd.waypoints:
            if not fence.contains(Point(wx, wy)):
                return self._decide(False, f"waypoint ({wx:.0f}, {wy:.0f}) outside the geofence", cmd)

        # Battery: fly the whole route and still get home with the reserve left.
        path = [(d.x, d.y), *cmd.waypoints]
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        needed = (length / d.speed + d.seconds_to_home_from(*cmd.waypoints[-1])) / d.battery_seconds
        if d.battery - needed < self.reserve:
            return self._decide(False, f"battery {d.battery:.0%} too low for route needing {needed:.0%} "
                                       f"plus {self.reserve:.0%} reserve", cmd)

        # Separation: the first target must stay clear of every other airborne
        # drone's current position and its next target. Drones on the home pad
        # are ignored (take-off is deconflicted by altitude in a real system).
        tx, ty = cmd.waypoints[0]
        for oid, o in drones.items():
            if oid == cmd.drone_id or o.status.value in ("charging", "landed", "idle"):
                continue
            if math.dist((o.x, o.y), o.home) < 1:
                continue
            spots = [(o.x, o.y)] + ([tuple(o.waypoints[0])] if o.waypoints else [])
            for sx, sy in spots:
                if math.dist((tx, ty), (sx, sy)) < self.min_separation:
                    return self._decide(False, f"target within {self.min_separation:.0f} m of drone {oid}", cmd)
        return self._decide(True, "ok", cmd)
