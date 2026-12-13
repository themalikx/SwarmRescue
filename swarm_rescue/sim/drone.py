"""Simple drone model: position, battery, waypoint queue."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    IDLE = "idle"
    FLYING = "flying"
    HOVERING = "hovering"
    RETURNING = "returning"
    CHARGING = "charging"
    LANDED = "landed"


@dataclass
class Drone:
    did: int
    x: float
    y: float
    home: tuple[float, float]
    altitude: float = 60.0
    speed: float = 8.0
    battery: float = 1.0                 # fraction 0..1
    battery_seconds: float = 1200.0      # full battery flight time
    swap_seconds: float = 120.0          # time to swap a battery at home
    swap_ready: bool = True              # a charged battery is at hand (else wait on the pad)
    status: Status = Status.IDLE
    waypoints: deque = field(default_factory=deque)   # deque[(x, y)]
    hover_left: float = 0.0
    charge_left: float = 0.0
    distance_flown: float = 0.0
    link_ok: bool = True

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def seconds_to_home_from(self, x: float, y: float) -> float:
        return math.hypot(x - self.home[0], y - self.home[1]) / self.speed

    def step(self, dt: float) -> list[tuple[float, float]]:
        """Advance dt seconds. Returns the waypoints reached during this step."""
        reached: list[tuple[float, float]] = []
        if self.status == Status.CHARGING:
            if not self.swap_ready:      # no charged battery at the base yet
                return reached
            self.charge_left -= dt
            if self.charge_left <= 0:
                self.battery, self.status = 1.0, Status.IDLE
            return reached
        if self.status in (Status.IDLE, Status.LANDED):
            return reached
        self.battery = max(0.0, self.battery - dt / self.battery_seconds)
        if self.status == Status.HOVERING:
            self.hover_left -= dt
            if self.hover_left <= 0:
                self.status = Status.FLYING if self.waypoints else Status.IDLE
            return reached
        budget = self.speed * dt
        while budget > 0 and self.waypoints:
            tx, ty = self.waypoints[0]
            d = self.distance_to(tx, ty)
            if d <= budget:
                self.x, self.y = tx, ty
                budget -= d
                self.distance_flown += d
                reached.append(self.waypoints.popleft())
            else:
                self.x += (tx - self.x) / d * budget
                self.y += (ty - self.y) / d * budget
                self.distance_flown += budget
                budget = 0
        if not self.waypoints:
            if self.status == Status.RETURNING and self.distance_to(*self.home) < 1:
                self.status, self.charge_left = Status.CHARGING, self.swap_seconds
            elif self.status == Status.FLYING:
                self.status = Status.IDLE
        return reached
