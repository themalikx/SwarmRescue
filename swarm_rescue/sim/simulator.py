"""Time-stepped simulator: moves drones, runs each drone's onboard sensor,
sends data over the radio link, and applies the autopilot's battery failsafe.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from shapely.geometry import Polygon

from ..config import MissionSettings
from .battery import BatteryBank
from .drone import Drone, Status
from .flight_api import SimDroneAPI
from .radio import TELEMETRY_BYTES, Packet, RadioLink
from .safety import SafetyGate
from .world import Cell, World

# sensor(drone, cell, world) -> list of packets to send (detections, crops)
Sensor = Callable[[Drone, Cell, World], list[Packet]]


def no_sensor(drone: Drone, cell: Cell, world: World) -> list[Packet]:
    return []


@dataclass
class Event:
    t: float
    kind: str            # "sector_done" | "low_battery" | "back_home" | "no_battery" | "battery_available"
                         # | "ready" | "link_lost" | "link_back"
    drone_id: int
    detail: str = ""


@dataclass
class Simulator:
    world: World
    settings: MissionSettings
    sensor: Sensor = no_sensor
    radio: RadioLink = field(default_factory=RadioLink)
    link_drop_prob: float = 0.0          # per step, per drone
    t: float = 0.0
    searched: np.ndarray = field(init=False)       # searched in the current pass
    visits: np.ndarray = field(init=False)         # how many times each cell has been imaged
    pass_no: int = 1
    drones: dict[int, Drone] = field(init=False)
    gate: SafetyGate = field(init=False)
    api: SimDroneAPI = field(init=False)
    events: deque = field(default_factory=deque)
    bank: BatteryBank = field(init=False)
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        s, w = self.settings, self.world
        self._rng = np.random.default_rng(s.seed + 1)
        self.searched = np.zeros((w.size, w.size), bool)
        self.visits = np.zeros((w.size, w.size), int)
        hx, hy = w.home
        self.drones = {
            i: Drone(i, hx, hy, home=(hx, hy), altitude=s.altitude_m, speed=s.speed_mps,
                     battery_seconds=s.battery_minutes * 60)
            for i in range(s.n_drones)
        }
        side = w.extent_m
        self.gate = SafetyGate(Polygon([(0, 0), (side, 0), (side, side), (0, side)]),
                               min_separation_m=s.min_separation_m, max_altitude_m=s.max_altitude_m,
                               battery_reserve=s.battery_reserve)
        self.api = SimDroneAPI(w, self.drones, self.gate)
        self.bank = BatteryBank(s.spare_batteries, s.chargers, s.charge_minutes * 60)

    def remaining_cells(self, drone_id: int) -> list[Cell]:
        """Cells assigned to a drone that it has not searched yet."""
        return [c for c in self.api.assigned_cells.get(drone_id, []) if not self.searched[c]]

    def step(self, dt: float = 5.0) -> None:
        self.t += dt
        self.bank.step(dt)
        for d in self.drones.values():
            was = d.status
            if d.status == Status.CHARGING and not d.swap_ready and self.bank.take():
                d.swap_ready = True
                self.events.append(Event(self.t, "battery_available", d.did))
            # random link outages (the drone keeps flying and detecting)
            if self.link_drop_prob and self._rng.random() < self.link_drop_prob:
                d.link_ok = not d.link_ok
                self.events.append(Event(self.t, "link_back" if d.link_ok else "link_lost", d.did))

            for wx, wy in d.step(dt):
                cell = self.world.cell_of(wx, wy)
                if d.status in (Status.FLYING, Status.IDLE, Status.HOVERING) and not self.searched[cell]:
                    self.searched[cell] = True
                    self.visits[cell] += 1
                    for pkt in self.sensor(d, cell, self.world):
                        self.radio.send(pkt, d.link_ok)

            if d.status not in (Status.CHARGING, Status.LANDED, Status.IDLE) or was != d.status:
                self.radio.send(Packet(d.did, "telemetry", TELEMETRY_BYTES,
                                       {"x": d.x, "y": d.y, "battery": d.battery, "status": d.status.value}),
                                d.link_ok)

            # Autopilot failsafe (not an agent decision): go home when the battery
            # can just cover the trip home plus the reserve.
            if d.status in (Status.FLYING, Status.HOVERING):
                need = d.seconds_to_home_from(d.x, d.y) / d.battery_seconds + self.settings.battery_reserve
                if d.battery <= need + 0.02:
                    d.waypoints = deque([d.home])
                    d.status = Status.RETURNING
                    self.events.append(Event(self.t, "low_battery", d.did, f"{d.battery:.0%}"))

            if was == Status.FLYING and d.status == Status.IDLE:
                self.events.append(Event(self.t, "sector_done", d.did))
            if was == Status.RETURNING and d.status == Status.CHARGING:
                self.bank.put(d.battery)              # the flat battery goes to a charger
                d.swap_ready = self.bank.take()
                self.events.append(Event(self.t, "back_home", d.did))
                if not d.swap_ready:
                    self.bank.waits += 1
                    self.events.append(Event(self.t, "no_battery", d.did, "waiting for a charged battery"))
            if was == Status.CHARGING and d.status == Status.IDLE:
                self.events.append(Event(self.t, "ready", d.did, "battery swapped"))
        self.radio.retry(lambda did: self.drones[did].link_ok)

    def pop_events(self) -> list[Event]:
        out = list(self.events)
        self.events.clear()
        return out

    def reopen(self, cells) -> None:
        """Start another pass over these cells: they count as unsearched again."""
        self.pass_no += 1
        for c in cells:
            self.searched[c] = False

    @property
    def pass_complete(self) -> bool:
        return bool(self.searched.all())

    @property
    def coverage(self) -> float:
        """Share of the area imaged at least once."""
        return float((self.visits > 0).mean())
