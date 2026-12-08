"""DroneAPI: the one interface the agents use to fly drones.

The simulator implements it here. A PX4/MAVSDK backend can implement the same
methods later, and the agents will not need to change. Every method builds a
FlightCommand and passes it through the SafetyGate first.
"""

from __future__ import annotations

from collections import deque
from typing import Protocol

from .drone import Drone, Status
from .safety import FlightCommand, SafetyGate, Verdict
from .sectors import lawnmower
from .world import Cell, World


class DroneAPI(Protocol):
    def goto(self, drone_id: int, x: float, y: float) -> Verdict: ...
    def scan_cells(self, drone_id: int, cells: list[Cell]) -> Verdict: ...
    def hover(self, drone_id: int, seconds: float) -> Verdict: ...
    def return_home(self, drone_id: int) -> Verdict: ...
    def land(self, drone_id: int) -> Verdict: ...


class SimDroneAPI:
    def __init__(self, world: World, drones: dict[int, Drone], gate: SafetyGate):
        self.world, self.drones, self.gate = world, drones, gate
        self.assigned_cells: dict[int, list[Cell]] = {d: [] for d in drones}

    def _execute(self, cmd: FlightCommand) -> Verdict:
        v = self.gate.check(cmd, self.drones)
        if not v.approved:
            return v
        d = self.drones[cmd.drone_id]
        if cmd.action in ("goto", "scan_cells"):
            d.waypoints = deque(cmd.waypoints)
            d.status = Status.FLYING
        elif cmd.action == "hover":
            d.status, d.hover_left = Status.HOVERING, cmd.hover_seconds
        elif cmd.action == "return_home":
            d.waypoints = deque([d.home])
            d.status = Status.RETURNING
        elif cmd.action == "land":
            d.waypoints.clear()
            d.status = Status.LANDED
        return v

    def goto(self, drone_id: int, x: float, y: float) -> Verdict:
        return self._execute(FlightCommand(action="goto", drone_id=drone_id, waypoints=[(x, y)]))

    def scan_cells(self, drone_id: int, cells: list[Cell], ordered: bool = False) -> Verdict:
        """Search cells in a lawnmower pattern (or in the given order if ordered=True)."""
        path = list(cells) if ordered else lawnmower(cells)
        cmd = FlightCommand(action="scan_cells", drone_id=drone_id,
                            waypoints=[self.world.cell_center(c) for c in path])
        v = self._execute(cmd)
        if v.approved:
            self.assigned_cells[drone_id] = path
        return v

    def hover(self, drone_id: int, seconds: float) -> Verdict:
        return self._execute(FlightCommand(action="hover", drone_id=drone_id, hover_seconds=seconds))

    def return_home(self, drone_id: int) -> Verdict:
        return self._execute(FlightCommand(action="return_home", drone_id=drone_id))

    def land(self, drone_id: int) -> Verdict:
        return self._execute(FlightCommand(action="land", drone_id=drone_id))
