"""Batteries at the base camp: a limited stock of charged spares and a few chargers.

A drone that lands swaps its battery for a charged spare (if there is one) and
the flat battery goes into a charger. With no charged spare left, the drone
waits on the pad until a charger finishes one. spares < 0 means unlimited
(the old behaviour, handy for experiments that should not depend on logistics).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BatteryBank:
    spares: int = 8                  # charged spare batteries at the start (< 0 = unlimited)
    chargers: int = 4                # batteries that can charge at the same time
    charge_seconds: float = 2400.0   # empty to full
    charged: int = field(init=False)
    charging: list[float] = field(default_factory=list)   # seconds left, one per busy charger
    queue: list[float] = field(default_factory=list)      # seconds needed, waiting for a free charger
    swaps: int = 0
    waits: int = 0                   # times a drone found no charged battery

    def __post_init__(self) -> None:
        self.charged = max(self.spares, 0)

    @property
    def unlimited(self) -> bool:
        return self.spares < 0

    def take(self) -> bool:
        """Take a charged battery for a swap. False if none is ready."""
        if self.unlimited:
            self.swaps += 1
            return True
        if self.charged > 0:
            self.charged -= 1
            self.swaps += 1
            return True
        return False

    def put(self, level: float) -> None:
        """A battery taken out of a drone at `level` (0..1) goes to the chargers."""
        if self.unlimited:
            return
        need = self.charge_seconds * (1.0 - min(max(level, 0.0), 1.0))
        if need <= 0:
            self.charged += 1
            return
        self.queue.append(need)
        self._fill()

    def _fill(self) -> None:
        while self.queue and len(self.charging) < self.chargers:
            self.charging.append(self.queue.pop(0))

    def step(self, dt: float) -> None:
        if self.unlimited:
            return
        left = []
        for s in self.charging:
            s -= dt
            if s <= 0:
                self.charged += 1
            else:
                left.append(s)
        self.charging = left
        self._fill()

    def next_ready_s(self) -> float | None:
        """Seconds until the next battery finishes charging (None if nothing is charging)."""
        return min(self.charging) if self.charging else None

    def status(self) -> dict:
        if self.unlimited:
            return {"charged": "unlimited", "charging": 0, "queued": 0, "swaps": self.swaps}
        nxt = self.next_ready_s()
        return {"charged": self.charged, "charging": len(self.charging), "queued": len(self.queue),
                "next_ready_min": round(nxt / 60, 1) if nxt is not None else None,
                "swaps": self.swaps, "waits": self.waits}
