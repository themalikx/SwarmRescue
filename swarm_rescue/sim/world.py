"""Grid world: terrain, trails, streams, forest canopy and hidden victims.

Coordinates: cells are (row, col); metric positions are (x, y) in metres with
x = (col + 0.5) * cell_size and y = (row + 0.5) * cell_size.

Victims are placed by a *behaviour model* (random walk from the last-seen
point, drawn downhill and towards trails and streams). The planner's
probability map (sim/probability.py) uses a simpler, noisier version of the
same idea, so the planner is helped by the map but cannot read the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

Cell = tuple[int, int]


def smooth(a: np.ndarray, passes: int = 6) -> np.ndarray:
    """Cheap box blur (no scipy needed)."""
    out = a.astype(float)
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4 * p[1:-1, 1:-1]) / 8.0
    return out


@dataclass
class Victim:
    vid: int
    x: float
    y: float
    found: bool = False


@dataclass
class World:
    size: int = 30
    cell_size: float = 50.0
    seed: int = 7
    n_victims: int = 1
    last_seen: Cell | None = None
    home_cell: Cell | None = None                 # base camp; default: bottom-left corner
    terrain: Any = None                           # geo.osm.Terrain from a real map, or None (generated)
    geo: Any = None                               # geo.frame.GeoFrame: metres <-> lat/lon, or None
    basemap: Any = None                           # map image (H x W x 3 uint8) covering the area, or None
    place: str = ""                               # name of the real place, if any
    elevation: np.ndarray = field(init=False)
    canopy: np.ndarray = field(init=False)        # 0 = open, 1 = dense forest
    trails: np.ndarray = field(init=False)        # bool
    streams: np.ndarray = field(init=False)       # bool
    water: np.ndarray = field(init=False)         # bool: lakes and ponds, nobody is placed there
    victims: list[Victim] = field(init=False)
    home: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = self.size
        if self.terrain is None:
            self.elevation = smooth(rng.normal(size=(n, n)), passes=10) * 80 + 300
            self.canopy = np.clip(smooth(rng.random((n, n)), 4) * 1.6 - 0.25, 0, 1)
            self.trails = self._random_path(rng, horizontal=True) | self._random_path(rng, horizontal=False)
            self.streams = self._stream(rng)
            self.water = np.zeros((n, n), bool)
        else:
            t = self.terrain
            assert t.canopy.shape == (n, n), "terrain does not match the grid size"
            self.elevation = np.asarray(t.elevation, float).copy()
            self.canopy = np.asarray(t.canopy, float).copy()
            self.trails = np.asarray(t.trails, bool).copy()
            self.streams = np.asarray(t.streams, bool).copy()
            self.water = np.asarray(t.water, bool).copy()
        if self.last_seen is None:
            self.last_seen = (int(rng.integers(n // 3, 2 * n // 3)), int(rng.integers(n // 3, 2 * n // 3)))
        self.home = self.cell_center(self.home_cell or (n - 1, 0))
        self.victims = [self._place_victim(rng, i) for i in range(self.n_victims)]

    # ---------- geometry ----------
    @property
    def extent_m(self) -> float:
        return self.size * self.cell_size

    def cell_center(self, cell: Cell) -> tuple[float, float]:
        r, c = cell
        return ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)

    def cell_of(self, x: float, y: float) -> Cell:
        c = int(np.clip(x // self.cell_size, 0, self.size - 1))
        r = int(np.clip(y // self.cell_size, 0, self.size - 1))
        return (r, c)

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size

    # ---------- terrain features ----------
    def _random_path(self, rng: np.random.Generator, horizontal: bool) -> np.ndarray:
        n = self.size
        m = np.zeros((n, n), bool)
        pos = int(rng.integers(n // 4, 3 * n // 4))
        for i in range(n):
            pos = int(np.clip(pos + rng.integers(-1, 2), 1, n - 2))
            if horizontal:
                m[pos, i] = True
            else:
                m[i, pos] = True
        return m

    def _stream(self, rng: np.random.Generator) -> np.ndarray:
        """A stream from a high point, flowing to the lowest neighbour until it reaches a hollow
        or the map edge."""
        n = self.size
        m = np.zeros((n, n), bool)
        r, c = (int(v) for v in np.unravel_index(np.argmax(self.elevation), self.elevation.shape))
        for _ in range(2 * n):
            m[r, c] = True
            nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < n and 0 <= c + dc < n and not m[r + dr, c + dc]]
            if not nbrs:
                break
            nxt = min(nbrs, key=lambda p: self.elevation[p])
            if self.elevation[nxt] > self.elevation[r, c] + 1.0:   # reached a hollow
                break
            r, c = nxt
        return m

    # ---------- victims ----------
    def _place_victim(self, rng: np.random.Generator, vid: int) -> Victim:
        """Behaviour model: a biased random walk from the last-seen point."""
        r, c = self.last_seen
        steps = int(rng.integers(6, 18))
        for _ in range(steps):
            options = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                       if (dr or dc) and self.in_bounds((r + dr, c + dc)) and not self.water[r + dr, c + dc]]
            if not options:
                break
            w = []
            for p in options:
                score = 1.0
                score += 1.5 * (self.elevation[p] < self.elevation[r, c])   # walk downhill
                score += 2.0 * self.trails[p] + 1.5 * self.streams[p]        # follow trails / streams
                w.append(score)
            w = np.array(w) / sum(w)
            r, c = options[int(rng.choice(len(options), p=w))]
        x, y = self.cell_center((r, c))
        jitter = self.cell_size * 0.35
        return Victim(vid, x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))

    def latlon(self, x: float, y: float) -> tuple[float, float] | None:
        return self.geo.to_latlon(x, y) if self.geo is not None else None

    def victims_in_cell(self, cell: Cell) -> list[Victim]:
        return [v for v in self.victims if self.cell_of(v.x, v.y) == cell]
