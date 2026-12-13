"""Probability map used by the planner (the Dispatcher's `probability_map` tool).

Deliberately simpler than the behaviour model that places victims: it only
knows distance from the last-seen point plus a modest bonus for trails,
streams and lower ground. It never sees victim positions.
"""

from __future__ import annotations

import numpy as np

from .world import World, smooth


def probability_map(world: World, typical_distance_cells: float = 7.0) -> np.ndarray:
    n = world.size
    rr, cc = np.mgrid[0:n, 0:n]
    r0, c0 = world.last_seen
    d = np.hypot(rr - r0, cc - c0)
    # ring-shaped distance prior: lost people rarely stay put, rarely go very far
    prior = np.exp(-((d - typical_distance_cells * 0.6) ** 2) / (2 * typical_distance_cells ** 2))
    low = (world.elevation.max() - world.elevation) / max(float(np.ptp(world.elevation)), 1e-6)
    p = prior * (1 + 0.8 * world.trails + 0.6 * world.streams + 0.4 * low)
    p = smooth(p, passes=2)
    p = p * ~world.water + 1e-12          # nobody to find in a lake
    return p / p.sum()
