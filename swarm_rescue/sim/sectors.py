"""Split the search area into one sector per drone and build lawnmower paths."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .world import Cell, World


def partition_area(world: World, prob: np.ndarray, n_sectors: int, coverage: float = 0.85,
                   seed: int = 0) -> list[list[Cell]]:
    """k-means over the most probable cells (weighted by probability).

    Only the smallest set of cells that holds `coverage` of the probability
    mass is assigned, so drones start where the person most likely is.
    """
    order = np.argsort(prob, axis=None)[::-1]
    cum = np.cumsum(prob.ravel()[order])
    keep = order[: int(np.searchsorted(cum, coverage)) + 1]
    cells = np.array([np.unravel_index(i, prob.shape) for i in keep])
    weights = prob.ravel()[keep]
    km = KMeans(n_clusters=n_sectors, n_init=5, random_state=seed).fit(cells, sample_weight=weights)
    sectors: list[list[Cell]] = [[] for _ in range(n_sectors)]
    for cell, lab in zip(cells, km.labels_):
        sectors[lab].append((int(cell[0]), int(cell[1])))
    # biggest probability mass first
    sectors.sort(key=lambda s: -sum(prob[c] for c in s))
    return sectors


def lawnmower(cells: list[Cell]) -> list[Cell]:
    """Order cells row by row, alternating direction (boustrophedon)."""
    rows: dict[int, list[int]] = {}
    for r, c in cells:
        rows.setdefault(r, []).append(c)
    path: list[Cell] = []
    for i, r in enumerate(sorted(rows)):
        cols = sorted(rows[r], reverse=bool(i % 2))
        path.extend((r, c) for c in cols)
    return path


def grid_sectors(world: World, n_sectors: int) -> list[list[Cell]]:
    """Baseline for experiment B: equal vertical strips covering the whole area."""
    n = world.size
    bounds = np.linspace(0, n, n_sectors + 1).astype(int)
    return [[(r, c) for r in range(n) for c in range(bounds[i], bounds[i + 1])] for i in range(n_sectors)]
