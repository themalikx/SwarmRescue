"""A mission area on the real map: the search grid centred on the last-seen point.

The 30 x 30 grid (1.5 km square with 50 m cells) is placed so the last-seen
point is at its centre cell. The base camp is wherever the user put it (it
must be inside the grid), else the south-west corner as in the synthetic world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frame import GeoFrame


@dataclass
class MissionArea:
    frame: GeoFrame
    last_seen: tuple[int, int]
    home_cell: tuple[int, int]
    name: str = ""
    terrain: object | None = None         # osm.Terrain, or None for the synthetic forest
    basemap: np.ndarray | None = None     # OpenStreetMap picture of the grid square
    notes: list[str] = field(default_factory=list)


def _why(e: Exception) -> str:
    code = getattr(getattr(e, "response", None), "status_code", None)
    return f"{type(e).__name__} {code}" if code else type(e).__name__


def grid_frame(lat: float, lon: float, size: int, cell_m: float) -> tuple[GeoFrame, tuple[int, int]]:
    """Frame that puts (lat, lon) at the centre of the middle cell, and that cell."""
    mid = (size // 2, size // 2)
    return GeoFrame.anchored(lat, lon, (mid[1] + 0.5) * cell_m, (mid[0] + 0.5) * cell_m), mid


def base_cell(frame: GeoFrame, size: int, cell_m: float, base: tuple[float, float] | None) -> tuple[tuple[int, int], str]:
    if base is None:
        return (size - 1, 0), ""
    x, y = frame.to_xy(*base)
    ext = size * cell_m
    note = ""
    if not (0 <= x < ext and 0 <= y < ext):
        note = "the base camp was outside the search square; it was moved to the nearest edge"
    c = int(np.clip(x // cell_m, 0, size - 1))
    r = int(np.clip(y // cell_m, 0, size - 1))
    return (r, c), note


def build_area(last_seen: tuple[float, float], base: tuple[float, float] | None = None, *, size: int = 30,
               cell_m: float = 50.0, name: str = "", real_terrain: bool = True, with_basemap: bool = True,
               osm: dict | None = None, elevation=None) -> MissionArea:
    """Download what is needed (cached). Missing map data never stops a mission: it is noted instead."""
    frame, mid = grid_frame(*last_seen, size, cell_m)
    home, note = base_cell(frame, size, cell_m, base)
    area = MissionArea(frame, mid, home, name=name or f"{last_seen[0]:.4f}, {last_seen[1]:.4f}")
    if note:
        area.notes.append(note)
    if real_terrain:
        from .osm import build_terrain
        try:
            area.terrain = build_terrain(frame, size, cell_m, osm=osm, elevation=elevation)
            area.notes += area.terrain.notes
        except Exception as e:  # noqa: BLE001 - shown to the user
            area.notes.append(f"could not load OpenStreetMap terrain ({_why(e)}); using a synthetic forest")
    if with_basemap:
        from .tiles import basemap
        try:
            area.basemap = basemap(frame, size * cell_m)
        except Exception as e:  # noqa: BLE001
            area.notes.append(f"could not load map tiles ({_why(e)}); drawing the plain grid")
    return area
