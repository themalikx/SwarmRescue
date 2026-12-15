"""A mission area on the real map: the search grid centred on the last-seen point.

The 30 x 30 grid (1.5 km square with 50 m cells) is placed so the last-seen
point is at its centre cell. The base camp is wherever the user put it (it
must be inside the grid), else the south-west corner as in the generated world.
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
    terrain: object | None = None         # osm.Terrain (None only if no terrain was asked for)
    basemap: np.ndarray | None = None     # OpenStreetMap picture of the grid square
    terrain_source: str = ""              # where the terrain came from (shown in the dashboard)
    notes: list[str] = field(default_factory=list)


def _why(e: Exception) -> str:
    """A short reason a person can act on."""
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code in (429, 502, 503, 504):
        return f"the free OpenStreetMap server is busy (HTTP {code}); wait a minute and try again"
    if code:
        return f"{type(e).__name__} {code}"
    name = type(e).__name__
    if name in ("Timeout", "ReadTimeout", "ConnectTimeout", "TimeoutError"):
        return "the free OpenStreetMap server did not answer in time (it is often overloaded)"
    if name == "ConnectionError":
        return f"no connection to the map server ({name}); check the internet connection"
    return f"{name}: {e}"[:200]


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
    """Download what is needed (cached). A mission can always start; the notes say where the
    terrain came from. In order of preference:
      1. OpenStreetMap map data (exact forest, water, trails, streams), short retry if busy;
      2. the same, read from the colours of the map picture (when the data server is busy);
      3. the same medium forest everywhere (when there is no picture either)."""
    frame, mid = grid_frame(*last_seen, size, cell_m)
    home, note = base_cell(frame, size, cell_m, base)
    area = MissionArea(frame, mid, home, name=name or f"{last_seen[0]:.4f}, {last_seen[1]:.4f}")
    if note:
        area.notes.append(note)
    if with_basemap:
        from .tiles import basemap
        try:
            area.basemap = basemap(frame, size * cell_m)
        except Exception as e:  # noqa: BLE001
            area.notes.append(f"could not load the map picture ({_why(e)}); drawing the plain grid")
    if real_terrain:
        from .osm import build_terrain
        try:
            area.terrain = build_terrain(frame, size, cell_m, osm=osm, elevation=elevation)
            area.terrain_source = "OpenStreetMap map data"
        except Exception as e:  # noqa: BLE001 - fall back, and say so
            from .picture import terrain_from_picture, uniform_terrain
            why = f"OpenStreetMap map data unavailable ({_why(e)})"
            if area.basemap is not None:
                grid = terrain_from_picture(area.basemap, size)
                area.terrain_source = "read from the map picture"
                note = f"{why}; forest, water, trails and streams were read from the map picture"
            else:
                grid = uniform_terrain(size)
                area.terrain_source = "uniform forest (no map data)"
                note = f"{why}; the whole area is treated as the same medium forest"
            area.terrain = build_terrain(frame, size, cell_m, elevation=elevation, grid=grid, notes=[note])
        area.notes += area.terrain.notes
    return area
