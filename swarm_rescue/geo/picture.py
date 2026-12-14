"""Read the terrain from the map picture, when OpenStreetMap's data server is busy.

The standard OpenStreetMap map picture paints each kind of land in a fixed colour
(forest green, water blue, grass light green, paths salmon-red, tracks brown...).
So the forest share, water, streams and trails of each 50 m square can be read
from the colours of its pixels. This is less exact than the map data itself
(labels and icons hide some pixels, thin lines are blurred), but it needs only
the map picture, which comes from a separate, more reliable server.

If even the picture is missing, uniform_terrain() treats the whole area as the
same medium forest, so a mission can always start.
"""

from __future__ import annotations

import numpy as np

# Colours of the standard OpenStreetMap style ("OSM Carto"), measured on real tiles.
FOREST = [(173, 209, 158), (157, 193, 142), (146, 196, 134)]    # woods + its darker tree symbols
SCRUB = [(200, 215, 171), (214, 217, 159)]                       # scrub, heath: half-open
OPEN = [(205, 235, 176), (242, 239, 233), (238, 240, 213), (224, 223, 223), (217, 208, 201),
        (222, 246, 192), (255, 255, 255), (236, 236, 236)]       # grass, bare land, farmland, buildings, roads
MATCH_DIST = 30.0         # a pixel further than this from every reference colour is ignored (labels, icons)

WATER_CELL = 0.40         # share of blue pixels that makes a square open water
STREAM_CELL = 0.02        # a few blue pixels: a stream or a shore
TRAIL_CELL = 0.010        # share of red/brown line pixels that marks a path or track
ROAD_CELL = (0.012, 0.30)  # share of white/grey pixels that marks a small road (more: a built-up area)


def _nearest(px: np.ndarray, refs: list[tuple[int, int, int]]) -> np.ndarray:
    d = np.min([np.linalg.norm(px - np.array(c, float), axis=-1) for c in refs], axis=0)
    return d


def classify_pixels(img: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks per pixel: forest, scrub, open, water, line (path/track), road (small road)."""
    px = img[..., :3].astype(float)
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    # light blue (lakes, rivers, streams), not the dark blue dotted lines of cycleways
    water = (b > r + 20) & (b >= g - 5) & (g > 180) & (r > 130)
    # salmon footpaths and brown tracks (even blurred), not pink motorways (bluer than green)
    # or orange main roads (light)
    line = (r > g + 35) & (r > b + 30) & (b < g) & (g < 200)
    road = ((np.abs(r - g) <= 4) & (np.abs(g - b) <= 4)   # small roads: white / light grey lines
            & (px.mean(axis=-1) >= 205) & (px.mean(axis=-1) <= 252))
    d_forest, d_scrub, d_open = _nearest(px, FOREST), _nearest(px, SCRUB), _nearest(px, OPEN)
    best = np.minimum(np.minimum(d_forest, d_scrub), d_open)
    known = (best <= MATCH_DIST) & ~water & ~line
    return {"forest": known & (d_forest == best), "scrub": known & (d_scrub == best) & (d_forest != best),
            "open": known & (d_open == best) & (d_forest != best) & (d_scrub != best),
            "water": water, "line": line, "road": road}


def terrain_from_picture(img: np.ndarray, size: int) -> dict[str, np.ndarray]:
    """Per-cell forest share (0-1) and water / stream / trail flags from a north-up map picture
    of the whole grid square (row 0 = north), like geo.osm.rasterize returns from map data."""
    h, w = img.shape[:2]
    m = classify_pixels(img)
    forest = np.zeros((size, size))
    water = np.zeros((size, size), bool)
    streams = np.zeros((size, size), bool)
    trails = np.zeros((size, size), bool)
    ys = np.linspace(0, h, size + 1).astype(int)
    xs = np.linspace(0, w, size + 1).astype(int)
    for i in range(size):
        for j in range(size):
            cell = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            n = max(1, (ys[i + 1] - ys[i]) * (xs[j + 1] - xs[j]))
            land = m["forest"][cell].sum() + m["scrub"][cell].sum() + m["open"][cell].sum()
            if land:
                forest[i, j] = (m["forest"][cell].sum() + 0.5 * m["scrub"][cell].sum()) / land
            wet = m["water"][cell].sum() / n
            water[i, j] = wet >= WATER_CELL
            streams[i, j] = STREAM_CELL <= wet < WATER_CELL
            road = m["road"][cell].sum() / n
            trails[i, j] = (m["line"][cell].sum() / n >= TRAIL_CELL) or (ROAD_CELL[0] <= road <= ROAD_CELL[1])
    return {"forest": forest, "water": water, "streams": streams, "trails": trails}


def uniform_terrain(size: int, forest: float = 0.6) -> dict[str, np.ndarray]:
    """No map data at all: the same medium forest everywhere, no water, trails or streams."""
    z = np.zeros((size, size), bool)
    return {"forest": np.full((size, size), forest), "water": z, "streams": z.copy(), "trails": z.copy()}
