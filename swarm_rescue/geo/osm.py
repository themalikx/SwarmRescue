"""Real terrain for the search grid from free open data.

* forests, paths, streams and lakes: OpenStreetMap via the Overpass API (ODbL)
* ground height: Open-Meteo elevation API (Copernicus DEM, about 90 m resolution)

Both are turned into the same 30 x 30 arrays the generated world uses, so the
probability map and the behaviour model work unchanged. Downloads are cached.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

from . import net
from .frame import GeoFrame

OVERPASS = "https://overpass-api.de/api/interpreter"
OVERPASS_MIRRORS = [OVERPASS, "https://overpass.private.coffee/api/interpreter",
                    "https://overpass.kumi.systems/api/interpreter"]
# The main server answers 429/502/504 when it is busy and asks clients to wait and retry with
# growing pauses. Seconds to wait before each new try of the main server. Kept short: if the
# server stays busy, the terrain is read from the map picture instead (see geo.picture).
OVERPASS_RETRY_WAITS = (4,)
OVERPASS_BUDGET_S = 20.0   # give up on the map-data servers after this long (a normal answer takes 1-5 s)
ELEVATION = "https://api.open-meteo.com/v1/elevation"
TRAIL_HIGHWAYS = "path|track|footway|bridleway|cycleway|unclassified|service|residential|tertiary|secondary"
STREAMS = "stream|river|ditch|drain|brook|canal"


@dataclass
class Terrain:
    elevation: np.ndarray
    canopy: np.ndarray
    trails: np.ndarray
    streams: np.ndarray
    water: np.ndarray
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return (f"forest {float((self.canopy > 0.5).mean()):.0%} of cells, trails in {int(self.trails.sum())}, "
                f"streams in {int(self.streams.sum())}, water {int(self.water.sum())} cells")


# ------------------------------------------------------------------ download
def overpass_query(bbox: tuple[float, float, float, float]) -> str:
    s, w, n, e = bbox
    bb = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    return f"""[out:json][timeout:60];
(
  way["landuse"="forest"]({bb}); relation["landuse"="forest"]({bb});
  way["natural"="wood"]({bb});   relation["natural"="wood"]({bb});
  way["natural"="water"]({bb});  relation["natural"="water"]({bb});
  way["highway"~"^({TRAIL_HIGHWAYS})$"]({bb});
  way["waterway"~"^({STREAMS})$"]({bb});
);
out geom;"""


class OverpassError(RuntimeError):
    """The map-data server answered, but not with map data."""


def fetch_osm(bbox) -> dict:
    q = overpass_query(bbox)

    deadline = time.monotonic() + OVERPASS_BUDGET_S

    def one(url: str) -> bytes:
        left = deadline - time.monotonic()
        if left < 2:
            raise TimeoutError(f"no answer from the map-data servers within {OVERPASS_BUDGET_S:.0f} s")
        body = net.get(url, data={"data": q}, timeout=min(15.0, left), min_gap_s=2.0).content
        try:
            data = json.loads(body)              # an error page is HTML, even with status 200
        except json.JSONDecodeError:
            raise OverpassError("the server sent an error page instead of map data") from None
        if "elements" not in data or "runtime error" in str(data.get("remark", "")):
            raise OverpassError(f"overpass error: {data.get('remark', 'no elements')}")
        return body

    def fetch() -> bytes:
        last: Exception | None = None
        for url in OVERPASS_MIRRORS:             # every server once ...
            try:
                return one(url)
            except Exception as e:  # noqa: BLE001 - try the next server
                last = e if url == OVERPASS or last is None else last   # report the main server's error
        for wait in OVERPASS_RETRY_WAITS:        # ... then the main one again, with growing pauses
            if time.monotonic() + wait + 2 > deadline:
                break
            time.sleep(wait)
            try:
                return one(OVERPASS)
            except Exception as e:  # noqa: BLE001
                last = e
        raise last

    return json.loads(net.cached_bytes("overpass", q, ".json", fetch))


def fetch_elevation(points: list[tuple[float, float]]) -> np.ndarray:
    """Heights in metres for (lat, lon) points, 100 per request (retried once if rate-limited)."""
    import time

    import requests
    out: list[float] = []
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        lat = ",".join(f"{p[0]:.5f}" for p in chunk)
        lon = ",".join(f"{p[1]:.5f}" for p in chunk)

        def fetch() -> bytes:
            try:
                return net.get(ELEVATION, params={"latitude": lat, "longitude": lon}).content
            except requests.HTTPError as e:
                if e.response is None or e.response.status_code != 429:
                    raise
                time.sleep(8)
                return net.get(ELEVATION, params={"latitude": lat, "longitude": lon}).content

        out += [float(v) for v in json.loads(net.cached_bytes("elevation", lat + "|" + lon, ".json", fetch))["elevation"]]
    return np.array(out)


def elevation_grid(frame: GeoFrame, size: int, cell_m: float, step: int = 2) -> np.ndarray:
    """Ground height per cell. The source data is ~90 m, so every `step`-th cell is sampled and
    the rest interpolated (fewer requests, same detail)."""
    idx = np.unique(np.r_[np.arange(0, size, step), size - 1])
    pts = [frame.to_latlon((c + 0.5) * cell_m, (r + 0.5) * cell_m) for r in idx for c in idx]
    coarse = fetch_elevation(pts).reshape(len(idx), len(idx))
    full = np.arange(size)
    rows = np.array([np.interp(full, idx, coarse[i]) for i in range(len(idx))])     # along columns
    return np.array([np.interp(full, idx, rows[:, j]) for j in range(size)]).T        # along rows


# ------------------------------------------------------------------ geometry
def _kind(tags: dict) -> str | None:
    if tags.get("landuse") == "forest" or tags.get("natural") == "wood":
        return "forest"
    if tags.get("natural") == "water":
        return "water"
    if "highway" in tags:
        return "trail"
    if "waterway" in tags:
        return "stream"
    return None


def _coords(geom, frame: GeoFrame) -> list[tuple[float, float]]:
    return [frame.to_xy(p["lat"], p["lon"]) for p in geom or [] if p]


def _way_polygon(pts) -> Polygon | None:
    if len(pts) >= 4 and pts[0] == pts[-1]:
        p = Polygon(pts)
        return p if p.is_valid else p.buffer(0)
    return None


def _relation_polygon(members, frame: GeoFrame):
    outer = [LineString(c) for m in members if m.get("type") == "way" and m.get("role", "outer") in ("outer", "")
             and len(c := _coords(m.get("geometry"), frame)) >= 2]
    inner = [LineString(c) for m in members if m.get("type") == "way" and m.get("role") == "inner"
             and len(c := _coords(m.get("geometry"), frame)) >= 2]
    if not outer:
        return None
    shape = unary_union(list(polygonize(linemerge(outer))))
    if inner:
        shape = shape.difference(unary_union(list(polygonize(linemerge(inner)))))
    return shape


def features(osm: dict, frame: GeoFrame) -> dict[str, list]:
    """Shapes in grid metres, grouped by kind (forest, water: polygons; trail, stream: lines)."""
    out: dict[str, list] = {"forest": [], "water": [], "trail": [], "stream": []}
    for el in osm.get("elements", []):
        kind = _kind(el.get("tags", {}))
        if kind is None:
            continue
        try:
            if el["type"] == "way":
                pts = _coords(el.get("geometry"), frame)
                if kind in ("forest", "water"):
                    shape = _way_polygon(pts)
                else:
                    shape = LineString(pts) if len(pts) >= 2 else None
            elif el["type"] == "relation" and kind in ("forest", "water"):
                shape = _relation_polygon(el.get("members", []), frame)
            else:
                shape = None
        except (ValueError, shapely.errors.GEOSException):
            shape = None              # broken geometry in the source data: skip it
        if shape is not None and not shape.is_empty:
            out[kind].append(shape)
    return out


def rasterize(osm: dict, frame: GeoFrame, size: int, cell_m: float) -> dict[str, np.ndarray]:
    """Per-cell forest share, trail / stream presence and water (more than half the cell)."""
    feats = features(osm, frame)
    ext = size * cell_m
    area = box(0, 0, ext, ext)
    cells = np.array([box(c * cell_m, r * cell_m, (c + 1) * cell_m, (r + 1) * cell_m)
                      for r in range(size) for c in range(size)])

    def share(polys) -> np.ndarray:
        if not polys:
            return np.zeros((size, size))
        u = unary_union(polys).intersection(area)
        return (shapely.area(shapely.intersection(u, cells)) / cell_m ** 2).reshape(size, size)

    def touches(lines) -> np.ndarray:
        if not lines:
            return np.zeros((size, size), bool)
        return shapely.intersects(unary_union(lines), cells).reshape(size, size)

    return {"forest": np.clip(share(feats["forest"]), 0, 1), "water": share(feats["water"]) > 0.5,
            "trails": touches(feats["trail"]), "streams": touches(feats["stream"])}


def build_terrain(frame: GeoFrame, size: int, cell_m: float, osm: dict | None = None,
                  elevation: np.ndarray | None = None, grid: dict | None = None,
                  notes: list[str] | None = None) -> Terrain:
    """Grid the real terrain. The land cover comes from `grid` if given (e.g. read from the map
    picture), else from OpenStreetMap map data (downloaded unless `osm` is given; raises if it
    cannot be had). Elevation falls back to flat ground."""
    notes = list(notes or [])
    if grid is None:
        if osm is None:
            osm = fetch_osm(frame.bbox(size * cell_m))
        grid = rasterize(osm, frame, size, cell_m)
    g = grid
    if elevation is None:
        try:
            elevation = elevation_grid(frame, size, cell_m)
        except Exception as e:  # noqa: BLE001 - optional data
            elevation = np.full((size, size), 100.0)
            notes.append(f"no elevation data ({type(e).__name__}); ground treated as flat")
    water = g["water"]
    canopy = np.where(water, 0.0, np.clip(0.1 + 0.85 * g["forest"], 0, 1))
    if not g["forest"].any():
        notes.append("no forest mapped here; the area is treated as open ground")
    return Terrain(elevation=np.asarray(elevation, float), canopy=canopy, trails=g["trails"] & ~water,
                   streams=g["streams"], water=water, notes=notes)
