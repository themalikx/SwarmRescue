"""Place the simulator's metre grid on the real map.

The grid uses x to the east and y to the south (row 0 is the northern edge).
Over a 1.5 km area a flat local approximation is accurate to well under a metre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

M_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class GeoFrame:
    lat0: float      # north-west corner of the grid (x = 0, y = 0)
    lon0: float

    @property
    def m_per_deg_lon(self) -> float:
        return M_PER_DEG_LAT * math.cos(math.radians(self.lat0))

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        return self.lat0 - y / M_PER_DEG_LAT, self.lon0 + x / self.m_per_deg_lon

    def to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - self.lon0) * self.m_per_deg_lon, (self.lat0 - lat) * M_PER_DEG_LAT

    @classmethod
    def anchored(cls, lat: float, lon: float, x: float, y: float) -> "GeoFrame":
        """The frame in which grid point (x, y) lies at (lat, lon)."""
        lat0 = lat + y / M_PER_DEG_LAT
        return cls(lat0, lon - x / (M_PER_DEG_LAT * math.cos(math.radians(lat0))))

    def bbox(self, extent_m: float) -> tuple[float, float, float, float]:
        """(south, west, north, east) of the square grid."""
        south, east = self.to_latlon(extent_m, extent_m)
        return south, self.lon0, self.lat0, east
