"""Camera geometry: how many pixels a person covers at a given altitude."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    width_px: int = 4000
    height_px: int = 3000
    hfov_deg: float = 70.0

    def swath_m(self, altitude_m: float) -> float:
        """Ground width covered by one image, camera pointing straight down."""
        return 2 * altitude_m * math.tan(math.radians(self.hfov_deg / 2))

    def metres_per_px(self, altitude_m: float, input_width_px: int | None = None) -> float:
        return self.swath_m(altitude_m) / (input_width_px or self.width_px)

    def person_px(self, altitude_m: float, input_width_px: int | None = None, person_m: float = 0.5) -> float:
        """Width of a person in pixels, for the full image or an image resized to input_width_px."""
        return person_m / self.metres_per_px(altitude_m, input_width_px)
