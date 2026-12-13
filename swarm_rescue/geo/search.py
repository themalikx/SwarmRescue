"""Find a place by name with Nominatim, the free OpenStreetMap search (1 request per second)."""

from __future__ import annotations

import json

from . import net

NOMINATIM = "https://nominatim.openstreetmap.org/search"


def search_place(query: str, limit: int = 6) -> list[dict]:
    """[{"name", "lat", "lon"}] best match first. Raises on network errors."""
    query = " ".join(query.split())[:200]
    if not query:
        return []

    def fetch() -> bytes:
        return net.get(NOMINATIM, params={"q": query, "format": "jsonv2", "limit": limit}).content

    raw = net.cached_bytes("search", f"{query.lower()}|{limit}", ".json", fetch)
    return [{"name": r.get("display_name", ""), "lat": float(r["lat"]), "lon": float(r["lon"])}
            for r in json.loads(raw)]
