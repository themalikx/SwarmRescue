"""Polite HTTP for the free map services (Nominatim, OpenStreetMap tiles, Overpass, Open-Meteo).

* one generic User-Agent naming the app (their usage policies ask for one; no personal data)
* at most one request per second to each host
* results are cached on disk so a place is downloaded only once
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from ..config import PROJECT_ROOT

USER_AGENT = "SwarmRescue/0.1 (student search-and-rescue simulation)"
CACHE_DIR = PROJECT_ROOT / "data" / "map_cache"
_last: dict[str, float] = {}
_lock = threading.Lock()


def _throttle(url: str, min_gap_s: float = 1.0) -> None:
    host = urlparse(url).netloc
    with _lock:
        wait = _last.get(host, 0.0) + min_gap_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.monotonic()


def cache_path(kind: str, key: str, suffix: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()[:20]
    return CACHE_DIR / kind / f"{h}{suffix}"


def get(url: str, *, params: dict | None = None, data: dict | None = None, timeout: float = 20.0,
        min_gap_s: float = 1.0) -> requests.Response:
    _throttle(url, min_gap_s)
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        r = requests.post(url, data=data, headers=headers, timeout=timeout)
    else:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r


def cached_bytes(kind: str, key: str, suffix: str, fetch) -> bytes:
    """Return the cached bytes for `key`, or call fetch() -> bytes and cache them."""
    p = cache_path(kind, key, suffix)
    if p.exists():
        return p.read_bytes()
    body = fetch()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return body
