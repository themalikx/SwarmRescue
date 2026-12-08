"""Simulated radio link: counts bytes, drops packets, compares edge vs stream."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

TELEMETRY_BYTES = 120          # position, battery, heading
DETECTION_META_BYTES = 200     # box, score, GPS, time


@dataclass
class Packet:
    drone_id: int
    kind: str          # "telemetry" | "detection" | "crop" | "stream_frame"
    nbytes: int
    payload: object = None


@dataclass
class RadioLink:
    loss_prob: float = 0.0
    seed: int = 0
    sent_bytes: dict = field(default_factory=lambda: defaultdict(int))     # kind -> bytes
    delivered: list = field(default_factory=list)
    retry_queue: list = field(default_factory=list)
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def send(self, pkt: Packet, link_ok: bool = True) -> bool:
        """Send a packet. Lost crops and detections are queued and retried later."""
        self.sent_bytes[pkt.kind] += pkt.nbytes
        if link_ok and self._rng.random() >= self.loss_prob:
            self.delivered.append(pkt)
            return True
        if pkt.kind in ("detection", "crop"):
            self.retry_queue.append(pkt)
        return False

    def retry(self, link_ok_for) -> None:
        pending, self.retry_queue = self.retry_queue, []
        for pkt in pending:
            self.send(pkt, link_ok_for(pkt.drone_id))

    def drain(self) -> list[Packet]:
        out, self.delivered = self.delivered, []
        return out

    @property
    def total_bytes(self) -> int:
        return int(sum(self.sent_bytes.values()))
