"""Experiment A: detect on the drone (edge) versus on a compressed video stream.

Measured with the HERIDAL-trained detector on the labelled HERIDAL test photos. No language model.

* edge:   the detector sees the full-quality photo on the drone; only small crops are sent
* stream: every photo is shrunk and JPEG-compressed as in live video, sent, and the same detector
          runs at the ground station, at three quality levels

The bytes are measured by really compressing the photos.
"""

from __future__ import annotations

from swarm_rescue.vision.crops import compress_like_stream, crop_with_context, jpeg_bytes
from swarm_rescue.vision.frame import Box, Frame

STREAM_LEVELS = {            # name: (frame width, JPEG quality)
    "stream high (1280 px, q50)": (1280, 50),
    "stream mid (960 px, q25)": (960, 25),
    "stream low (640 px, q10)": (640, 10),
}
SECONDS_PER_FRAME = 6.25      # one 50 m cell at 8 m/s


def load_frames(folder, limit: int | None = None):
    """The labelled photos, one at a time (they are large)."""
    from swarm_rescue.vision.dataset import load_dataset
    for s in load_dataset(folder, limit=limit):
        yield Frame(s.load(), people=[Box(*b) for b in s.boxes])


def evaluate(frames, detector) -> list[dict]:
    configs = {"edge (full photo on the drone)": None, **STREAM_LEVELS}
    total = {c: dict(tp=0, people=0, fp=0, sent=0) for c in configs}
    n = 0
    for f in frames:
        n += 1
        for name, stream in configs.items():
            seen, sent = f, 0
            if stream:
                image, sent = compress_like_stream(f.image, width=stream[0], quality=stream[1])
                seen = Frame(image, f.people, f.decoys, f.canopy)
            dets = detector.detect(seen)
            if not stream:
                sent = 120 + sum(200 + len(jpeg_bytes(crop_with_context(f.image, d.box))) for d in dets)
            t = total[name]
            t["tp"] += len({d.truth for d in dets if d.truth is not None})
            t["people"] += len(f.people)
            t["fp"] += sum(1 for d in dets if d.truth is None)
            t["sent"] += sent
    return [{"config": name, "photos": n, "people": t["people"],
             "recall": round(t["tp"] / max(1, t["people"]), 3),
             "false_alarms_per_photo": round(t["fp"] / n, 3),
             "kb_per_photo": round(t["sent"] / n / 1024, 1),
             "kb_per_minute": round(t["sent"] / n / 1024 * 60 / SECONDS_PER_FRAME, 1)} for name, t in total.items()]
