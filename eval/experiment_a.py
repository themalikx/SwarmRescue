"""Experiment A: detect on the drone (edge) versus on a compressed video stream.

Frame-level and offline: no agents, no language model. Each test frame is a
cell with or without a person, at a random canopy density.

* edge:   small tiled model on the full-quality frame; only crops are sent
* stream: frames are downscaled and JPEG-compressed as in live video, then a
          LARGER model runs at the ground station (the realistic advantage of
          streaming), at three quality levels

With the SimulatedDetector the recall numbers come from its calibrated sensor
model (pixel size, canopy, compression), so they show the *expected* trade-off;
re-run with --detector yolo on real images to measure it. Bandwidth is measured
by actually compressing the frames.
"""

from __future__ import annotations

import numpy as np

from swarm_rescue.vision.camera import Camera
from swarm_rescue.vision.crops import compress_like_stream, crop_with_context, jpeg_bytes
from swarm_rescue.vision.detector import SimulatedDetector
from swarm_rescue.vision.synthetic import Frame, render_cell

STREAM_LEVELS = {            # name: (frame width, JPEG quality, compression penalty for the sensor model)
    "stream high (1280 px, q50)": (1280, 50, 0.3),
    "stream mid (960 px, q25)": (960, 25, 0.6),
    "stream low (640 px, q10)": (640, 10, 1.0),
}
SECONDS_PER_FRAME = 6.25      # one 50 m cell at 8 m/s


def make_frames(n: int, seed: int, p_person: float = 0.4):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        canopy = float(np.clip(rng.beta(2, 2.5), 0, 1))
        people = [(rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85))] if rng.random() < p_person else []
        frames.append(render_cell(seed * 7919 + i, canopy, people, person_px=10))
    return frames


def evaluate(frames: list[Frame], altitude: float = 60.0, seed: int = 0) -> list[dict]:
    cam = Camera()
    configs = {"edge (tiled nano, full frame)": (SimulatedDetector(altitude_m=altitude, seed=seed), None)}
    for name, (w, q, pen) in STREAM_LEVELS.items():
        det = SimulatedDetector(altitude_m=altitude, input_width_px=w, compression_penalty=pen,
                                model_strength=0.8, seed=seed)
        configs[name] = (det, (w, q))
    rows = []
    for name, (det, stream) in configs.items():
        tp = fn = fp = 0
        sent = 0
        for f in frames:
            if stream:
                degraded, nbytes = compress_like_stream(f.image, width=stream[0], quality=stream[1])
                sent += nbytes
                f = Frame(degraded, f.people, f.decoys, f.canopy)
            dets = det.detect(f)
            hits = {d.truth for d in dets if d.truth is not None}
            tp += len(hits)
            fn += len(f.people) - len(hits)
            fp += sum(1 for d in dets if d.truth is None)
            if not stream:
                sent += 120 + sum(200 + len(jpeg_bytes(crop_with_context(f.image, d.box))) for d in dets)
        n = len(frames)
        rows.append({
            "config": name,
            "person_px": round(cam.person_px(altitude, det.input_width_px), 1),
            "recall": round(tp / max(1, tp + fn), 3),
            "false_alarms_per_frame": round(fp / n, 3),
            "kb_per_frame": round(sent / n / 1024, 2),
            "kb_per_minute": round(sent / n / 1024 * 60 / SECONDS_PER_FRAME, 1),
        })
    return rows
