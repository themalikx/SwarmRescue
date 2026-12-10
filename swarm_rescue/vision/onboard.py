"""The simulated onboard computer: capture -> detect -> crop -> send.

`make_onboard_sensor` returns a function the Simulator calls every time a
drone reaches a cell centre. In "onboard" mode detection runs on the drone on
the full-quality frame and only small crops are sent. In "stream" mode every
frame is compressed and sent, and detection happens at the ground station.
"""

from __future__ import annotations

import time

from dataclasses import dataclass

from ..sim.drone import Drone
from ..sim.radio import DETECTION_META_BYTES, Packet
from ..sim.world import Cell, World
from .camera import Camera
from .crops import compress_like_stream, crop_with_context, jpeg_bytes
from .detector import Detector
from .synthetic import Frame, render_cell


@dataclass
class Sighting:
    """What the ground station receives for one onboard hit."""
    sid: int
    drone_id: int
    cell: Cell
    x: float              # metres (GPS stand-in)
    y: float
    score: float
    crop_jpeg: bytes
    t: float = 0.0
    truth_victim: int | None = None   # ground truth for evaluation and the mock VLM only


def capture(world: World, drone: Drone, cell: Cell, camera: Camera, visit: int = 1) -> tuple[Frame, list]:
    """Render what the camera sees over `cell`, with people placed where victims are.
    Each visit gives a new frame (other angle, light and moment), so a second look is a new chance."""
    cx, cy = world.cell_center(cell)
    swath = camera.swath_m(drone.altitude)
    victims = world.victims_in_cell(cell)
    xy = [(0.5 + (v.x - cx) / swath, 0.5 + (v.y - cy) / (swath * 0.75)) for v in victims]
    r, c = cell
    frame = render_cell(seed=world.seed * 100003 + r * 1000 + c + 7919 * (visit - 1), canopy=float(world.canopy[cell]),
                        people_xy=xy, person_px=6 + 4 * (60 / drone.altitude),
                        trail=bool(world.trails[cell]), stream=bool(world.streams[cell]))
    return frame, victims


def make_onboard_sensor(detector: Detector, mode: str = "onboard", camera: Camera | None = None,
                        clock=lambda: 0.0, scene=None):
    """scene: what the camera sees (vision.scene.SyntheticScene by default, or DatasetScene)."""
    camera = camera or Camera()
    if scene is None:
        from .scene import SyntheticScene
        scene = SyntheticScene()
    counter = {"n": 0}
    stats = {"frames": 0, "seconds": 0.0}      # onboard detector timing, shown in the dashboard
    visits: dict[Cell, int] = {}

    def sensor(drone: Drone, cell: Cell, world: World) -> list[Packet]:
        visits[cell] = visit = visits.get(cell, 0) + 1
        frame, victims = scene.capture(world, drone, cell, camera, visit)
        packets: list[Packet] = []
        if mode == "stream":
            degraded, nbytes = compress_like_stream(frame.image)
            packets.append(Packet(drone.did, "stream_frame", nbytes))
            frame = Frame(degraded, frame.people, frame.decoys, frame.canopy)
        t0 = time.perf_counter()
        detections = detector.detect(frame)
        stats["frames"] += 1
        stats["seconds"] += time.perf_counter() - t0
        for det in detections:
            counter["n"] += 1
            crop = jpeg_bytes(crop_with_context(frame.image, det.box))
            fx, fy = det.box.center
            cx, cy = world.cell_center(cell)
            swath = camera.swath_m(drone.altitude)
            x = cx + (fx / frame.image.width - 0.5) * swath
            y = cy + (fy / frame.image.height - 0.5) * swath * 0.75
            truth = victims[det.truth].vid if det.truth is not None and det.truth < len(victims) else None
            s = Sighting(counter["n"], drone.did, cell, x, y, det.score, crop, clock(), truth)
            if mode == "onboard":
                packets.append(Packet(drone.did, "detection", DETECTION_META_BYTES, s))
                packets.append(Packet(drone.did, "crop", len(crop)))
            else:   # stream mode: detection already happened on the ground, nothing extra to send
                packets.append(Packet(drone.did, "detection", 0, s))
        return packets

    sensor.stats = stats
    sensor.detector_name = getattr(detector, "name", type(detector).__name__)
    sensor.scene_name = scene.name
    return sensor
