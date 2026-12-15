import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.experiment_a import evaluate  # noqa: E402
from standins.camera import SimulatedDetector, render_cell  # noqa: E402
from swarm_rescue.config import MissionSettings, Settings  # noqa: E402
from swarm_rescue.mission.baseline import FixedPlanMission  # noqa: E402


def test_experiment_a_counts_people_and_bytes():
    frames = [render_cell(i, 0.0, [(0.5, 0.5)] if i % 2 else [], person_px=10) for i in range(12)]
    rows = evaluate(frames, SimulatedDetector(false_alarm_rate=0.0))
    edge, streams = rows[0], rows[1:]
    assert edge["people"] == 6 and edge["photos"] == 12 and edge["recall"] > 0.5
    assert len(streams) == 3 and all(edge["kb_per_photo"] < s["kb_per_photo"] for s in streams)


def test_fixed_plan_baseline_uses_no_model_calls():
    r = asyncio.run(FixedPlanMission(Settings(mission=MissionSettings(seed=1, max_steps=600))).run())
    assert r.llm_calls == 0 and r.coverage > 0.1
