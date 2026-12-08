import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.experiment_a import evaluate, make_frames  # noqa: E402
from swarm_rescue.config import MissionSettings, Settings  # noqa: E402
from swarm_rescue.mission.baseline import FixedPlanMission  # noqa: E402


def test_experiment_a_edge_sends_less_and_finds_more():
    rows = {r["config"].split()[0] + r["config"].split()[1]: r for r in evaluate(make_frames(40, seed=3))}
    edge = rows["edge(tiled"]
    worst_stream = min((r for k, r in rows.items() if k.startswith("stream")), key=lambda r: r["kb_per_frame"])
    assert edge["kb_per_frame"] < worst_stream["kb_per_frame"]
    assert edge["recall"] >= max(r["recall"] for k, r in rows.items() if k.startswith("stream"))


def test_fixed_plan_baseline_uses_no_model_calls():
    r = asyncio.run(FixedPlanMission(Settings(mission=MissionSettings(seed=1, max_steps=600))).run())
    assert r.llm_calls == 0 and r.coverage > 0.1
