"""Run one SwarmRescue mission without a human, for tests and evaluation.

Approvals are made by the evaluation stand-in for a perfect human (it knows the
ground truth). To approve sightings yourself, use the dashboard:
    streamlit run dashboard.py

Examples:
    python main.py                                  # offline (mock models)
    python main.py --drones 3 --seed 12 --mode stream
    python main.py --description "red jacket, may be lying down"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from swarm_rescue.config import load_settings
from swarm_rescue.mission.approval import AutoApprover
from swarm_rescue.mission.orchestrator import Mission


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SwarmRescue mission runner")
    p.add_argument("--drones", type=int, default=4)
    p.add_argument("--victims", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--minutes", type=float, default=120, help="simulated time limit")
    p.add_argument("--description", default="", help="what is known about the lost person (free text)")
    p.add_argument("--spare-batteries", type=int, default=None,
                   help="charged spare batteries at the base (-1 = unlimited; default from settings)")
    p.add_argument("--mode", choices=["onboard", "stream"], default="onboard")
    p.add_argument("--detector", choices=["simulated", "onnx", "onnx-stock", "yolo"], default="simulated",
                   help="onnx: YOLO11n fine-tuned on HERIDAL (stock if not trained yet); onnx-stock: stock "
                        "YOLO11n. Real models need real photos (--images); on drawn images they find little")
    p.add_argument("--images", default=None,
                   help="dataset folder of real aerial photos (e.g. data/heridal/testImages); default: drawn images")
    p.add_argument("--run-dir", type=Path, default=None, help="where to save the log, map and results")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


async def main() -> None:
    a = parse_args()
    settings = load_settings()
    m = settings.mission
    m.n_drones, m.n_victims, m.seed = a.drones, a.victims, a.seed
    m.max_steps = int(a.minutes * 60 / 5)
    m.person_description = a.description
    if a.spare_batteries is not None:
        m.spare_batteries = a.spare_batteries
    run_dir = a.run_dir or Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    mission = Mission(settings, approver=AutoApprover(), mode=a.mode, detector=a.detector, run_dir=run_dir, images=a.images)

    print(f"SwarmRescue | backend={settings.llm.backend} drones={a.drones} seed={a.seed} mode={a.mode} "
          f"detector={a.detector} images={a.images or 'synthetic'} | log: {run_dir}")
    shown = 0

    def on_tick(ms: Mission) -> None:
        nonlocal shown
        if a.quiet:
            return
        for entry in ms.transcript[shown:]:
            ev = {k: v for k, v in entry["event"].items() if k != "t_minutes"}
            print(f"[{entry['t'] / 60:5.1f} min] event {json.dumps(ev)}")
            print(f"            commander: {entry['reply'][:150]}")
        shown = len(ms.transcript)

    t0 = time.perf_counter()
    result = await mission.run(on_tick=on_tick)
    wall = time.perf_counter() - t0

    for msg in mission.state.messages:
        print(f"MESSAGE to {msg['to']} via {msg['via']}: {msg['text']}")
    print("\nRESULT", json.dumps(asdict(result), indent=2))
    t = result.extra
    print(f"wall time {wall:.1f} s | agent model {t['llm_calls']} calls, avg {t['llm_avg_ms']} ms | "
          f"vision model {t['vlm_calls']} calls, avg {t['vlm_avg_ms']} ms | detector avg {t['detector_avg_ms']} ms/frame")

    from swarm_rescue.ui.map_view import draw_map
    run_dir.mkdir(parents=True, exist_ok=True)
    draw_map(mission.state, show_truth=True).savefig(run_dir / "final_map.png", dpi=130)
    (run_dir / "result.json").write_text(json.dumps(asdict(result), indent=2))
    (run_dir / "transcript.json").write_text(json.dumps(mission.transcript, indent=2, default=str))
    print(f"saved {run_dir / 'final_map.png'}")


if __name__ == "__main__":
    # real models may reply with emoji, which a Windows console (cp1252) cannot print
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(main())
