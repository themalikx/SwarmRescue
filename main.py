"""Run one SwarmRescue mission without a human, for evaluation.

Uses the real parts: the HERIDAL-trained detector on HERIDAL photos, and the Lehmus models (VPN on,
key in .env). Approvals are made by a stand-in for a perfect human, which knows the right answer.
To approve sightings yourself, use the dashboard:
    streamlit run dashboard.py

Examples:
    python main.py
    python main.py --drones 3 --seed 12 --description "red jacket, may be lying down"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from swarm_rescue import setup_check
from swarm_rescue.config import load_settings
from swarm_rescue.mission import ai_link
from swarm_rescue.mission.approval import AutoApprover
from swarm_rescue.mission.orchestrator import Mission


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SwarmRescue mission runner")
    p.add_argument("--drones", type=int, default=4)
    p.add_argument("--victims", type=int, default=1)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--minutes", type=float, default=120, help="simulated time limit")
    p.add_argument("--description", default="", help="what is known about the lost person (free text)")
    p.add_argument("--spare-batteries", type=int, default=None,
                   help="charged spare batteries at the base (-1 = unlimited; default from settings)")
    p.add_argument("--mode", choices=["onboard", "stream"], default="onboard")
    p.add_argument("--images", default=None, help="folder of labelled aerial photos (default: data/heridal/testImages, or data/sample_images without it)")
    p.add_argument("--run-dir", type=Path, default=None, help="where to save the log, map and results")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


async def main() -> None:
    a = parse_args()
    missing = setup_check.problems(a.images)
    if missing:
        sys.exit("Cannot start:\n  - " + "\n  - ".join(missing))
    settings = load_settings()
    m = settings.mission
    m.n_drones, m.n_victims, m.seed = a.drones, a.victims, a.seed
    m.max_steps = int(a.minutes * 60 / 5)
    m.person_description = a.description
    if a.spare_batteries is not None:
        m.spare_batteries = a.spare_batteries
    run_dir = a.run_dir or Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-seed{a.seed}"
    mission = Mission(settings, approver=AutoApprover(), mode=a.mode, run_dir=run_dir, images=a.images)

    print(f"SwarmRescue | drones={a.drones} seed={a.seed} mode={a.mode} model={settings.llm.model} | log: {run_dir}",
          flush=True)
    shown, offline = 0, False

    def on_tick(ms: Mission) -> None:
        nonlocal shown, offline
        if bool(ms.ai_down) != offline:            # always shown, so a wait is never silent
            offline = bool(ms.ai_down)
            print(f"AI not available: {ms.ai_down['why']}. Trying again every {ai_link.RETRY_S:.0f} s; the mission "
                  f"ends after {ai_link.GIVE_UP_S / 60:.0f} min without it." if offline else "AI is back.", flush=True)
        if a.quiet:
            return
        for entry in ms.transcript[shown:]:
            ev = {k: v for k, v in entry["event"].items() if k != "t_minutes"}
            print(f"[{entry['t'] / 60:5.1f} min] event {json.dumps(ev)}")
            print(f"            commander: {entry['reply'][:150]}", flush=True)
        shown = len(ms.transcript)

    t0 = time.perf_counter()
    result = await mission.run(on_tick=on_tick)
    wall = time.perf_counter() - t0
    mission.close()
    print(f"\nEnded: {mission.end_reason}")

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
