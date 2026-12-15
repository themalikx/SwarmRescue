"""Run experiments A and B and save tables and charts.

    python eval/run_eval.py --only a           # detector on the HERIDAL test photos (all 101: 20 min or more; no AI calls)
    python eval/run_eval.py --only b --seeds 5 # agents vs fixed plan with the Lehmus models (VPN on, slow)

Both use the HERIDAL-trained detector. Experiment B can be stopped and started again: finished
missions are kept. Outputs go to eval/results/: CSV tables, PNG charts and summary.md.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.experiment_a import evaluate, load_frames  # noqa: E402
from swarm_rescue.config import MissionSettings, Settings, load_settings  # noqa: E402
from swarm_rescue.mission.baseline import FixedPlanMission  # noqa: E402
from swarm_rescue.mission.orchestrator import Mission  # noqa: E402
from swarm_rescue.vision.detector import make_detector  # noqa: E402
from swarm_rescue.vision.scene import DEFAULT_PHOTOS  # noqa: E402

OUT = ROOT / "eval" / "results"
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#b3b3b3", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ebebeb", "axes.axisbelow": True, "font.size": 9})


def experiment_a(limit: int | None) -> pd.DataFrame:
    df = pd.DataFrame(evaluate(load_frames(DEFAULT_PHOTOS, limit), make_detector()))
    df.to_csv(OUT / "experiment_a.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = [c.replace(" (", "\n(") for c in df.config]
    colors = [BLUE] + [ORANGE] * (len(df) - 1)
    axes[0].barh(names, df.recall, color=colors)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_title("Share of people detected", loc="left", fontsize=10)
    axes[0].invert_yaxis()
    for i, v in enumerate(df.recall):
        axes[0].text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8)
    axes[1].barh(names, df.kb_per_minute, color=colors)
    axes[1].set_xlim(0, df.kb_per_minute.max() * 1.15)
    axes[1].set_title("Data over the radio per drone (KB per minute)", loc="left", fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_yticklabels([])
    for i, v in enumerate(df.kb_per_minute):
        axes[1].text(v + df.kb_per_minute.max() * 0.01, i, f"{v:,.0f}", va="center", fontsize=8)
    fig.suptitle("Experiment A: detect on the drone vs on compressed video (HERIDAL test photos)", x=0.01, ha="left",
                 fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "experiment_a.png", dpi=150)
    plt.close(fig)
    return df


async def _one(kind: str, seed: int, base: Settings, minutes: float) -> dict:
    s = Settings(llm=base.llm, mission=MissionSettings(seed=seed, n_drones=4, max_steps=int(minutes * 12)))
    m = Mission(s) if kind == "agents" else FixedPlanMission(s)
    t0 = time.perf_counter()
    r = await m.run()
    if getattr(m, "ended_by", None):
        sys.exit(f"Stopped, this mission is not counted: {m.end_reason}")
    d = asdict(r)
    d.pop("extra")
    found = d.pop("found_t_min")
    return {"arm": kind, "seed": seed, "time_to_find_min": found.get(0), "wall_s": round(time.perf_counter() - t0, 1), **d}


def experiment_b(seeds: int, minutes: float, budget_s: float | None = None, fresh: bool = False) -> pd.DataFrame | None:
    """Runs are appended to experiment_b_runs.jsonl and skipped if already done, so a long
    evaluation (e.g. against Lehmus) can be stopped and resumed. Returns None if the time
    budget ran out before every scenario finished."""
    import json
    runs_file = OUT / "experiment_b_runs.jsonl"
    if fresh and runs_file.exists():
        runs_file.unlink()
    done = set()
    if runs_file.exists():
        for line in runs_file.read_text().splitlines():
            r = json.loads(line)
            done.add((r["arm"], r["seed"]))
    base = load_settings()
    t_start = time.perf_counter()
    for seed in range(1, seeds + 1):
        for kind in ("agents", "fixed"):
            if (kind, seed) in done:
                continue
            if budget_s and time.perf_counter() - t_start > budget_s:
                print(f"time budget reached; {len(done)} runs saved. Run the same command again to continue.")
                return None
            row = asyncio.run(_one(kind, seed, base, minutes))
            with runs_file.open("a") as f:
                f.write(json.dumps(row) + "\n")
            done.add((kind, seed))
            print(f"  seed {seed:3d} {kind:6s} found={row['found_all']!s:5s} t={row['time_to_find_min']} "
                  f"coverage={row['coverage']} model_calls={row['llm_calls']}", flush=True)
    rows = [json.loads(line) for line in runs_file.read_text().splitlines()]
    df = pd.DataFrame([r for r in rows if r["seed"] <= seeds]).sort_values(["seed", "arm"])
    df.to_csv(OUT / "experiment_b.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2, 1]})
    for i, (arm, col) in enumerate((("agents", BLUE), ("fixed", ORANGE))):
        sub = df[df.arm == arm]
        t = sub.time_to_find_min.fillna(minutes)
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(t))
        axes[0].scatter(t, i + jitter, s=22, color=col, alpha=0.8,
                        label=f"{arm} (median {t.median():.0f} min)")
        axes[0].plot([t.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    axes[0].axvline(minutes, color=GRAY, ls="--", lw=1)
    axes[0].text(minutes, 1.45, " not found", fontsize=8, color="#666")
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["agent re-planning", "fixed grid plan"])
    axes[0].set_xlabel("Minutes until the person was confirmed (one dot per scenario)")
    axes[0].set_ylim(-0.6, 1.6)
    found = df.groupby("arm").found_all.mean().reindex(["agents", "fixed"])
    axes[1].bar(["agent re-planning", "fixed grid plan"], found.values, color=[BLUE, ORANGE], width=0.5)
    for i, v in enumerate(found.values):
        axes[1].text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title(f"Found within {minutes:.0f} min", loc="left", fontsize=10)
    fig.suptitle(f"Experiment B: agents vs fixed plan ({seeds} scenarios, same seeds for both)",
                 x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "experiment_b.png", dpi=150)
    plt.close(fig)
    return df


def summary(a: pd.DataFrame | None, b: pd.DataFrame | None, models: str, minutes: float) -> str:
    lines = ["# Evaluation results", "",
             f"AI models on Lehmus: **{models}**. Detector: YOLO11n trained on HERIDAL, on the HERIDAL "
             "test photos (not used for training).", ""]
    if a is not None:
        lines += ["## Experiment A: edge vs stream", "", a.to_markdown(index=False), "", "![](experiment_a.png)", ""]
    if b is not None:
        g = b.groupby("arm")
        t = b.assign(t=b.time_to_find_min.fillna(minutes)).groupby("arm").t
        tab = pd.DataFrame({
            "scenarios": g.size(),
            "found": g.found_all.mean().map("{:.0%}".format),
            "median minutes to find": t.median().round(1),
            "25-75% range": [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(t.quantile(0.25), t.quantile(0.75))],
            "mean coverage": g.coverage.mean().round(2),
            "model calls (mean)": g.llm_calls.mean().round(0),
            "VLM calls (mean)": g.vlm_calls.mean().round(0),
            "false approvals": g.false_approvals.sum(),
            "unsafe commands blocked": g.unsafe_blocked.sum(),
        })
        lines += ["## Experiment B: agent re-planning vs fixed grid plan", "", tab.to_markdown(), "",
                  f"Not-found scenarios are counted as {minutes:.0f} min in the medians.", "", "![](experiment_b.png)", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["a", "b"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--photos", type=int, default=None, help="experiment A: only the first N photos")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--budget-s", type=float, default=None, help="stop after this many seconds; rerun to resume")
    ap.add_argument("--fresh", action="store_true", help="discard saved experiment B runs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    a = b = None
    if args.only in (None, "a"):
        print("Experiment A ...", flush=True)
        a = experiment_a(args.photos)
        print(a.to_string(index=False))
    if args.only in (None, "b"):
        print(f"Experiment B ({args.seeds} seeds) ...", flush=True)
        b = experiment_b(args.seeds, args.minutes, args.budget_s, args.fresh)
        if b is None:
            return
    if a is None and (OUT / "experiment_a.csv").exists():
        a = pd.read_csv(OUT / "experiment_a.csv")
    if b is None and (OUT / "experiment_b.csv").exists():
        b = pd.read_csv(OUT / "experiment_b.csv")
    llm = load_settings().llm
    (OUT / "summary.md").write_text(summary(a, b, f"{llm.model} (agents), {llm.vlm_model} (vision)", args.minutes),
                                    encoding="utf-8")
    print(f"saved results to {OUT}")


if __name__ == "__main__":
    main()
