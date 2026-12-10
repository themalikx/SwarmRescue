"""SwarmRescue live dashboard.

    streamlit run dashboard.py

The mission runs in the background. When the Commander asks for approval, the
crop, the vision model's verdict and Approve / Dismiss buttons appear on the
right. Nothing is sent to the lost person or the ground team until you approve.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from swarm_rescue.config import load_settings
from swarm_rescue.ui.map_view import draw_map
from swarm_rescue.ui.runner import MissionRunner

st.set_page_config(page_title="SwarmRescue", layout="wide")


def fmt_ms(ms: float) -> str:
    if ms <= 0:
        return "-"
    if ms < 1:
        return "< 1 ms"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def new_runner(seed: int, drones: int, victims: int) -> MissionRunner:
    s = load_settings()
    s.mission.seed, s.mission.n_drones, s.mission.n_victims = seed, drones, victims
    s.mission.max_steps = 1440
    old = st.session_state.get("runner")
    if old:
        old.stop()
    r = MissionRunner(s, run_dir=Path("runs") / f"dashboard-{time.strftime('%Y%m%d-%H%M%S')}")
    st.session_state.runner = r
    return r


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("SwarmRescue")
    st.caption(f"Model backend: **{load_settings().llm.backend}** (set LLM_BACKEND in .env)")
    seed = st.number_input("Scenario seed", 0, 10_000, 7)
    drones = st.slider("Drones", 2, 6, 4)
    victims = st.slider("Lost people", 1, 3, 1)
    if st.button("New mission", type="primary", use_container_width=True) or "runner" not in st.session_state:
        new_runner(int(seed), drones, victims)
    runner: MissionRunner = st.session_state.runner
    runner.paused = not st.toggle("Run mission", value=not runner.paused, key=f"run-{id(runner)}")
    runner.speed = st.select_slider("Speed (ticks per second)", [0.5, 1, 2, 4, 8], value=2)
    show_truth = st.toggle("Show true position (evaluation only)", value=False)
    st.caption("Each tick is 30 s of simulated time. The Commander is called only when something happens.")


@st.fragment(run_every=1.0)
def live() -> None:
    runner: MissionRunner = st.session_state.runner
    m = runner.mission
    with runner.lock:
        state = m.state
        status = "finished" if m.done else ("paused" if runner.paused else "running")
        if runner.error:
            st.error(f"Mission stopped: {runner.error}")
        k = st.columns(6)
        k[0].metric("Status", status)
        k[1].metric("Mission time", f"{state.t / 60:.1f} min")
        k[2].metric("Area searched", f"{m.sim.coverage:.0%}")
        k[3].metric("Sightings", len(state.sightings))
        k[4].metric("Model calls", state.llm_calls)
        k[5].metric("Found", f"{sum(v.found for v in m.sim.world.victims)}/{len(m.sim.world.victims)}")
        t = m.timing()
        g = st.columns(3)
        g[0].metric("Agent model: avg per call", fmt_ms(t["llm_avg_ms"]),
                    help=f"{t['llm_calls']} calls to the agents' language model ({m.settings.llm.model}).")
        g[1].metric("Vision model: avg per call", fmt_ms(t["vlm_avg_ms"]),
                    help=f"{t['vlm_calls']} image checks by the vision model ({m.settings.llm.vlm_model}).")
        g[2].metric("Onboard detector: avg per frame", fmt_ms(t["detector_avg_ms"]),
                    help=f"{t['detector_frames']} frames processed by {getattr(m.sim.sensor, 'detector_name', 'detector')}.")

        left, right = st.columns([3, 2])
        with left:
            fig = draw_map(state, show_truth=show_truth, figsize=(7, 7))
            st.pyplot(fig, clear_figure=True)
        with right:
            st.subheader("Approval needed")
            pending = state.pending_approvals()
            if not pending:
                st.info("No sighting is waiting for you.")
            for sid in pending:
                rec = state.sightings[sid]
                with st.container(border=True):
                    a, b = st.columns([1, 2], gap="medium")
                    a.image(Image.open(io.BytesIO(rec.s.crop_jpeg)), caption=f"sighting {sid}",
                            use_container_width=True)
                    b.markdown(f"**{state.approvals[sid]['summary']}**")
                    if rec.vlm:
                        b.caption(f"Vision model: person={rec.vlm.person}, confidence {rec.vlm.confidence:.2f} - "
                                  f"{rec.vlm.reason}")
                    b.caption(f"Onboard score {rec.s.score:.2f}, drone {rec.s.drone_id}, "
                              f"position x={rec.s.x:.0f} m, y={rec.s.y:.0f} m")
                    y, n = b.columns(2)
                    if y.button("Approve", key=f"y{sid}", type="primary", use_container_width=True):
                        runner.decide(sid, True)
                    if n.button("Dismiss", key=f"n{sid}", use_container_width=True):
                        runner.decide(sid, False)

            st.subheader("Messages sent")
            if state.messages:
                for msg in state.messages[-6:]:
                    st.success(f"**To {msg['to']}** ({msg['via']}, t={msg['t'] / 60:.1f} min): {msg['text']}")
            else:
                st.caption("Nothing is sent before a human approves a sighting.")

        tabs = st.tabs(["Ranked sightings", "Drones", "Commander log", "Safety gate"])
        with tabs[0]:
            rows = sorted((r.public() for r in state.sightings.values()), key=lambda r: -r["rank_score"])
            if rows:
                df = pd.DataFrame(rows)[["sighting_id", "status", "rank_score", "onboard_score", "drone_id", "x_m", "y_m"]]
                st.dataframe(df, hide_index=True, use_container_width=True, height=260)
            st.caption("Low-ranked sightings are never deleted; they stay here for review.")
        with tabs[1]:
            st.dataframe(pd.DataFrame(state.drone_status()), hide_index=True, use_container_width=True)
        with tabs[2]:
            for e in reversed(m.transcript[-15:]):
                ev = {k: v for k, v in e["event"].items() if k != "t_minutes"}
                st.markdown(f"`{e['t'] / 60:5.1f} min` **event** {ev}  \n→ {e['reply'][:300]}")
        with tabs[3]:
            log = m.sim.gate.log
            st.write(f"{len(log)} commands checked, {sum(not v.approved for v in log)} rejected")
            rej = [{"drone": v.command.drone_id if v.command else None, "action": v.command.action if v.command else None,
                    "reason": v.reason} for v in log if not v.approved][-20:]
            if rej:
                st.dataframe(pd.DataFrame(rej), hide_index=True, use_container_width=True)


live()
