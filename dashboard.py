"""SwarmRescue live dashboard.

    python -m streamlit run dashboard.py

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

from swarm_rescue.config import PROJECT_ROOT, load_settings
from swarm_rescue.ui.runner import MissionRunner

st.set_page_config(page_title="SwarmRescue", layout="wide")

MODELS = PROJECT_ROOT / "models"
# label -> (detector kind, model file it needs, or None)
DETECTORS = {
    "YOLO11n fine-tuned on HERIDAL": ("onnx", MODELS / "heridal_yolo11n.onnx"),
    "YOLO11n stock (COCO)": ("onnx-stock", MODELS / "yolo11n.onnx"),
    "Simulated (sensor model)": ("simulated", None),
}
DEFAULT_DATASET = "data/heridal/testImages"     # the fine-tuned model never saw these (trained on trainImages)
REAL_MODELS_DOC = {"onnx": "scripts/train_yolo.py", "onnx-stock": "models/README.md"}


def available(label: str) -> bool:
    model = DETECTORS[label][1]
    return model is None or model.exists()


def default_setup() -> tuple[str, str | None]:
    """Detector kind and images for the first mission: the fine-tuned model on real photos
    when both are on disk, else the simulated detector on drawn images."""
    label = next(iter(DETECTORS))
    data = PROJECT_ROOT / DEFAULT_DATASET
    if available(label) and data.exists():
        return DETECTORS[label][0], str(data)
    return "simulated", None


def fmt_ms(ms: float) -> str:
    if ms <= 0:
        return "-"
    if ms < 1:
        return "< 1 ms"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


@st.cache_resource(show_spinner="Loading the photo dataset ...")
def load_scene(folder: str):
    from swarm_rescue.vision.scene import DatasetScene
    return DatasetScene(folder)


def new_runner(seed: int, drones: int, victims: int, detector: str, images) -> MissionRunner:
    s = load_settings()
    s.mission.seed, s.mission.n_drones, s.mission.n_victims = seed, drones, victims
    s.mission.max_steps = 1440
    old = st.session_state.get("runner")
    if old:
        old.stop()
    r = MissionRunner(s, run_dir=Path("runs") / f"dashboard-{time.strftime('%Y%m%d-%H%M%S')}",
                      detector=detector, images=images)
    st.session_state.runner = r
    return r


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("SwarmRescue")
    st.caption(f"Model backend: **{load_settings().llm.backend}** (set LLM_BACKEND in .env)")
    seed = st.number_input("Scenario seed", 0, 10_000, 7)
    drones = st.slider("Drones", 2, 6, 4)
    victims = st.slider("Lost people", 1, 3, 1)

    labels = list(DETECTORS)
    first_ok = next((i for i, lab in enumerate(labels) if available(lab)), len(labels) - 1)
    det_label = st.selectbox("Onboard detector", labels, index=first_ok,
                             help="Fine-tuned: YOLO11n trained on HERIDAL aerial photos (recall 0.90 on the "
                                  "test photos). Stock: the same model with COCO weights (recall 0.28). Both "
                                  "run tiled, about 0.3 s per camera frame on a CPU. Simulated: calibrated "
                                  "sensor model, instant, for drawn images.")
    detector, model_file = DETECTORS[det_label]
    problems = []
    if model_file is not None and not model_file.exists():
        problems.append(f"models/{model_file.name} is missing (see {REAL_MODELS_DOC[detector]}).")

    img_mode = st.radio("Camera images", ["Drawn (synthetic)", "Real photos (dataset)"],
                        index=0 if detector == "simulated" else 1,
                        help="Real photos: each cell the drones image shows a window from a dataset photo; "
                             "cells with the lost person show a labelled person.")
    images = None
    if img_mode.startswith("Real"):
        folder = st.text_input("Dataset folder", DEFAULT_DATASET)
        path = (PROJECT_ROOT / folder) if not Path(folder).is_absolute() else Path(folder)
        if not path.exists():
            problems.append(f"{folder} not found (see data/README.md).")
        else:
            images = str(path)
    if detector != "simulated" and images is None and not problems:
        st.caption("Tip: the real detector finds little on drawn images; use real photos with it.")
    for p in problems:
        st.error(p)

    start = st.button("New mission", type="primary", use_container_width=True, disabled=bool(problems))
    if (start or "runner" not in st.session_state) and not problems:
        scene = load_scene(images) if images else None
        new_runner(int(seed), drones, victims, detector, scene)
    elif "runner" not in st.session_state:
        kind, data = default_setup()
        new_runner(int(seed), drones, victims, kind, load_scene(data) if data else None)
    runner: MissionRunner = st.session_state.runner
    st.caption(f"This mission: **{runner.detector}** detector, **{runner.images_name}** images. "
               "Changes apply when you click New mission.")

    runner.paused = not st.toggle("Run mission", value=not runner.paused, key=f"run-{id(runner)}")
    runner.speed = st.select_slider("Speed (steps per second, at most)", [0.5, 1, 2, 4, 8], value=2)
    truth = st.toggle("Show true position (evaluation only)", value=runner.show_truth, key=f"truth-{id(runner)}")
    if truth != runner.show_truth:
        runner.show_truth = truth
        runner.refresh()
    st.caption("Each step is 30 s of mission time. The Commander is called only when something happens.")


@st.fragment(run_every=1.0)
def live() -> None:
    runner: MissionRunner = st.session_state.runner
    snap = runner.snapshot
    if runner.error:
        st.error(f"Mission stopped: {runner.error}")
    if not snap:
        st.info("Preparing the mission ...")
        return
    k = st.columns(6)
    k[0].metric("Status", snap["status"])
    k[1].metric("Mission time", f"{snap['t_min']:.1f} min")
    k[2].metric("Area searched", f"{snap['coverage']:.0%}")
    k[3].metric("Sightings", snap["n_sightings"])
    k[4].metric("Model calls", snap["llm_calls"])
    k[5].metric("Found", f"{snap['found']}/{snap['victims']}")
    t = snap["timing"]
    m = runner.mission
    g = st.columns(4)
    g[0].metric("Agent model: avg per call", fmt_ms(t["llm_avg_ms"]),
                help=f"{t['llm_calls']} calls to the agents' language model ({m.settings.llm.model}).")
    g[1].metric("Vision model: avg per call", fmt_ms(t["vlm_avg_ms"]),
                help=f"{t['vlm_calls']} image checks by the vision model ({m.settings.llm.vlm_model}).")
    g[2].metric("Onboard detector: avg per frame", fmt_ms(t["detector_avg_ms"]),
                help=f"{t['detector_frames']} camera frames processed by "
                     f"{getattr(m.sim.sensor, 'detector_name', 'the detector')}.")
    g[3].metric("Last step took", fmt_ms(1000 * snap["step_s"]),
                help="Real time for one 30-second mission step (all drones, detector and model calls).")

    left, right = st.columns([3, 2])
    with left:
        st.image(snap["map_png"], use_container_width=True)
    with right:
        st.subheader("Approval needed")
        pending = [p for p in snap["pending"] if p["sid"] not in runner.decided]
        if not pending:
            st.info("No sighting is waiting for you.")
        for p in pending:
            sid = p["sid"]
            with st.container(border=True):
                a, b = st.columns([1, 2], gap="medium")
                a.image(Image.open(io.BytesIO(p["crop"])), caption=f"sighting {sid}", use_container_width=True)
                b.markdown(f"**{p['summary']}**")
                if p["vlm"]:
                    person, conf, reason = p["vlm"]
                    b.caption(f"Vision model: person={person}, confidence {conf:.2f} - {reason}")
                b.caption(f"Onboard score {p['score']:.2f}, drone {p['drone']}, "
                          f"position x={p['x']:.0f} m, y={p['y']:.0f} m")
                y, n = b.columns(2)
                if y.button("Approve", key=f"y{sid}", type="primary", use_container_width=True):
                    runner.decide(sid, True)
                    st.rerun(scope="fragment")
                if n.button("Dismiss", key=f"n{sid}", use_container_width=True):
                    runner.decide(sid, False)
                    st.rerun(scope="fragment")

        st.subheader("Messages sent")
        if snap["messages"]:
            for msg in snap["messages"]:
                st.success(f"**To {msg['to']}** ({msg['via']}, t={msg['t'] / 60:.1f} min): {msg['text']}")
        else:
            st.caption("Nothing is sent before a human approves a sighting.")

    tabs = st.tabs(["Ranked sightings", "Drones", "Commander log", "Safety gate"])
    with tabs[0]:
        if snap["ranked"]:
            df = pd.DataFrame(snap["ranked"])[["sighting_id", "status", "rank_score", "onboard_score",
                                               "drone_id", "x_m", "y_m"]]
            st.dataframe(df, hide_index=True, use_container_width=True, height=260)
        st.caption("Low-ranked sightings are never deleted; they stay here for review.")
    with tabs[1]:
        st.dataframe(pd.DataFrame(snap["drones"]), hide_index=True, use_container_width=True)
    with tabs[2]:
        for e in reversed(snap["transcript"]):
            ev = {k: v for k, v in e["event"].items() if k != "t_minutes"}
            st.markdown(f"`{e['t'] / 60:5.1f} min` **event** {ev}  \n→ {e['reply'][:300]}")
    with tabs[3]:
        st.write(f"{snap['gate_checked']} commands checked, {len(snap['gate_rejected'])} rejected")
        if snap["gate_rejected"]:
            st.dataframe(pd.DataFrame(snap["gate_rejected"]), hide_index=True, use_container_width=True)


live()
