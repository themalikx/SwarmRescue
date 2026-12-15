"""SwarmRescue live dashboard.

    python -m streamlit run dashboard.py

The mission runs in the background. When the Commander asks for approval, the
crop, the vision model's verdict and Approve / Dismiss buttons appear on the
right. Several sightings can wait at once; the mission and the other drones keep
going while they do. Nothing is sent to the lost person or the ground team until
you approve.

Search area: a real place picked on an OpenStreetMap map (search by name, click
the last-seen point and the base camp). Forests, paths, streams, lakes and ground
height come from open map data.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from swarm_rescue import setup_check
from swarm_rescue.config import MissionSettings, load_settings
from swarm_rescue.mission import ai_link
from swarm_rescue.ui.calls_view import ai_calls_tab
from swarm_rescue.ui.runner import MissionRunner

st.set_page_config(page_title="SwarmRescue", layout="wide")
st.markdown("""<style>
[data-testid="stMetricValue"] { font-size: 1.15rem; }
[data-testid="stMetricLabel"] p { font-size: 0.8rem; }
[data-testid="stMetric"] { padding: 0; }
/* less empty space above the page and around the sidebar */
[data-testid="stMainBlockContainer"] { padding: 2.4rem 2rem 1rem; }
/* the top bar (Deploy, menu) becomes a small see-through strip in the top-right corner,
   so it no longer takes a full row above the page */
[data-testid="stHeader"] { position: fixed; top: 0; right: 0; left: auto; width: 13rem; height: 2.2rem;
  background: transparent; }
[data-testid="stHeader"] [data-testid="stToolbar"] { right: 0.6rem; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stSidebarHeader"] { height: 2.2rem; padding: 0.4rem 0.8rem 0; }
[data-testid="stSidebarUserContent"] { padding: 0 0.9rem 0.5rem; }
/* arrow at the bottom of the sidebar while there is more to scroll;
   it fades out at the end (browsers without scroll timelines just show it) */
[data-testid="stSidebarUserContent"]::after {
  content: "\\2304  more below"; display: block; position: sticky; bottom: 0;
  margin: 0 -0.9rem; padding: 0.6rem 0 0.3rem; text-align: center;
  font-size: 0.8rem; color: rgba(250,250,250,0.75); pointer-events: none;
  background: linear-gradient(to bottom, transparent, var(--sidebar-bg, rgba(38,39,48,0.97)) 55%);
  opacity: 0; animation: sr-more linear both; animation-timeline: scroll(nearest block);
}
@keyframes sr-more { 0%, 92% { opacity: 1; } 100% { opacity: 0; } }
</style>""", unsafe_allow_html=True)

DEFAULT_CENTER = (65.0121, 25.4651)       # Oulu, Finland: where the map opens before a search
DESCRIPTION_HELP = ("What the search team knows, e.g. 'red jacket, blue backpack, may be lying down'. "
                    "From 60 m only clothing colour, posture and large objects are visible. The vision model "
                    "says whether each person matches; a match ranks a sighting higher, a mismatch never "
                    "hides it.")


def fmt_ms(ms: float) -> str:
    if ms <= 0:
        return "-"
    if ms < 1:
        return "< 1 ms"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


@st.cache_resource(show_spinner="Loading the photo dataset ...")
def load_scene():
    from swarm_rescue.vision import scene
    return scene.make_scene()


@st.cache_resource(show_spinner="Loading map data for the area (OpenStreetMap, elevation) ... "
                   "If the free map-data server is busy, the terrain is read from the map picture instead.")
def load_area(last_seen: tuple, base: tuple | None, name: str):
    from swarm_rescue.geo.area import build_area
    m = MissionSettings()
    return build_area(last_seen, base, size=m.grid_size, cell_m=m.cell_size_m, name=name)


@st.cache_data(show_spinner="Searching ...", ttl=3600)
def find_place(query: str) -> list[dict]:
    from swarm_rescue.geo.search import search_place
    return search_place(query)


@st.cache_resource
def mission_store() -> dict:
    """The running mission lives on the server, not in the browser tab, so a page refresh
    (which Streamlit treats as a new visitor) reconnects to it instead of orphaning it."""
    return {"runner": None, "alerted": set()}


def attach_mission() -> None:
    """Put the server's current mission into this page's session (after a refresh too)."""
    store = mission_store()
    r = store["runner"]
    if r is not None and r.stopped:
        store["runner"] = r = None
    if r is not None and st.session_state.get("runner") is not r:
        st.session_state.runner = r
        st.session_state.alerted = store["alerted"]


def new_runner(seed: int, drones: int, victims: int, images, description: str = "",
               batteries: tuple[int, int, float] | None = None, area=None, live: bool = True,
               watch_wait: bool = False, end_on_approve: bool = True) -> MissionRunner:
    s = load_settings()
    s.mission.seed, s.mission.n_drones, s.mission.n_victims = seed, drones, victims
    s.mission.max_steps = 1440
    s.mission.person_description = description
    s.mission.watch_while_waiting = watch_wait
    s.mission.end_on_approval = end_on_approve
    if batteries:
        s.mission.spare_batteries, s.mission.chargers, s.mission.charge_minutes = batteries
    store = mission_store()
    for old in {id(x): x for x in (st.session_state.get("runner"), store["runner"]) if x}.values():
        old.stop()
    r = MissionRunner(s, run_dir=Path("runs") / f"dashboard-{time.strftime('%Y%m%d-%H%M%S')}",
                      images=images, area=area, live=live)
    st.session_state.runner = store["runner"] = r
    st.session_state.alerted = store["alerted"] = set()
    return r


# ------------------------------------------------------------------ area picker (real place)
def area_state() -> dict:
    return st.session_state.setdefault("area", {"last_seen": None, "base": None, "name": "",
                                                "center": DEFAULT_CENTER, "zoom": 12})


def _use_result() -> None:
    a, label = area_state(), st.session_state.get("place_choice")
    hit = next((r for r in st.session_state.get("place_results", []) if r["name"] == label), None)
    if hit:
        a.update(last_seen=(hit["lat"], hit["lon"]), base=None, name=hit["name"].split(",")[0],
                 center=(hit["lat"], hit["lon"]), zoom=14)


def area_picker() -> None:
    import folium
    from streamlit_folium import st_folium

    from swarm_rescue.geo.area import grid_frame
    a = area_state()
    q, b = st.columns([4, 1], vertical_alignment="bottom")
    query = q.text_input("Search a place", key="place_query", placeholder="e.g. Oulanka National Park, Kuusamo")
    if b.button("Search", width="stretch") and query.strip():
        try:
            st.session_state.place_results = find_place(query.strip())
            if not st.session_state.place_results:
                st.warning("No place found with that name.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Place search failed ({type(e).__name__}). Check the internet connection.")
    results = st.session_state.get("place_results", [])
    if results:
        st.selectbox("Pick a result (sets the last-seen point there)", [r["name"] for r in results],
                     index=None, key="place_choice", on_change=_use_result)
    mode = st.radio("A click on the map sets the", ["last-seen point", "base camp"], horizontal=True,
                    key="click_mode")

    fmap = folium.Map(location=a["center"], zoom_start=a["zoom"], tiles="OpenStreetMap", control_scale=True)
    if a["last_seen"]:
        m = MissionSettings()
        frame, _ = grid_frame(*a["last_seen"], m.grid_size, m.cell_size_m)
        s, w, n, e = frame.bbox(m.grid_size * m.cell_size_m)
        folium.Rectangle([(s, w), (n, e)], color="#6a4ce2", weight=2, fill=False,
                         tooltip="search area (1.5 km square)").add_to(fmap)
        folium.Marker(a["last_seen"], tooltip="last seen", icon=folium.Icon(color="purple", icon="user")).add_to(fmap)
        if a["base"]:
            folium.Marker(a["base"], tooltip="base camp", icon=folium.Icon(color="black", icon="home")).add_to(fmap)
        else:
            corner = frame.to_latlon(0.5 * m.cell_size_m, (m.grid_size - 0.5) * m.cell_size_m)
            folium.Marker(corner, tooltip="base camp (default corner)",
                          icon=folium.Icon(color="gray", icon="home")).add_to(fmap)
    out = st_folium(fmap, height=440, use_container_width=True, key="area_map", returned_objects=["last_clicked"])
    click = (out or {}).get("last_clicked")
    if click and click != st.session_state.get("last_click_used"):
        st.session_state.last_click_used = click
        point = (round(click["lat"], 6), round(click["lng"], 6))
        if mode == "base camp":
            a["base"] = point
        else:
            a.update(last_seen=point, name="", center=point)
        st.rerun()
    ls = f"{a['last_seen'][0]:.5f}, {a['last_seen'][1]:.5f}" if a["last_seen"] else "not set (click the map)"
    base = f"{a['base'][0]:.5f}, {a['base'][1]:.5f}" if a["base"] else "south-west corner of the square"
    st.caption(f"Last seen: **{ls}** · Base camp: **{base}** · The search square is centred on the last-seen "
               "point. Map data (c) OpenStreetMap contributors; place search by Nominatim; heights by Open-Meteo.")


# ------------------------------------------------------------------ sidebar
attach_mission()
with st.sidebar:
    st.title("SwarmRescue")
    st.caption(f"AI: **{load_settings().llm.model or 'not set'}** on Lehmus. Detector: **YOLO11n trained on HERIDAL**.")
    st.caption("Pick the search area on the map, then start a mission.")
    seed = st.number_input("Scenario seed", 0, 10_000, 7,
                           help="Fixes where the simulated person really is (their walk from the last-seen point).")
    drones = st.slider("Drones", 2, 6, 4)
    victims = st.slider("Lost people", 1, 3, 1)
    description = st.text_area("Lost person description (optional)", max_chars=300, help=DESCRIPTION_HELP,
                               placeholder="e.g. red jacket, blue backpack, may be lying down")
    live = st.toggle(
        "Keep flying while the AI thinks", value=True,
        help="On: the drones keep flying while the vision model and the agents work, so a slow "
             "model costs mission time, like in real life (use a low speed for realistic timing). "
             "Off: the mission clock waits for the models.")
    end_on_approve = st.toggle(
        "End the search when I approve", value=True,
        help="On: approving a sighting (one per lost person) sends the rescuers and ends the search; "
             "the result then shows whether it really was the person. Off: the drones keep searching "
             "until the real person is approved, the time runs out or the area is searched twice.")
    watch_wait = st.toggle(
        "Circle over sightings while I decide", value=False,
        help="Off (default): every drone keeps searching while you decide, and one flies to the spot "
             "when you approve. On: a drone circles over each waiting sighting (keeps the person in "
             "view, but that drone stops searching).")
    with st.expander("Batteries at the base"):
        defaults = MissionSettings()
        unlimited = st.checkbox("Unlimited spare batteries", value=False)
        spares = -1 if unlimited else st.slider("Charged spare batteries", 0, 24, defaults.spare_batteries)
        chargers = st.slider("Chargers", 1, 8, defaults.chargers)
        charge_min = st.slider("Charging time, empty to full (min)", 10, 90, int(defaults.charge_minutes))
        st.caption("A landing drone swaps its battery for a charged spare (2 min). With none ready, it waits "
                   "on the pad until a charger finishes one.")

    problems = setup_check.problems()
    if not area_state()["last_seen"]:
        problems.append("Pick the last-seen point on the map (search a place or click the map).")
    for p in problems:
        st.error(p)

    start = st.button("New mission", type="primary", width="stretch", disabled=bool(problems))
    batteries = (spares, chargers, float(charge_min))
    if start and not problems:
        a = area_state()
        key = (tuple(a["last_seen"]), tuple(a["base"]) if a["base"] else None, a["name"])
        # tests put a ready-made area here, so they never touch the network
        area = st.session_state.get("area_override") or load_area(*key)
        if area.terrain is None:
            load_area.clear()           # let the next click try the download again
            st.error("Could not load the map data for this place: " + "; ".join(area.notes) + ".")
        else:
            new_runner(int(seed), drones, victims, load_scene(),
                       description, batteries, area, live, watch_wait, end_on_approve)
    runner: MissionRunner | None = st.session_state.get("runner")
    if runner is not None:
        st.caption(f"This mission: **{runner.area.name}**, **{runner.images_name}**, drones "
                   + ("**keep flying** while the AI thinks" if runner.live else "**wait** for the AI")
                   + (f". Terrain: **{runner.area.terrain_source}**" if getattr(runner.area, "terrain_source", "") else "")
                   + ". Changes apply when you click New mission.")
        for note in runner.area.notes:
            st.warning(note)
        def flip_pause() -> None:
            runner.paused = not runner.paused
        if not runner.mission.done:              # after the end the drones fly home by themselves
            st.button("▶ Run mission" if runner.paused else "⏸ Pause", on_click=flip_pause,
                      key=f"run-{id(runner)}", type="primary" if runner.paused else "secondary")
        runner.speed = st.select_slider(
            "Speed (steps per second, at most)", [0.1, 0.25, 0.5, 1, 2, 4, 8], value=2,
            help="One step is 30 s of mission time: 0.1 = 3x real time, 1 = 30x, 2 = 60x.")
        truth = st.toggle("Show true position (evaluation only)", value=runner.show_truth,
                          key=f"truth-{id(runner)}")
        if truth != runner.show_truth:
            runner.show_truth = truth
            runner.refresh()
        st.caption("Each step is 30 s of mission time. The Commander is called only when something happens.")
        with st.expander("Map layers"):
            layers = {"show_prob": st.checkbox("Probability lines (where the person likely is)", runner.show_prob),
                      "show_routes": st.checkbox("Drone routes", runner.show_routes),
                      "show_dismissed": st.checkbox("Dismissed sightings", runner.show_dismissed)}
            if any(getattr(runner, k) != v for k, v in layers.items()):
                for k, v in layers.items():
                    setattr(runner, k, v)
                runner.refresh()
        if not runner.mission.done:
            with st.popover("End mission", width="stretch"):
                st.write("All drones fly back to base and nothing more is sent. Sightings still "
                         "waiting stay undecided.")
                if st.button("Yes, end the mission", type="primary", key=f"end-{id(runner)}"):
                    runner.end_mission()


with st.expander("Mission area: pick the place on the map", expanded=st.session_state.get("runner") is None):
    area_picker()


def review_card(runner: MissionRunner, snap: dict, p: dict, first: bool) -> None:
    """One sighting waiting for the human: photo, where it is, what the AI thinks, and the buttons."""
    sid = p["sid"]
    with st.container(border=True):
        st.markdown(f"**#{sid}** · {p['summary']}")
        a, b = st.columns(2, gap="small")
        a.image(Image.open(io.BytesIO(p["crop"])), caption=f"#{sid}: drone photo (click to enlarge)",
                width="stretch")
        if p.get("minimap"):
            b.image(p["minimap"], caption="where (about 400 m across)", width="stretch")
        if p["vlm"]:
            person, conf, reason = p["vlm"]
            st.caption(f"Vision model: {'person' if person else 'no person'}, confidence {conf:.2f}: {reason}")
        if p["match"]:
            st.caption(f"Matches the description: **{p['match']}**")
        where = (f"lat {p['latlon']['lat']:.5f}, lon {p['latlon']['lon']:.5f}" if p["latlon"]
                 else f"x={p['x']:.0f} m, y={p['y']:.0f} m")
        waited = snap["t_min"] - p["requested_t"] / 60
        watch = f" · drone {p['watcher']} is circling over it" if p["watcher"] is not None else ""
        st.caption(f"Rank {p['rank']:.2f} · onboard score {p['score']:.2f} · drone {p['drone']} · {where} · "
                   f"⏱ waiting {waited:.1f} min{watch}")
        r = p.get("relook")
        if r:
            icon = {"flying": "🛫", "done": "📷", "failed": "⚠️"}[r["status"]]
            st.caption(f"{icon} {r['result']}")
            for n, crop in zip(r["new_sids"], r["crops"]):
                st.image(Image.open(io.BytesIO(crop)), caption=f"second look: sighting {n}", width=160)
        elif sid in runner.notes:
            st.caption(runner.notes[sid])
        y, n, look = st.columns(3)
        keys = {"y": "a", "n": "d", "l": "l"} if first else {}
        if y.button("Approve", key=f"y{sid}", type="primary", width="stretch", shortcut=keys.get("y")):
            runner.decide(sid, True)
            st.rerun(scope="fragment")
        if n.button("Dismiss", key=f"n{sid}", width="stretch", shortcut=keys.get("n")):
            runner.decide(sid, False)
            st.rerun(scope="fragment")
        flying = bool(r and r["status"] == "flying")
        if look.button("Look again", key=f"l{sid}", width="stretch", disabled=flying, shortcut=keys.get("l"),
                       help="A drone flies there for a new picture, then goes back to searching."):
            runner.look_again(sid)


MAP_WIDTH_PX = 640      # the live map; small enough to leave room for the review cards


def status_banner(snap: dict) -> None:
    """One line saying what is going on; at the end, why it ended and the results."""
    sm = snap.get("summary")
    if sm:
        found = (f"found at {min(sm['found_t_min'].values()):.1f} min" if sm["found"] and sm["found_t_min"]
                 else "not found")
        if sm["approved"] and not sm["found"]:
            found += " (the approved sighting was a false alarm)"
        text = (f"**Mission ended: {sm['reason']}.** Person {found} · {sm['t_min']:.1f} min · "
                f"{sm['coverage']:.0%} of the area searched · {sm['sightings']} sightings · "
                f"{sm['approved']} approved ({sm['false_approvals']} false alarm(s)) · "
                f"{sm['llm_calls']} agent calls, {sm['vlm_calls']} image checks")
        if snap.get("phase") == "returning":
            text += " · ✈️ drones flying back to base"
        st.markdown(f":{'green' if sm['found'] else 'orange'}-background[🏁 {text}]")
        return
    waiting = snap.get("waiting", 0)
    state = {"running": "Searching", "paused": "Paused"}.get(snap["status"], snap["status"].capitalize())
    text = (f"**{state}** · {snap['t_min']:.1f} min · {snap['coverage']:.0%} searched · "
            f"{snap['n_sightings']} sightings · found {snap['found']}/{snap['victims']}")
    if waiting:
        st.markdown(f":red-background[🚨 {text} · **{waiting} waiting for your decision** (Mission tab)]")
    else:
        st.markdown(f":blue-background[🛰️ {text} · nothing waiting for you]")


def drone_positions(drones: list[dict]) -> None:
    """Where every drone is right now, updated with the map."""
    rows = []
    for d in drones:
        where = (f"{d['lat']:.5f}, {d['lon']:.5f}" if "lat" in d else f"x={d['x_m']} m, y={d['y_m']} m")
        rows.append({"drone": f"D{d['drone_id']}", "status": d["status"], "battery": f"{d['battery']:.0%}",
                     "position (lat, lon)" if "lat" in d else "position": where,
                     "cells left": d["cells_left"], "radio": "ok" if d["link_ok"] else "lost"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def sighting_viewer(snap: dict) -> None:
    """Look at the image the vision model saw for any sighting, with its verdict."""
    by_id = {r["sighting_id"]: r for r in snap["ranked"]}
    sid = st.selectbox("View the image of sighting", list(by_id),
                       format_func=lambda i: f"{i} ({by_id[i]['status']}, rank {by_id[i]['rank_score']:.2f})",
                       key="view_sid")
    if sid is None or sid not in snap["crops"]:
        return
    r = by_id[sid]
    a, b = st.columns([1, 2], gap="medium")
    a.image(Image.open(io.BytesIO(snap["crops"][sid])), caption=f"sighting {sid}", width="stretch")
    v = r.get("vlm")
    if v:
        b.markdown(f"**Vision model:** {'person' if v['person'] else 'no person'}, "
                   f"confidence {v['confidence']:.2f}  \n{v['reason']}")
        if v.get("matches_description"):
            b.caption(f"Matches the description: **{v['matches_description']}**")
    else:
        b.caption("Not checked by the vision model yet.")
    b.caption(f"Status: {r['status']} · onboard score {r['onboard_score']:.2f} · drone {r['drone_id']} · "
              f"x={r['x_m']} m, y={r['y_m']} m")
    if sid in snap.get("labelled", {}):
        b.caption("Test data: " + ("**a labelled person is in this image**" if snap["labelled"][sid]
                                   else "**no labelled person in this image** (anyone you see was not labelled)"))


def mission_tab(runner: MissionRunner, snap: dict) -> None:
    """The map, the sightings waiting for a decision, and the tables."""
    t = snap["timing"]
    m = runner.mission
    g = st.columns(5)
    g[0].metric("Model calls", snap["llm_calls"], help="Calls to the agents' language model so far.")
    g[1].metric("Agent model / call", fmt_ms(t["llm_avg_ms"]),
                help=f"{t['llm_calls']} calls to the agents' language model ({m.settings.llm.model}).")
    g[2].metric("Vision model / call", fmt_ms(t["vlm_avg_ms"]),
                help=f"{t['vlm_calls']} image checks by the vision model ({m.settings.llm.vlm_model}).")
    g[3].metric("Detector / frame", fmt_ms(t["detector_avg_ms"]),
                help=f"{t['detector_frames']} camera frames processed by "
                     f"{getattr(m.sim.sensor, 'detector_name', 'the detector')}.")
    g[4].metric("Last step took", fmt_ms(1000 * snap["step_s"]),
                help="Real time for one 30-second mission step (all drones, detector and model calls).")

    bank = snap["bank"]
    if bank["charged"] != "unlimited":
        waiting = sum(1 for d in snap["drones"] if d["status"] == "waiting_for_battery")
        nxt = f", next ready in {bank['next_ready_min']} min" if bank.get("next_ready_min") is not None else ""
        st.caption(f"🔋 Batteries at base: **{bank['charged']} charged**, {bank['charging']} charging, "
                   f"{bank['queued']} waiting for a charger{nxt} · {bank['swaps']} swaps so far"
                   + (f" · **{waiting} drone(s) waiting for a battery**" if waiting else ""))

    pending = [p for p in snap["pending"] if p["sid"] not in runner.decided]
    alerted = st.session_state.setdefault("alerted", set())
    for p in pending:
        if p["sid"] not in alerted:
            alerted.add(p["sid"])
            st.toast(f"Sighting {p['sid']} needs your decision (score {p['rank']:.2f})", icon="🚨")

    left, right = st.columns([1, 1], gap="medium")      # map and review side by side, same width
    with left:
        st.image(snap["map_png"], width=MAP_WIDTH_PX)
        phase = runner.mission.phase if snap["status"] == "running" else None
        meanwhile = ("the drones keep flying meanwhile" if runner.live
                     else "the mission clock waits, so the drones pause")
        if phase == "agents":
            st.caption(f"🧠 The AI agents are deciding; {meanwhile}.")
        elif phase == "vision":
            st.caption(f"🔎 The vision model is checking new sightings; {meanwhile}.")
        drone_positions(snap["drones"])
    with right:
        st.subheader(f"Approval needed ({len(pending)})" if pending else "Approval needed")
        if not pending:
            st.info("No sighting is waiting for you. The drones keep searching.")
        else:
            st.caption("Most convincing first. The mission keeps running while you decide. "
                       "Keys for the top card: **A** approve, **D** dismiss, **L** look again.")
        for i, p in enumerate(pending):
            review_card(runner, snap, p, first=(i == 0))

        if snap["decided"]:
            with st.expander(f"Your decisions ({len(snap['decided'])})"):
                st.dataframe(pd.DataFrame(snap["decided"]), hide_index=True, width="stretch")

        st.subheader("Messages sent")
        if snap["messages"]:
            for msg in snap["messages"]:
                st.success(f"**To {msg['to']}** ({msg['via']}, t={msg['t'] / 60:.1f} min): {msg['text']}")
        else:
            st.caption("Nothing is sent before a human approves a sighting.")

    tabs = st.tabs(["Ranked sightings", "Drones", "Commander log", "Safety gate"])
    with tabs[0]:
        if snap["ranked"]:
            rows = []
            for r in snap["ranked"]:
                v = r.get("vlm") or {}
                rows.append({"sighting_id": r["sighting_id"], "status": r["status"], "rank_score": r["rank_score"],
                             "vision: person": v.get("person"), "vision: confidence": v.get("confidence"),
                             "matches description": v.get("matches_description"),
                             "onboard_score": r["onboard_score"], "drone_id": r["drone_id"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=260)
            sighting_viewer(snap)
        st.caption("Low-ranked sightings are never deleted; they stay here for review.")
    with tabs[1]:
        st.dataframe(pd.DataFrame(snap["drones"]), hide_index=True, width="stretch")
    with tabs[2]:
        for e in reversed(snap["transcript"]):
            ev = {k: v for k, v in e["event"].items() if k != "t_minutes"}
            st.markdown(f"`{e['t'] / 60:5.1f} min` **event** {ev}  \n→ {e['reply'][:300]}")
    with tabs[3]:
        st.write(f"{snap['gate_checked']} commands checked, {len(snap['gate_rejected'])} rejected")
        if snap["gate_rejected"]:
            st.dataframe(pd.DataFrame(snap["gate_rejected"]), hide_index=True, width="stretch")


@st.fragment(run_every=0.5)
def live() -> None:
    runner: MissionRunner | None = st.session_state.get("runner")
    if runner is None:
        st.info("Search a place or click the map to set where the person was last seen, then click "
                "**New mission** in the sidebar.")
        return
    snap = runner.snapshot
    if runner.error:
        st.error(f"Mission stopped: {runner.error}")
    if not snap:
        st.info("Preparing the mission ...")
        return
    status_banner(snap)
    down = snap.get("ai_down")
    if down:
        left = max(0.0, ai_link.GIVE_UP_S - down["waited"]) / 60
        st.warning(f"**AI not available:** {down['why']}. The drones finish their routes, keep taking photos and "
                   f"then wait at the base. {snap['unchecked']} photo(s) saved for checking. Trying again every "
                   f"{ai_link.RETRY_S:.0f} s; without the AI the mission ends in {left:.1f} min.")
    # only the open tab is drawn, so the keys A / D / L cannot decide about a card you do not see
    mission, calls = st.tabs(["🗺️ Mission", "🤖 AI calls"], key="main_tab", on_change="rerun")
    if calls.open:
        with calls:
            ai_calls_tab(runner)
    else:
        with mission:
            mission_tab(runner, snap)


live()
