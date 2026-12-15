"""The "AI calls" tab: a live list of every AI, tool and photo call, with the full text of one."""

from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st
from PIL import Image

from ..mission.ai_calls import KEEP

TYPES = {"🤖 AI": "ai", "🔧 Tools": "tool", "👁 Photos": "photo"}
ICON = {v: k.split()[0] for k, v in TYPES.items()}
STATUS = {"running": "⏳ running", "ok": "✅ ok", "failed": "❌ failed"}
NAMES = {"commander": "Commander", "dispatcher": "Dispatcher", "vision_analyst": "Vision Analyst",
         "comms": "Comms", "program": "Program"}


def _pretty(text: str | None) -> tuple[str, str | None]:
    try:
        return json.dumps(json.loads(text or ""), indent=2, ensure_ascii=False), "json"
    except ValueError:
        return text or "(empty)", None


def _remember_click(key: str, ids: list[int]) -> None:
    cells = st.session_state[key]["selection"]["cells"]        # [(row, column)]: any cell opens its row
    if cells and cells[0][0] < len(ids):
        st.session_state.open_call = ids[cells[0][0]]


def _what(call: dict) -> str:
    """"asks vision_analyst" reads better as "asks Vision Analyst"."""
    verb, _, agent = call["what"].partition(" ")
    return f"asks {NAMES[agent]}" if verb == "asks" and agent in NAMES else call["what"]


def ai_calls_tab(runner) -> None:
    log = runner.mission.state.calls
    calls = log.view()
    if st.session_state.get("calls_of") != id(runner):      # a new mission starts with a clean tab
        st.session_state.calls_of, st.session_state.open_call = id(runner), None
        st.session_state.open_copy = None
    if not calls:
        st.info("No AI calls yet. They appear here as soon as the mission runs.")
        return
    a, b, c = st.columns([3, 2, 1], vertical_alignment="bottom")
    kinds = a.pills("Type", list(TYPES), selection_mode="multi", default=list(TYPES), key="call_types")
    who = b.selectbox("Made by", ["Everyone", *NAMES.values()], key="call_who")
    bad = c.toggle("Only errors", key="call_errors")
    wanted = {TYPES[k] for k in kinds}
    shown = [x for x in calls if x["kind"] in wanted and (who == "Everyone" or NAMES.get(x["who"]) == who)
             and (not bad or x["status"] == "failed")]
    running = sum(x["status"] == "running" for x in calls)
    st.caption(f"**{log.total}** calls so far, **{running}** running now"
               + (f" · only the newest {KEEP} are listed here" if log.total > KEEP else "")
               + " · Click a row to read the call. All calls are saved in the mission's folder in `runs/`.")

    left, right = st.columns([5, 4], gap="medium")
    with left:
        if not shown:
            st.info("No calls match these filters.")
        else:
            ids = [x["id"] for x in shown]
            opened = st.session_state.open_call
            table = pd.DataFrame([{"": "👉" if x["id"] == opened else "", "#": x["id"], "min": x["t_min"],
                                   "type": ICON[x["kind"]], "made by": NAMES.get(x["who"], x["who"]),
                                   "call": _what(x), "seconds": x["seconds"], "result": STATUS[x["status"]]}
                                  for x in shown])
            # a new key when the list changes: the table remembers a click by position, not by call
            key = f"calls-{ids[0]}-{ids[-1]}-{len(ids)}"
            st.dataframe(table, hide_index=True, width="stretch", height=560, key=key,
                         on_select=lambda: _remember_click(key, ids), selection_mode="single-cell",
                         column_config={"": st.column_config.TextColumn(width=30),
                                        "#": st.column_config.NumberColumn(width=40),
                                        "min": st.column_config.NumberColumn(format="%.1f", width=50,
                                                                             help="Mission time in minutes"),
                                        "type": st.column_config.TextColumn(width=40),
                                        "seconds": st.column_config.NumberColumn(format="%.1f", width=70)})
    with right:
        one = next((x for x in calls if x["id"] == st.session_state.open_call), None)
        if one is not None:
            st.session_state.open_copy = one           # stays readable when it drops off the list
        elif st.session_state.open_call is not None:
            one = st.session_state.get("open_copy")
        if one is None:
            st.info("Click a row to see what was sent and what came back.")
            return
        st.markdown(f"**#{one['id']} · {ICON[one['kind']]} {NAMES.get(one['who'], one['who'])} → {_what(one)}**  \n"
                    f"{STATUS[one['status']]} · {one['seconds']:.1f} s · at {one['t_min']:.1f} min")
        with st.container(height=500, border=True):
            rec = runner.mission.state.sightings.get(one["sighting_id"]) if one["sighting_id"] is not None else None
            if rec is not None:
                st.image(Image.open(io.BytesIO(rec.s.crop_jpeg)), caption=f"photo of sighting {rec.s.sid}", width=240)
            if one["error"]:
                st.error(one["error"])
            st.markdown("**Answer**")
            if one["status"] == "running":
                st.caption("Waiting for the answer ...")
            elif one["answer"] is not None:
                text, lang = _pretty(one["answer"])
                st.code(text, language=lang, wrap_lines=True)
            else:
                st.caption("No answer.")
            st.markdown("**Sent**")
            text, lang = _pretty(one["sent"])
            st.code(text, language=lang, wrap_lines=True)
