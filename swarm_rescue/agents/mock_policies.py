"""Scripted policies that stand in for a language model in each agent (offline mode).

They follow the same instructions as the prompts in prompts.py, step by step,
by reading the task and the tool results so far. They are deterministic, which
keeps tests and evaluation runs reproducible.
"""

from __future__ import annotations

import json

from ..llm.mock import Turn


def _obj(x):
    """Tool results may arrive as JSON text or already decoded."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return {}
    return x if x is not None else {}


def _match_note(r: dict) -> str:
    m = r.get("vlm", {}).get("matches_description")
    return {"yes": "; matches the description", "no": "; does not match the description",
            "unclear": "; match with the description unclear"}.get(m, "")


def commander(turn: Turn):
    ev = turn.task_json()
    calls = []
    asked = {n for n, _ in turn.results()}
    if ev.get("mission_start") and "dispatcher" not in asked:
        n = ev.get("n_drones", 4)
        return [("dispatcher", {"task": f'Plan the search and assign every drone. {{"plan": true, "n_drones": {n}}}'})]
    if not turn.results():
        if ev.get("area_searched"):
            n = ev.get("n_drones", 4)
            calls.append(("dispatcher", {"task": json.dumps({"second_pass": True, "n_drones": n})}))
        if ev.get("new_sightings"):
            calls.append(("vision_analyst", {"task": json.dumps({"check": ev["new_sightings"]})}))
        replan = [] if ev.get("area_searched") else sorted(set(ev.get("idle_drones", [])))
        if replan:
            calls.append(("dispatcher", {"task": json.dumps({"replan": replan})}))
        if ev.get("approved"):
            calls.append(("comms", {"task": json.dumps({"approved": ev["approved"]})}))
        if calls:
            return calls
        return "No action needed."
    # second step: request approval for strong sightings reported by the Vision Analyst
    if "vision_analyst" in asked and "request_human_approval" not in asked:
        for res in turn.called("vision_analyst"):
            r = _obj(res)
            ranked = r.get("ranked", []) if isinstance(r, dict) else []
            strong = [r for r in ranked if r.get("status") == "checked" and r.get("rank_score", 0) >= 0.6
                      and r.get("vlm", {}).get("person")]
            if strong:
                return [("request_human_approval",
                         {"sighting_id": r["sighting_id"],
                          "summary": f"Possible person at x={r['x_m']} m, y={r['y_m']} m "
                                     f"(score {r['rank_score']}): {r['vlm']['reason']}"
                                     + _match_note(r)}) for r in strong]
    return "Done: " + ", ".join(sorted(asked))


def dispatcher(turn: Turn):
    task = turn.task_json()
    if task.get("plan"):
        if not turn.called("plan_search"):
            return [("plan_search", {"n_sectors": task.get("n_drones", 4)})]
        if not turn.called("assign_sector"):
            n = len(_obj(turn.called("plan_search")[0])["sectors"])
            return [("assign_sector", {"drone_id": i, "sector": i}) for i in range(n)]
    if task.get("second_pass"):
        if not turn.called("plan_second_pass"):
            return [("plan_second_pass", {"fraction": 0.35})]
        if not turn.called("assign_sector"):
            n = len(_obj(turn.called("plan_second_pass")[0])["sectors"])
            return [("assign_sector", {"drone_id": i, "sector": i}) for i in range(n)]
    if task.get("replan") and not turn.called("reassign_drone"):
        return [("reassign_drone", {"drone_id": d}) for d in task["replan"]]
    done = [_obj(r) for r in turn.called("assign_sector") + turn.called("reassign_drone")]
    ok = [d["drone_id"] for d in done if d.get("approved")]
    bad = [f"{d.get('drone_id')}: {d.get('reason')}" for d in done if not d.get("approved")]
    return f"Assigned drones {ok}." + (f" Rejected: {bad}." if bad else "")


def vision(turn: Turn):
    if not turn.called("list_new_sightings"):
        return [("list_new_sightings", {})]
    if not turn.called("verify_with_vlm"):
        new = _obj(turn.called("list_new_sightings")[0])
        if new:
            return [("verify_with_vlm", {"sighting_id": r["sighting_id"]}) for r in new]
    if not turn.called("rank_sightings"):
        return [("rank_sightings", {})]
    r = turn.called("rank_sightings")[0]
    return r if isinstance(r, str) else json.dumps(r)


def comms(turn: Turn):
    sids = turn.task_json().get("approved", [])
    if sids and not turn.called("broadcast_message"):
        calls = []
        for sid in sids:
            calls.append(("broadcast_message", {"sighting_id": sid, "text":
                          "This is a rescue drone. Please stay where you are. Help is on the way. "
                          "If you can, wave your arms at the drone."}))
            calls.append(("notify_ground_team", {"sighting_id": sid, "text":
                          f"Confirmed sighting {sid}, approved by the incident commander. Person seen from the air."}))
        return calls
    return f"Messages sent for sightings {sids}."
