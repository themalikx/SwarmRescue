"""Send every new sighting to the vision model, in code.

Earlier the Vision Analyst agent chose which sightings to check, and a real
language model sometimes checked only a few. Now the mission checks all of them
itself (a few at a time) before the agents are told about them, so no sighting
is left unchecked. Each checked image is also saved to the run folder so a
human can look at it later (for example, to see what caused a false alarm).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ..llm.clients import VLMChecker, vlm_prompt
from .ai_calls import NO_ANSWER
from .state import MissionState, SightingRecord

MAX_PARALLEL = 4      # vision model calls at the same time
MAX_ATTEMPTS = 3      # a failed check is retried on the next steps, then given up


async def check_sighting(state: MissionState, vlm: VLMChecker, rec: SightingRecord) -> bool:
    """Check one sighting with the vision model. Returns True when it has a verdict."""
    if rec.vlm is not None:
        return True
    rec.vlm_attempts += 1
    cid = state.calls.start("photo", "program", f"checks photo of sighting {rec.s.sid}",
                            vlm_prompt(state.person_description) + "\n\n[+ the photo]", state.t, sid=rec.s.sid)
    try:
        verdict = await vlm.check(rec.s.crop_jpeg, state.person_description)
    except asyncio.CancelledError:
        state.calls.finish(cid, error=NO_ANSWER)
        raise
    except Exception as e:   # noqa: BLE001 - a network error must not stop the mission
        state.calls.finish(cid, error=repr(e))
        state.record("vlm_error", sighting_id=rec.s.sid, attempt=rec.vlm_attempts, error=repr(e)[:200])
        return False
    state.calls.finish(cid, verdict.raw or f"person={verdict.person}, confidence={verdict.confidence:.2f}: {verdict.reason}")
    with state.lock:
        rec.vlm = verdict
        if rec.status == "new":
            rec.status = "checked"
    state.record("vlm_check", sighting_id=rec.s.sid, person=verdict.person,
                 confidence=round(verdict.confidence, 2), match=verdict.match)
    return True


async def check_new_sightings(state: MissionState, vlm: VLMChecker, save_dir: Path | None = None) -> list[int]:
    """Check every sighting that has no verdict yet. Returns the ids checked in this call."""
    todo = [r for r in state.by_status("new") if r.vlm is None and r.vlm_attempts < MAX_ATTEMPTS]
    if not todo:
        return []
    gate = asyncio.Semaphore(MAX_PARALLEL)

    async def one(rec: SightingRecord) -> bool:
        async with gate:
            return await check_sighting(state, vlm, rec)

    ok = await asyncio.gather(*(one(r) for r in todo))
    done = [r for r, good in zip(todo, ok) if good]
    if save_dir is not None:
        for rec in done:
            save_sighting(save_dir, rec)
    return [r.s.sid for r in done]


def save_sighting(save_dir: Path, rec: SightingRecord) -> None:
    """Save the image the vision model saw and its verdict, for review after the mission.
    The file also says whether the test data had a labelled person in view: this is for
    checking results only, the agents never see it."""
    save_dir.mkdir(parents=True, exist_ok=True)
    img = save_dir / f"sighting_{rec.s.sid:04d}.jpg"
    img.write_bytes(rec.s.crop_jpeg)
    v = rec.vlm
    row = {"sighting_id": rec.s.sid, "image": img.name, "t_min": round(rec.s.t / 60, 2),
           "drone_id": rec.s.drone_id, "x_m": round(rec.s.x), "y_m": round(rec.s.y),
           "onboard_score": round(rec.s.score, 3),
           "vlm_person": v.person if v else None, "vlm_confidence": round(v.confidence, 3) if v else None,
           "vlm_reason": v.reason if v else None, "matches_description": v.match if v else None,
           "labelled_person_in_view": rec.s.truth_victim is not None}
    with open(save_dir / "sightings.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
