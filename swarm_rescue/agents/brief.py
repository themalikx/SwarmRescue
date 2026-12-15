"""The ground-team brief and loudspeaker message, built from facts.

In a real test the Comms agent (a language model) invented details in the brief
("near the river bend, waving, bright orange jacket") that contradicted what the
vision model saw. So the safety-critical part of the brief is now written by
code from the mission's own records: position, what the vision model said (quoted),
the person description and whether it matched, the terrain at the spot, who
approved it and which drone marks the spot. The agent may add one short sentence
of advice, which is checked: if it mentions a colour, a piece of clothing, what
the person is doing, or a landmark that is not in those facts, it is dropped.
"""

from __future__ import annotations

import re

from ..mission.state import MissionState, SightingRecord, distance_from_home
from ..mission.watch import watcher_of

# Words that describe the person or the place. The agent may use one only if the facts contain it.
DETAIL_WORDS = {
    # colours and brightness
    "red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "white", "black", "grey",
    "gray", "brown", "beige", "dark", "light", "bright", "striped", "colourful", "colorful",
    # clothing and gear
    "jacket", "coat", "shirt", "t-shirt", "trousers", "pants", "jeans", "shorts", "hat", "cap", "hood",
    "hoodie", "sweater", "vest", "backpack", "rucksack", "bag", "boots", "shoes", "helmet", "clothes",
    "clothing", "dress", "skirt", "uniform",
    # what the person is doing or how they are
    # (not general movement words like "moving" or "walking": the advice uses them for the team)
    "waving", "standing", "sitting", "lying", "crawling", "injured",
    "bleeding", "unconscious", "conscious", "crying", "shouting", "hurt", "wounded", "limping", "asleep",
    # people
    "man", "woman", "child", "boy", "girl", "adult", "elderly", "teenager",
    # landmarks
    "river", "bend", "bank", "rock", "rocks", "rocky", "boulder", "bridge", "cliff", "lake", "pond",
    "stream", "creek", "swamp", "bog", "marsh", "clearing", "meadow", "hill", "ridge", "valley", "cabin",
    "tent", "fire", "shore", "beach", "waterfall", "fallen", "log",
}
MAX_NOTE = 200

STANDARD_BROADCAST = ("This is a rescue drone. Please stay where you are. Help is on the way. "
                      "If you can, wave your arms at the drone.")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z\-]*", text.lower()))


def unsupported_details(text: str, facts: str) -> list[str]:
    """Detail words in `text` that the facts do not contain (singular/plural tolerant)."""
    known = _words(facts)
    known |= {w.rstrip("s") for w in known}
    out = []
    for w in sorted(_words(text) & DETAIL_WORDS):
        if w not in known and w.rstrip("s") not in known:
            out.append(w)
    return out


def terrain_at(state: MissionState, x: float, y: float) -> str:
    """Terrain facts at the spot, from the map (the cell and its 8 neighbours)."""
    w = state.sim.world
    r, c = w.cell_of(x, y)
    rs, cs = slice(max(r - 1, 0), r + 2), slice(max(c - 1, 0), c + 2)
    canopy = float(w.canopy[r, c])
    cover = "dense forest" if canopy > 0.7 else "open forest" if canopy > 0.4 else "open ground"
    near = [name for name, grid in (("a trail", w.trails), ("a stream", w.streams),
                                    ("water", getattr(w, "water", None)))
            if grid is not None and bool(grid[rs, cs].any())]
    return cover + (", " + " and ".join(near) + " within 50 m" if near else "")


def facts(state: MissionState, rec: SightingRecord) -> dict:
    a = state.approvals.get(rec.s.sid, {})
    dist, bearing = distance_from_home(state, rec.s.x, rec.s.y)
    ll = state.latlon(rec.s.x, rec.s.y)
    out = {
        "sighting": rec.s.sid,
        "approved": f"by {a.get('by', 'the human')} at {a.get('decided_t', state.t) / 60:.1f} min",
        "position": ((f"lat {ll['lat']:.5f}, lon {ll['lon']:.5f}; " if ll else "")
                     + f"x={rec.s.x:.0f} m, y={rec.s.y:.0f} m; {dist:.0f} m from base, bearing {bearing:.0f} deg"),
        "terrain": terrain_at(state, rec.s.x, rec.s.y),
        "seen": f"photo by drone {rec.s.drone_id} at {rec.s.t / 60:.1f} min",
    }
    if rec.vlm is not None:
        out["vision"] = (f'"{rec.vlm.reason}" (vision model, person={rec.vlm.person}, '
                         f"confidence {rec.vlm.confidence:.2f})")
    if state.person_description:
        out["description"] = f'"{state.person_description}"'
        if rec.vlm is not None and rec.vlm.match:
            out["description"] += f" (matches: {rec.vlm.match})"
    did = watcher_of(state, rec.s.sid)
    out["marker"] = (f"drone {did} is going to circle over the spot" if did is not None
                     else "no drone is marking the spot")
    return out


def build_brief(state: MissionState, rec: SightingRecord, note: str = "") -> tuple[str, str | None]:
    """The ground-team brief. Returns (text, why the agent's note was dropped or None)."""
    f = facts(state, rec)
    lines = [f"APPROVED SIGHTING #{f['sighting']} ({f['approved']})",
             f"Position: {f['position']}",
             f"Terrain at the spot: {f['terrain']}",
             f"Seen: {f['seen']}"]
    if "vision" in f:
        lines.append(f"Vision check: {f['vision']}")
    if "description" in f:
        lines.append(f"Missing person described as: {f['description']}")
    lines.append(f"Marker: {f['marker']}")
    dropped = None
    note = " ".join((note or "").split())[:MAX_NOTE]
    if note:
        bad = unsupported_details(note, " ".join(str(v) for v in f.values()))
        if bad:
            dropped = f"AI note removed, it added details not in the facts: {', '.join(bad)}"
        else:
            lines.append(f"Note: {note}")
    return "\n".join(lines), dropped


def check_broadcast(state: MissionState, rec: SightingRecord, text: str) -> tuple[str, str | None]:
    """The loudspeaker message, with the same check (no invented details about the person)."""
    text = " ".join((text or "").split())[:300]
    if not text:
        return STANDARD_BROADCAST, "empty message replaced by the standard one"
    bad = unsupported_details(text, " ".join(str(v) for v in facts(state, rec).values()))
    if bad:
        return STANDARD_BROADCAST, f"message replaced, it added details not in the facts: {', '.join(bad)}"
    return text, None
