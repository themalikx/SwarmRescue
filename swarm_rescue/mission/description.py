"""The search team's description of the lost person (free text from the dashboard).

It is passed to the vision model and the agents as *data*: it is cleaned,
shortened and always quoted, and the prompts say it is not an instruction.
It only changes the *ranking* of sightings: a sighting that does not match is
never dropped (clothes look different from the air, and anyone found may need help).
"""

from __future__ import annotations

import re

MAX_CHARS = 300
MATCH_BONUS = 0.10        # added to the rank score when the vision model says "matches"


def clean_description(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)          # control characters, newlines
    text = text.replace('"""', "'").replace("```", "'")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]


def match_bonus(match: str | None) -> float:
    return MATCH_BONUS if match == "yes" else 0.0
