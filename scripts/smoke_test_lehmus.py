"""Day-1 smoke test: does the model server work for everything SwarmRescue needs?

Run after filling in .env (LLM_BACKEND=openai, URL, key, models) with the VPN on:
    python scripts/smoke_test_lehmus.py

Checks, in order:
  1. a plain text reply
  2. an Agent Framework agent that calls a tool
  3. a vision question about an image crop
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_framework import Agent, tool  # noqa: E402

from swarm_rescue.config import load_settings  # noqa: E402
from swarm_rescue.llm.clients import VLMChecker, make_chat_client  # noqa: E402
from swarm_rescue.vision.crops import crop_with_context, jpeg_bytes  # noqa: E402
from swarm_rescue.vision.synthetic import render_cell  # noqa: E402


@tool
def get_battery(drone_id: int) -> str:
    """Return the battery level of a drone."""
    return f"drone {drone_id} battery is 73%"


def mock_policy(turn):
    if "battery" in turn.task and not turn.called("get_battery"):
        return [("get_battery", {"drone_id": 2})]
    res = turn.called("get_battery")
    return f"The answer: {res[0]}" if res else "Hello from the mock model."


async def main() -> int:
    s = load_settings()
    print(f"backend={s.llm.backend} style={s.llm.api_style} model={s.llm.model} vlm={s.llm.vlm_model}")
    ok = True
    client = make_chat_client(s.llm, mock_policy)

    t = time.perf_counter()
    try:
        r = await Agent(client, "Answer in one short sentence.").run("Say hello to the SwarmRescue team.")
        print(f"[1] text reply OK ({time.perf_counter() - t:.1f}s): {r.text[:120]}")
    except Exception as e:   # noqa: BLE001
        ok = False
        print(f"[1] text reply FAILED: {e!r}")

    t = time.perf_counter()
    try:
        agent = Agent(client, "Use your tools to answer.", tools=[get_battery])
        r = await agent.run("What is the battery level of drone 2? Use the tool.")
        good = "73" in r.text
        ok &= good
        print(f"[2] tool call {'OK' if good else 'NO TOOL RESULT IN ANSWER'} ({time.perf_counter() - t:.1f}s): {r.text[:120]}")
    except Exception as e:   # noqa: BLE001
        ok = False
        print(f"[2] tool call FAILED: {e!r}")

    t = time.perf_counter()
    try:
        f = render_cell(3, 0.1, [(0.5, 0.5)], person_px=14)
        v = await VLMChecker(s.llm).check(jpeg_bytes(crop_with_context(f.image, f.people[0])), truth_victim=0)
        print(f"[3] image question OK ({time.perf_counter() - t:.1f}s): person={v.person} "
              f"confidence={v.confidence:.2f} reason={v.reason}")
    except Exception as e:   # noqa: BLE001
        ok = False
        print(f"[3] image question FAILED: {e!r}")

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED - see above")
    return 0 if ok else 1


if __name__ == "__main__":
    # real models may reply with emoji, which a Windows console (cp1252) cannot print
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(asyncio.run(main()))
