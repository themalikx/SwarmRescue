"""Compare the models on an OpenAI-compatible server (e.g. Lehmus) for SwarmRescue's two jobs.

1. Agents: does the model call a tool when asked (chat and responses API styles), and how fast?
2. Vision check: real HERIDAL crops, half with a person and half without. Does the model say
   "person" correctly, in the JSON format the project parses, and how fast?

Uses LLM_BASE_URL and LLM_API_KEY from .env. Needs data/heridal/testImages and the VPN.

    python scripts/compare_models.py
    python scripts/compare_models.py --models gemma4-31b-jwwqb qwen-qwen3-8-27b --crops 10

Writes eval/results/model_comparison.csv and prints a table.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import AsyncOpenAI                                  # noqa: E402

from swarm_rescue.config import load_settings                   # noqa: E402
from swarm_rescue.llm.clients import VLM_PROMPT, _parse_verdict  # noqa: E402
from swarm_rescue.vision.dataset import load_dataset            # noqa: E402

DEFAULT_MODELS = [
    "gemma4-26b-moe-wnofi", "gemma4-31b-jwwqb", "gpt-oss-120b-azsyd", "nvidia-muse-glimmer-30b-nvfp4",
    "qwen3-6-35b-a3b-ctrax", "qwen-qwen3-8-27b", "nvidia-qwen3-8-flash-next-nvfp4",
]
TOOL = {"name": "get_battery", "description": "Return the battery level of a drone.",
        "parameters": {"type": "object", "properties": {"drone_id": {"type": "integer"}},
                       "required": ["drone_id"]}}
ASK = "What is the battery level of drone 2? Use the tool."


def crops(n: int, seed: int = 0) -> list[tuple[bytes, bool]]:
    """n crops with a person and n without, from the HERIDAL test set, as (jpeg, has_person)."""
    rng = random.Random(seed)
    samples = [s for s in load_dataset(ROOT / "data" / "heridal" / "testImages") if s.boxes]
    rng.shuffle(samples)
    out = []
    for s in samples[:n]:
        img = s.load()
        x0, y0, x1, y1 = s.boxes[0]
        side = max(128, int(max(x1 - x0, y1 - y0) * 2.5))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left = int(min(max(0, cx - side / 2), img.width - side))
        top = int(min(max(0, cy - side / 2), img.height - side))
        out.append((img.crop((left, top, left + side, top + side)), True))
        for _ in range(50):          # an empty spot of the same size in the same photo
            ex, ey = rng.randint(0, img.width - side), rng.randint(0, img.height - side)
            if all(ex + side < bx0 or ex > bx1 or ey + side < by0 or ey > by1 for bx0, by0, bx1, by1 in s.boxes):
                out.append((img.crop((ex, ey, ex + side, ey + side)), False))
                break
    res = []
    for im, label in out:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=90)
        res.append((buf.getvalue(), label))
    return res


async def timed(coro):
    t = time.perf_counter()
    try:
        return await coro, time.perf_counter() - t, None
    except Exception as e:      # noqa: BLE001
        return None, time.perf_counter() - t, f"{type(e).__name__}: {str(e)[:120]}"


async def tool_chat(c, model):
    r = await c.chat.completions.create(model=model, messages=[{"role": "user", "content": ASK}],
                                        tools=[{"type": "function", "function": TOOL}])
    calls = r.choices[0].message.tool_calls or []
    return any(tc.function.name == "get_battery" and json.loads(tc.function.arguments or "{}").get("drone_id") == 2
               for tc in calls)


async def tool_responses(c, model):
    r = await c.responses.create(model=model, input=ASK, tools=[{"type": "function", **TOOL}])
    return any(getattr(o, "type", "") == "function_call" and o.name == "get_battery"
               and json.loads(o.arguments or "{}").get("drone_id") == 2 for o in r.output)


async def vision(c, model, jpeg):
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    r = await c.chat.completions.create(model=model, messages=[{"role": "user", "content": [
        {"type": "text", "text": VLM_PROMPT}, {"type": "image_url", "image_url": {"url": url}}]}])
    text = r.choices[0].message.content or ""
    return text, _parse_verdict(text, model)


async def run_model(c, model, images, tries):
    row = {"model": model}
    for style, fn in (("chat", tool_chat), ("responses", tool_responses)):
        ok, secs, errs = 0, [], []
        for _ in range(tries):
            good, dt, err = await timed(fn(c, model))
            ok += bool(good)
            secs.append(dt)
            if err:
                errs.append(err)
        row[f"tools_{style}"] = f"{ok}/{tries}"
        row[f"tools_{style}_s"] = round(sum(secs) / len(secs), 1)
        if errs:
            row[f"tools_{style}_error"] = errs[0]
        print(f"  {model}: tools via {style} {ok}/{tries}" + (f"  ({errs[0]})" if errs else ""))
    right = parsed = 0
    secs, err = [], None
    for jpeg, label in images:
        res, dt, e = await timed(vision(c, model, jpeg))
        secs.append(dt)
        if e:
            err = err or e
            if "image" in e.lower() or "multimodal" in e.lower():
                break                  # model does not take images; stop early
            continue
        text, v = res
        if "{" in text:
            parsed += 1
        right += v.person == label
    n = len(images)
    row.update(vision_correct=f"{right}/{n}", vision_json=f"{parsed}/{n}",
               vision_s=round(sum(secs) / max(1, len(secs)), 1))
    if err:
        row["vision_error"] = err
    print(f"  {model}: vision {right}/{n} correct, json {parsed}/{n}" + (f"  ({err})" if err else ""))
    return row


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--crops", type=int, default=6, help="crops with a person (and as many without)")
    ap.add_argument("--tries", type=int, default=3, help="tool-call attempts per API style")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "model_comparison.csv")
    args = ap.parse_args()

    s = load_settings().llm
    c = AsyncOpenAI(api_key=s.api_key, base_url=s.base_url, timeout=90)
    images = crops(args.crops)
    print(f"{len(images)} crops ({sum(l for _, l in images)} with a person)")
    rows = []
    for m in args.models:
        print(m)
        rows.append(await run_model(c, m, images, args.tries))

    keys = list(dict.fromkeys(k for r in rows for k in r))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    cols = ["model", "tools_chat", "tools_chat_s", "tools_responses", "tools_responses_s",
            "vision_correct", "vision_json", "vision_s"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    print("\nwrote", args.out)


if __name__ == "__main__":
    asyncio.run(main())
