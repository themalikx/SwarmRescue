"""A live record of every AI call, for the "AI calls" tab in the dashboard.

Three kinds are recorded: "ai" (an agent asks its language model, or the Commander asks another
agent), "tool" (an agent uses a tool) and "photo" (the vision model checks a photo). The record only
watches: it never changes what is sent or answered. The newest KEEP calls stay in memory, and every
finished call is written to ai_calls.jsonl in the run folder. The API key is removed from all text.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

KEEP = 100               # calls shown in the dashboard
MAX_CHARS = 20_000       # per text, so one long prompt cannot fill the memory
NO_ANSWER = "stopped before it answered"


class AICallLog:
    def __init__(self, path: Path | None = None, secret: str | None = None):
        self._calls: deque[dict] = deque(maxlen=KEEP)
        self._open: dict[int, dict] = {}
        self._lock = threading.Lock()      # agents, tools and the page use different threads
        self._path, self._secret = path, secret
        self.total = 0

    def _clean(self, text: Any) -> str:
        text = text if isinstance(text, str) else json.dumps(text, default=str, ensure_ascii=False)
        if self._secret:
            text = text.replace(self._secret, "<hidden key>")
        return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + f"\n... ({len(text) - MAX_CHARS} more characters)"

    def start(self, kind: str, who: str, what: str, sent: Any, t: float, sid: int | None = None) -> int:
        """Record that a call has begun. Returns its number, for finish()."""
        sent = self._clean(sent)
        with self._lock:
            self.total += 1
            c = {"id": self.total, "kind": kind, "who": who, "what": what, "t_min": round(t / 60, 2),
                 "sent": sent, "answer": None, "error": None, "seconds": None, "status": "running",
                 "sighting_id": sid, "began": time.time(), "_t0": time.perf_counter()}
            self._calls.append(c)
            self._open[c["id"]] = c
            return c["id"]

    def mark_time(self, cid: int) -> None:
        """The answer has fully arrived (a streamed answer is put together a little later)."""
        with self._lock:
            c = self._open.get(cid)
            if c is not None and c["seconds"] is None:
                c["seconds"] = round(time.perf_counter() - c["_t0"], 2)

    def finish(self, cid: int, answer: Any = None, error: Any = None) -> None:
        self.mark_time(cid)
        answer = None if answer is None else self._clean(answer)
        error = None if error is None else self._clean(str(error) or repr(error))
        with self._lock:
            c = self._open.pop(cid, None)
            if c is None:
                return                     # already closed
            c.update(answer=answer, error=error, status="failed" if error else "ok")
            if self._path is not None:
                try:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({k: v for k, v in c.items() if k != "_t0"}, ensure_ascii=False) + "\n")
                except OSError:
                    self._path = None      # a full disk must not stop the mission

    def close_agent_calls(self) -> None:
        """The agents have stopped working (done, failed or cancelled): nothing of theirs is still running."""
        with self._lock:
            left = [i for i, c in self._open.items() if c["kind"] != "photo"]
        for i in left:
            self.finish(i, error=NO_ANSWER)

    def view(self) -> list[dict]:
        """The calls in memory, newest first. A running call shows how long it has taken so far."""
        with self._lock:
            out = []
            for c in reversed(self._calls):
                d = {k: v for k, v in c.items() if k != "_t0"}
                if d["seconds"] is None:
                    d["seconds"] = round(time.perf_counter() - c["_t0"], 1)
                out.append(d)
            return out


# ------------------------------------------------------------------ Agent Framework -> readable text
def contents_text(contents) -> str:
    """Text, tool calls and tool results of one message."""
    if isinstance(contents, str):
        return contents
    out = []
    for c in contents or []:
        kind = getattr(c, "type", None)
        if kind == "text":
            out.append(c.text or "")
        elif kind == "function_call":
            a = c.arguments
            out.append(f"[uses {c.name}] {a if isinstance(a, str) else json.dumps(dict(a or {}), default=str)}")
        elif kind == "function_result":
            out.append(f"[result] {c.result if isinstance(c.result, str) else contents_text(c.result)}")
        elif kind is None:
            out.append(str(c))
    return "\n".join(x for x in out if x)


def messages_text(messages, instructions: str | None = None) -> str:
    parts = [f"INSTRUCTIONS\n{instructions}"] if instructions else []
    parts += [f"{str(m.role).upper()}\n{contents_text(m.contents)}" for m in messages or []]
    return "\n\n".join(parts)


def recorders(state, who: str, model: str, agent_tools: tuple[str, ...] = ()) -> list:
    """Middleware for one agent: records (and counts and times) its model calls and its tool calls."""
    from agent_framework import chat_middleware, function_middleware
    calls: AICallLog = state.calls

    @chat_middleware
    async def model_call(context, call_next):
        state.llm_calls += 1
        t0 = time.perf_counter()
        timed = False
        cid = calls.start("ai", who, model,
                          messages_text(context.messages, (context.options or {}).get("instructions")), state.t)

        def arrived() -> None:
            nonlocal timed
            if not timed:
                timed = True
                state.llm_seconds += time.perf_counter() - t0
                calls.mark_time(cid)

        def answered(response) -> None:
            arrived()
            calls.finish(cid, "\n".join(contents_text(m.contents) for m in response.messages))

        if context.stream:              # an agent used as a tool streams: the answer comes after call_next
            context.stream_cleanup_hooks.append(arrived)
            context.stream_result_hooks.append(answered)
        try:
            await call_next()
        except BaseException as e:
            arrived()
            calls.finish(cid, error=NO_ANSWER if type(e).__name__ == "CancelledError" else e)
            raise
        if not context.stream:
            answered(context.result)

    @function_middleware
    async def tool_call(context, call_next):
        name = context.function.name
        args = context.arguments
        args = args.model_dump() if hasattr(args, "model_dump") else dict(args or {})
        is_agent = name in agent_tools
        cid = calls.start("ai" if is_agent else "tool", who, f"asks {name}" if is_agent else name, args, state.t)
        try:
            await call_next()
        except BaseException as e:
            calls.finish(cid, error=NO_ANSWER if type(e).__name__ == "CancelledError" else e)
            raise
        r = context.result
        calls.finish(cid, contents_text(r if isinstance(r, (list, str)) else [r]))

    return [model_call, tool_call]
