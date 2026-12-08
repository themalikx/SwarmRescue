"""Offline stand-in for a language model, so the whole system runs without Lehmus.

MockChatClient is a real Agent Framework chat client (it gets the same
function-calling loop as the OpenAI client). Instead of a neural network it
asks a small *policy* function what to do next: call some tools, or answer
with text. Each agent has its own scripted policy (agents/mock_policies.py).

This makes tests and grading reproducible. It is not presented as AI
reasoning: switch LLM_BACKEND=openai to use a real model.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Union

from agent_framework import (BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content,
                             FunctionInvocationLayer, Message)

ToolCall = tuple[str, dict]
PolicyResult = Union[str, list[ToolCall]]
Policy = Callable[["Turn"], PolicyResult]


class Turn:
    """What a policy can see: the conversation so far and the tools offered."""

    def __init__(self, messages: list[Message], options: dict):
        self.messages = messages
        self.tool_names = [getattr(t, "name", str(t)) for t in (options or {}).get("tools", []) or []]

    @property
    def task(self) -> str:
        """Text of the last user message."""
        for m in reversed(self.messages):
            if m.role == "user":
                return " ".join(c.text for c in m.contents if c.type == "text" and c.text)
        return ""

    def task_json(self) -> dict:
        """First {...} JSON object inside the task text, if any."""
        t = self.task
        i = t.find("{")
        if i < 0:
            return {}
        depth = 0
        for j in range(i, len(t)):
            depth += {"{": 1, "}": -1}.get(t[j], 0)
            if depth == 0:
                try:
                    return json.loads(t[i:j + 1])
                except json.JSONDecodeError:
                    return {}
        return {}

    def results(self) -> list[tuple[str, Any]]:
        """(tool name, result) for every tool call answered since the last user message."""
        names: dict[str, str] = {}
        out: list[tuple[str, Any]] = []
        start = max((i for i, m in enumerate(self.messages) if m.role == "user"), default=-1)
        for m in self.messages[start + 1:]:
            for c in m.contents:
                if c.type == "function_call":
                    names[c.call_id] = c.name
                elif c.type == "function_result":
                    res = c.result
                    if isinstance(res, str):
                        try:
                            res = json.loads(res)
                        except json.JSONDecodeError:
                            pass
                    out.append((names.get(c.call_id, "?"), res))
        return out

    def called(self, name: str) -> list[Any]:
        return [r for n, r in self.results() if n == name]


class MockChatClient(FunctionInvocationLayer, ChatMiddlewareLayer, BaseChatClient):
    OTEL_PROVIDER_NAME = "mock"

    def __init__(self, policy: Policy, **kwargs):
        super().__init__(**kwargs)
        self.policy = policy
        self.calls = 0

    def _contents(self, messages, options) -> list:
        self.calls += 1
        out = self.policy(Turn(list(messages), options))
        if isinstance(out, str):
            return [Content.from_text(out)]
        return [Content.from_function_call(call_id=uuid.uuid4().hex[:12], name=n, arguments=a) for n, a in out]

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if stream:   # used e.g. when an agent runs as another agent's tool
            async def updates():
                yield ChatResponseUpdate(role="assistant", contents=self._contents(messages, options), model="mock")
            return self._build_response_stream(updates())

        async def respond() -> ChatResponse:
            return ChatResponse(messages=[Message("assistant", self._contents(messages, options))], model="mock")
        return respond()
