import asyncio

import pytest
from agent_framework import Agent, tool

from swarm_rescue.config import LLMSettings
from swarm_rescue.llm.clients import _parse_verdict, make_chat_client

from standins import ScriptedVLM
from standins.model import MockChatClient


@tool
def double(x: int) -> int:
    """Double a number."""
    return 2 * x


def policy(turn):
    if not turn.called("double"):
        return [("double", {"x": turn.task_json().get("x", 1)})]
    return f"result {turn.called('double')[0]}"


def test_scripted_client_drives_real_tool_calls():
    agent = Agent(MockChatClient(policy), "test", tools=[double])
    r = asyncio.run(agent.run('please double {"x": 21}'))
    assert r.text == "result 42"


def test_the_real_client_requires_settings():
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        make_chat_client(LLMSettings())


def test_parse_verdict_keeps_confidence_between_0_and_1():
    assert _parse_verdict('{"person": true, "confidence": 85, "reason": "x"}', "m").confidence == 0.85
    assert _parse_verdict('{"person": false, "confidence": 7000, "reason": "x"}', "m").confidence == 1.0
    assert _parse_verdict('{"person": true, "confidence": -2, "reason": "x"}', "m").confidence == 0.0


def test_parse_verdict_handles_json_and_prose():
    v = _parse_verdict('Sure: {"person": true, "confidence": 0.9, "reason": "red jacket"}', "m")
    assert v.person and v.confidence == 0.9
    assert _parse_verdict("Yes, a person is visible.", "m").person


def test_scripted_vlm_is_mostly_right():
    vlm = ScriptedVLM(LLMSettings(), seed=1)
    right = sum(vlm.verdict(0).person for _ in range(200))
    assert 150 < right < 195
