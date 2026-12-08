import asyncio

import pytest
from agent_framework import Agent, tool

from swarm_rescue.config import LLMSettings
from swarm_rescue.llm.clients import VLMChecker, _parse_verdict, make_chat_client


@tool
def double(x: int) -> int:
    """Double a number."""
    return 2 * x


def policy(turn):
    if not turn.called("double"):
        return [("double", {"x": turn.task_json().get("x", 1)})]
    return f"result {turn.called('double')[0]}"


def test_mock_client_drives_real_tool_calls():
    agent = Agent(make_chat_client(LLMSettings(), policy), "test", tools=[double])
    r = asyncio.run(agent.run('please double {"x": 21}'))
    assert r.text == "result 42"


def test_openai_backend_requires_settings():
    with pytest.raises(ValueError):
        make_chat_client(LLMSettings(backend="openai"))


def test_parse_verdict_handles_json_and_prose():
    v = _parse_verdict('Sure: {"person": true, "confidence": 0.9, "reason": "red jacket"}', "m")
    assert v.person and v.confidence == 0.9
    assert _parse_verdict("Yes, a person is visible.", "m").person


def test_mock_vlm_is_mostly_right():
    vlm = VLMChecker(LLMSettings(), seed=1)
    right = sum(asyncio.run(vlm.check(b"", truth_victim=0)).person for _ in range(200))
    assert 150 < right < 195
