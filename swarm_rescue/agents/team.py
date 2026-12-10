"""Build the four agents with Microsoft Agent Framework (supervisor pattern).

The Commander is the supervisor. The Dispatcher, Vision Analyst and Comms
agents are given to it as tools (Agent.as_tool), so it decides who works on
what. Every model call is counted and timed by a chat middleware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from agent_framework import Agent, chat_middleware

from ..config import LLMSettings
from ..llm.clients import VLMChecker, make_chat_client
from ..mission.state import MissionState
from . import mock_policies, prompts
from .tools import commander_tools, comms_tools, dispatcher_tools, vision_tools


@dataclass
class Team:
    commander: Agent
    dispatcher: Agent
    vision: Agent
    comms: Agent


def build_team(state: MissionState, llm: LLMSettings, vlm: VLMChecker) -> Team:
    @chat_middleware
    async def count_calls(context, call_next):
        state.llm_calls += 1
        t0 = time.perf_counter()
        try:
            await call_next()
        finally:
            state.llm_seconds += time.perf_counter() - t0

    def client(policy):
        return make_chat_client(llm, policy)

    mw = [count_calls]
    dispatcher = Agent(client(mock_policies.dispatcher), prompts.DISPATCHER, name="dispatcher",
                       description="Plans sectors and flies drones through the safety gate",
                       tools=dispatcher_tools(state), middleware=mw)
    vision = Agent(client(mock_policies.vision), prompts.VISION, name="vision_analyst",
                   description="Checks onboard sightings with a vision model and ranks them",
                   tools=vision_tools(state, vlm), middleware=mw)
    comms = Agent(client(mock_policies.comms), prompts.COMMS, name="comms",
                  description="Briefs the lost person and the ground team after human approval",
                  tools=comms_tools(state), middleware=mw)
    sub_agents = [
        dispatcher.as_tool(name="dispatcher", description=dispatcher.description,
                           arg_description="What the dispatcher should do"),
        vision.as_tool(name="vision_analyst", description=vision.description,
                       arg_description="Which sightings to check"),
        comms.as_tool(name="comms", description=comms.description,
                      arg_description="Which approved sightings to brief"),
    ]
    commander = Agent(client(mock_policies.commander), prompts.COMMANDER, name="commander",
                      description="Mission supervisor", tools=[*commander_tools(state), *sub_agents],
                      middleware=mw)
    return Team(commander, dispatcher, vision, comms)
