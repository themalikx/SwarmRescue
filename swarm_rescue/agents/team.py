"""Build the four agents with Microsoft Agent Framework (supervisor pattern).

The Commander is the supervisor. The Dispatcher, Vision Analyst and Comms
agents are given to it as tools (Agent.as_tool), so it decides who works on
what. Every model and tool call is counted, timed and recorded (mission/ai_calls.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_framework import Agent

from ..config import LLMSettings
from ..llm.clients import VLMChecker, make_chat_client
from ..mission.ai_calls import recorders
from ..mission.state import MissionState
from . import prompts
from .tools import commander_tools, comms_tools, dispatcher_tools, vision_tools


@dataclass
class Team:
    commander: Agent
    dispatcher: Agent
    vision: Agent
    comms: Agent


def build_team(state: MissionState, llm: LLMSettings, vlm: VLMChecker) -> Team:
    def mw(name, agent_tools=()):
        return recorders(state, name, llm.model, agent_tools)

    dispatcher = Agent(make_chat_client(llm), prompts.DISPATCHER, name="dispatcher",
                       description="Plans sectors and flies drones through the safety gate",
                       tools=dispatcher_tools(state), middleware=mw("dispatcher"))
    vision = Agent(make_chat_client(llm), prompts.VISION, name="vision_analyst",
                   description="Checks onboard sightings with a vision model and ranks them",
                   tools=vision_tools(state, vlm), middleware=mw("vision_analyst"))
    comms = Agent(make_chat_client(llm), prompts.COMMS, name="comms",
                  description="Briefs the lost person and the ground team after human approval",
                  tools=comms_tools(state), middleware=mw("comms"))
    sub_agents = [
        dispatcher.as_tool(name="dispatcher", description=dispatcher.description,
                           arg_description="What the dispatcher should do"),
        vision.as_tool(name="vision_analyst", description=vision.description,
                       arg_description="Which sightings to check"),
        comms.as_tool(name="comms", description=comms.description,
                      arg_description="Which approved sightings to brief"),
    ]
    commander = Agent(make_chat_client(llm), prompts.COMMANDER, name="commander",
                      description="Mission supervisor", tools=[*commander_tools(state), *sub_agents],
                      middleware=mw("commander", ("dispatcher", "vision_analyst", "comms")))
    return Team(commander, dispatcher, vision, comms)
