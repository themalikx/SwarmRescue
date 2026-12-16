"""Stand-ins for the AI models, the detector and the photos. Only for the automated tests: the
program itself has no offline mode. install() puts them in place of the real parts."""

from __future__ import annotations

import zlib

import numpy as np

from swarm_rescue import setup_check
from swarm_rescue.agents import prompts, team
from swarm_rescue.llm.clients import VLMChecker, VLMVerdict
from swarm_rescue.agents import tools
from swarm_rescue.mission import baseline, orchestrator, vlm_check
from swarm_rescue.vision import scene

from . import policies
from .camera import DrawnScene, SimulatedDetector
from .model import MockChatClient

POLICIES = {prompts.COMMANDER: policies.commander, prompts.DISPATCHER: policies.dispatcher,
            prompts.VISION: policies.vision, prompts.COMMS: policies.comms}


def scripted_agent(turn):
    """Pick the script that belongs to the agent whose instructions were sent."""
    return POLICIES[turn.instructions](turn)


class ScriptedVLM(VLMChecker):
    def __init__(self, llm, seed: int = 0):
        self.llm, self.calls, self.seconds = llm, 0, 0.0
        self._seed, self._rng = seed, np.random.default_rng(seed)

    async def _check(self, crop_jpeg: bytes, description: str = "") -> VLMVerdict:
        self.calls += 1
        # the verdict depends on the photo, not on the order of the calls (the agent may check in any order)
        rng = np.random.default_rng([self._seed, zlib.crc32(crop_jpeg)])
        return self.verdict(TRUTH.get(crop_jpeg), description, rng)

    def verdict(self, truth_victim: int | None, description: str = "", rng=None) -> VLMVerdict:
        """Offline stand-in: right about 85% of the time (uses evaluation ground truth).
        With a description it says "yes" for most real victims and "unclear" otherwise."""
        rng = rng if rng is not None else self._rng
        correct = rng.random() < 0.85
        person = (truth_victim is not None) == correct
        conf = float(np.clip(rng.normal(0.8 if correct else 0.55, 0.1), 0.05, 0.99))
        reason = "human shape with head and clothing colour" if person else "looks like a rock, log or shadow"
        match = None
        if description:
            match = "unclear"
            if person:
                match = "yes" if (truth_victim is not None and rng.random() < 0.7) else "unclear"
        return VLMVerdict(person, conf, reason + " (scripted)", "scripted", match)


TRUTH: dict[bytes, int | None] = {}      # photo -> who is really in it (only the stand-in uses this)
_real_check = vlm_check.check_sighting
_real_scene = scene.make_scene


async def _check_sighting(state, vlm, rec):
    TRUTH[rec.s.crop_jpeg] = rec.s.truth_victim
    return await _real_check(state, vlm, rec)


async def _always_reachable(self) -> bool:
    return True      # tests never look at the real AI server (the VPN may be off)


def install() -> None:
    orchestrator.Mission.ai_reachable = _always_reachable
    team.make_chat_client = lambda llm: MockChatClient(scripted_agent)
    orchestrator.VLMChecker = baseline.VLMChecker = ScriptedVLM
    orchestrator.make_detector = SimulatedDetector
    vlm_check.check_sighting = _check_sighting
    tools.check_sighting = _check_sighting       # the Vision Analyst's verify_with_vlm tool
    scene.make_scene = lambda images=None: _real_scene(images) if images else DrawnScene()
    setup_check.problems = lambda photos=None: []
