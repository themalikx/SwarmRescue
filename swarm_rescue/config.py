"""Settings loaded from environment variables and the optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LLMSettings:
    base_url: str | None = None
    api_key: str | None = None
    api_style: str = "chat"        # "chat" or "responses"
    model: str = ""                # the agents' language model
    vlm_model: str = ""            # the vision model that checks photos
    timeout: float = 60.0

    def missing(self) -> list[str]:
        """Names of the .env settings that still have to be filled in."""
        have = {"LLM_BASE_URL": self.base_url, "LLM_API_KEY": self.api_key,
                "LLM_MODEL": self.model, "VLM_MODEL": self.vlm_model}
        return [k for k, v in have.items() if not v or v == "put-your-key-here"]


@dataclass
class MissionSettings:
    grid_size: int = 30            # cells per side
    cell_size_m: float = 50.0      # metres per cell
    n_drones: int = 4
    n_victims: int = 1
    altitude_m: float = 60.0
    speed_mps: float = 8.0
    battery_minutes: float = 20.0
    battery_reserve: float = 0.2   # return home below this fraction
    min_separation_m: float = 30.0
    max_altitude_m: float = 120.0
    max_steps: int = 400
    max_passes: int = 2            # a second, targeted pass if the first finds nobody
    spare_batteries: int = 8       # charged spares at the base (-1 = unlimited)
    chargers: int = 4              # batteries charging at the same time
    charge_minutes: float = 40.0   # one battery, empty to full
    max_watchers: int = 2          # drones that may circle over a spot at the same time
    watch_while_waiting: bool = False  # True: a drone circles over a sighting while the human decides;
                                       # False: all drones keep searching, one flies there on approval
    end_on_approval: bool = False      # end the search once the human has approved as many sightings as
                                       # there are lost people (after the messages are sent)
    agentic_vision: bool = True    # the Vision Analyst agent chooses to verify new sightings (code checks any it skipped)
    person_description: str = ""   # what the search team knows about the person (free text)
    seed: int = 7


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    mission: MissionSettings = field(default_factory=MissionSettings)


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Read settings from .env (if present) and the environment."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    llm = LLMSettings(
        base_url=os.getenv("LLM_BASE_URL") or None,
        api_key=os.getenv("LLM_API_KEY") or None,
        api_style=os.getenv("LLM_API_STYLE", "chat").strip().lower(),
        model=os.getenv("LLM_MODEL", ""),
        vlm_model=os.getenv("VLM_MODEL", os.getenv("LLM_MODEL", "")),
        timeout=float(os.getenv("LLM_TIMEOUT", "60")),
    )
    return Settings(llm=llm)
