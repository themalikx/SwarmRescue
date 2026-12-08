"""Runs a Mission in a background thread so a UI (the Streamlit dashboard)
can watch it and send the human's decisions while drones keep flying."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import asdict

from ..config import Settings
from ..mission.approval import DashboardApprover
from ..mission.orchestrator import Mission


class MissionRunner:
    def __init__(self, settings: Settings, run_dir=None):
        self.mission = Mission(settings, approver=DashboardApprover(), run_dir=run_dir)
        self.lock = threading.RLock()
        self.speed = 1.0            # ticks per real second
        self.paused = True
        self.error: str | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            while not self._stop:
                if self.paused or self.mission.done:
                    time.sleep(0.1)
                    continue
                with self.lock:
                    loop.run_until_complete(self.mission.tick())
                time.sleep(max(0.0, 1.0 / max(self.speed, 0.1)))
        except Exception as e:   # noqa: BLE001 - shown in the dashboard
            self.error = repr(e)
        finally:
            loop.close()

    def decide(self, sid: int, approved: bool) -> None:
        with self.lock:
            self.mission.state.decide(sid, approved, by="human (dashboard)")

    def stop(self) -> None:
        self._stop = True

    def result(self) -> dict:
        with self.lock:
            return asdict(self.mission.result())
