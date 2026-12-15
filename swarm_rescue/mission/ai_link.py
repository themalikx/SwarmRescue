"""Is the AI server there? What the mission does when it is not (e.g. the VPN is off).

While the agents' model cannot be used, the drones finish the routes they already have and keep
taking photos, then fly back to base and wait there (the mission clock waits too). The mission
tries the AI again every few seconds. When it answers, the saved photos are checked and the
search goes on; if it stays away too long, the mission ends with the drones at the base.
"""

from __future__ import annotations

import asyncio
import contextlib
from urllib.parse import urlparse
from urllib.request import getproxies

from ..config import LLMSettings

RETRY_S = 10.0         # real seconds between two tries
GIVE_UP_S = 300.0      # real seconds without the AI (pauses do not count) before the mission ends
PROBE_EVERY_S = 4.0    # while a model call is running, look this often if the server is still there
PROBE_TIMEOUT_S = 4.0


class AIUnavailable(Exception):
    """The AI server cannot be reached."""


async def server_reachable(llm: LLMSettings) -> bool:
    """Can a connection to the AI server be opened? Takes a few seconds at most, while a model
    call to a server behind a closed VPN hangs for minutes."""
    if not llm.base_url:
        return True
    u = urlparse(llm.base_url)
    if u.scheme in getproxies():          # behind a proxy a direct connection proves nothing
        return True
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(u.hostname, u.port or (443 if u.scheme == "https" else 80)), PROBE_TIMEOUT_S)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(writer.wait_closed(), 1)
    return True


async def run_with_ai(coro, reachable, probe_first: bool = False):
    """Run work that needs the AI. Stops it early when the server is gone (two failed probes)."""
    if probe_first and not await reachable():
        coro.close()
        raise AIUnavailable("the AI server cannot be reached")
    work = asyncio.ensure_future(coro)
    missed = 0
    try:
        while True:
            done, _ = await asyncio.wait({work}, timeout=PROBE_EVERY_S)
            if done:
                return work.result()
            missed = 0 if await reachable() else missed + 1
            if missed >= 2 and not work.done():
                raise AIUnavailable("the AI server cannot be reached")
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


def ai_problem(e: BaseException | None) -> str | None:
    """A short reason if `e` came from the AI service, or None if it is some other error (a bug)."""
    from agent_framework.exceptions import ChatClientException
    from openai import APIConnectionError, APIStatusError, OpenAIError
    ours, seen = False, set()
    reason = "the AI model did not answer correctly"
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (AIUnavailable, APIConnectionError)):
            return "the AI server cannot be reached (is the VPN connected?)"
        if isinstance(e, APIStatusError):
            return f"the AI server answered with error {e.status_code}" + (
                " (check LLM_API_KEY in .env)" if e.status_code in (401, 403) else "")
        ours = ours or isinstance(e, (ChatClientException, OpenAIError))
        e = e.__cause__ or e.__context__
    return reason if ours else None
