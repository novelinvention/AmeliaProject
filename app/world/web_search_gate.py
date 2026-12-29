"""Whether web lookups are allowed at all, and the player's yes or no before each one.

The master switch (the campaign menu, `data/web_search.json`) is off unless turned on: off, neither the narrator nor Arch
can even ask. On, every lookup is still asked about (the narrator's `[[web_search: ...]]`, see game_actions.py).
A lookup sends text off this machine, so every one is asked about: the player is shown what would be looked up and nothing
is sent unless they allow that request. No answer in time means no. Nothing is remembered from one request to the next.
(Arch asks the same way, in its own request and reply: app/api/arch.py.)"""
from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path

ANSWER_TIMEOUT = 300.0
_WAITING: dict[str, tuple[int, "asyncio.Future[bool]"]] = {}


_SETTING = Path("data/web_search.json")


def enabled() -> bool:
    """The master switch. Off when never set or unreadable."""
    try:
        return json.loads(_SETTING.read_text(encoding="utf-8")).get("enabled") is True
    except (OSError, ValueError, AttributeError):
        return False


def set_enabled(on: bool) -> None:
    _SETTING.parent.mkdir(parents=True, exist_ok=True)
    _SETTING.write_text(json.dumps({"enabled": bool(on)}), encoding="utf-8")


def open_request(session_id: int) -> str:
    """Register a question for this session's player; returns its id."""
    request_id = secrets.token_hex(8)
    _WAITING[request_id] = (session_id, asyncio.get_running_loop().create_future())
    return request_id


def answer(session_id: int, request_id: str, allow: bool) -> bool:
    """Record the player's answer. False if there is no such question waiting for this session."""
    waiting = _WAITING.get(request_id)
    if not waiting or waiting[0] != session_id or waiting[1].done():
        return False
    waiting[1].set_result(bool(allow))
    return True


async def wait(request_id: str, timeout: float = ANSWER_TIMEOUT) -> bool:
    """The player's answer; False when none comes in time."""
    try:
        return await asyncio.wait_for(_WAITING[request_id][1], timeout)
    except (asyncio.TimeoutError, KeyError):
        return False
    finally:
        _WAITING.pop(request_id, None)
