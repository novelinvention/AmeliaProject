"""Is there a newer version? Reads the VERSION file of the public repository and compares it with ours.

Apart from a web search the player allows (app/world/web_search_gate.py), this is what the game asks of the internet while you play. It is a plain download of that one file: nothing
about the player, the computer or the story is sent. Turn it off with `app: {check_for_updates: false}` in config.yaml.
Any failure (offline, blocked, GitHub down) means no notice and nothing else.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.request

logger = logging.getLogger(__name__)

REPO_URL = "https://github.com/novelinvention/AmeliaProject"
CHANGELOG_URL = REPO_URL + "/blob/main/CHANGELOG.md"
VERSION_URL = "https://raw.githubusercontent.com/novelinvention/AmeliaProject/main/VERSION"
RECHECK_SECONDS = 6 * 3600
_VERSION = re.compile(r"\d{1,4}(\.\d{1,4}){0,3}")
_cache: tuple[float, str] | None = None


def _parts(version: str) -> tuple[int, ...]:
    numbers = [int(n) for n in version.split(".")]
    return tuple(numbers + [0] * (4 - len(numbers)))


def newer(latest: str, current: str) -> bool:
    """True when `latest` is a higher version number than `current`; anything that is not a version number is not."""
    if not (_VERSION.fullmatch(latest or "") and _VERSION.fullmatch(current or "")):
        return False
    return _parts(latest) > _parts(current)


def latest_version() -> str:
    """The public repository's version number, or "" when it cannot be read. Remembered for a few hours."""
    global _cache
    if _cache and time.monotonic() - _cache[0] < RECHECK_SECONDS:
        return _cache[1]
    latest = ""
    try:
        with urllib.request.urlopen(VERSION_URL, timeout=4) as reply:
            text = reply.read(64).decode("ascii", "replace").strip()
        latest = text if _VERSION.fullmatch(text) else ""
    except Exception as exc:          # offline is normal
        logger.info("Update check skipped: %s", exc)
    _cache = (time.monotonic(), latest)
    return latest
