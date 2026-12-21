"""How far a game may leave the book: a slider with five stops, chosen when the game is created
(`settings.improvisation_level`, 0-4). Stop 0 is "match the book"; every higher stop allows improvisation and raises the
model's temperature a little (config `ollama.improvisation_temperatures`). Games made before the slider have
`settings.improvisation` (on unless False): on is the default stop, off is stop 0.

Level 0 means "match the book": the story, people and items cannot drift. Nothing the narrator mentions is made real (a
search that names something else is taken back), it cannot create things or people and is told not to, every turn uses
the full narrator prompt, /improv stays off and the book's events cannot be stopped.
"""
from __future__ import annotations

import json
import logging

from app.db.database import get_db

logger = logging.getLogger(__name__)

#: Game-action tags a book-faithful game does not have.
BOOK_ONLY_OFF = frozenset({"create_item", "create_npc"})

BOOK_ONLY_PROMPT = ("\n\nMATCH THE BOOK: this game follows the book. Invent no new objects, people, places or events; "
                    "use only what this prompt gives you.")


#: The stops, for the screen: (name, what it means).
LEVELS = [
    ("Match the book", "Nothing is invented. The story, people and items stay as the book has them."),
    ("Faithful", "The book leads. Small unscripted details are allowed."),
    ("Balanced", "Room to explore: the story bends when you go your own way."),
    ("Free", "Your choices change what happens, and the narrator invents more."),
    ("Wild", "Anything can happen. Expect surprises."),
]
DEFAULT_LEVEL = 2


def clamp_level(level) -> int:
    try:
        return max(0, min(len(LEVELS) - 1, int(level)))
    except (TypeError, ValueError):
        return DEFAULT_LEVEL


def level_from_settings(settings: dict | None) -> int:
    settings = settings or {}
    if "improvisation_level" in settings:
        return clamp_level(settings["improvisation_level"])
    return 0 if settings.get("improvisation", True) is False else DEFAULT_LEVEL


async def improvisation_level(campaign_id: int | None) -> int:
    if not campaign_id:
        return DEFAULT_LEVEL
    try:
        async with get_db() as db:
            async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
                row = await cur.fetchone()
        return level_from_settings(json.loads((row["settings"] if row else "") or "{}"))
    except Exception:
        logger.warning("improvisation setting unreadable for campaign %s", campaign_id, exc_info=True)
        return DEFAULT_LEVEL


async def allows_improvisation(campaign_id: int | None) -> bool:
    return await improvisation_level(campaign_id) > 0


def temperature_for_level(level: int, authored: bool = False) -> float:
    """The model temperature for a slider stop. Authored turns (scripted lines, exact item text, scene notes) are always 0.0."""
    if authored:
        return 0.0
    from app.config import get_config
    temps = list(get_config().ollama.improvisation_temperatures or [0.0, 0.05, 0.15, 0.3, 0.5])
    return float(temps[min(clamp_level(level), len(temps) - 1)])


async def temperature_for(campaign_id: int | None, authored: bool = False) -> float:
    return temperature_for_level(await improvisation_level(campaign_id), authored)
