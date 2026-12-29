"""Whether a skill check is rolled at all.

How strictly the game follows the book (the improvisation slider, app/world/improvisation.py) decides how much gets
rolled: "Match the book" rolls only for physical risk, "Faithful" adds searching and dealing with people, and every
stop above rolls for anything. And an attempt already rolled keeps its result: saying the same thing again in the same
place does not roll again. Traps, barriers, theft and an encounter's non-fight way have rules of their own."""
from __future__ import annotations

import json
import re
from typing import Any

from app.db.repositories.world import WorldStateRepository

_PHYSICAL_ABILITIES = frozenset({"STR", "DEX", "CON"})
_PHYSICAL_SKILLS = frozenset({"athletics", "acrobatics", "stealth", "sleight of hand"})
_FAITHFUL_SKILLS = frozenset({"perception", "investigation", "insight", "persuasion", "deception", "intimidation"})

#: Words that do not make an attempt a different one.
_FILLER = frozenset("i a an the my our again once more now then also please try to and around carefully quickly".split())
_KEEP = 200


def roll_matters(level: int, decision: dict[str, Any]) -> bool:
    if level >= 2 or decision.get("roll_type") == "saving_throw":
        return True
    skill = str(decision.get("skill") or "").lower()
    if skill in _PHYSICAL_SKILLS or (not skill and str(decision.get("ability") or "").upper() in _PHYSICAL_ABILITIES):
        return True
    return level == 1 and skill in _FAITHFUL_SKILLS


def attempt_key(location_id: str, decision: dict[str, Any], action: str) -> str:
    """Empty for anything but an ability check: a saving throw answers a new danger each time."""
    if decision.get("roll_type") != "ability_check":
        return ""
    words = sorted({w for w in re.findall(r"[a-z0-9']+", (action or "").lower()) if w not in _FILLER})
    what = str(decision.get("skill") or decision.get("ability") or "").lower()
    return f"{location_id}|{what}|{' '.join(words)}"


async def _load(db, campaign_id: int, character_id: int) -> dict[str, Any]:
    raw = await WorldStateRepository(db).get(campaign_id, f"tried_rolls_{character_id}")
    try:
        found = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


async def earlier_roll(db, campaign_id: int, character_id: int, key: str) -> dict[str, Any] | None:
    """The result of this same attempt, marked so the player sees it was not rolled again."""
    old = (await _load(db, campaign_id, character_id)).get(key) if key else None
    if not old:
        return None
    return {**old, "summary": f"{old.get('summary', '')} You tried this already, so there is no new roll."}


async def keep_roll(db, campaign_id: int, character_id: int, key: str, roll: dict[str, Any] | None) -> None:
    if not key or not roll:
        return
    tried = await _load(db, campaign_id, character_id)
    tried[key] = roll
    tried = dict(list(tried.items())[-_KEEP:])
    await WorldStateRepository(db).set(campaign_id, f"tried_rolls_{character_id}", json.dumps(tried))
    await db.commit()
