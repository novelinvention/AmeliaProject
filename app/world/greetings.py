"""People who are glad to see you say hello when you walk in.

When the player WALKS into a room (the ordinary move, not a chapter jump, a teleport, a restart or character
creation) and someone there is not cross with them, one or two of those people may notice and call out a short
greeting. The walk is marked by WorldEngine.move_character; the next narrator turn at that location reads and
clears the mark and, if anyone qualifies, adds a short block to the NPC context telling the narrator who might
greet and how warm they are. No model call is made here.

"Not cross" comes from the same npc_encounters history that drives attitude everywhere else: a person with a hostile
encounter, or more negative encounters than positive, never greets. A warm one almost always does, a familiar one
often, a stranger sometimes. The narrator still decides whether it fits the moment (asleep, hiding, mid-task).
"""
from __future__ import annotations

import json
import logging
import random
from typing import Any, Callable

from app.db.database import get_db

logger = logging.getLogger(__name__)

WALKED_IN_KEY = "walked_in_{character_id}"
MAX_GREETERS = 2

# Chance that a person of this kind greets a player who just walked in.
GREET_CHANCE = {"warm": 0.8, "familiar": 0.5, "stranger": 0.25}


def classify_attitude(counts: dict[str, int]) -> str:
    """'warm' | 'familiar' | 'stranger' | 'mad' from sentiment counts of past encounters."""
    total = sum(counts.values())
    if total == 0:
        return "stranger"
    hostile, positive, negative = counts.get("hostile", 0), counts.get("positive", 0), counts.get("negative", 0)
    if hostile or negative > positive:
        return "mad"
    if negative:                      # an equal number of good and bad: knows them, not warm
        return "familiar"
    return "warm" if positive else "familiar"


def pick_greeters(candidates: list[tuple[str, str]], rng: Callable[[], float] | None = None) -> list[tuple[str, str]]:
    """Which of (name, attitude) say hello: each rolls against its attitude's chance, warmest first, at most two."""
    roll = rng or random.random
    order = {"warm": 0, "familiar": 1, "stranger": 2}
    chosen = [(n, a) for n, a in candidates if a in GREET_CHANCE and roll() < GREET_CHANCE[a]]
    chosen.sort(key=lambda c: order[c[1]])
    return chosen[:MAX_GREETERS]


async def mark_walked_in(world_engine: Any, campaign_id: int, character_id: int, from_id: str, to_id: str,
                         came_along: list[str] | None = None) -> None:
    """Record that the character walked (not teleported) from `from_id` into `to_id`."""
    try:
        await world_engine.set_state(campaign_id, WALKED_IN_KEY.format(character_id=character_id),
                                     json.dumps({"from": from_id, "to": to_id, "came_along": list(came_along or [])}))
    except Exception as exc:  # never let this break a move
        logger.debug("walked-in mark skipped: %s", exc)


async def take_walked_in(world_engine: Any, campaign_id: int, character_id: int, current_location: str,
                         came_along: set[str] | None = None) -> bool:
    """True once per walk, when the character is still in the room they walked into. Clears the mark either way."""
    key = WALKED_IN_KEY.format(character_id=character_id)
    try:
        raw = await world_engine.get_state(campaign_id, key)
        if not raw:
            return False
        await world_engine.set_state(campaign_id, key, "")
        mark = json.loads(raw) or {}
        if came_along is not None:      # those the walk itself brought in (friends following the player)
            came_along.update(mark.get("came_along") or [])
        return mark.get("to") == current_location
    except Exception as exc:
        logger.debug("walked-in read skipped: %s", exc)
        return False


async def attitudes_of(campaign_id: int, character_id: int, names: list[str]) -> list[tuple[str, str]]:
    from app.world.attitude import attitude_for_npc
    out: list[tuple[str, str]] = []
    async with get_db() as db:
        for name in names:
            async with db.execute(
                """SELECT e.sentiment AS s, COUNT(*) AS n FROM npc_encounters e JOIN npcs n ON n.id = e.npc_id
                   WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE
                     AND n.is_alive = 1 GROUP BY e.sentiment""",
                (campaign_id, character_id, name),
            ) as cur:
                rows = await cur.fetchall()
            # someone travelling with the player walked in beside them, so has no hello to say
            async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1"
                                  " AND travels_with_player = 0",
                                  (campaign_id, name)) as cur2:
                npc = await cur2.fetchone()
            if not npc:
                continue
            kind = classify_attitude({r["s"]: r["n"] for r in rows})
            # a stored or story-set mood wins over counting past encounters
            att = await attitude_for_npc(db, npc["id"], character_id)
            if att["known"] and att["level"] < 0:
                kind = "mad"
            elif att["level"] > 0:
                kind = "warm"
            elif kind == "mad":
                kind = "familiar"
            out.append((name, kind))
    return out


def format_block(greeters: list[tuple[str, str]], shown: dict[str, str] | None = None) -> str:
    if not greeters:
        return ""
    shown = shown or {}
    lines = []
    for name, att in greeters:
        who = shown.get(name, name)
        how = {"warm": "pleased to see the player",
               "familiar": "knows the player and is easy with them"}.get(att, "has no history with the player but is friendly enough")
        lines.append(f"- {who} ({how})")
    return (
        "═══ SOMEONE NOTICES THE PLAYER WALK IN ═══\n"
        "The player has just walked into this room. These people notice and may say hello:\n"
        + "\n".join(lines) + "\n"
        "Give each of them ONE short greeting in their own voice, a plain statement or an exclamation rather than a "
        "question, near the start of the narration (a nod, a wave and a few words). Do not make it a conversation, do "
        "not have them ask anything, and do not speak for the player. Skip it for anyone it does not suit right now "
        "(asleep, hiding, in the middle of something urgent, or keeping a secret). Everyone else just goes about their business."
    )


async def build_greeting_block(world_engine: Any, campaign_id: int, character_id: int, current_location: str,
                               present_names: list[str], shown: dict[str, str] | None = None,
                               rng: Callable[[], float] | None = None) -> str:
    """The narrator block for this turn, or "" (not a walk-in, nobody here, nobody friendly, or the dice said no)."""
    came: set[str] = set()
    if not present_names or not await take_walked_in(world_engine, campaign_id, character_id, current_location, came):
        return ""
    cands = await attitudes_of(campaign_id, character_id, [n for n in present_names if n not in came])
    return format_block(pick_greeters(cands, rng), shown)
