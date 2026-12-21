"""Who came into or left the player's room while the player stayed put, so the narration can say so.

An NPC can move without the player (a reaction, a schedule, a chapter change, a roaming creature). Without this, a person
simply vanished from the "who is here" list, or was suddenly there. Each turn the room's people are compared with the
snapshot taken the turn before, and the difference becomes a line the narrator is told to work in.
"""
from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)


def presence_changes(before: list[str], now: list[str], gone_for_good: set[str] = frozenset()) -> tuple[list[str], list[str]]:
    """(arrived, left): who is in `now` but not `before`, and who was in `before` but is not in `now`. Someone who died, or is
    in `gone_for_good`, did not "leave"."""
    arrived = [n for n in now if n not in before]
    left = [n for n in before if n not in now and n not in gone_for_good]
    return arrived, left


def presence_lines(arrived: list[str], left: list[str]) -> list[str]:
    lines: list[str] = []
    if arrived:
        lines.append(f"{_names(arrived)} {'has' if len(arrived) == 1 else 'have'} just arrived in this room while the player "
                     f"stood here: show the arrival briefly before anything else.")
    if left:
        lines.append(f"{_names(left)} {'has' if len(left) == 1 else 'have'} just left this room and {'is' if len(left) == 1 else 'are'} "
                     f"no longer here: show the departure briefly. They cannot speak or act in this scene now.")
    return lines


def _names(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


async def room_presence_notes(db, campaign_id: int, character_id: int, location_id: str, here: list[str],
                              shown: dict[str, str] | None = None) -> list[str]:
    """Compare `here` (the people physically in the room now) with last turn's snapshot for this character and store the new
    one. Returns the lines to tell the narrator. Nothing when the player has moved since the snapshot (every room's people
    are new to them) or on the first turn."""
    key = f"room_npcs_{character_id}"
    async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key = ?", (campaign_id, key)) as cur:
        row = await cur.fetchone()
    before: list[str] | None = None
    if row and row[0]:
        try:
            snap = json.loads(row[0])
            if snap.get("loc") == location_id:
                before = list(snap.get("npcs") or [])
        except (TypeError, ValueError):
            before = None
    await db.execute(
        "INSERT INTO world_state (campaign_id, key, value) VALUES (?, ?, ?) "
        "ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value",
        (campaign_id, key, json.dumps({"loc": location_id, "npcs": list(here)})))
    if before is None:
        return []
    dead: set[str] = set()
    temps: set[str] = set()
    async with db.execute("SELECT name, is_alive, is_combat_temp FROM npcs WHERE campaign_id = ?", (campaign_id,)) as cur:
        for r in await cur.fetchall():
            if not r["is_alive"]:
                dead.add(r["name"])
            if r["is_combat_temp"]:
                temps.add(r["name"])
    arrived, left = presence_changes(before, here, dead)
    arrived = [n for n in arrived if n not in temps]          # a foe staged for a fight is the encounter's to announce
    left = [n for n in left if n not in temps]
    show = shown or {}
    return presence_lines([show.get(n, n) for n in arrived], [show.get(n, n) for n in left])
