"""Wandering (roaming) encounters — monsters that move between locations
on their own and start a fight when they walk into a party.

WHY THIS EXISTS
---------------
Until now every encounter in this engine was static: bound to one location,
fired by `trigger: on_enter`, and marked consumed forever after
(app/world/world_engine.py's resolve_entry skips any trigger that isn't
"on_enter"). That models a guarded room perfectly well and models nothing
else. Standard D&D modules also define roaming threats -- patrol routes,
territory a creature prowls, and the classic wandering-monster check rolled
every so often while the party is in a dungeon. None of that could be
represented at all, so an imported module's patrols became scenery: the
narration would mention zombies pacing the hall and the player could never
meet them.

HOW IT WORKS
------------
A wanderer is a creature group with a `roams` territory (a list of real
location ids) rather than a fixed home. On each tick it may relocate to a
connected location inside that territory. If it lands where a player
character is standing, an encounter check is rolled (the classic "N in 6");
on a hit the fight is delivered through the SAME pending-entry pipeline a
normal on-enter encounter uses, so nothing downstream needed changing --
app/agents/narrator.py picks it up as this turn's encounter and the
existing Begin Encounter button starts real combat from it.

Two properties this deliberately preserves:

* Determinism. Movement and the encounter check are driven by a seeded RNG
  keyed on (campaign, wanderer, tick index), never the global `random`
  module. The same campaign replayed through tools/replay_harness.py takes
  the same path, so a wandering encounter can't silently make before/after
  measurements incomparable.
* Campaign-agnosticism. Nothing here knows about any particular adventure.
  Territories, timings and odds all come from campaign data; this module
  only moves what the data defines.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import WorldStateRepository

logger = logging.getLogger(__name__)

STATE_KEY = "wanderers"          # runtime positions
DEFS_KEY = "wandering_encounters"  # authored definitions (set by the loader)

DEFAULT_MOVE_EVERY_MINUTES = 30
DEFAULT_CHANCE_IN_6 = 2


def _seeded_roll(campaign_id: int, wanderer_id: str, tick: int, sides: int) -> int:
    """Deterministic 1..sides roll.

    Uses a hash of the identifying tuple rather than `random`, so results
    depend only on (campaign, wanderer, tick) -- reproducible across runs,
    processes and machines, and immune to anything else in the process
    touching the global RNG. That matters because tools/replay_harness.py's
    whole value is that two runs differ only by the code between them.
    """
    key = f"{campaign_id}:{wanderer_id}:{tick}".encode()
    digest = hashlib.sha256(key).digest()
    return (int.from_bytes(digest[:8], "big") % sides) + 1


def _next_location(
    current: str, territory: list[str], connections: dict[str, dict[str, str]],
    campaign_id: int, wanderer_id: str, tick: int,
) -> str:
    """Pick the wanderer's next location: a connected neighbour inside its
    territory when one exists, otherwise any other territory location (so a
    disconnected or badly-authored territory still roams instead of getting
    stuck), otherwise stay put."""
    if len(territory) <= 1:
        return current
    neighbours = [
        target for target in (connections.get(current) or {}).values()
        if target in territory and target != current
    ]
    pool = neighbours or [loc for loc in territory if loc != current]
    if not pool:
        return current
    pool = sorted(pool)          # stable ordering -> stable seeded choice
    idx = _seeded_roll(campaign_id, f"{wanderer_id}:move", tick, len(pool)) - 1
    return pool[idx]


async def get_definitions(campaign_id: int) -> list[dict[str, Any]]:
    """Authored wandering encounters for this campaign (empty for any
    campaign that doesn't define them -- i.e. every existing campaign)."""
    async with get_db() as db:
        raw = await WorldStateRepository(db).get(campaign_id, DEFS_KEY)
    if not raw:
        return []
    try:
        defs = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Campaign %d has unparseable %s", campaign_id, DEFS_KEY)
        return []
    return [d for d in defs if isinstance(d, dict) and d.get("id")]


async def _get_state(campaign_id: int) -> dict[str, Any]:
    async with get_db() as db:
        raw = await WorldStateRepository(db).get(campaign_id, STATE_KEY)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


async def _set_state(campaign_id: int, state: dict[str, Any]) -> None:
    async with get_db() as db:
        await WorldStateRepository(db).set(campaign_id, STATE_KEY, json.dumps(state))


def encounter_from_wanderer(wanderer: dict[str, Any]) -> dict[str, Any]:
    """Shape a wanderer as the encounter dict the rest of the engine already
    understands (app/combat/manager.py's start_from_bestiary and
    app/agents/narrator.py's _format_encounter_context both consume this)."""
    return {
        "id": wanderer.get("id", "wandering"),
        "creatures": wanderer.get("creatures", []),
        "behavior": wanderer.get("behavior", ""),
        "wandering": True,
        "once": bool(wanderer.get("once", False)),
    }


async def advance(
    campaign_id: int,
    total_minutes: int,
    party_positions: dict[int, str],
    connections: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Move every wanderer that is due, and report any that caught a player.

    `party_positions` maps character_id -> current location_id; only
    characters someone is actually playing should be passed. `connections`
    is the real location graph, so roaming follows routes a player could
    walk rather than teleporting around the map.

    Returns a list of {character_id, location_id, wanderer, encounter}
    for each collision that passed its encounter check. Callers deliver
    those; this function only decides them (and persists positions).
    """
    definitions = await get_definitions(campaign_id)
    if not definitions:
        return []

    state = await _get_state(campaign_id)
    collisions: list[dict[str, Any]] = []
    changed = False

    for wanderer in definitions:
        wid = wanderer["id"]
        territory = [loc for loc in (wanderer.get("roams") or []) if loc]
        if not territory:
            continue

        entry = state.get(wid) or {}
        if entry.get("spent"):
            continue

        current = entry.get("location") or wanderer.get("start") or territory[0]
        last_move = int(entry.get("last_move_minute", 0))
        every = int(wanderer.get("move_every_minutes") or DEFAULT_MOVE_EVERY_MINUTES)
        every = max(1, every)

        if total_minutes - last_move >= every:
            tick = total_minutes // every
            current = _next_location(
                current, territory, connections, campaign_id, wid, tick
            )
            entry["location"] = current
            entry["last_move_minute"] = total_minutes
            changed = True

            # Collision check, only against players standing in the square it
            # just moved into. Sorted for determinism when several characters
            # share a location.
            caught = sorted(
                cid for cid, loc in party_positions.items() if loc == current
            )
            if caught:
                chance = int(wanderer.get("chance_in_6") or DEFAULT_CHANCE_IN_6)
                roll = _seeded_roll(campaign_id, f"{wid}:check", tick, 6)
                if roll <= max(0, min(6, chance)):
                    for cid in caught:
                        collisions.append({
                            "character_id": cid,
                            "location_id": current,
                            "wanderer": wanderer,
                            "encounter": encounter_from_wanderer(wanderer),
                        })
                    if wanderer.get("once"):
                        entry["spent"] = True
                    logger.info(
                        "Campaign %d wanderer '%s' moved to %s and caught %s "
                        "(check %d <= %d)",
                        campaign_id, wid, current, caught, roll, chance,
                    )
        state[wid] = entry

    if changed:
        await _set_state(campaign_id, state)
    return collisions


async def positions(campaign_id: int) -> dict[str, str]:
    """Current location of each wanderer -- for the world/debug views and
    for tests; never needed to run the simulation itself."""
    state = await _get_state(campaign_id)
    return {
        wid: entry.get("location", "")
        for wid, entry in state.items()
        if isinstance(entry, dict) and not entry.get("spent")
    }
