"""A fight the player settled the other way (an encounter's alt_approach) cannot be started afterwards.

The settled encounters are kept in the campaign's world state, so the offer, the Start Combat picker and the server all
agree. A repeatable encounter (`once: false`) is not recorded: it is meant to happen again.
"""

from __future__ import annotations

import json

from app.db.repositories.world import WorldStateRepository

KEY = "settled_fights"


async def settled(db, campaign_id: int) -> list[dict]:
    try:
        return json.loads(await WorldStateRepository(db).get(campaign_id, KEY) or "[]")
    except (TypeError, ValueError):
        return []


async def settle(db, campaign_id: int, character_id: int, encounter: dict, location_id: str,
                 outcome: str = "") -> None:
    """Close this one fight: nothing is left waiting to be started, and its opponent is remembered."""
    ws = WorldStateRepository(db)
    for prefix in ("last_encounter_", "owed_encounter_", "pending_entry_"):
        await ws.set(campaign_id, f"{prefix}{character_id}", "")
    if encounter.get("once", True):
        rows = await settled(db, campaign_id)
        rows.append({"id": encounter.get("id"), "location": location_id,
                     "npc": encounter.get("npc_participant") or "", "outcome": outcome})
        await ws.set(campaign_id, KEY, json.dumps(rows))
    await db.commit()


async def settled_opponents(db, campaign_id: int, location_id: str) -> set[str]:
    """Lower-cased names of the people a fight here was settled with."""
    return {str(r.get("npc", "")).lower() for r in await settled(db, campaign_id)
            if r.get("location") == location_id and r.get("npc")}


async def settled_note(db, campaign_id: int, location_id: str) -> str:
    """Tell the narrator a fight here is over, so it does not bring the beaten people back."""
    over = [r["outcome"] for r in await settled(db, campaign_id) if r.get("location") == location_id and r.get("outcome")]
    if not over:
        return ""
    return ("═══ ALREADY SETTLED HERE ═══\nThis happened here and is over: " + " ".join(over) +
            " Do not narrate those people as still here or still doing it.")
