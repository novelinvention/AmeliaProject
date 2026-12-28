"""The fight a room is holding: the authored, mandatory on_enter encounter in it that has not been resolved."""
from __future__ import annotations

import json

import re


def unresolved_in(location: dict | None) -> list[dict]:
    return [e for e in ((location or {}).get("state") or {}).get("encounters") or []
            if not e.get("resolved") and e.get("mandatory", True) and e.get("trigger", "on_enter") == "on_enter"]


async def in_fight(db, campaign_id: int, character_id: int) -> bool:
    async with db.execute(
        "SELECT participants FROM combat_encounters WHERE campaign_id = ? AND is_active = 1", (campaign_id,)
    ) as cur:
        fights = [json.loads(r[0] or "[]") for r in await cur.fetchall()]
    return any(c.get("combatant_type") == "player" and c.get("db_id") == character_id for f in fights for c in f)


async def authored_fight_waiting(db, campaign_id: int, character) -> bool:
    """True when this character is already fighting, or the fight on offer is one this room's author wrote. A fight the narrator makes up must not replace it:
    that loses the other way out it was written with (and the story step waiting on it)."""
    from app.db.repositories.world import LocationRepository, WorldStateRepository

    if await in_fight(db, campaign_id, character.id):
        return True  # nothing typed during a fight may offer another
    try:
        raw = await WorldStateRepository(db).get(campaign_id, f"last_encounter_{character.id}")
        waiting = (json.loads(raw) if raw else {}).get("id")
    except (TypeError, ValueError):
        return False
    loc = await LocationRepository(db).get(campaign_id, character.current_location)
    return bool(waiting) and any(e.get("id") == waiting for e in unresolved_in(loc))


async def hold_room_fight(engine, campaign_id: int, character) -> dict | None:
    """After a fight is fled, put the room's still-unresolved encounter back on offer, so its buttons are there again
    for as long as it blocks the way on."""
    loc = await engine.get_location(campaign_id, character.current_location)
    found = unresolved_in(loc)
    if not found:
        return None
    enc = found[0]
    name = enc.get("npc_participant") or ", ".join(
        str(c.get("name") or c.get("ref") or "") for c in enc.get("creatures") or []) or "the encounter"
    await engine.set_state(campaign_id, f"last_encounter_{character.id}", json.dumps(enc))
    await engine.set_state(campaign_id, f"owed_encounter_{character.id}",
                           json.dumps({"location": character.current_location, "name": name}))
    return enc


#: A blow struck by typing: "I attack", "I draw my sword and stab the sentry".
_ATTACK = re.compile(r"^\s*i\s+(?:[\w']+\s+){0,6}?(?:attack|punch|stab|shoot|strike|slash|hit|swing\s+at|fight)\b", re.IGNORECASE)


def is_typed_attack(action: str) -> bool:
    return bool(_ATTACK.match(action or ""))
