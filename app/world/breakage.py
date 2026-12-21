"""Item-breaking mechanic — deterministic detection + flagging.

No combat math anywhere in this codebase reads item state yet (see Phase 5's
non-goal note in PHASES.md) — "broken" is currently cosmetic/narrative-only:
it flags an item so the DM narrates it as ruined/non-functional, without
(yet) changing any character stat.
"""

from __future__ import annotations
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.character import CharacterRepository, NPCRepository, ItemRepository
from app.world.world_engine import is_quoted_speech

logger = logging.getLogger(__name__)

_BREAK_PATTERN = re.compile(
    r"\b(break|breaks|broke|breaking|smash|smashes|smashed|smashing|"
    r"shatter|shatters|shattered|shattering|destroy|destroys|destroyed|"
    r"destroying|snap|snaps|snapped|snapping)\b",
    re.IGNORECASE,
)


def is_break_intent(player_action: str) -> bool:
    """True if the action text contains a break/destroy verb."""
    if is_quoted_speech(player_action):
        return False
    return bool(_BREAK_PATTERN.search(player_action))


async def resolve_break(
    campaign_id: int, character: Any, player_action: str
) -> dict[str, Any] | None:
    """Find an item named in the action text that's reachable (owned by the
    character, lying at their location, or owned by a co-located NPC or
    player) and flag it broken.

    Returns None if no named item matches anything reachable -- deliberately
    conservative (unlike steal's "sole candidate" fallback): guessing which
    item someone means to destroy is a worse mistake than resolving nothing
    and letting the LLM narrate an ordinary, unresolved action instead.
    """
    action_lower = player_action.lower()

    async with get_db() as db:
        item_repo = ItemRepository(db)
        char_repo = CharacterRepository(db)
        npc_repo = NPCRepository(db)

        candidates = list(await item_repo.list_for_owner("player", character.id))
        candidates += await item_repo.list_at_location(campaign_id, character.current_location)

        from app.world.chapters import filter_present_npcs

        npcs_here = [
            n for n in await npc_repo.list_for_campaign(campaign_id)
            if n.is_alive and n.location == character.current_location
        ]
        npcs_here = await filter_present_npcs(db, campaign_id, npcs_here)
        for n in npcs_here:
            candidates += await item_repo.list_for_owner("npc", n.id)

        players_here = [
            c for c in await char_repo.list_for_campaign(campaign_id)
            if c.id != character.id and c.current_location == character.current_location
        ]
        for p in players_here:
            candidates += await item_repo.list_for_owner("player", p.id)

    matches = [i for i in candidates if i.name.lower() in action_lower]
    if not matches:
        return None
    target = matches[0]

    if target.properties.get("broken"):
        return {"item_name": target.name, "already_broken": True}

    async with get_db() as db:
        item_repo = ItemRepository(db)
        new_props = dict(target.properties)
        new_props["broken"] = True
        await item_repo.update_properties(target.id, new_props)

    return {"item_name": target.name, "already_broken": False}
