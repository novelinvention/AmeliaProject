"""Theft/steal mechanic — deterministic DC-vs-roll resolution for stealing
an item or coin from a co-located NPC or player.

No opposed-roll system exists anywhere in this codebase (RulesAgent only
supports DC-vs-roll) -- so a target's passive Perception (10 + WIS
modifier) stands in for the DC, following the same "deterministic where
possible" approach as the rest of app/world/*.
"""

from __future__ import annotations
import logging
import re
from typing import Any

from app.core.dice import ability_modifier, parse_roll
from app.core.items import MAX_INVENTORY_ITEMS
from app.db.database import get_db
from app.db.repositories.character import CharacterRepository, NPCRepository, ItemRepository
from app.world.world_engine import is_quoted_speech

logger = logging.getLogger(__name__)

_STEAL_PATTERN = re.compile(
    r"\b(steal|steals|stole|stealing|pickpocket|pickpockets|pickpocketed|"
    r"pickpocketing|swipe|swipes|swiped|swiping|filch|filches|filched|"
    r"filching|rob|robs|robbed|robbing|lift|lifts|lifted|lifting)\b",
    re.IGNORECASE,
)


def is_steal_intent(player_action: str) -> bool:
    """True if the action text contains a theft verb."""
    if is_quoted_speech(player_action):
        return False
    return bool(_STEAL_PATTERN.search(player_action))


async def resolve_steal(
    campaign_id: int, character: Any, player_action: str
) -> dict[str, Any] | None:
    """Attempt to steal an item or coin from a co-located NPC or player.

    Target resolution: if the action text names one of the co-located
    candidates, that's the target; otherwise, if there's exactly one
    candidate present, they're the target by default; if there's more than
    one candidate and none is named, this returns None (too ambiguous to
    resolve deterministically) and the caller's normal narration should
    just proceed as an unresolved action.

    What gets stolen: an owned item whose name appears in the action text,
    otherwise the target's coin if they have any, otherwise None (nothing
    worth stealing).

    Returns None if there's nothing to resolve. Otherwise a dict:
      {success, target_name, target_type, stolen_item_name, stolen_currency,
       roll_total, dc}
    """
    async with get_db() as db:
        npc_repo = NPCRepository(db)
        char_repo = CharacterRepository(db)

        from app.world.chapters import filter_present_npcs

        npcs_here = [
            n for n in await npc_repo.list_for_campaign(campaign_id)
            if n.is_alive and n.location == character.current_location
        ]
        npcs_here = await filter_present_npcs(db, campaign_id, npcs_here)
        players_here = [
            c for c in await char_repo.list_for_campaign(campaign_id)
            if c.id != character.id and c.current_location == character.current_location
        ]

    candidates: list[tuple[str, Any]] = (
        [("npc", n) for n in npcs_here] + [("player", c) for c in players_here]
    )
    if not candidates:
        return None

    action_lower = player_action.lower()
    named_matches = [(t, e) for t, e in candidates if e.name.lower() in action_lower]
    if named_matches:
        target_type, target = named_matches[0]
    elif len(candidates) == 1:
        target_type, target = candidates[0]
    else:
        return None

    async with get_db() as db:
        item_repo = ItemRepository(db)
        owned_items = await item_repo.list_for_owner(target_type, target.id)

    item_matches = [i for i in owned_items if i.name.lower() in action_lower]
    stolen_item = item_matches[0] if item_matches else None
    target_has_currency = any(v > 0 for v in target.currency.values())

    if stolen_item is None and not target_has_currency:
        return None

    dc = 10 + ability_modifier(target.wis_score)
    roll = parse_roll("1d20")
    total = roll.total + ability_modifier(character.dex_score)
    success = total >= dc

    result: dict[str, Any] = {
        "success": success,
        "target_name": target.name,
        "target_type": target_type,
        "stolen_item_name": None,
        "stolen_currency": None,
        "roll_total": total,
        "dc": dc,
    }

    if not success:
        return result

    async with get_db() as db:
        item_repo = ItemRepository(db)
        char_repo = CharacterRepository(db)
        npc_repo = NPCRepository(db)

        # A full inventory can't take a stolen item -- fall back to
        # currency (if the target has any) rather than blowing past
        # MAX_INVENTORY_ITEMS. A coin purse never counts against the cap,
        # so it's always stealable regardless.
        item_capped = (
            stolen_item is not None
            and stolen_item.item_type != "currency"
            and (await item_repo.count_non_currency_for_owner("player", character.id))
            >= MAX_INVENTORY_ITEMS
        )

        if stolen_item is not None and not item_capped:
            await item_repo.transfer(stolen_item.id, "player", character.id)
            result["stolen_item_name"] = stolen_item.name
        elif target_has_currency:
            currency = dict(target.currency)
            if target_type == "npc":
                await npc_repo.set_currency(
                    target.id, {"cp": 0, "sp": 0, "ep": 0, "gp": 0, "pp": 0}
                )
            else:
                await char_repo.update_currency(
                    target.id, {k: -v for k, v in currency.items()}
                )
            await char_repo.update_currency(character.id, currency)
            result["stolen_currency"] = currency

    return result
