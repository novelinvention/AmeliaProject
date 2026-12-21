"""Search mechanic — deterministic reveal of hidden location secrets.

Movement and item pickup/drop are now buttons-only (see
app/agents/narrator.py's lockdown gates); this is the one remaining
free-text-triggered world mutation, kept because a player can't yet know
a hidden object's name to click it -- there's nothing to click until
something reveals it. The reveal itself is deterministic (this module);
the DM still narrates flavor text about what was found.
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import LocationRepository
from app.world.world_engine import is_quoted_speech

logger = logging.getLogger(__name__)

_SEARCH_PATTERN = re.compile(
    r"\b(search|searches|searched|searching|investigate|investigates|investigated|"
    r"investigating|examine|examines|examined|examining|inspect|inspects|inspected|"
    r"inspecting|rummage|rummages|rummaged|rummaging|"
    r"scan|scans|scanned|scanning|survey|surveys|surveyed|surveying|"
    r"sweep|sweeps|swept|sweeping|canvass|canvasses|canvassed|canvassing|"
    r"look(?:s|ing|ed)? (?:for|around|through)|"
    r"check(?:s|ed|ing)? (?:for|behind|under|inside))\b",
    re.IGNORECASE,
)


def is_search_intent(player_action: str) -> bool:
    """True if the action text contains a search/investigate verb."""
    if is_quoted_speech(player_action):
        return False
    return bool(_SEARCH_PATTERN.search(player_action))


async def resolve_search(
    campaign_id: int, location_id: str,
) -> list[dict[str, Any]] | None:
    """Reveal every untaken `kind: "secret"` feature at this location by
    materializing each as a real `items` row with owner_type="location" --
    the same clickable "objects in the room" list any other loose loot
    appears in (ItemRepository.list_at_location / the narrator's "ITEMS
    HERE" block), NOT handed directly to the player the way the old
    scripted-secret pickup path used to. Taking it afterward still
    requires the Take button.

    Reveals everything hidden here in one search rather than matching a
    named item -- the player can't yet know a hidden object's name to
    type it, so name-matching doesn't make sense as the discovery step
    the way it did for the old (now-removed) pickup path, which matched a
    name because the object was already known/described.

    Marks each revealed feature `taken` (same flag/semantics
    `_get_location_context` in narrator.py already checks to stop feeding
    a resolved feature back as a still-hidden mechanic) so it can't be
    revealed twice. Returns a list of {"item_name", "effect", "item_id"}
    dicts, or None if there was nothing left to find.
    """
    async with get_db() as db:
        loc = await LocationRepository(db).get(campaign_id, location_id)
    if not loc:
        return None

    features = loc["state"].get("features", [])
    untaken = [
        f for f in features
        if f.get("kind") == "secret" and not f.get("taken") and f.get("name")
    ]
    if not untaken:
        return None

    from app.core.items import infer_item_properties
    from app.db.repositories.character import ItemRepository
    from app.models.character import ItemCreate

    async with get_db() as db:
        item_repo = ItemRepository(db)
        location_row_id = await item_repo.resolve_location_row_id(campaign_id, location_id)
        if location_row_id is None:
            return None

        revealed: list[dict[str, Any]] = []
        for feat in untaken:
            name = feat["name"]
            # A procedurally-stocked secret (app/core/loot.py) carries its
            # own explicit item_type/properties/value so a hidden magic
            # item's attack_bonus/damage_bonus/armor_class survives into
            # the real item row -- infer_item_properties only knows mundane
            # catalog names and would silently drop them. A hand-authored
            # `kind: secret` feature (just name + effect) has none of these
            # fields, so it falls back to today's name-based inference.
            if "properties" in feat:
                item_type = feat.get("item_type", "misc")
                props = feat.get("properties", {})
            else:
                props = infer_item_properties(name, "misc")
                item_type = props.get("item_type", "misc")
                props = {k: v for k, v in props.items() if k != "item_type"}
            item = await item_repo.create(ItemCreate(
                campaign_id=campaign_id,
                name=name,
                description=feat.get("effect", ""),
                item_type=item_type,
                properties=props,
                weight=float(feat.get("item_weight", 0.0)),
                value_cp=int(feat.get("value_cp", 0)),
                quantity=int(feat.get("quantity", 1)),
                owner_type="location",
                owner_id=location_row_id,
                is_magical=bool(feat.get("is_magical", "+1" in name or "magic" in name.lower())),
                attunement_required=bool(feat.get("attunement_required", False)),
            ))
            feat["taken"] = True
            revealed.append({"item_name": name, "effect": feat.get("effect", ""), "item_id": item.id})

        loc["state"]["features"] = features
        await db.execute(
            "UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
            (json.dumps(loc["state"]), campaign_id, location_id),
        )
        await db.commit()

    return revealed
