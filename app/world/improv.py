"""Improv world -- let the narrator/NPCs conjure a new room or item mid-play.

OFF by default. This feature deliberately *inverts* the rest of the codebase,
which fights LLM invention (see detect_item_hallucination and the 2026-09
fidelity stretch). The Phase-0 demos (Hunter, a modern-thriller campaign) must stay strict,
so nothing here runs unless a campaign explicitly flips the world-state flag
`improv_world` on -- via the `/improv` action-box command (see
`handle_improv_command`).

Design notes live in ENHANCEMENTS_BACKLOG.md ("Improv world").
"""

from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

# World-state key (WorldStateRepository) holding "1" / "0".
STATE_KEY = "improv_world"

# Per-campaign ceiling on improvised locations, so a runaway model can't
# balloon the map. Improvised items are not separately capped -- they land in
# a single character's inventory and are self-limiting.
MAX_IMPROV_LOCATIONS = 12

# Directions we'll hang a new room off the current one, in preference order.
_DIR_PREFERENCE = (
    "north", "east", "south", "west",
    "northeast", "southeast", "northwest", "southwest",
    "up", "down", "inside", "outside",
)

# `/improv`, `/improv on`, `/improv off`, `/improv status`, `/improv on 1234`
_COMMAND_RE = re.compile(
    r"^\s*/improv(?:\s+(on|off|status|enable|disable))?(?:\s+(\d{3,8}))?\s*$",
    re.IGNORECASE,
)

_PROMPT = """You are a game engine helper. Read one paragraph of narration that \
was just shown to a player. Decide if it introduces a NEW place the player can \
now physically walk into, or a NEW portable object the player now holds -- \
something that does not exist in the game world yet.

Only report a location if the narration clearly opens a walkable space (a door \
swings open, a passage is revealed, "your room is the third on the left"). Do \
NOT report a place merely mentioned, remembered, or seen at a distance.
Only report an item if the narration clearly puts it in the player's hands or \
pack right now.

Existing places (do not re-create these): {places}

NARRATION:
{narration}

Reply with ONLY a JSON object, no prose:
{{"new_location": {{"name": "...", "location_type": "room|passage|building|wilderness", "description": "one or two grounded sentences", "exit_label": "north|east|a wooden door|..."}} OR null,
 "new_items": [{{"name": "...", "description": "short"}}]}}
If nothing new: {{"new_location": null, "new_items": []}}"""

_MAX_NARRATION_CHARS = 2000


async def improv_enabled(world_engine, campaign_id: int) -> bool:
    """True if this campaign has the improv-world flag flipped on."""
    from app.world.improvisation import allows_improvisation
    if not await allows_improvisation(campaign_id):
        return False
    try:
        return (await world_engine.get_state(campaign_id, STATE_KEY)) == "1"
    except Exception as exc:  # pragma: no cover - degrade to strict
        logger.warning("improv_enabled check failed for campaign %s: %s", campaign_id, exc)
        return False


async def handle_improv_command(
    text: str, world_engine, campaign_id: int, campaigns_pin: str = "0000"
) -> str | None:
    """If `text` is the `/improv` command, apply it and return a notice string
    for the player. Return None if it isn't the command at all.

    PIN gate: when `campaigns_pin` is set to something other than the default
    "0000", flipping the flag ON requires that pin as a trailing argument
    (`/improv on 1234`). Turning it OFF and checking status never need a pin.
    """
    m = _COMMAND_RE.match(text or "")
    if not m:
        return None
    verb = (m.group(1) or "status").lower()
    supplied_pin = m.group(2)

    if verb in ("status",):
        on = await improv_enabled(world_engine, campaign_id)
        return (
            f"Improv world is {'ON' if on else 'OFF'}. "
            "Use `/improv on` to let the story conjure new rooms and items, "
            "`/improv off` to return to strict mode."
        )

    turn_on = verb in ("on", "enable")
    from app.world.improvisation import allows_improvisation
    if turn_on and not await allows_improvisation(campaign_id):
        return "This game was created to match the book, so improv world stays off."
    if turn_on and campaigns_pin and campaigns_pin != "0000" and supplied_pin != campaigns_pin:
        return "Improv world is PIN-gated on this server. Use `/improv on <pin>`."

    try:
        await world_engine.set_state(campaign_id, STATE_KEY, "1" if turn_on else "0")
    except Exception as exc:
        logger.warning("Could not set improv flag for campaign %s: %s", campaign_id, exc)
        return "Could not change the improv-world setting right now."

    if turn_on:
        return (
            "Improv world is now ON. When the narration opens a new room or "
            "hands you a new object, it will actually be added to the world. "
            "`/improv off` restores strict mode."
        )
    return "Improv world is now OFF. The story will stay within the imported map."


def _extract_json(raw: str) -> dict | None:
    if not raw:
        return None
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", raw).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _pick_direction(connections: dict) -> str:
    taken = {d.lower() for d in (connections or {})}
    for d in _DIR_PREFERENCE:
        if d not in taken:
            return d
    return "onward"


async def run_improv_pass(
    *,
    llm,
    world_engine,
    campaign_id: int,
    character_id: int,
    from_location_id: str,
    narration_text: str,
    existing_locations: list[dict],
    connections: dict,
    model: str | None = None,
) -> dict | None:
    """One LLM call over the just-narrated paragraph; materialise any new
    location / items it introduces. Returns a summary dict
    `{"location": name|None, "items": [names]}` when something was created,
    else None. Fails open (returns None) on any error -- never breaks a turn.
    """
    if not llm or not narration_text or not narration_text.strip():
        return None

    place_names = [str(l.get("name") or "") for l in existing_locations if l.get("name")]
    prompt = _PROMPT.format(
        places=", ".join(sorted(place_names)) or "(none)",
        narration=narration_text[:_MAX_NARRATION_CHARS],
    )
    try:
        raw = await llm.chat(
            [{"role": "user", "content": prompt}],
            model=model, temperature=0.0, timeout=30,
        )
    except Exception as exc:
        logger.warning("improv pass LLM call failed (campaign %s): %s", campaign_id, exc)
        return None

    data = _extract_json(raw)
    if not data:
        return None

    summary: dict = {"location": None, "items": []}
    existing_names_lc = {n.lower() for n in place_names}

    # ── New location ────────────────────────────────────────────────────
    loc = data.get("new_location")
    if isinstance(loc, dict) and str(loc.get("name") or "").strip():
        name = str(loc["name"]).strip()
        improv_count = sum(
            1 for l in existing_locations if (l.get("state") or {}).get("improvised")
        )
        if name.lower() in existing_names_lc:
            logger.info("improv: '%s' already exists, skipping", name)
        elif improv_count >= MAX_IMPROV_LOCATIONS:
            logger.info("improv: location cap (%d) reached for campaign %s",
                        MAX_IMPROV_LOCATIONS, campaign_id)
        else:
            direction = _pick_direction(connections)
            try:
                created = await world_engine.improvise_location(
                    campaign_id=campaign_id,
                    character_id=character_id,
                    from_location_id=from_location_id,
                    direction=direction,
                    name=name,
                    location_type=str(loc.get("location_type") or "room"),
                    description=str(loc.get("description") or name),
                    move_character=False,
                )
                if created:
                    summary["location"] = name
            except Exception as exc:
                logger.warning("improv: could not create location '%s': %s", name, exc)

    # ── New items ──────────────────────────────────────────────────────
    items = data.get("new_items")
    if isinstance(items, list) and items:
        try:
            from app.db.database import get_db
            from app.db.repositories.character import ItemRepository
            from app.models.character import ItemCreate
            async with get_db() as db:
                repo = ItemRepository(db)
                owned = {i.name.lower() for i in await repo.list_for_owner("player", character_id)}
                for it in items[:3]:
                    if not isinstance(it, dict):
                        continue
                    iname = str(it.get("name") or "").strip()
                    if not iname or iname.lower() in owned:
                        continue
                    await repo.create(ItemCreate(
                        campaign_id=campaign_id,
                        name=iname,
                        description=str(it.get("description") or ""),
                        properties={"improvised": True},
                        owner_type="player",
                        owner_id=character_id,
                    ))
                    owned.add(iname.lower())
                    summary["items"].append(iname)
        except Exception as exc:
            logger.warning("improv: could not create items %s: %s", items, exc)

    if summary["location"] or summary["items"]:
        logger.info("improv pass materialised %s for campaign %s", summary, campaign_id)
        return summary
    return None


def notice_for(summary: dict) -> str:
    """Player-facing sentence describing what the improv pass just added."""
    bits = []
    if summary.get("location"):
        bits.append(f"a new way to “{summary['location']}”")
    if summary.get("items"):
        names = ", ".join(summary["items"])
        bits.append(f"{names} (now in your pack)")
    return "✨ The story takes shape: " + " and ".join(bits) + "."
