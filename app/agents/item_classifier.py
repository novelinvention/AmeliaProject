"""One-shot weapon classification for a name WEAPON_CATALOG doesn't know.

app/core/items.py's WEAPON_CATALOG only recognizes generic category names
("pistol", "rifle", "longsword") plus a short hand-maintained list of
common real-world brand/model names -- it can never be exhaustive across
every campaign (confirmed real: a player's "Glock 19" matched nothing at
all and silently mechanically played as a melee weapon with no ammo
requirement, see that file's own catalog comment). Rather than only ever
growing that list by hand, this asks the LLM ONCE, at item-creation time,
to classify a name the deterministic catalog missed -- matching this
project's "LLM only narrates/classifies, the actual game math stays
deterministic" rule (see app/core/loot.py's module docstring, and
app/agents/genre_classifier.py for the identical one-shot-then-cache
shape this mirrors).

The caller persists the result into that item's own `properties`, so this
never runs again for the same item -- unlike combat resolution, which
only ever reads whatever's already stored (app/core/items.py:
`item.properties or infer_item_properties(...)`), so a wrong or failed
classification here costs nothing beyond that one item falling back to
GENERIC_WEAPON_FALLBACK, exactly as before this existed.

Deliberately NOT wired into app/combat/manager.py's automatic loot-drop
item creation (every enemy defeat) -- that path is latency-sensitive and
runs without any narration happening around it, unlike the call sites
this IS wired into (starting equipment, a shop purchase), which already
tolerate LLM-call latency elsewhere in the same request.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.core.dice import parse_roll
from app.llm.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

_PROMPT = load_prompt("item_classifier.txt")

_VALID_DAMAGE_TYPES = {"bludgeoning", "piercing", "slashing", "ballistic", "energy"}
_VALID_AMMO_TYPES = {
    "arrows", "bolts", "sling_bullets", "revolver_rounds", "pistol_rounds",
    "smg_rounds", "rifle_rounds", "shotgun_shells", "energy_cell",
}


def _extract_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    return text[start:end + 1]


async def classify_unrecognized_weapon(
    name: str, genre: str = "fantasy", *, llm: Any = None,
) -> dict[str, Any] | None:
    """{damage_dice, damage_type, ranged, ammo_type, two_handed} for a
    weapon name the deterministic catalog doesn't recognize, or None on
    any classification failure (an unparseable response, an invalid
    field, or the call itself failing) -- the caller's existing
    GENERIC_WEAPON_FALLBACK-based inference is the safe fallback, exactly
    as if this function didn't exist. `llm` is an already-constructed
    client (OllamaClient); one is created from config if not given, so
    callers that already hold one (most agents) can skip a second
    instantiation.
    """
    try:
        if llm is None:
            from app.config import get_config
            from app.llm.client import OllamaClient
            llm = OllamaClient(get_config().ollama)

        prompt = _PROMPT.format(name=name, genre=genre)
        response = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0)
        parsed = json.loads(_extract_json(response))

        damage_dice = str(parsed.get("damage_dice", "")).strip()
        parse_roll(damage_dice)   # raises ValueError if unparseable

        damage_type = str(parsed.get("damage_type", "")).strip().lower()
        if damage_type not in _VALID_DAMAGE_TYPES:
            raise ValueError(f"invalid damage_type {damage_type!r}")

        ammo_type = parsed.get("ammo_type")
        ammo_type = str(ammo_type).strip().lower() if ammo_type else None
        if ammo_type and ammo_type not in _VALID_AMMO_TYPES:
            raise ValueError(f"invalid ammo_type {ammo_type!r}")

        props: dict[str, Any] = {
            "damage_dice": damage_dice,
            "damage_type": damage_type,
            "ranged": bool(parsed.get("ranged", False)),
        }
        if ammo_type:
            props["ammo_type"] = ammo_type
        if parsed.get("two_handed"):
            props["two_handed"] = True

        logger.info("Classified unrecognized weapon %r as %s", name, props)
        return props
    except Exception as exc:
        logger.warning("Weapon classification failed for %r (%s); "
                        "falling back to the generic weapon stat block", name, exc)
        return None
