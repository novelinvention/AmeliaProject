"""Physical barrier between locations -- a portcullis, a barred gate, a
stuck stone door. Deterministic: the move endpoint refuses to cross an
uncleared barrier, and a "force it" action rolls a single Strength check
(a natural 20 always succeeds; the party can also pool Strength scores, or
a `knock` spell / a named item bypasses it). Once opened it stays open.

Authored on a location's `state.entry_barrier`:

    state:
      entry_barrier:
        name: "the great double portcullis"
        blocked_prose: "Two grids of three-inch iron bars, a hand apart..."
        opened_prose: "The bars grind upward and lock..."
        check: {ability: STR, dc: 22}
        combined_str: 30            # pooled Strength SCORES that auto-succeed
        bypass_spells: [knock]
        bypass_items: []            # e.g. ["iron gate key"]
        bypass_powers: []           # ability ids from the campaign's `powers:` block (app/world/powers.py)
        no_force: false             # true = brute force cannot open it; only a bypass can (a gap, a sealed hatch)

Everything but `name` is optional (dc defaults to 22, ability to STR). A barrier with `bypass_powers` and `no_force` is a
"requires a power" traversal: the player uses the named power while standing next to it and it opens for good.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.core.dice import parse_roll, ability_modifier
from app.db.database import get_db
from app.db.repositories.character import CharacterRepository
from app.world.world_engine import is_quoted_speech

logger = logging.getLogger(__name__)

_FAILS_KEY = "barrier_fails"       # world_state: JSON {location_id: failed force attempts}
PITY_AFTER = 6                      # after this many failed tries the party gets it open together
_OPEN_KEY = "barriers_open"        # world_state: JSON list of location ids

_FORCE_VERB = re.compile(
    r"\b(force|forces|forced|forcing|pry|pries|pried|prying|prise|prises|"
    r"heave|heaves|heaved|heaving|lift|lifts|lifted|lifting|raise|raises|raised|"
    r"raising|wrench|wrenches|wrenched|hoist|hoists|hoisted|shoulder|shoulders|"
    r"shove|shoves|shoved|push|pushes|pushed|pushing|strain|strains|strained|"
    r"haul|hauls|hauled|bend|bends|bent|break|breaks|broke|breaking|budge|budges|"
    r"open|opens|opened|opening|move|moves|moved|moving|shift|shifts|shifted|"
    r"pull|pulls|pulled|pulling|drag|drags|dragged|smash|smashes|smashed|bash|bashes|bashed|"
    r"ram|rams|rammed|kick|kicks|kicked|hit|hits|batter|batters|barge|barges|slam|slams|"
    r"crack|cracks|punch|punches|swing at|chop|chops)\b",
    re.IGNORECASE,
)
_BARRIER_NOUN = re.compile(
    r"\b(portcullis|portcullises|gate|gates|grate|grating|bars|grille|grill|"
    r"grid|door|doors|barrier|obstacle|slab|way|passage|wall|walls|boulder|rock|stone)\b",
    re.IGNORECASE,
)


def is_force_intent(player_action: str) -> bool:
    """True if the action reads as trying to physically force a barrier."""
    a = player_action or ""
    if is_quoted_speech(a):
        return False
    if not _FORCE_VERB.search(a):
        return False
    return bool(_BARRIER_NOUN.search(a) or "through" in a.lower())


def _barrier_of(loc: dict[str, Any] | None) -> dict[str, Any] | None:
    b = ((loc or {}).get("state") or {}).get("entry_barrier")
    return b if isinstance(b, dict) and b.get("name") else None


async def _open_set(db, campaign_id: int) -> set[str]:
    from app.db.repositories.world import WorldStateRepository
    raw = await WorldStateRepository(db).get(campaign_id, _OPEN_KEY)
    try:
        return {str(x) for x in json.loads(raw)} if raw else set()
    except (TypeError, ValueError):
        return set()


async def _mark_open(db, campaign_id: int, location_id: str) -> None:
    from app.db.repositories.world import WorldStateRepository
    have = await _open_set(db, campaign_id)
    if location_id in have:
        return
    have.add(location_id)
    await WorldStateRepository(db).set(campaign_id, _OPEN_KEY, json.dumps(sorted(have)))


async def blocking_barrier(
    db, campaign_id: int, dest_location: dict[str, Any] | None,
    character: Any | None = None, from_location: str | None = None,
) -> dict[str, Any] | None:
    """The barrier that should STOP a move into `dest_location`, or None.

    None when there is no barrier, when it has already been opened, when
    `character` is carrying one of its `bypass_items` (which also opens it
    for good), or when the barrier lists `blocks_from` and the move is not
    coming from one of those origins -- a portcullis at a location's mouth
    guards the way IN, not every internal doorway or the way back out."""
    barrier = _barrier_of(dest_location)
    if not barrier:
        return None
    dest_id = dest_location.get("location_id") or dest_location.get("id")
    if dest_id in await _open_set(db, campaign_id):
        return None
    only_from = {str(x) for x in barrier.get("blocks_from") or []}
    if only_from and from_location is not None and from_location not in only_from:
        return None
    want_items = {str(i).strip().lower() for i in barrier.get("bypass_items") or [] if str(i).strip()}
    if want_items and character is not None:
        from app.db.repositories.character import ItemRepository
        held = {
            (getattr(i, "name", "") or "").strip().lower()
            for i in await ItemRepository(db).list_for_owner("player", character.id)
        }
        if held & want_items:
            await _mark_open(db, campaign_id, dest_id)
            return None
    return {**barrier, "location_id": dest_id}


def refusal_message(barrier: dict[str, Any], char_name: str) -> str:
    name = barrier.get("name", "the way")
    return (
        f"{char_name} cannot simply walk past {name}. "
        + ("It will not yield to force; the suit may have a way, or there may be another route."
           if barrier.get("no_force") else
           "Try to force it open, cast a spell that could shift it, or find another way.")
    )


async def resolve_force(
    campaign_id: int, character: Any, player_action: str,
) -> dict[str, Any] | None:
    """Resolve a 'force the barrier' action against a barrier on a location
    adjacent to the character. Returns a result dict (with a `dice` payload
    for the roll callout) or None if there is no adjacent barrier to force.
    """
    from app.world.world_engine import WorldEngine  # local: avoid import cycle
    engine = WorldEngine()
    async with get_db() as db:
        here = character.current_location
        conns = await engine.get_connections(campaign_id, here)
        open_now = await _open_set(db, campaign_id)
        targets: list[dict[str, Any]] = []
        for dest_id in dict.fromkeys(conns.values()):
            loc = await engine.get_location(campaign_id, dest_id)
            b = _barrier_of(loc)
            if not b or dest_id in open_now:
                continue
            only_from = {str(x) for x in b.get("blocks_from") or []}
            if only_from and here not in only_from:
                continue          # this barrier doesn't block the way we're going
            targets.append({**b, "location_id": dest_id})
        if not targets:
            return None
        if all(t.get("no_force") for t in targets):
            # nothing here yields to force: say so, so the narrator cannot invent a success
            t = targets[0]
            hint = ("The suit may have a way." if t.get("bypass_powers") else "Brute force will not do it.")
            return {"name": t.get("name", "the way"), "success": False, "opened": False,
                    "location_id": t["location_id"], "opened_prose": "", "blocked_prose": t.get("blocked_prose", ""),
                    "text": f"{str(t.get('name', 'The way'))[:1].upper()}{str(t.get('name', 'the way'))[1:]} will not "
                            f"yield to force. {hint}", "dice": None}
        targets = [t for t in targets if not t.get("no_force")] or targets
        # If more than one, pick the one the action names; else the first.
        barrier = targets[0]
        low = (player_action or "").lower()
        for t in targets:
            noun = re.sub(r"^(the|a|an)\s+", "", str(t.get("name", "")).lower())
            if noun and noun.split()[-1] in low:
                barrier = t
                break

        check = barrier.get("check") or {}
        ability = str(check.get("ability") or "STR").upper()
        dc = int(check.get("dc") or 22)
        combined_needed = int(barrier.get("combined_str") or 0)

        # Everyone conscious at this location can pool their Strength.
        from app.db.repositories.character import CharacterRepository
        here = [
            c for c in await CharacterRepository(db).list_for_campaign(campaign_id)
            if c.current_location == character.current_location and c.hp > 0
        ]
        pooled = sum(_get_score(c, ability) for c in here) or _get_score(character, ability)

        mod = ability_modifier(_get_score(character, ability))
        # the suit's help (a pending check bonus from a power the player just used): app/world/powers.py
        from app.world import powers as _powers
        _help = await _powers.check_help(db, campaign_id, ability)
        mod += int(_help["bonus"])
        roll = parse_roll("1d20")
        d20 = roll.dice_groups[0][0]
        total = d20 + mod
        nat20 = d20 == 20
        by_pool = combined_needed and len(here) > 1 and pooled >= combined_needed
        success = nat20 or total >= dc or bool(by_pool)

        # Safety valve: a player must never be stuck at a wall because of bad dice. Every failed try is
        # counted; the sixth one succeeds with everyone's help (self-improve rule: a give-up is a failure).
        from app.db.repositories.world import WorldStateRepository
        _ws = WorldStateRepository(db)
        try:
            _fails = json.loads(await _ws.get(campaign_id, _FAILS_KEY) or "{}")
        except (TypeError, ValueError):
            _fails = {}
        lid = barrier["location_id"]
        by_pity = False
        if not success:
            _fails[lid] = int(_fails.get(lid, 0)) + 1
            if _fails[lid] > PITY_AFTER - 1:
                success = by_pity = True
            await _ws.set(campaign_id, _FAILS_KEY, json.dumps(_fails))

        if success:
            await _mark_open(db, campaign_id, barrier["location_id"])

    name = barrier.get("name", "the barrier")
    if by_pity:
        summary = (f"You have tried again and again, and now everyone pushes together. "
                   f"{name[:1].upper()}{name[1:]} gives way at last.")
        detail_dc = "everyone together"
        check_label = f"{_ABIL_FULL.get(ability, ability)} check"
    elif by_pool and not (nat20 or total >= dc):
        summary = (f"Working together, the party's combined {_ABIL_FULL.get(ability, ability)} "
                   f"({pooled}) is enough to shift {name}.")
        detail_dc = f"combined {ability} {pooled} vs {combined_needed}"
        check_label = f"combined {_ABIL_FULL.get(ability, ability)}"
    else:
        verb = "succeeded" if success else "failed"
        extra = " — a natural 20!" if (nat20 and success) else ""
        summary = (f"Your {_ABIL_FULL.get(ability, ability)} check to force {name} {verb}{extra} "
                   f"— you rolled {total} (d20 {d20}, {mod:+d}) vs DC {dc}.")
        detail_dc = f"vs DC {dc}"
        check_label = f"{_ABIL_FULL.get(ability, ability)} check"

    return {
        "name": name,
        "success": success,
        "opened": success,
        "location_id": barrier["location_id"],
        "opened_prose": barrier.get("opened_prose", ""),
        "blocked_prose": barrier.get("blocked_prose", ""),
        # authoritative narration line
        "text": summary + ("" if success else " It does not give yet. You can try again, as many times as you like."),
        # the roll callout payload (same shape as narrator._execute_roll)
        "dice": {
            "check": check_label,
            "roll_type": "ability_check",
            "ability": ability,
            "skill": "",
            "d20": d20,
            "modifier": mod,
            "total": total,
            "dc": dc,
            "outcome": "success" if success else "failure",
            "damage": None,
            "summary": summary,
        },
    }


_ABIL_FULL = {
    "STR": "Strength", "DEX": "Dexterity", "CON": "Constitution",
    "INT": "Intelligence", "WIS": "Wisdom", "CHA": "Charisma",
}
_SCORE_ATTR = {
    "STR": ("strength", "str_score", "STR"),
    "DEX": ("dexterity", "dex_score", "DEX"),
    "CON": ("constitution", "con_score", "CON"),
    "INT": ("intelligence", "int_score", "INT"),
    "WIS": ("wisdom", "wis_score", "WIS"),
    "CHA": ("charisma", "cha_score", "CHA"),
}


def _get_score(character: Any, ability: str) -> int:
    for attr in _SCORE_ATTR.get(ability.upper(), ()):
        v = getattr(character, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    return 10


async def clear_barrier_for_spell(
    campaign_id: int, character: Any, spell_name: str,
) -> dict[str, Any] | None:
    """A spell (knock, etc.) cast while adjacent to a barrier that lists it
    in `bypass_spells` opens it. Returns the opened barrier or None."""
    from app.world.world_engine import WorldEngine
    engine = WorldEngine()
    sp = (spell_name or "").strip().lower()
    if not sp:
        return None
    async with get_db() as db:
        conns = await engine.get_connections(campaign_id, character.current_location)
        for dest_id in dict.fromkeys(conns.values()):
            loc = await engine.get_location(campaign_id, dest_id)
            b = _barrier_of(loc)
            if not b or dest_id in await _open_set(db, campaign_id):
                continue
            spells = {str(s).strip().lower() for s in b.get("bypass_spells") or []}
            if sp in spells:
                await _mark_open(db, campaign_id, dest_id)
                return {**b, "location_id": dest_id}
    return None


async def clear_barrier_for_power(
    campaign_id: int, character: Any, power_id: str,
) -> dict[str, Any] | None:
    """A suit power (app/world/powers.py) used while adjacent to a barrier that lists its ability id in `bypass_powers`
    opens it for good. Returns the opened barrier or None."""
    from app.world.world_engine import WorldEngine
    engine = WorldEngine()
    pid = (power_id or "").strip().lower()
    if not pid or character is None:
        return None
    async with get_db() as db:
        conns = await engine.get_connections(campaign_id, character.current_location)
        opened = await _open_set(db, campaign_id)
        for dest_id in dict.fromkeys(conns.values()):
            loc = await engine.get_location(campaign_id, dest_id)
            b = _barrier_of(loc)
            if not b or dest_id in opened:
                continue
            only_from = {str(x) for x in b.get("blocks_from") or []}
            if only_from and character.current_location not in only_from:
                continue
            if pid in {str(x).strip().lower() for x in b.get("bypass_powers") or []}:
                await _mark_open(db, campaign_id, dest_id)
                return {**b, "location_id": dest_id}
    return None


async def try_idea(campaign_id: int, character: Any, player_action: str) -> dict[str, Any] | None:
    """A clever plan (app/world/ideas.py) that matches an `ideas` entry of an adjacent barrier opens it for good,
    no roll. Returns {"name", "insight", "text"} or None."""
    from app.world.ideas import match_idea
    from app.world.world_engine import WorldEngine
    if character is None:
        return None
    engine = WorldEngine()
    async with get_db() as db:
        conns = await engine.get_connections(campaign_id, character.current_location)
        opened = await _open_set(db, campaign_id)
        for dest_id in dict.fromkeys(conns.values()):
            b = _barrier_of(await engine.get_location(campaign_id, dest_id))
            if not b or dest_id in opened:
                continue
            only_from = {str(x) for x in b.get("blocks_from") or []}
            if only_from and character.current_location not in only_from:
                continue
            idea = match_idea(b.get("ideas"), player_action)
            if idea:
                await _mark_open(db, campaign_id, dest_id)
                prose = str(idea.get("opened_prose") or b.get("opened_prose") or "").strip()
                return {"name": b.get("name", "the way"), "insight": idea["insight"],
                        "text": (f"The player's plan works on {b.get('name', 'the way')}, with no roll: "
                                 f"{idea['insight']} It is open now. {prose}").strip()}
    return None
