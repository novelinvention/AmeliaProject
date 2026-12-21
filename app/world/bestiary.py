"""Bestiary — SRD creature stat blocks loaded from data/bestiary.yaml.

Provides lookup by creature ref and a factory that turns bestiary entries
into combat-ready Combatant objects for location encounters. All deterministic —
no LLM involvement.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_BESTIARY_PATH = Path("data/bestiary.yaml")

_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] | None = None


def _normalize_ref(ref: str) -> str:
    return ref.strip().lower().replace(" ", "_").replace("-", "_")


def _merged(extra: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The SRD bestiary with a campaign-specific overlay layered on top --
    campaign entries win. `extra` is a campaign's own `bestiary:` block
    (see get_campaign_bestiary); None or {} gives the plain SRD file."""
    base = load_bestiary()
    if not extra:
        return base
    return {**base, **{_normalize_ref(k): v for k, v in extra.items()}}


async def get_campaign_bestiary(db, campaign_id: int) -> dict[str, dict[str, Any]]:
    """Campaign-specific creature stat blocks from campaigns.settings.bestiary
    (the loader stores campaign.yaml's top-level `bestiary:` there). Refs
    here overlay data/bestiary.yaml for that campaign only, so a distributed
    campaign carries every creature its encounters reference. {} when the
    campaign defines none -- callers then behave exactly as before."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return {}
    try:
        settings = json.loads(row["settings"] or "{}")
    except (TypeError, ValueError):
        return {}
    b = settings.get("bestiary")
    return {_normalize_ref(k): v for k, v in b.items()} if isinstance(b, dict) else {}


def load_bestiary(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and cache the bestiary. Returns {} if the file is missing."""
    global _cache
    with _lock:
        if _cache is not None and path is None:
            return _cache
        p = path or _BESTIARY_PATH
        if not p.exists():
            logger.warning("Bestiary file not found: %s", p)
            return {}
        with open(p, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if path is None:
            _cache = data
        logger.info("Bestiary loaded: %d creatures", len(data))
        return data


def get_monster(ref: str, extra: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Look up a creature by ref. Tolerant of spacing/case differences.

    `extra` is an optional campaign bestiary overlay (get_campaign_bestiary);
    its refs win over the SRD file."""
    bestiary = _merged(extra)
    key = _normalize_ref(ref)
    if key in bestiary:
        return bestiary[key]
    # Fuzzy: singular/plural and name-field matches
    if key.endswith("s") and key[:-1] in bestiary:
        return bestiary[key[:-1]]
    for k, m in bestiary.items():
        if _normalize_ref(m.get("name", "")) == key:
            return m
    return None


def list_refs() -> list[str]:
    return sorted(load_bestiary().keys())


def resolve_creature_name(name: str, extra: dict[str, Any] | None = None) -> str | None:
    """Best-effort match of a free-text creature name to a bestiary ref.

    'giant ice frog' → 'giant_frog' (substring containment both ways).
    Used by the importer and encounter loader. `extra` is an optional
    campaign bestiary overlay whose refs are matched too.
    """
    bestiary = _merged(extra)
    key = _normalize_ref(name)
    if get_monster(key, extra):
        return key if key in bestiary else _normalize_ref(get_monster(key, extra)["name"])

    def _singular(w: str) -> str:
        # "wolves" -> "wolf" (also covers dwarves/elves/thieves/halves/etc.)
        # -- the plain trailing-"s" strip below turns this into "wolve",
        # which then never matches the bestiary's "wolf" ref at all.
        if len(w) > 4 and w.endswith("ves"):
            return w[:-3] + "f"
        # "frogs" -> "frog", but not "boss" -> "bos"
        return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

    # Word-overlap match with singularization so plurals resolve correctly
    words = {_singular(w) for w in key.split("_")}
    best_ref, best_score = None, 0
    for ref in bestiary:
        ref_words = {_singular(w) for w in ref.split("_")}
        score = len(words & ref_words)
        if score > best_score and score >= max(1, len(ref_words) - 1):
            best_ref, best_score = ref, score
    return best_ref


def make_combatant(
    ref: str,
    index: int = 1,
    display_name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> "Any | None":
    """Build a Combatant from a bestiary entry.

    db_id is 0 here — CombatManager.start_from_bestiary immediately gives
    this combatant a real npcs-table row and overwrites db_id once combat
    actually starts, so each individual monster instance can be looted,
    remembered, and targeted after the fight instead of sharing identity 0.
    combatant_id is made unique with the ref and index. `extra` is the
    campaign bestiary overlay.
    """
    monster = get_monster(ref, extra)
    if not monster:
        # get_monster only does exact/singular/name-field matching; the
        # importer's own validation pass (_normalize_encounters) already
        # falls back to resolve_creature_name's fuzzy word-overlap match
        # for a ref it can't place directly, but that fallback was never
        # mirrored here at actual combat-start time -- so an LLM-extracted
        # ref the importer itself flagged as unresolved (e.g.
        # "wraith_hidden", kept as-is rather than dropped) silently
        # produced no combatant at all when the encounter actually fired,
        # even after a matching creature ("wraith") was added to the
        # bestiary. Confirmed live: a real encounter with two "bandit"
        # creatures (exact match) and one "wraith_hidden" (no exact match)
        # started combat with only the two bandits.
        resolved = resolve_creature_name(ref, extra)
        monster = get_monster(resolved, extra) if resolved else None
    if not monster:
        # Last-resort generic fallback (PHASES.md-style fix, mirrors
        # app/core/items.py's GENERIC_WEAPON_FALLBACK): this bestiary is
        # SRD/fantasy-only, so a modern or sci-fi campaign's own
        # LLM-authored refs -- "unknown_assailant", "gunman", "the_creature",
        # "gardening_robot" -- have no fantasy-named entry to fuzzy-match
        # against at all, not even approximately. Confirmed real, live,
        # across two campaigns: 12/29 refs in a modern-thriller campaign and 17/22 in
        # an example book fail to resolve this way. Silently returning None
        # here (the old behavior) is far worse than a generic stand-in --
        # when the encounter's `creatures:` entry is the one that's
        # supposed to be hostile and an unrelated `npc_participant` is
        # also present (a bystander/negotiator, not the threat), a
        # dropped creature combatant left that bystander as the ONLY
        # combatant, so the player ended up fighting the wrong,
        # non-hostile character instead (confirmed live: an example book's
        # chiba_street encounter fought Jorornis, a negotiator, while
        # "the creature" he was standing next to -- the actual intended
        # threat -- never joined combat at all). A generic humanoid
        # attacker (CR 1/8, borrowed from "bandit") is a far more honest
        # placeholder: display_name/spec["name"] still names it whatever
        # the encounter called it, so nothing about this is visible to the
        # player -- only the combat log's own ref lookup ever sees "bandit".
        monster = get_monster("bandit")
        if not monster:
            return None

    from app.combat.encounter import Combatant

    abilities = monster.get("abilities", {})
    primary = (monster.get("attacks") or [{}])[0]
    name = display_name or monster.get("name", ref)
    if index > 1 or display_name is None:
        # Number duplicates so narration can tell them apart: "Bandit 2"
        name = f"{name} {index}" if index > 1 else name

    from app.core.rules import parse_currency

    return Combatant(
        combatant_id=f"monster_{_normalize_ref(ref)}_{index}",
        combatant_type="npc",
        db_id=0,
        name=name,
        hp=int(monster.get("hp", 10)),
        max_hp=int(monster.get("hp", 10)),
        temp_hp=0,
        ac=int(monster.get("ac", 10)),
        initiative=0,
        dex_score=int(abilities.get("dex", 10)),
        str_score=int(abilities.get("str", 10)),
        attack_bonus=int(primary.get("attack_bonus", 2)),
        damage_dice=str(primary.get("damage_dice") or "1d4"),
        damage_type=primary.get("damage_type") or None,
        cr=str(monster.get("cr", "0")),
        pending_loot=list(monster.get("loot", []) or []),
        pending_currency=parse_currency(monster.get("currency")),
    )


import re as _re

_HOSTILE_BEHAVIOR_RE = _re.compile(
    r"\b(attack|attacks|attacking|lunge|lunges|charge|charges|ambush|assault|"
    r"assaults|strike|strikes|fight|fights|fighting|combat|brawl|draw(?:s)? (?:a |their )?"
    r"(?:blade|weapon|knife|sword)|threaten|threatens|menac|hostil|confront|confronts|"
    r"corner|corners|block(?:s)? (?:the |your )?(?:path|way)|swing|swings|claw|claws|"
    r"talon|fangs|snarl|snarls|pounce)\b",
    _re.IGNORECASE,
)


def encounter_is_hostile(encounter: dict[str, Any]) -> bool:
    """True when an `encounters:` entry is a fight the player is walking
    into -- anonymous combatant creatures present, or the encounter's own
    authored prose describes violence / a threat. A purely social
    encounter (a briefing, an audience) has neither and returns False, so
    its `npc_participant` is never mis-flagged hostile in the room panel.
    """
    if encounter.get("creatures"):
        return True
    text = " ".join(
        str(encounter.get(k) or "")
        for k in ("behavior", "canon_note", "situation")
    ) + " " + str((encounter.get("alt_approach") or {}).get("failure") or "")
    return bool(_HOSTILE_BEHAVIOR_RE.search(text))


def pending_hostile_participant_names(state: dict[str, Any]) -> set[str]:
    """Lower-cased names of every roster NPC standing as the antagonist of
    an unresolved, hostile `on_enter` encounter in a location's `state` --
    for flagging them hostile in the 'who's here' panel the same way the
    encounter's anonymous creatures already are."""
    out: set[str] = set()
    for enc in state.get("encounters") or []:
        if enc.get("trigger", "on_enter") != "on_enter" or enc.get("resolved"):
            continue
        name = str(enc.get("npc_participant") or "").strip()
        if name and encounter_is_hostile(enc):
            out.add(name.lower())
    return out


def make_encounter_combatants(
    encounter: dict[str, Any], extra: dict[str, Any] | None = None
) -> list["Any"]:
    """Instantiate all creatures for an `encounters:` block entry.

    encounter format:
      {trigger: on_enter, creatures: [{ref: giant_frog, count: 2, name: "giant ice frog"}], ...}
    `extra` is the campaign bestiary overlay (get_campaign_bestiary).
    """
    combatants = []
    for spec in encounter.get("creatures", []):
        ref = spec.get("ref", "")
        count = int(spec.get("count", 1) or 1)
        display = spec.get("name")  # optional reskin name, e.g. "giant ice frog"
        for i in range(1, count + 1):
            c = make_combatant(ref, index=i, display_name=display, extra=extra)
            if c:
                combatants.append(c)
            else:
                logger.warning("Encounter creature ref not in bestiary: %r", ref)
    return combatants


def monster_context_line(ref: str, extra: dict[str, Any] | None = None) -> str:
    """One-line stat summary for narrator context. Same fuzzy fallback as
    make_combatant, for the same reason -- an LLM-extracted ref like
    "wraith_hidden" won't exact-match a bestiary key "wraith" directly.
    `extra` is the campaign bestiary overlay."""
    m = get_monster(ref, extra)
    if not m:
        resolved = resolve_creature_name(ref, extra)
        m = get_monster(resolved, extra) if resolved else None
    if not m:
        return ""
    atk = (m.get("attacks") or [{}])[0]
    traits = f"  Traits: {m['traits']}" if m.get("traits") else ""
    return (
        f"{m['name']} — AC {m['ac']}, HP {m['hp']}, CR {m['cr']}, "
        f"{atk.get('name', 'attack')} {atk.get('attack_bonus', 0):+d} "
        f"({atk.get('damage_dice', '1d4')} {atk.get('damage_type', '')}).{traits}"
    )
