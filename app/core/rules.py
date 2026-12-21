"""D&D 5e rules engine — fully deterministic, no LLM involvement.

Handles: ability checks, saving throws, attack rolls, damage, conditions,
initiative, death saves, and HP management.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Any

from app.core.dice import (
    roll_dice,
    parse_roll,
    ability_modifier,
    ability_check,
    RollResult,
)


_CURRENCY_KEYS = ("cp", "sp", "ep", "gp", "pp")


def parse_currency(raw: Any) -> dict[str, int]:
    """Accepts either an explicit denomination dict (`{gp: 15, sp: 5}`,
    authored NPCs) or a dice-notation string (`"2d6"`, interpreted as gp --
    used for randomized bestiary loot); returns a full 5-denomination dict."""
    base = {k: 0 for k in _CURRENCY_KEYS}
    if not raw:
        return base
    if isinstance(raw, str):
        try:
            base["gp"] = parse_roll(raw).total
        except ValueError:
            pass
        return base
    if isinstance(raw, dict):
        for key in _CURRENCY_KEYS:
            if key in raw:
                base[key] = int(raw[key])
    return base


_CURRENCY_TO_CP = {"cp": 1, "sp": 10, "ep": 50, "gp": 100, "pp": 1000}


def currency_to_cp(currency: dict[str, int]) -> int:
    """Total value of a denomination dict in copper pieces (standard 5e
    conversion rates), used to convert a dead NPC's currency into a single
    lootable "coin purse" item."""
    return sum(currency.get(k, 0) * v for k, v in _CURRENCY_TO_CP.items())


def cp_to_currency(cp: int) -> dict[str, int]:
    """Inverse of currency_to_cp: a copper total broken into a clean
    denomination dict (pp, then gp, then ep, then sp, then cp), greedy
    highest-first. Used when a picked-up coin purse item is opened into
    the character's actual spendable currency balance."""
    remaining = max(0, cp)
    result = {k: 0 for k in _CURRENCY_KEYS}
    for key in ("pp", "gp", "ep", "sp", "cp"):
        rate = _CURRENCY_TO_CP[key]
        result[key] = remaining // rate
        remaining -= result[key] * rate
    return result


def loot_cp_for_hp(max_hp: int, rng: random.Random | None = None) -> int:
    """Copper-piece value of a defeated NPC/monster's dropped coin purse,
    scaled by how tough the fight was (their max HP) with a randomized
    bonus on top of that base. Deliberately independent of whatever
    currency the bestiary/campaign happened to author for this creature --
    many entries have none at all (e.g. the SRD thug stat block), which
    previously meant no gold ever dropped no matter how dangerous the kill
    was, while a weaker creature with an authored "2d6 gp" still paid out.
    Always at least 1 gp: a dropped coin purse should never be empty."""
    r = rng or random
    base_gp = max(1, max_hp // 3)
    bonus_gp = r.randint(0, base_gp)
    return (base_gp + bonus_gp) * _CURRENCY_TO_CP["gp"]


# ---------------------------------------------------------------------------
# Proficiency bonus by level (SRD 5e table)
# ---------------------------------------------------------------------------
def proficiency_bonus(level: int) -> int:
    return max(2, (level - 1) // 4 + 2)


# ---------------------------------------------------------------------------
# Extra Attack (SRD 5e) -- classes that get a second attack on their own
# "attack" action starting at level 5. The Fighter's further progression
# (3 attacks at 11, 4 at 20) IS modelled -- it matters for a high-level
# story-mode protagonist stand-in (level_from_npc_hp routinely lands a
# canonically-powerful hero at 11+), where capping them at 2 was a
# noticeable chunk of missing damage in playtest. Every other Extra-Attack
# class stays at the shared level-5 baseline of 2 (their own scaling comes
# from ki/rage/spell features this engine doesn't model).
# ---------------------------------------------------------------------------
_EXTRA_ATTACK_CLASSES = {"fighter", "barbarian", "paladin", "ranger", "monk"}
# Fighter and its non-fantasy reskins (app/core/genre_catalog.py's
# position-0 archetype) -- the only classes whose Extra Attack keeps
# scaling past level 5 in SRD.
_FIGHTER_LIKE = {"fighter", "trooper", "operative", "survivor"}


def attacks_per_turn(character_class: str, level: int) -> int:
    cls = character_class.lower()
    if cls in _FIGHTER_LIKE:
        if level >= 20:
            return 4
        if level >= 11:
            return 3
        if level >= 5:
            return 2
        return 1
    if cls in _EXTRA_ATTACK_CLASSES and level >= 5:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Skill → ability mapping (SRD 5e)
# ---------------------------------------------------------------------------
SKILL_ABILITIES: dict[str, str] = {
    "acrobatics": "DEX",
    "animal_handling": "WIS",
    "arcana": "INT",
    "athletics": "STR",
    "deception": "CHA",
    "history": "INT",
    "insight": "WIS",
    "intimidation": "CHA",
    "investigation": "INT",
    "medicine": "WIS",
    "nature": "INT",
    "perception": "WIS",
    "performance": "CHA",
    "persuasion": "CHA",
    "religion": "INT",
    "sleight_of_hand": "DEX",
    "stealth": "DEX",
    "survival": "WIS",
}

CONDITIONS = frozenset({
    "blinded", "charmed", "deafened", "exhaustion",
    "frightened", "grappled", "incapacitated", "invisible",
    "paralyzed", "petrified", "poisoned", "prone",
    "restrained", "stunned", "unconscious",
})

HIT_DICE: dict[str, str] = {
    "barbarian": "1d12",
    "fighter": "1d10",
    "paladin": "1d10",
    "ranger": "1d10",
    "bard": "1d8",
    "cleric": "1d8",
    "druid": "1d8",
    "monk": "1d8",
    "rogue": "1d8",
    "warlock": "1d8",
    "sorcerer": "1d6",
    "wizard": "1d6",
    "artificer": "1d8",
    # Non-fantasy genre classes (app/core/genre_catalog.py) -- each is a
    # reskin of one of the fantasy non-caster archetypes above, matched to
    # the same hit die rather than falling back to this function's own
    # generic "1d8" default for an unrecognised class.
    "trooper": "1d10", "operative": "1d10", "survivor": "1d10",       # Fighter-equivalent
    "infiltrator": "1d8", "saboteur": "1d8", "investigator": "1d8",   # Rogue-equivalent
    "berserker": "1d12", "enforcer": "1d12", "brawler": "1d12",       # Barbarian-equivalent
    "adept": "1d8", "specialist": "1d8", "ascetic": "1d8",            # Monk-equivalent
    "engineer": "1d8", "tech expert": "1d8", "tinkerer": "1d8",       # Artificer-equivalent
}


# ---------------------------------------------------------------------------
# Attack roll
# ---------------------------------------------------------------------------
@dataclass
class AttackResult:
    attack_roll: int
    d20: int
    attack_modifier: int
    target_ac: int
    hit: bool
    critical: bool
    fumble: bool
    damage_roll: RollResult | None
    damage_total: int


def make_attack(
    attack_mod: int,
    target_ac: int,
    damage_dice: str,
    advantage: bool = False,
    disadvantage: bool = False,
    critical_threshold: int = 20,
    rng: random.Random | None = None,
) -> AttackResult:
    """Resolve a single attack including damage on a hit."""
    r = rng or random

    if advantage and not disadvantage:
        rolls = roll_dice(20, 2, r)
        d20 = max(rolls)
    elif disadvantage and not advantage:
        rolls = roll_dice(20, 2, r)
        d20 = min(rolls)
    else:
        d20 = roll_dice(20, 1, r)[0]

    critical = d20 >= critical_threshold
    fumble = d20 == 1
    attack_total = d20 + attack_mod
    hit = not fumble and (critical or attack_total >= target_ac)

    damage: RollResult | None = None
    damage_total = 0
    if hit:
        damage = parse_roll(damage_dice, r)
        if critical:
            # Double damage dice on critical (SRD 5e)
            extra = parse_roll(damage_dice, r)
            damage.dice_groups.extend(extra.dice_groups)
            damage.natural += extra.natural
            damage.total = damage.natural + damage.modifier
        damage_total = damage.total

    return AttackResult(
        attack_roll=attack_total,
        d20=d20,
        attack_modifier=attack_mod,
        target_ac=target_ac,
        hit=hit,
        critical=critical,
        fumble=fumble,
        damage_roll=damage,
        damage_total=damage_total,
    )


# ---------------------------------------------------------------------------
# Saving throw
# ---------------------------------------------------------------------------
def saving_throw(
    score: int,
    dc: int,
    proficient: bool = False,
    prof_bonus: int = 2,
    advantage: bool = False,
    disadvantage: bool = False,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    return ability_check(score, dc, proficient, prof_bonus, advantage, disadvantage, rng)


# ---------------------------------------------------------------------------
# Initiative
# ---------------------------------------------------------------------------
def roll_initiative(dex_score: int, rng: random.Random | None = None) -> int:
    r = rng or random
    d20 = roll_dice(20, 1, r)[0]
    return d20 + ability_modifier(dex_score)


# ---------------------------------------------------------------------------
# Death saves
# ---------------------------------------------------------------------------
@dataclass
class DeathSaveResult:
    roll: int
    success: bool
    critical_success: bool
    critical_failure: bool
    total_successes: int
    total_failures: int
    stabilized: bool
    dead: bool


def death_save(
    current_successes: int,
    current_failures: int,
    rng: random.Random | None = None,
) -> DeathSaveResult:
    r = rng or random
    d20 = roll_dice(20, 1, r)[0]

    crit_success = d20 == 20
    crit_fail = d20 == 1

    if crit_success:
        new_successes = min(3, current_successes + 2)
        new_failures = current_failures
    elif crit_fail:
        new_failures = min(3, current_failures + 2)
        new_successes = current_successes
    elif d20 >= 10:
        new_successes = min(3, current_successes + 1)
        new_failures = current_failures
    else:
        new_failures = min(3, current_failures + 1)
        new_successes = current_successes

    return DeathSaveResult(
        roll=d20,
        success=d20 >= 10 or crit_success,
        critical_success=crit_success,
        critical_failure=crit_fail,
        total_successes=new_successes,
        total_failures=new_failures,
        stabilized=new_successes >= 3,
        dead=new_failures >= 3,
    )


# ---------------------------------------------------------------------------
# HP management
# ---------------------------------------------------------------------------
def apply_damage(current_hp: int, max_hp: int, damage: int, temp_hp: int = 0) -> dict[str, int]:
    remaining_temp = max(0, temp_hp - damage)
    overflow = max(0, damage - temp_hp)
    new_hp = max(0, current_hp - overflow)
    return {
        "hp": new_hp,
        "temp_hp": remaining_temp,
        "damage_dealt": damage,
        "unconscious": new_hp == 0,
        "instant_death": overflow >= max_hp and current_hp == 0,
    }


def apply_healing(current_hp: int, max_hp: int, amount: int) -> dict[str, int]:
    new_hp = min(max_hp, current_hp + amount)
    return {"hp": new_hp, "healed": new_hp - current_hp}


# ---------------------------------------------------------------------------
# Starting HP by class
# ---------------------------------------------------------------------------
def starting_hp(character_class: str, con_score: int) -> int:
    """Max hit die + CON modifier for level 1."""
    hit_die_str = HIT_DICE.get(character_class.lower(), "1d8")
    max_die = int(hit_die_str.split("d")[1])
    return max(1, max_die + ability_modifier(con_score))


# ---------------------------------------------------------------------------
# Spell slot table (SRD 5e, levels 1-20)
# ---------------------------------------------------------------------------
_SPELL_SLOTS: dict[int, list[int]] = {
    1:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    2:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    3:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    4:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    5:  [4, 3, 2, 0, 0, 0, 0, 0, 0],
    6:  [4, 3, 3, 0, 0, 0, 0, 0, 0],
    7:  [4, 3, 3, 1, 0, 0, 0, 0, 0],
    8:  [4, 3, 3, 2, 0, 0, 0, 0, 0],
    9:  [4, 3, 3, 3, 1, 0, 0, 0, 0],
    10: [4, 3, 3, 3, 2, 0, 0, 0, 0],
    11: [4, 3, 3, 3, 2, 1, 0, 0, 0],
    12: [4, 3, 3, 3, 2, 1, 0, 0, 0],
    13: [4, 3, 3, 3, 2, 1, 1, 0, 0],
    14: [4, 3, 3, 3, 2, 1, 1, 0, 0],
    15: [4, 3, 3, 3, 2, 1, 1, 1, 0],
    16: [4, 3, 3, 3, 2, 1, 1, 1, 0],
    17: [4, 3, 3, 3, 2, 1, 1, 1, 1],
    18: [4, 3, 3, 3, 3, 1, 1, 1, 1],
    19: [4, 3, 3, 3, 3, 2, 1, 1, 1],
    20: [4, 3, 3, 3, 3, 2, 2, 1, 1],
}


def spell_slots_for_level(level: int) -> list[int]:
    return _SPELL_SLOTS.get(max(1, min(level, 20)), [0] * 9)
