"""Character advancement — XP thresholds, levelling, proficiency, hit die."""

from __future__ import annotations
from app.core.dice import ability_modifier

# XP required to REACH each level (index = level 1–20)
XP_THRESHOLDS: list[int] = [
    0,       # sentinel — index 0 unused
    0,       # level 1
    300,     # level 2
    900,     # level 3
    2700,    # level 4
    6500,    # level 5
    14000,   # level 6
    23000,   # level 7
    34000,   # level 8
    48000,   # level 9
    64000,   # level 10
    85000,   # level 11
    100000,  # level 12
    120000,  # level 13
    140000,  # level 14
    165000,  # level 15
    195000,  # level 16
    225000,  # level 17
    265000,  # level 18
    305000,  # level 19
    355000,  # level 20
]

HIT_DIE: dict[str, int] = {
    "Barbarian": 12,
    "Fighter": 10, "Paladin": 10, "Ranger": 10,
    "Artificer": 8, "Bard": 8, "Cleric": 8, "Druid": 8,
    "Monk": 8, "Rogue": 8, "Warlock": 8,
    "Sorcerer": 6, "Wizard": 6,
}


def level_for_xp(xp: int) -> int:
    """Return the character level (1–20) corresponding to the given XP total."""
    level = 1
    for i in range(2, 21):
        if xp >= XP_THRESHOLDS[i]:
            level = i
        else:
            break
    return level


def xp_to_next_level(xp: int) -> int:
    """XP threshold for the next level, or 0 if already at max level."""
    current = level_for_xp(xp)
    if current >= 20:
        return 0
    return XP_THRESHOLDS[current + 1]


def proficiency_for_level(level: int) -> int:
    return 2 + max(0, (level - 1) // 4)


def hp_gain_for_level(character_class: str, con_score: int) -> int:
    """Average HP gained per level (PHB: average die value + CON modifier)."""
    die = HIT_DIE.get(character_class, 8)
    return max(1, (die // 2 + 1) + ability_modifier(con_score))


def level_from_npc_hp(max_hp: int) -> int:
    """Rough starting level for a story-mode protagonist stand-in, derived
    from the source NPC's stat-block HP -- so a canonically powerful
    character (e.g. a monster-hunting hunter with 70 HP) doesn't start as
    fragile as a fresh level-1 adventurer just because the player hasn't
    picked a class yet. The player's eventual class/CON aren't known at
    suggestion time, so this assumes a generic d8 hit die and +2 CON
    modifier (most NPC imports don't carry a real CON score either); it's
    a floor to keep the narrative power level roughly honest, not a
    precise conversion.
    """
    if max_hp <= 0:
        return 1
    generic_start = 8 + 2               # d8 max + assumed +2 CON at level 1
    generic_gain = (8 // 2 + 1) + 2     # average d8 roll + assumed +2 CON per level
    level = 1 + round((max_hp - generic_start) / generic_gain)
    return max(1, min(20, level))
