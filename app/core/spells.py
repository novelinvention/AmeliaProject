"""Spellcasting system — caster classification, slot tables, spell database."""

from __future__ import annotations
import re
from typing import Any

from app.core.rules import spell_slots_for_level  # full-caster table

# ---------------------------------------------------------------------------
# Caster classification
# ---------------------------------------------------------------------------

FULL_CASTERS = {"Wizard", "Cleric", "Druid", "Bard", "Sorcerer"}
HALF_CASTERS = {"Paladin", "Ranger"}
WARLOCK_CASTERS = {"Warlock"}
NON_CASTERS = {"Fighter", "Rogue", "Barbarian", "Monk", "Artificer"}

_HALF_CASTER_SLOTS: dict[int, list[int]] = {
    1:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    2:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    3:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    4:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    5:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    6:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    7:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    8:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    9:  [4, 3, 2, 0, 0, 0, 0, 0, 0],
    10: [4, 3, 2, 0, 0, 0, 0, 0, 0],
    11: [4, 3, 3, 0, 0, 0, 0, 0, 0],
    12: [4, 3, 3, 0, 0, 0, 0, 0, 0],
    13: [4, 3, 3, 1, 0, 0, 0, 0, 0],
    14: [4, 3, 3, 1, 0, 0, 0, 0, 0],
    15: [4, 3, 3, 2, 0, 0, 0, 0, 0],
    16: [4, 3, 3, 2, 0, 0, 0, 0, 0],
    17: [4, 3, 3, 3, 0, 0, 0, 0, 0],
    18: [4, 3, 3, 3, 0, 0, 0, 0, 0],
    19: [4, 3, 3, 3, 1, 0, 0, 0, 0],
    20: [4, 3, 3, 3, 1, 0, 0, 0, 0],
}

# Warlock pact magic: all slots are at the pact magic slot level
_WARLOCK_SLOTS: dict[int, list[int]] = {
    1:  [1, 0, 0, 0, 0, 0, 0, 0, 0],
    2:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    3:  [0, 2, 0, 0, 0, 0, 0, 0, 0],
    4:  [0, 2, 0, 0, 0, 0, 0, 0, 0],
    5:  [0, 0, 2, 0, 0, 0, 0, 0, 0],
    6:  [0, 0, 2, 0, 0, 0, 0, 0, 0],
    7:  [0, 0, 0, 2, 0, 0, 0, 0, 0],
    8:  [0, 0, 0, 2, 0, 0, 0, 0, 0],
    9:  [0, 0, 0, 0, 2, 0, 0, 0, 0],
    10: [0, 0, 0, 0, 2, 0, 0, 0, 0],
    11: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    12: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    13: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    14: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    15: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    16: [0, 0, 0, 0, 3, 0, 0, 0, 0],
    17: [0, 0, 0, 0, 4, 0, 0, 0, 0],
    18: [0, 0, 0, 0, 4, 0, 0, 0, 0],
    19: [0, 0, 0, 0, 4, 0, 0, 0, 0],
    20: [0, 0, 0, 0, 4, 0, 0, 0, 0],
}


def max_slots_for(character_class: str, level: int) -> list[int]:
    """Return 9-element list of max spell slots per spell level (0-indexed: [1st,2nd,...9th])."""
    level = max(1, min(level, 20))
    if character_class in FULL_CASTERS:
        return list(spell_slots_for_level(level))
    if character_class in HALF_CASTERS:
        return list(_HALF_CASTER_SLOTS.get(level, [0] * 9))
    if character_class in WARLOCK_CASTERS:
        return list(_WARLOCK_SLOTS.get(level, [0] * 9))
    return [0] * 9  # non-caster


def is_caster(character_class: str) -> bool:
    return character_class not in NON_CASTERS and any(
        character_class in g for g in (FULL_CASTERS, HALF_CASTERS, WARLOCK_CASTERS)
    )


# ---------------------------------------------------------------------------
# Spell state (stored in player_characters.spells JSON column)
# ---------------------------------------------------------------------------
# Schema: {
#   "max_slots":       [int, int, int, int, int, int, int, int, int],  # index 0 = 1st level
#   "remaining_slots": [int, ...],
#   "cantrips":        [str, ...],
#   "known":           [str, ...],   # spell names (slugified)
# }

def init_spell_state(character_class: str, level: int) -> dict[str, Any]:
    max_s = max_slots_for(character_class, level)
    return {
        "max_slots": max_s,
        "remaining_slots": list(max_s),
        "cantrips": [],
        "known": [],
    }


def normalise_spell_state(raw: dict[str, Any], character_class: str, level: int) -> dict[str, Any]:
    """Ensure all fields are present (graceful upgrade for old '{}' records)."""
    if not raw or "max_slots" not in raw:
        return init_spell_state(character_class, level)
    # Pad lists to length 9 if needed
    for key in ("max_slots", "remaining_slots"):
        lst = raw.get(key, [])
        while len(lst) < 9:
            lst.append(0)
        raw[key] = lst[:9]
    raw.setdefault("cantrips", [])
    raw.setdefault("known", [])
    return raw


def can_cast(spell_state: dict[str, Any], spell_level: int) -> bool:
    """True if at least one slot of the given level remains (0=cantrip always ok)."""
    if spell_level == 0:
        return True
    idx = spell_level - 1
    remaining = spell_state.get("remaining_slots", [])
    if idx >= len(remaining):
        return False
    return remaining[idx] > 0


def spend_slot(spell_state: dict[str, Any], spell_level: int) -> dict[str, Any]:
    """Deduct one slot of the given level and return updated state."""
    if spell_level == 0:
        return spell_state
    idx = spell_level - 1
    remaining = list(spell_state.get("remaining_slots", [0] * 9))
    while len(remaining) < 9:
        remaining.append(0)
    if remaining[idx] > 0:
        remaining[idx] -= 1
    spell_state["remaining_slots"] = remaining
    return spell_state


def restore_slots_long(spell_state: dict[str, Any]) -> dict[str, Any]:
    """Long rest: restore all spell slots to maximum."""
    spell_state["remaining_slots"] = list(spell_state.get("max_slots", [0] * 9))
    return spell_state


def restore_slots_short(spell_state: dict[str, Any], character_class: str) -> dict[str, Any]:
    """Short rest: only Warlocks regain pact magic slots; others get nothing back."""
    if character_class in WARLOCK_CASTERS:
        spell_state["remaining_slots"] = list(spell_state.get("max_slots", [0] * 9))
    return spell_state


def recalculate_max_slots(spell_state: dict[str, Any], character_class: str, new_level: int) -> dict[str, Any]:
    """Update max_slots after a level-up; give bonus slots to remaining."""
    old_max = spell_state.get("max_slots", [0] * 9)
    new_max = max_slots_for(character_class, new_level)
    remaining = list(spell_state.get("remaining_slots", [0] * 9))
    for i in range(9):
        gain = new_max[i] - old_max[i]
        if gain > 0:
            remaining[i] = min(new_max[i], remaining[i] + gain)
    spell_state["max_slots"] = new_max
    spell_state["remaining_slots"] = remaining
    return spell_state


# ---------------------------------------------------------------------------
# Spell database (common SRD spells used for detection)
# ---------------------------------------------------------------------------
# level: slot level (0 = cantrip), requires_attack: bool, save_ability: str|None
# damage_dice: None for utility/healing spells

SPELL_DB: dict[str, dict[str, Any]] = {
    # Cantrips (level 0)
    "acid_splash":       {"level": 0, "school": "conjuration",  "requires_attack": False, "save_ability": "DEX", "damage_dice": "1d6"},
    "chill_touch":       {"level": 0, "school": "necromancy",   "requires_attack": True,  "save_ability": None,  "damage_dice": "1d8"},
    "dancing_lights":    {"level": 0, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "eldritch_blast":    {"level": 0, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d10"},
    "fire_bolt":         {"level": 0, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d10"},
    "guidance":          {"level": 0, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "light":             {"level": 0, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "mage_hand":         {"level": 0, "school": "conjuration",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "message":           {"level": 0, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "minor_illusion":    {"level": 0, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "poison_spray":      {"level": 0, "school": "conjuration",  "requires_attack": False, "save_ability": "CON", "damage_dice": "1d12"},
    "prestidigitation":  {"level": 0, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "ray_of_frost":      {"level": 0, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d8"},
    "sacred_flame":      {"level": 0, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "1d8"},
    "shocking_grasp":    {"level": 0, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d8"},
    "thaumaturgy":       {"level": 0, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "toll_the_dead":     {"level": 0, "school": "necromancy",   "requires_attack": False, "save_ability": "WIS", "damage_dice": "1d8"},
    "vicious_mockery":   {"level": 0, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": "1d4"},
    # 1st-level spells
    "bless":             {"level": 1, "school": "enchantment",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "burning_hands":     {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "3d6"},
    "charm_person":      {"level": 1, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "command":           {"level": 1, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "cure_wounds":       {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "1d8", "is_healing": True},
    "detect_magic":      {"level": 1, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "disguise_self":     {"level": 1, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "divine_favor":      {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "faerie_fire":       {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": None},
    "false_life":        {"level": 1, "school": "necromancy",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "feather_fall":      {"level": 1, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "fog_cloud":         {"level": 1, "school": "conjuration",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "goodberry":         {"level": 1, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "grease":            {"level": 1, "school": "conjuration",  "requires_attack": False, "save_ability": "DEX", "damage_dice": None},
    "guiding_bolt":      {"level": 1, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "4d6"},
    "healing_word":      {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "1d4", "is_healing": True},
    "hellish_rebuke":    {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "2d10"},
    "hex":               {"level": 1, "school": "enchantment",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "identify":          {"level": 1, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "inflict_wounds":    {"level": 1, "school": "necromancy",   "requires_attack": True,  "save_ability": None,  "damage_dice": "3d10"},
    "jump":              {"level": 1, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "longjorolen":       {"level": 1, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "magic_missile":     {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "1d4+1"},
    "protection_from_evil_and_good": {"level": 1, "school": "abjuration", "requires_attack": False, "save_ability": None, "damage_dice": None},
    "sanctuary":         {"level": 1, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "shield":            {"level": 1, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "shield_of_faith":   {"level": 1, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "sleep":             {"level": 1, "school": "enchantment",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "thunderwave":       {"level": 1, "school": "evocation",    "requires_attack": False, "save_ability": "CON", "damage_dice": "2d8"},
    "witch_bolt":        {"level": 1, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d12"},
    # 2nd-level spells
    "aid":               {"level": 2, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "augury":            {"level": 2, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "barkskin":          {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "blindness_deafness":{"level": 2, "school": "necromancy",   "requires_attack": False, "save_ability": "CON", "damage_dice": None},
    "blur":              {"level": 2, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "calm_emotions":     {"level": 2, "school": "enchantment",  "requires_attack": False, "save_ability": "CHA", "damage_dice": None},
    "darkness":          {"level": 2, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "darkvision":        {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "enhance_ability":   {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "enlarge_reduce":    {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": "CON", "damage_dice": None},
    "flaming_sphere":    {"level": 2, "school": "conjuration",  "requires_attack": False, "save_ability": "DEX", "damage_dice": "2d6"},
    "heat_metal":        {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": "CON", "damage_dice": "2d8"},
    "hold_person":       {"level": 2, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "invisibility":      {"level": 2, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "knock":             {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "lesser_restoration":{"level": 2, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "magic_weapon":      {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "mirror_image":      {"level": 2, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "misty_step":        {"level": 2, "school": "conjuration",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "moonbeam":          {"level": 2, "school": "evocation",    "requires_attack": False, "save_ability": "CON", "damage_dice": "2d10"},
    "pass_without_trace":{"level": 2, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "prayer_of_healing": {"level": 2, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "2d8", "is_healing": True},
    "scorching_ray":     {"level": 2, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "2d6"},
    "shatter":           {"level": 2, "school": "evocation",    "requires_attack": False, "save_ability": "CON", "damage_dice": "3d8"},
    "silence":           {"level": 2, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "spider_climb":      {"level": 2, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "spiritual_weapon":  {"level": 2, "school": "evocation",    "requires_attack": True,  "save_ability": None,  "damage_dice": "1d8"},
    "suggestion":        {"level": 2, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    # 3rd-level spells
    "animate_dead":      {"level": 3, "school": "necromancy",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "bestow_curse":      {"level": 3, "school": "necromancy",   "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "blink":             {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "call_lightning":    {"level": 3, "school": "conjuration",  "requires_attack": False, "save_ability": "DEX", "damage_dice": "3d10"},
    "clairvoyance":      {"level": 3, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "counterspell":      {"level": 3, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "dispel_magic":      {"level": 3, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "fear":              {"level": 3, "school": "illusion",     "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "fireball":          {"level": 3, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "8d6"},
    "fly":               {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "gaseous_form":      {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "haste":             {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "hypnotic_pattern":  {"level": 3, "school": "illusion",     "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "lightning_bolt":    {"level": 3, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "8d6"},
    "mass_healing_word": {"level": 3, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "1d4", "is_healing": True},
    "meld_into_stone":   {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "plant_growth":      {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "remove_curse":      {"level": 3, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "sending":           {"level": 3, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "sleet_storm":       {"level": 3, "school": "conjuration",  "requires_attack": False, "save_ability": "DEX", "damage_dice": None},
    "slow":              {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "spirit_guardians":  {"level": 3, "school": "conjuration",  "requires_attack": False, "save_ability": "WIS", "damage_dice": "3d8"},
    "stinking_cloud":    {"level": 3, "school": "conjuration",  "requires_attack": False, "save_ability": "CON", "damage_dice": None},
    "tongues":           {"level": 3, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "vampiric_touch":    {"level": 3, "school": "necromancy",   "requires_attack": True,  "save_ability": None,  "damage_dice": "3d6"},
    "water_breathing":   {"level": 3, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "wind_wall":         {"level": 3, "school": "evocation",    "requires_attack": False, "save_ability": "STR", "damage_dice": "3d8"},
    # 4th-level spells
    "banishment":        {"level": 4, "school": "abjuration",   "requires_attack": False, "save_ability": "CHA", "damage_dice": None},
    "blight":            {"level": 4, "school": "necromancy",   "requires_attack": False, "save_ability": "CON", "damage_dice": "8d8"},
    "compulsion":        {"level": 4, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "confusion":         {"level": 4, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "death_ward":        {"level": 4, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "dimension_door":    {"level": 4, "school": "conjuration",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "fire_shield":       {"level": 4, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "freedom_of_movement":{"level": 4,"school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "ice_storm":         {"level": 4, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "2d8+4d6"},
    "polymorph":         {"level": 4, "school": "transmutation","requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "stone_shape":       {"level": 4, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "stoneskin":         {"level": 4, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "wall_of_fire":      {"level": 4, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "5d8"},
    # 5th-level spells
    "cloudkill":         {"level": 5, "school": "conjuration",  "requires_attack": False, "save_ability": "CON", "damage_dice": "5d8"},
    "cone_of_cold":      {"level": 5, "school": "evocation",    "requires_attack": False, "save_ability": "CON", "damage_dice": "8d8"},
    "conjure_elemental": {"level": 5, "school": "conjuration",  "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "contact_other_plane":{"level":5, "school": "divination",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "dominate_person":   {"level": 5, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "flame_strike":      {"level": 5, "school": "evocation",    "requires_attack": False, "save_ability": "DEX", "damage_dice": "4d6+4d6"},
    "greater_restoration":{"level":5, "school": "abjuration",   "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "hold_monster":      {"level": 5, "school": "enchantment",  "requires_attack": False, "save_ability": "WIS", "damage_dice": None},
    "insect_plague":     {"level": 5, "school": "conjuration",  "requires_attack": False, "save_ability": "CON", "damage_dice": "4d10"},
    "mass_cure_wounds":  {"level": 5, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": "3d8", "is_healing": True},
    "mislead":           {"level": 5, "school": "illusion",     "requires_attack": False, "save_ability": None,  "damage_dice": None},
    "passwall":          {"level": 5, "school": "transmutation","requires_attack": False, "save_ability": None,  "damage_dice": None},
    "telekinesis":       {"level": 5, "school": "transmutation","requires_attack": False, "save_ability": "STR", "damage_dice": None},
    "wall_of_stone":     {"level": 5, "school": "evocation",    "requires_attack": False, "save_ability": None,  "damage_dice": None},
}

# ---------------------------------------------------------------------------
# Spell detection
# ---------------------------------------------------------------------------

# Build lookup maps for matching spell names in free text
_SLUG_TO_NAME: dict[str, str] = {k: k for k in SPELL_DB}
# Also map display names (with spaces) to slugs
_DISPLAY_TO_SLUG: dict[str, str] = {
    k.replace("_", " "): k for k in SPELL_DB
}

_CAST_PATTERN = re.compile(
    r"\b(?:cast|use|unleash|invoke|channel|conjure|summon|release)\b",
    re.IGNORECASE,
)


def detect_spell(action: str) -> tuple[str, dict[str, Any]] | None:
    """Scan a player action for a known spell name. Returns (slug, data) or None."""
    action_lower = action.lower()

    # Check by display name first (most specific match)
    for display, slug in _DISPLAY_TO_SLUG.items():
        if display in action_lower:
            return slug, SPELL_DB[slug]

    # Also try slug form
    for slug in SPELL_DB:
        if slug in action_lower:
            return slug, SPELL_DB[slug]

    return None
