"""Procedural loot stocking — deterministic, no LLM involvement.

Generates the coins, gems, mundane gear, and magic items scattered across
a freshly-instantiated campaign's locations. Fires once per campaign (see
app/campaign_loader/loader.py._populate_campaign_content, which is shared
by both the initial template load and restart_campaign) via a seed derived
from the campaign_id, so a restart reproduces exactly the same loot layout
rather than rerolling it.
"""

from __future__ import annotations
import random
from typing import Any

# ---------------------------------------------------------------------------
# Rarity tiers — weight is relative selection probability; detect_dc/dc are
# the search-check difficulty when a tier's item is placed hidden (kind:
# "secret" feature, resolved by app/world/search.py). Higher power, higher
# DC, matching "the more powerful they are, the harder they should be to
# find."
# ---------------------------------------------------------------------------
RARITY_TIERS: dict[str, dict[str, Any]] = {
    "common":      {"detect_dc": 10, "weight_visible": 65, "weight_hidden": 35},
    "uncommon":    {"detect_dc": 13, "weight_visible": 28, "weight_hidden": 30},
    "rare":        {"detect_dc": 16, "weight_visible": 6,  "weight_hidden": 22},
    "very_rare":   {"detect_dc": 19, "weight_visible": 1,  "weight_hidden": 10},
    "legendary":   {"detect_dc": 22, "weight_visible": 0,  "weight_hidden": 3},
}

# Per-campaign caps so a small chapter-sized import doesn't get flooded with
# high-tier gear -- scaled by location count, floored at a small minimum.
def _tier_caps(num_locations: int) -> dict[str, int]:
    return {
        "legendary": max(1, num_locations // 20),
        "very_rare": max(1, num_locations // 10),
        "rare":      max(2, num_locations // 5),
    }

# ---------------------------------------------------------------------------
# Item templates, grouped by rarity, one set per campaign genre. Fields
# mirror ItemCreate (app/models/character.py): name, item_type, properties,
# weight, value_cp (per unit), quantity_range, is_magical,
# attunement_required.
#
# Weapon/armor `properties` are stored explicitly rather than left for
# name-based inference (app/core/items.infer_item_properties only knows
# mundane catalog entries) -- this is what makes a magic weapon's
# attack_bonus/damage_bonus and a magic armor's raised armor_class actually
# apply in combat (see app/core/items.effective_attack_stats). Genre-aware
# selection (PHASES.md Phase 36): app/agents/genre_classifier.py does a
# single, cached LLM scan of the campaign's own text to pick which of the
# dicts below generate_campaign_loot draws from, since campaign YAML has
# no explicit genre field and a fantasy-only table would scatter swords
# and gemstones into a sci-fi or horror setting.
# ---------------------------------------------------------------------------
FANTASY_LOOT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "common": [
        {"name": "Copper Coins", "item_type": "currency", "value_cp": 1,
         "weight": 0.01, "quantity_range": (8, 40)},
        {"name": "Silver Coins", "item_type": "currency", "value_cp": 10,
         "weight": 0.01, "quantity_range": (4, 20)},
        {"name": "Rough-Cut Gemstone", "item_type": "treasure", "value_cp": 500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Dagger", "item_type": "weapon", "value_cp": 200, "weight": 1.0,
         "properties": {"damage_dice": "1d4", "damage_type": "piercing", "finesse": True}},
        {"name": "Shortsword", "item_type": "weapon", "value_cp": 1000, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "piercing", "finesse": True}},
        {"name": "Handaxe", "item_type": "weapon", "value_cp": 500, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "slashing"}},
        {"name": "Shortbow", "item_type": "weapon", "value_cp": 2500, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "piercing", "ranged": True, "ammo_type": "arrows"}},
        {"name": "Arrows", "item_type": "ammunition", "value_cp": 5, "weight": 0.05,
         "properties": {"ammo_type": "arrows"}, "quantity_range": (10, 30)},
        {"name": "Leather Armor", "item_type": "armor", "value_cp": 1000, "weight": 10.0,
         "properties": {"armor_class": 11, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Wooden Shield", "item_type": "armor", "value_cp": 1000, "weight": 6.0,
         "properties": {"armor_class": 2, "armor_type": "shield", "is_bonus": True}},
        {"name": "Traveler's Signet Ring", "item_type": "treasure", "value_cp": 300, "weight": 0.1},
    ],
    "uncommon": [
        {"name": "Gold Coins", "item_type": "currency", "value_cp": 100,
         "weight": 0.01, "quantity_range": (5, 30)},
        {"name": "Polished Gemstone", "item_type": "treasure", "value_cp": 2500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Potion of Healing", "item_type": "potion", "value_cp": 5000, "weight": 0.5,
         "properties": {"dice": "2d4+2", "effect_type": "heal"}},
        {"name": "Studded Leather Armor", "item_type": "armor", "value_cp": 4500, "weight": 13.0,
         "properties": {"armor_class": 12, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Fine Steel Longsword", "item_type": "weapon", "value_cp": 3500, "weight": 3.0,
         "properties": {"damage_dice": "1d8", "damage_type": "slashing"}},
        {"name": "Silvered Shortsword", "item_type": "weapon", "value_cp": 4000, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "piercing", "finesse": True}},
        {"name": "Engraved Silver Necklace", "item_type": "treasure", "value_cp": 3000, "weight": 0.2},
    ],
    "rare": [
        {"name": "Flawless Ruby", "item_type": "treasure", "value_cp": 10000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Longsword +1", "item_type": "weapon", "value_cp": 20000, "weight": 3.0,
         "is_magical": True,
         "properties": {"damage_dice": "1d8", "damage_type": "slashing",
                        "attack_bonus": 1, "damage_bonus": 1}},
        {"name": "Chain Mail +1", "item_type": "armor", "value_cp": 25000, "weight": 55.0,
         "is_magical": True,
         "properties": {"armor_class": 17, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Potion of Greater Healing", "item_type": "potion", "value_cp": 15000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "4d4+4", "effect_type": "heal"}},
        {"name": "Cloak of Protection", "item_type": "armor", "value_cp": 22000, "weight": 1.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "cloak", "armor_class": 1, "is_bonus": True}},
    ],
    "very_rare": [
        {"name": "Perfect Sapphire", "item_type": "treasure", "value_cp": 50000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Greatsword +2", "item_type": "weapon", "value_cp": 80000, "weight": 6.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d6", "damage_type": "slashing", "two_handed": True,
                        "attack_bonus": 2, "damage_bonus": 2}},
        {"name": "Plate Armor +1", "item_type": "armor", "value_cp": 90000, "weight": 65.0,
         "is_magical": True,
         "properties": {"armor_class": 19, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Ring of Protection", "item_type": "armor", "value_cp": 75000, "weight": 0.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "ring", "armor_class": 1, "is_bonus": True}},
        {"name": "Potion of Superior Healing", "item_type": "potion", "value_cp": 45000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "8d4+8", "effect_type": "heal"}},
    ],
    "legendary": [
        {"name": "Ancient Warlord's Greatsword", "item_type": "weapon", "value_cp": 250000, "weight": 6.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"damage_dice": "2d6", "damage_type": "slashing", "two_handed": True,
                        "attack_bonus": 3, "damage_bonus": 3}},
        {"name": "Dragon-Scale Breastplate", "item_type": "armor", "value_cp": 300000, "weight": 20.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_class": 20, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "Perfect-Cut Diamond", "item_type": "treasure", "value_cp": 500000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Elixir of Vitality", "item_type": "potion", "value_cp": 200000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "10d4+20", "effect_type": "heal"}},
    ],
}

# Sci-fi: same rarity ladder, weapons/armor pulled from the modern/sci-fi
# WEAPON_CATALOG/ARMOR_CATALOG/AMMO_CATALOG entries added alongside the
# fantasy ones (app/core/items.py) so combat math is identical either way.
# "is_magical"/"attunement_required" are reused as-is for a rare+ item's
# powered/prototype status -- they only ever gate loot-generation flavor
# and attunement bookkeeping, nothing about them is fantasy-specific.
SCIFI_LOOT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "common": [
        {"name": "Credit Chits", "item_type": "currency", "value_cp": 1,
         "weight": 0.01, "quantity_range": (8, 40)},
        {"name": "Platinum Chits", "item_type": "currency", "value_cp": 10,
         "weight": 0.01, "quantity_range": (4, 20)},
        {"name": "Raw Data Core", "item_type": "treasure", "value_cp": 500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Combat Knife", "item_type": "weapon", "value_cp": 200, "weight": 1.0,
         "properties": {"damage_dice": "1d4", "damage_type": "piercing", "finesse": True}},
        {"name": "Pistol", "item_type": "weapon", "value_cp": 1000, "weight": 2.0,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True, "ammo_type": "pistol_rounds"}},
        {"name": "Pistol Rounds", "item_type": "ammunition", "value_cp": 10, "weight": 0.03,
         "properties": {"ammo_type": "pistol_rounds"}, "quantity_range": (10, 30)},
        {"name": "Rifle", "item_type": "weapon", "value_cp": 2500, "weight": 3.0,
         "properties": {"damage_dice": "2d8", "damage_type": "ballistic", "ranged": True,
                        "two_handed": True, "ammo_type": "rifle_rounds"}},
        {"name": "Rifle Rounds", "item_type": "ammunition", "value_cp": 15, "weight": 0.05,
         "properties": {"ammo_type": "rifle_rounds"}, "quantity_range": (10, 30)},
        {"name": "Kevlar Vest", "item_type": "armor", "value_cp": 1000, "weight": 8.0,
         "properties": {"armor_class": 12, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Salvaged Access Card", "item_type": "treasure", "value_cp": 300, "weight": 0.1},
    ],
    "uncommon": [
        {"name": "Corporate Scrip", "item_type": "currency", "value_cp": 100,
         "weight": 0.01, "quantity_range": (5, 30)},
        {"name": "Refined Data Core", "item_type": "treasure", "value_cp": 2500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Med-Gel Injector", "item_type": "potion", "value_cp": 5000, "weight": 0.5,
         "properties": {"dice": "2d4+2", "effect_type": "heal"}},
        {"name": "Flak Jacket", "item_type": "armor", "value_cp": 4500, "weight": 12.0,
         "properties": {"armor_class": 13, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "Submachine Gun", "item_type": "weapon", "value_cp": 3500, "weight": 3.0,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True, "ammo_type": "smg_rounds"}},
        {"name": "SMG Rounds", "item_type": "ammunition", "value_cp": 10, "weight": 0.03,
         "properties": {"ammo_type": "smg_rounds"}, "quantity_range": (15, 40)},
        {"name": "Encrypted Cortex Chip", "item_type": "treasure", "value_cp": 3000, "weight": 0.2},
    ],
    "rare": [
        {"name": "Flawless Quantum Crystal", "item_type": "treasure", "value_cp": 10000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Prototype Laser Pistol", "item_type": "weapon", "value_cp": 20000, "weight": 2.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d6", "damage_type": "energy", "ranged": True,
                        "ammo_type": "energy_cell", "attack_bonus": 1, "damage_bonus": 1}},
        {"name": "Reinforced Combat Armor", "item_type": "armor", "value_cp": 25000, "weight": 22.0,
         "is_magical": True,
         "properties": {"armor_class": 17, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Combat Stim Injector", "item_type": "potion", "value_cp": 15000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": None, "effect_type": "giant_strength"}},
        {"name": "Cloaking Field Generator", "item_type": "armor", "value_cp": 22000, "weight": 1.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "cloak", "armor_class": 1, "is_bonus": True}},
    ],
    "very_rare": [
        {"name": "Perfect Fusion Core", "item_type": "treasure", "value_cp": 50000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Prototype Plasma Rifle", "item_type": "weapon", "value_cp": 80000, "weight": 5.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d10", "damage_type": "energy", "ranged": True, "two_handed": True,
                        "ammo_type": "energy_cell", "attack_bonus": 2, "damage_bonus": 2}},
        {"name": "Powered Combat Armor", "item_type": "armor", "value_cp": 90000, "weight": 40.0,
         "is_magical": True,
         "properties": {"armor_class": 19, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Neural Shield Implant", "item_type": "armor", "value_cp": 75000, "weight": 0.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "ring", "armor_class": 1, "is_bonus": True}},
        {"name": "Advanced Med-Gel Injector", "item_type": "potion", "value_cp": 45000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "8d4+8", "effect_type": "heal"}},
    ],
    "legendary": [
        {"name": "Experimental Railgun", "item_type": "weapon", "value_cp": 250000, "weight": 8.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"damage_dice": "2d10", "damage_type": "energy", "ranged": True, "two_handed": True,
                        "ammo_type": "energy_cell", "attack_bonus": 3, "damage_bonus": 3}},
        {"name": "Military-Grade Powered Armor", "item_type": "armor", "value_cp": 300000, "weight": 45.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_class": 20, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "Uncorrupted AI Core", "item_type": "treasure", "value_cp": 500000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Nanite Regeneration Injector", "item_type": "potion", "value_cp": 200000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "10d4+20", "effect_type": "heal"}},
    ],
}

# Horror: modern/period-appropriate money and mundane-but-desperate weapons
# -- deliberately less "powered gear" flavor at the high end (a flashlight
# that works reliably reads as legendary in a horror story) since found-
# object desperation is the genre's actual texture, not power escalation.
HORROR_LOOT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "common": [
        {"name": "Loose Bills", "item_type": "currency", "value_cp": 1,
         "weight": 0.01, "quantity_range": (8, 40)},
        {"name": "Spare Change", "item_type": "currency", "value_cp": 10,
         "weight": 0.01, "quantity_range": (4, 20)},
        {"name": "Old Photograph", "item_type": "treasure", "value_cp": 500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Kitchen Knife", "item_type": "weapon", "value_cp": 200, "weight": 1.0,
         "properties": {"damage_dice": "1d4", "damage_type": "piercing", "finesse": True}},
        {"name": "Crowbar", "item_type": "weapon", "value_cp": 500, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "bludgeoning"}},
        {"name": "Revolver", "item_type": "weapon", "value_cp": 2500, "weight": 2.0,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True, "ammo_type": "revolver_rounds"}},
        {"name": "Revolver Rounds", "item_type": "ammunition", "value_cp": 10, "weight": 0.03,
         "properties": {"ammo_type": "revolver_rounds"}, "quantity_range": (6, 18)},
        {"name": "Thick Winter Coat", "item_type": "armor", "value_cp": 1000, "weight": 6.0,
         "properties": {"armor_class": 11, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Faded Locket", "item_type": "treasure", "value_cp": 300, "weight": 0.1},
    ],
    "uncommon": [
        {"name": "Rolled Cash", "item_type": "currency", "value_cp": 100,
         "weight": 0.01, "quantity_range": (5, 30)},
        {"name": "Antique Pocket Watch", "item_type": "treasure", "value_cp": 2500,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Field Dressing Kit", "item_type": "potion", "value_cp": 5000, "weight": 0.5,
         "properties": {"dice": "2d4+2", "effect_type": "heal"}},
        {"name": "Kevlar Vest", "item_type": "armor", "value_cp": 4500, "weight": 10.0,
         "properties": {"armor_class": 12, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Fire Axe", "item_type": "weapon", "value_cp": 3500, "weight": 5.0,
         "properties": {"damage_dice": "1d8", "damage_type": "slashing", "two_handed": True}},
        {"name": "Shotgun", "item_type": "weapon", "value_cp": 4000, "weight": 4.0,
         "properties": {"damage_dice": "2d8", "damage_type": "ballistic", "ranged": True,
                        "two_handed": True, "ammo_type": "shotgun_shells"}},
        {"name": "Shotgun Shells", "item_type": "ammunition", "value_cp": 20, "weight": 0.1,
         "properties": {"ammo_type": "shotgun_shells"}, "quantity_range": (6, 16)},
        {"name": "Handwritten Journal", "item_type": "treasure", "value_cp": 3000, "weight": 0.2},
    ],
    "rare": [
        {"name": "Heirloom Ring", "item_type": "treasure", "value_cp": 10000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Well-Balanced Fire Axe", "item_type": "weapon", "value_cp": 20000, "weight": 5.0,
         "is_magical": True,
         "properties": {"damage_dice": "1d8", "damage_type": "slashing", "two_handed": True,
                        "attack_bonus": 1, "damage_bonus": 1}},
        {"name": "Reinforced Riot Armor", "item_type": "armor", "value_cp": 25000, "weight": 18.0,
         "is_magical": True,
         "properties": {"armor_class": 15, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "Adrenaline Shot", "item_type": "potion", "value_cp": 15000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": None, "effect_type": "speed"}},
        {"name": "Lucky Charm", "item_type": "armor", "value_cp": 22000, "weight": 1.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "cloak", "armor_class": 1, "is_bonus": True}},
    ],
    "very_rare": [
        {"name": "Sealed Evidence Box", "item_type": "treasure", "value_cp": 50000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Modified Shotgun", "item_type": "weapon", "value_cp": 80000, "weight": 4.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d8", "damage_type": "ballistic", "ranged": True, "two_handed": True,
                        "ammo_type": "shotgun_shells", "attack_bonus": 2, "damage_bonus": 2}},
        {"name": "Riot Squad Armor", "item_type": "armor", "value_cp": 90000, "weight": 30.0,
         "is_magical": True,
         "properties": {"armor_class": 16, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Warded Talisman", "item_type": "armor", "value_cp": 75000, "weight": 0.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "ring", "armor_class": 1, "is_bonus": True}},
        {"name": "Military Trauma Kit", "item_type": "potion", "value_cp": 45000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "8d4+8", "effect_type": "heal"}},
    ],
    "legendary": [
        {"name": "The Groundskeeper's Axe", "item_type": "weapon", "value_cp": 250000, "weight": 6.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"damage_dice": "1d8", "damage_type": "slashing", "two_handed": True,
                        "attack_bonus": 3, "damage_bonus": 3}},
        {"name": "Consecrated Vestments", "item_type": "armor", "value_cp": 300000, "weight": 5.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_class": 18, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "The Final Photograph", "item_type": "treasure", "value_cp": 500000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Unmarked Antidote", "item_type": "potion", "value_cp": 200000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "10d4+20", "effect_type": "heal"}},
    ],
}

# Modern: realistic present-day gear -- pistols, knives, grenades, body
# armor, cash -- for a contemporary thriller/espionage/crime/military
# setting, deliberately NOT fantasy trappings (no swords) and NOT horror's
# scavenged-desperation texture (no crowbars/kitchen knives as the top
# option) -- this is professional equipment, not improvised. "is_magical"/
# "attunement_required" are reused as-is for a rare+ item's professionally
# modified/prototype status, same non-fantasy-specific convention
# SCIFI_LOOT_TEMPLATES already established above. Ammo types (pistol_
# rounds/smg_rounds/rifle_rounds) intentionally match SCIFI_LOOT_TEMPLATES's
# own so the same ammunition item interoperates across either genre.
MODERN_LOOT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "common": [
        {"name": "Loose Cash", "item_type": "currency", "value_cp": 1,
         "weight": 0.01, "quantity_range": (8, 40)},
        {"name": "Folded Bills", "item_type": "currency", "value_cp": 10,
         "weight": 0.01, "quantity_range": (4, 20)},
        {"name": "Burner Phone", "item_type": "treasure", "value_cp": 300,
         "weight": 0.2, "quantity_range": (1, 1)},
        {"name": "Brass Knuckles", "item_type": "weapon", "value_cp": 150, "weight": 0.5,
         "properties": {"damage_dice": "1d4", "damage_type": "bludgeoning"}},
        {"name": "Switchblade Knife", "item_type": "weapon", "value_cp": 200, "weight": 0.3,
         "properties": {"damage_dice": "1d4", "damage_type": "piercing", "finesse": True}},
        {"name": "Pistol", "item_type": "weapon", "value_cp": 1000, "weight": 1.5,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True, "ammo_type": "pistol_rounds"}},
        {"name": "Pistol Rounds", "item_type": "ammunition", "value_cp": 10, "weight": 0.03,
         "properties": {"ammo_type": "pistol_rounds"}, "quantity_range": (10, 30)},
        {"name": "Concealable Vest", "item_type": "armor", "value_cp": 1200, "weight": 5.0,
         "properties": {"armor_class": 12, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Lockpick Set", "item_type": "treasure", "value_cp": 300, "weight": 0.3},
    ],
    "uncommon": [
        {"name": "Bundled Hundreds", "item_type": "currency", "value_cp": 100,
         "weight": 0.01, "quantity_range": (5, 30)},
        {"name": "Forged Passport", "item_type": "treasure", "value_cp": 3000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Trauma Kit", "item_type": "potion", "value_cp": 5000, "weight": 1.0,
         "properties": {"dice": "2d4+2", "effect_type": "heal"}},
        {"name": "Tactical Vest", "item_type": "armor", "value_cp": 4500, "weight": 10.0,
         "properties": {"armor_class": 14, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "Submachine Gun", "item_type": "weapon", "value_cp": 3500, "weight": 3.0,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True, "ammo_type": "smg_rounds"}},
        {"name": "SMG Rounds", "item_type": "ammunition", "value_cp": 10, "weight": 0.03,
         "properties": {"ammo_type": "smg_rounds"}, "quantity_range": (15, 40)},
        {"name": "Fragmentation Grenade", "item_type": "weapon", "value_cp": 3000, "weight": 1.0,
         "properties": {"damage_dice": "3d6", "damage_type": "explosive", "ranged": True}},
        {"name": "Encrypted Laptop", "item_type": "treasure", "value_cp": 4000, "weight": 2.0},
    ],
    "rare": [
        {"name": "Untraceable Cash Reserve", "item_type": "treasure", "value_cp": 10000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Suppressed Pistol", "item_type": "weapon", "value_cp": 20000, "weight": 2.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d6", "damage_type": "ballistic", "ranged": True,
                        "ammo_type": "pistol_rounds", "attack_bonus": 1, "damage_bonus": 1}},
        {"name": "Plated Body Armor", "item_type": "armor", "value_cp": 25000, "weight": 22.0,
         "is_magical": True,
         "properties": {"armor_class": 17, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Combat Stims", "item_type": "potion", "value_cp": 15000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": None, "effect_type": "speed"}},
        {"name": "Countersurveillance Earpiece", "item_type": "armor", "value_cp": 22000, "weight": 0.1,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "cloak", "armor_class": 1, "is_bonus": True}},
    ],
    "very_rare": [
        {"name": "Offshore Account Access", "item_type": "treasure", "value_cp": 50000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Suppressed Rifle", "item_type": "weapon", "value_cp": 80000, "weight": 5.0,
         "is_magical": True,
         "properties": {"damage_dice": "2d10", "damage_type": "ballistic", "ranged": True, "two_handed": True,
                        "ammo_type": "rifle_rounds", "attack_bonus": 2, "damage_bonus": 2}},
        {"name": "Full Tactical Rig", "item_type": "armor", "value_cp": 90000, "weight": 40.0,
         "is_magical": True,
         "properties": {"armor_class": 19, "armor_type": "heavy", "max_dex_bonus": 0}},
        {"name": "Neural Comms Suite", "item_type": "armor", "value_cp": 75000, "weight": 0.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_type": "ring", "armor_class": 1, "is_bonus": True}},
        {"name": "Field Trauma Suite", "item_type": "potion", "value_cp": 45000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "8d4+8", "effect_type": "heal"}},
    ],
    "legendary": [
        {"name": "Black-Market Anti-Materiel Rifle", "item_type": "weapon", "value_cp": 250000, "weight": 8.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"damage_dice": "2d10", "damage_type": "ballistic", "ranged": True, "two_handed": True,
                        "ammo_type": "rifle_rounds", "attack_bonus": 3, "damage_bonus": 3}},
        {"name": "Military Exosuit Prototype", "item_type": "armor", "value_cp": 300000, "weight": 45.0,
         "is_magical": True, "attunement_required": True,
         "properties": {"armor_class": 20, "armor_type": "medium", "max_dex_bonus": 2}},
        {"name": "The Ledger", "item_type": "treasure", "value_cp": 500000,
         "weight": 0.1, "quantity_range": (1, 1)},
        {"name": "Military-Grade Regenerative Serum", "item_type": "potion", "value_cp": 200000, "weight": 0.5,
         "is_magical": True, "properties": {"dice": "10d4+20", "effect_type": "heal"}},
    ],
}

def _without_magic(templates: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """The same old-world goods with nothing enchanted, and a surgeon's dressing where the healing potion was."""
    plain = {tier: [t for t in items if not t.get("is_magical")] for tier, items in templates.items()}
    plain["uncommon"] = [{**t, "name": "Surgeon's Dressing"} if t["name"] == "Potion of Healing" else t
                         for t in plain["uncommon"]]
    for tier, items in plain.items():
        if not items:       # a tier that was all magic still needs something to find
            plain[tier] = [{"name": "Strongbox of Old Coin", "item_type": "treasure", "value_cp": 100000, "weight": 8.0}]
    return plain


HISTORICAL_LOOT_TEMPLATES = _without_magic(FANTASY_LOOT_TEMPLATES)

# A children's book: things a child would take on an adventure. A stick and a sling are the worst of it.
CHILDRENS_LOOT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "common": [
        {"name": "Pennies", "item_type": "currency", "value_cp": 1, "weight": 0.01, "quantity_range": (8, 40)},
        {"name": "Walking Stick", "item_type": "weapon", "value_cp": 100, "weight": 2.0,
         "properties": {"damage_dice": "1d4", "damage_type": "bludgeoning"}},
        {"name": "Slingshot", "item_type": "weapon", "value_cp": 200, "weight": 0.5,
         "properties": {"damage_dice": "1d4", "damage_type": "bludgeoning", "ranged": True}},
        {"name": "Thick Winter Coat", "item_type": "armor", "value_cp": 500, "weight": 4.0,
         "properties": {"armor_class": 11, "armor_type": "light", "max_dex_bonus": None}},
        {"name": "Picnic Sandwich", "item_type": "potion", "value_cp": 100, "weight": 0.3,
         "properties": {"dice": "1d4+1", "effect_type": "heal"}},
        {"name": "Ball of String", "item_type": "misc", "value_cp": 20, "weight": 0.2},
        {"name": "Candle Lantern", "item_type": "misc", "value_cp": 150, "weight": 1.0},
        {"name": "Shiny Marble", "item_type": "treasure", "value_cp": 30, "weight": 0.05},
    ],
    "uncommon": [
        {"name": "Shillings", "item_type": "currency", "value_cp": 100, "weight": 0.01, "quantity_range": (2, 10)},
        {"name": "Jar of Honey", "item_type": "potion", "value_cp": 500, "weight": 1.0,
         "properties": {"dice": "2d4+2", "effect_type": "heal"}},
        {"name": "Stout Umbrella", "item_type": "weapon", "value_cp": 600, "weight": 2.0,
         "properties": {"damage_dice": "1d6", "damage_type": "bludgeoning"}},
        {"name": "Pocket Watch", "item_type": "treasure", "value_cp": 2000, "weight": 0.2},
    ],
    "rare": [{"name": "Silver Locket", "item_type": "treasure", "value_cp": 5000, "weight": 0.1}],
    "very_rare": [{"name": "Grandfather's Spyglass", "item_type": "treasure", "value_cp": 15000, "weight": 1.0}],
    "legendary": [{"name": "Long-Lost Family Treasure", "item_type": "treasure", "value_cp": 50000, "weight": 2.0}],
}


LOOT_TEMPLATES_BY_GENRE: dict[str, dict[str, list[dict[str, Any]]]] = {
    "fantasy": FANTASY_LOOT_TEMPLATES,
    "historical": HISTORICAL_LOOT_TEMPLATES,
    "childrens": CHILDRENS_LOOT_TEMPLATES,
    "sci-fi": SCIFI_LOOT_TEMPLATES,
    "horror": HORROR_LOOT_TEMPLATES,
    "modern": MODERN_LOOT_TEMPLATES,
}


def _weighted_tier(rng: random.Random, hidden: bool, caps: dict[str, int],
                    used: dict[str, int]) -> str:
    key = "weight_hidden" if hidden else "weight_visible"
    candidates = [
        (tier, cfg[key]) for tier, cfg in RARITY_TIERS.items()
        if cfg[key] > 0 and used.get(tier, 0) < caps.get(tier, 999)
    ]
    if not candidates:
        return "common"
    tiers, weights = zip(*candidates)
    return rng.choices(tiers, weights=weights, k=1)[0]


def _build_item(rng: random.Random, tier: str, location_name: str,
                 npc_name: str | None,
                 templates: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    template = rng.choice(templates[tier])
    item: dict[str, Any] = {
        "name": template["name"],
        "item_type": template.get("item_type", "misc"),
        "properties": dict(template.get("properties", {})),
        "weight": template.get("weight", 0.0),
        "value_cp": template.get("value_cp", 0),
        "is_magical": template.get("is_magical", False),
        "attunement_required": template.get("attunement_required", False),
    }
    qty_lo, qty_hi = template.get("quantity_range", (1, 1))
    item["quantity"] = rng.randint(qty_lo, qty_hi) if qty_hi > qty_lo else qty_lo

    if npc_name and rng.random() < 0.3:
        item["description"] = f"This looks like it once belonged to {npc_name}."
    else:
        item["description"] = f"Found among the belongings scattered around {location_name}."
    return item


def generate_campaign_loot(
    locations: list[dict[str, Any]],
    npcs: list[dict[str, Any]] | None = None,
    seed: int | str = 0,
    genre: str = "fantasy",
) -> None:
    """Mutate `locations` in place, scattering loot: visible entries appended
    to each location's `inventory` list, hidden entries appended to its
    `features` list as `kind: "secret"` (found via the search mechanic,
    app/world/search.py:resolve_search). Deterministic for a given seed --
    call with the campaign_id so a restart reproduces the same layout.

    `genre` selects which of LOOT_TEMPLATES_BY_GENRE's item sets to draw
    from (falls back to fantasy for an unrecognised value); the caller
    (app/campaign_loader/loader.py) resolves this once via
    app/agents/genre_classifier.py and caches it in campaign settings.
    """
    if not locations:
        return
    rng = random.Random(f"loot:{seed}")
    templates = LOOT_TEMPLATES_BY_GENRE.get(genre, FANTASY_LOOT_TEMPLATES)

    npcs_by_location: dict[str, list[str]] = {}
    for npc in (npcs or []):
        loc_id = npc.get("location")
        name = npc.get("name")
        if loc_id and name:
            npcs_by_location.setdefault(loc_id, []).append(name)

    caps = _tier_caps(len(locations))
    used: dict[str, int] = {}

    for loc in locations:
        loc_id = loc.get("id", "")
        loc_name = loc.get("name", loc_id)
        npc_here = rng.choice(npcs_by_location[loc_id]) if npcs_by_location.get(loc_id) else None

        visible_rolls = 0
        if rng.random() < 0.45:
            visible_rolls += 1
        if rng.random() < 0.15:
            visible_rolls += 1
        for _ in range(visible_rolls):
            tier = _weighted_tier(rng, hidden=False, caps=caps, used=used)
            used[tier] = used.get(tier, 0) + 1
            item = _build_item(rng, tier, loc_name, npc_here, templates)
            loc.setdefault("inventory", []).append(item)

        if rng.random() < 0.30:
            tier = _weighted_tier(rng, hidden=True, caps=caps, used=used)
            used[tier] = used.get(tier, 0) + 1
            item = _build_item(rng, tier, loc_name, npc_here, templates)
            feature: dict[str, Any] = {
                "kind": "secret",
                "name": item["name"],
                "detect_dc": RARITY_TIERS[tier]["detect_dc"],
                "dc": RARITY_TIERS[tier]["detect_dc"],
                "ability": "WIS",
                "effect": item["description"],
                # Consumed by resolve_search's item-materialization step
                # instead of app/core/items.infer_item_properties -- lets a
                # hidden magic item carry real combat-mechanical properties
                # (attack_bonus, damage_bonus, armor_class) instead of only
                # whatever the mundane WEAPON_CATALOG/ARMOR_CATALOG name
                # matching can infer.
                "item_type": item["item_type"],
                "properties": item["properties"],
                "value_cp": item["value_cp"],
                "item_weight": item["weight"],
                "quantity": item["quantity"],
                "is_magical": item["is_magical"],
                "attunement_required": item["attunement_required"],
            }
            loc.setdefault("features", []).append(feature)


def _template_to_item_dict(rng: random.Random, template: dict[str, Any], description: str) -> dict[str, Any]:
    """Shape one loot-catalog template entry as an `items` row dict, same
    fields _build_item produces -- but with a shop-appropriate
    description instead of _build_item's "found among the belongings"
    flavor, which doesn't fit a trading post."""
    item: dict[str, Any] = {
        "name": template["name"],
        "item_type": template.get("item_type", "misc"),
        "properties": dict(template.get("properties", {})),
        "weight": template.get("weight", 0.0),
        "value_cp": template.get("value_cp", 0),
        "is_magical": template.get("is_magical", False),
        "attunement_required": template.get("attunement_required", False),
        "description": description,
    }
    qty_lo, qty_hi = template.get("quantity_range", (1, 1))
    item["quantity"] = rng.randint(qty_lo, qty_hi) if qty_hi > qty_lo else qty_lo
    return item


def _cheapest_common_item(
    templates: dict[str, list[dict[str, Any]]], item_type: str | None = None,
) -> dict[str, Any] | None:
    """The lowest value_cp common-tier template, excluding currency entries
    (a coin pile isn't a meaningful "cheapest item" for either caller
    below). Optionally restricted to one item_type -- e.g. "weapon", for a
    caller that specifically needs something equippable, not just
    anything affordable. None if the tier has nothing matching."""
    pool = [
        t for t in templates.get("common", [])
        if t.get("item_type") != "currency"
        and (item_type is None or t.get("item_type") == item_type)
    ]
    return min(pool, key=lambda t: t.get("value_cp", 0), default=None)


def fallback_protagonist_weapon(genre: str, seed: int | str) -> dict[str, Any] | None:
    """A genre-appropriate weapon item dict for a protagonist stand-in
    whose protagonist_starting_equipment (tools/import_adventure.py's
    generate_protagonist_starting_equipment) came back with no weapon at
    all -- called from app/api/characters.py's create_character. Replaces
    a previous import-time hardcoded fallback ("Traveler's Shortsword")
    that couldn't be genre-aware, since genre isn't resolved until
    campaign-load time. None only if the resolved genre's own catalog has
    no common-tier weapon at all (shouldn't happen for any of today's
    catalogs, but character creation must still handle it gracefully
    rather than crash).

    Deterministic for a given seed (pass the campaign_id) for the same
    reason every other seeded pick in this module is -- not load-bearing
    here the way trading-post restock determinism is (this only ever
    fires once, at character creation), but there's no reason not to."""
    templates = LOOT_TEMPLATES_BY_GENRE.get(genre, FANTASY_LOOT_TEMPLATES)
    cheapest = _cheapest_common_item(templates, item_type="weapon")
    if not cheapest:
        return None
    rng = random.Random(f"protagonist_weapon:{seed}")
    return _template_to_item_dict(rng, cheapest, "Their trusted, ordinary weapon.")


# Class -> (body armor name, wants a shield?) for a protagonist stand-in
# who came out of import with no armor at all. A story's own hero is a
# competent, experienced figure (see level_from_npc_hp) -- starting them
# unarmoured at AC 10+DEX against encounters scaled to that same power
# level is what got a level-11 Hunter killed by two tavern thugs in a
# playtest. Names resolve against app/core/items.py's ARMOR_CATALOG.
# Non-fantasy class names are the genre-catalog archetypes
# (app/core/genre_catalog.py), same Fighter/Rogue/Barbarian/Monk/Artificer
# ordering in every genre.
_PROTAGONIST_ARMOR_BY_CLASS: dict[str, tuple[str, bool]] = {
    # fantasy
    "fighter": ("plate armor", True), "paladin": ("plate armor", True),
    "cleric": ("chain mail", True), "ranger": ("half plate", False),
    "barbarian": ("half plate", False), "druid": ("hide armor", False),
    "rogue": ("studded leather", False), "monk": ("studded leather", False),
    "bard": ("studded leather", False), "wizard": ("studded leather", False),
    "sorcerer": ("studded leather", False), "warlock": ("studded leather", False),
    "artificer": ("half plate", False),
    # sci-fi
    "trooper": ("power armor", False), "infiltrator": ("kevlar vest", False),
    "berserker": ("combat armor", False), "adept": ("kevlar vest", False),
    "engineer": ("flak jacket", False),
    # horror
    "survivor": ("flak jacket", False), "investigator": ("kevlar vest", False),
    "brawler": ("flak jacket", False), "ascetic": ("kevlar vest", False),
    "tinkerer": ("kevlar vest", False),
    # modern
    "operative": ("riot armor", False), "saboteur": ("flak jacket", False),
    "enforcer": ("riot armor", False), "specialist": ("flak jacket", False),
    "tech expert": ("kevlar vest", False),
}


# Rough resale value (in copper) for the body armour / shield a protagonist
# stand-in is handed when their starting kit named none -- so it can actually
# be sold for something at a vendor instead of vanishing for nothing.
# Standard 5e list prices where they exist, a plausible number where they
# don't (the sci-fi/horror/modern catalog armours have no canonical price).
_FALLBACK_ARMOR_VALUE_CP: dict[str, int] = {
    "leather armor": 1000, "hide armor": 1000, "studded leather": 4500,
    "chain shirt": 5000, "scale mail": 5000, "breastplate": 40000,
    "half plate": 75000, "chain mail": 7500, "splint": 20000,
    "plate armor": 150000, "shield": 1000,
    "kevlar vest": 5000, "flak jacket": 4500, "riot armor": 8000,
    "combat armor": 12000, "power armor": 60000, "power suit": 60000,
}


def fallback_protagonist_armor(
    genre: str, character_class: str, seed: int | str,
) -> list[dict[str, Any]]:
    """One or two armor item dicts (body armor, optionally a shield) for a
    protagonist stand-in whose protagonist_starting_equipment carried no
    armor -- called from app/api/characters.py's create_character right
    after the weapon fallback, same reasoning. Returns [] only for a class
    that fights better unarmoured anyway (none today -- Monk/Barbarian
    still get light/medium armour as an AC floor since effective_ac has no
    unarmoured-defence rule).

    genre is accepted for symmetry with fallback_protagonist_weapon and to
    keep the door open for genre-specific overrides; the class map already
    carries every genre's archetype names.
    """
    from app.core.items import ARMOR_CATALOG

    body_name, wants_shield = _PROTAGONIST_ARMOR_BY_CLASS.get(
        (character_class or "").strip().lower(), ("studded leather", False)
    )
    if body_name not in ARMOR_CATALOG:
        body_name = "leather armor"
    out: list[dict[str, Any]] = [{
        "name": body_name.title(),
        "description": "Well-worn protective gear, the kind a seasoned "
                       "professional would never step out without.",
        "item_type": "armor",
        "properties": {**ARMOR_CATALOG[body_name], "item_type": "armor"},
        "weight": 0.0,
        "value_cp": _FALLBACK_ARMOR_VALUE_CP.get(body_name, 2000),
        "quantity": 1,
    }]
    if wants_shield:
        out.append({
            "name": "Shield",
            "description": "A sturdy shield, scarred from use.",
            "item_type": "armor",
            "properties": {**ARMOR_CATALOG["shield"], "item_type": "armor"},
            "weight": 0.0,
            "value_cp": _FALLBACK_ARMOR_VALUE_CP["shield"],
            "quantity": 1,
        })
    return out


def sample_trading_post_stock(
    genre: str, seed: int | str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(for_sale_items, free_items) for the universal trading post (see
    app/campaign_loader/loader.py's _inject_trading_post) -- reuses this
    module's own genre-keyed loot catalogs rather than a separate item
    list, so shop stock is genre-appropriate the same way scattered loot
    already is.

    for_sale draws from common+uncommon tiers only (no rare/very_rare/
    legendary -- a starting-area shop shouldn't stock artifacts), owned
    by the shopkeeper NPC. free_items draws from common tier only, meant
    to sit as ordinary ground loot at the trading post (no new mechanic
    needed for "free" -- the existing Take button already lets anyone
    pick up a location-owned item at no cost).

    Bare currency entries (item_type == "currency", e.g. "Copper Coins")
    are excluded from both pools -- loose coin piles aren't shop stock or
    a meaningful freebie in a place explicitly about trading in currency.

    Deterministic for a given seed (pass the campaign_id) so a restart
    reproduces identical stock rather than rerolling it, same guarantee
    generate_campaign_loot already gives the rest of a campaign's loot.

    The cheapest common-tier item is always force-included in for_sale,
    not left to chance -- confirmed real: an unweighted 6-of-18 sample
    across common+uncommon combined drew four pricier uncommon items and
    only the two priciest common ones, leaving nothing under 500cp for
    sale even though create_character's NEW_CHARACTER_STARTING_CURRENCY
    (500cp) was calibrated specifically against the cheapest common-tier
    weapon. Anchoring to "the catalog's own cheapest item" rather than a
    hardcoded cp figure keeps this guarantee correct even if that
    constant or the catalogs themselves change later.
    """
    templates = LOOT_TEMPLATES_BY_GENRE.get(genre, FANTASY_LOOT_TEMPLATES)
    rng = random.Random(f"trading_post:{seed}")

    common_sellable = [t for t in templates["common"] if t.get("item_type") != "currency"]
    sellable_pool = [
        t for t in common_sellable + templates["uncommon"]
        if t.get("item_type") != "currency"
    ]
    cheapest = _cheapest_common_item(templates)
    rest_pool = [t for t in sellable_pool if t is not cheapest]
    rest_k = min(6, len(sellable_pool)) - (1 if cheapest else 0)
    for_sale_templates = ([cheapest] if cheapest else []) + rng.sample(
        rest_pool, k=max(0, min(rest_k, len(rest_pool)))
    )

    free_pool = [t for t in templates["common"] if t.get("item_type") != "currency"]
    free_templates = rng.sample(free_pool, k=min(2, len(free_pool)))

    for_sale = [
        _template_to_item_dict(rng, t, "Available for purchase at the trading post.")
        for t in for_sale_templates
    ]
    free_items = [
        _template_to_item_dict(rng, t, "Free for the taking.")
        for t in free_templates
    ]
    return for_sale, free_items


#: Small everyday things a person carries, by genre. Mundane on purpose: nothing here is a weapon, a key or a clue, so
#: giving them to someone never touches a story. Each is (name, description, value in copper).
NPC_BELONGINGS_BY_GENRE: dict[str, list[tuple[str, str, int]]] = {
    "fantasy": [("Coin Pouch", "A small leather pouch with a few coins.", 50), ("Waterskin", "A battered leather waterskin.", 20),
                ("Flint and Steel", "A strike-a-light kit worn smooth.", 20), ("Trail Rations", "Dried meat and hard bread wrapped in cloth.", 50),
                ("Belt Knife", "A plain knife used for meals and chores.", 50), ("Worn Cloak Pin", "A tarnished pin.", 10)],
    "sci-fi": [("Personal Comm Unit", "A scuffed wrist comm.", 150), ("Ration Pack", "A sealed meal pack.", 30),
               ("Pocket Multi-tool", "A folding multi-tool.", 80), ("Credit Chip", "A few credits on a plastic chip.", 100),
               ("Stim-Drink", "A dented can of caffeinated drink.", 20), ("Pocket Light", "A small hand light.", 40)],
    "modern": [("Phone", "A phone with a cracked corner.", 200), ("Wallet", "A worn wallet with a little cash.", 100),
               ("Keys", "A ring of keys.", 20), ("Pocket Knife", "A small folding knife.", 40),
               ("Bottle of Water", "A half-empty bottle.", 5), ("Notebook", "A small notebook and pen.", 20)],
    "historical": [("Coin Purse", "A small leather purse with a few coins.", 50), ("Water Flask", "A stoppered flask.", 20),
                   ("Tinderbox", "Flint, steel and dry tinder.", 20), ("Ship's Biscuit", "Hard bread wrapped in cloth.", 10),
                   ("Clasp Knife", "A plain knife for meals and ropework.", 50), ("Clay Pipe", "A stained clay pipe.", 10)],
    "childrens": [("Penny Purse", "A little purse with a few pennies.", 30), ("Apple", "A rosy apple.", 2),
                  ("Handkerchief", "A clean folded handkerchief.", 5), ("Pencil Stub", "A much-chewed pencil.", 1),
                  ("Bag of Sweets", "A paper bag of boiled sweets.", 5), ("Lucky Button", "A big brass button.", 3)],
    "horror": [("Flashlight", "A heavy flashlight.", 60), ("Wallet", "A worn wallet with a little cash.", 100),
               ("Keys", "A ring of keys.", 20), ("Pocket Knife", "A small folding knife.", 40),
               ("Candy Bar", "A squashed candy bar.", 5), ("Notebook", "A small notebook and pen.", 20)],
}


def npc_belongings(genre: str, seed: int | str) -> list[dict[str, Any]]:
    """Two or three everyday items for one person, deterministic for a given seed (their id)."""
    pool = NPC_BELONGINGS_BY_GENRE.get((genre or "").strip().lower(), NPC_BELONGINGS_BY_GENRE["fantasy"])
    rng = random.Random(f"belongings:{seed}")
    return [{"name": n, "description": d, "value_cp": v} for n, d, v in rng.sample(pool, k=min(len(pool), rng.choice((2, 3))))]
