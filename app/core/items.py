"""Item effects engine — catalogs, AC calculation, potion rolling, action detection."""

from __future__ import annotations
import re
from typing import Any

from app.core.dice import parse_roll, ability_modifier

# A carried coin purse/handful of coins doesn't take up a "slot" the way a
# sword or a suit of armor does, so it's excluded from this count -- see
# every call site's use of item_type != "currency".
MAX_INVENTORY_ITEMS = 20

# ---------------------------------------------------------------------------
# Weapon catalog: normalised name → {damage_dice, damage_type, attack_bonus, ...}
# ---------------------------------------------------------------------------
WEAPON_CATALOG: dict[str, dict[str, Any]] = {
    "club":             {"damage_dice": "1d4",  "damage_type": "bludgeoning"},
    "dagger":           {"damage_dice": "1d4",  "damage_type": "piercing",   "finesse": True},
    "greatclub":        {"damage_dice": "1d8",  "damage_type": "bludgeoning", "two_handed": True},
    "handaxe":          {"damage_dice": "1d6",  "damage_type": "slashing"},
    "javelin":          {"damage_dice": "1d6",  "damage_type": "piercing"},
    "light hammer":     {"damage_dice": "1d4",  "damage_type": "bludgeoning"},
    "mace":             {"damage_dice": "1d6",  "damage_type": "bludgeoning"},
    "quarterstaff":     {"damage_dice": "1d6",  "damage_type": "bludgeoning"},
    "spear":            {"damage_dice": "1d6",  "damage_type": "piercing"},
    "unarmed":          {"damage_dice": "1d1",  "damage_type": "bludgeoning"},
    "shortsword":       {"damage_dice": "1d6",  "damage_type": "piercing",   "finesse": True},
    "rapier":           {"damage_dice": "1d8",  "damage_type": "piercing",   "finesse": True},
    "longsword":        {"damage_dice": "1d8",  "damage_type": "slashing"},
    "battleaxe":        {"damage_dice": "1d8",  "damage_type": "slashing"},
    "flail":            {"damage_dice": "1d8",  "damage_type": "bludgeoning"},
    "morningstar":      {"damage_dice": "1d8",  "damage_type": "piercing"},
    "war pick":         {"damage_dice": "1d8",  "damage_type": "piercing"},
    "warhammer":        {"damage_dice": "1d8",  "damage_type": "bludgeoning"},
    "trident":          {"damage_dice": "1d6",  "damage_type": "piercing"},
    "greatsword":       {"damage_dice": "2d6",  "damage_type": "slashing",   "two_handed": True},
    "greataxe":         {"damage_dice": "1d12", "damage_type": "slashing",   "two_handed": True},
    "maul":             {"damage_dice": "2d6",  "damage_type": "bludgeoning","two_handed": True},
    "halberd":          {"damage_dice": "1d10", "damage_type": "slashing",   "two_handed": True},
    "pike":             {"damage_dice": "1d10", "damage_type": "piercing",   "two_handed": True},
    # ammo_type (PHASES.md Phase 32): the required app.core.items.AMMO_CATALOG
    # slug -- a real, owned, non-empty stack of it is required to fire this
    # weapon at all (CombatManager._resolve_attack). "dart" deliberately has
    # none: a thrown dart consumes itself (its own item stack), not a
    # separate ammunition item, matching 5e's actual treatment of thrown
    # weapons -- out of scope here to also track that self-consumption.
    "shortbow":         {"damage_dice": "1d6",  "damage_type": "piercing",   "ranged": True, "ammo_type": "arrows"},
    "longbow":          {"damage_dice": "1d8",  "damage_type": "piercing",   "ranged": True, "ammo_type": "arrows"},
    "light crossbow":   {"damage_dice": "1d8",  "damage_type": "piercing",   "ranged": True, "ammo_type": "bolts"},
    "hand crossbow":    {"damage_dice": "1d6",  "damage_type": "piercing",   "ranged": True, "ammo_type": "bolts"},
    "heavy crossbow":   {"damage_dice": "1d10", "damage_type": "piercing",   "ranged": True, "two_handed": True, "ammo_type": "bolts"},
    "dart":             {"damage_dice": "1d4",  "damage_type": "piercing",   "finesse": True, "ranged": True},
    "sling":            {"damage_dice": "1d4",  "damage_type": "bludgeoning","ranged": True, "ammo_type": "sling_bullets"},

    # Melee entries reusable across modern/horror settings (no reload, same
    # attack-roll-vs-AC math as any other melee weapon above).
    "crowbar":          {"damage_dice": "1d6",  "damage_type": "bludgeoning"},
    "baseball bat":     {"damage_dice": "1d6",  "damage_type": "bludgeoning"},
    "machete":          {"damage_dice": "1d6",  "damage_type": "slashing",   "finesse": True},
    "combat knife":     {"damage_dice": "1d4",  "damage_type": "piercing",   "finesse": True},
    "fire axe":         {"damage_dice": "1d8",  "damage_type": "slashing",   "two_handed": True},
    "chainsaw":         {"damage_dice": "2d6",  "damage_type": "slashing",   "two_handed": True},

    # Firearms and energy weapons (modern/horror/sci-fi): DEX-based like any
    # other ranged weapon in this engine (effective_attack_stats treats
    # `ranged` identically regardless of setting), gated by ammo_type the
    # same way a bow is gated by arrows (CombatManager._resolve_attack).
    "revolver":         {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "revolver_rounds"},
    "pistol":           {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "submachine gun":   {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "smg_rounds"},
    "rifle":            {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "assault rifle":    {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "shotgun":          {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "shotgun_shells"},
    "laser pistol":     {"damage_dice": "2d6",  "damage_type": "energy",     "ranged": True, "ammo_type": "energy_cell"},
    "plasma rifle":     {"damage_dice": "2d10", "damage_type": "energy",     "ranged": True, "two_handed": True, "ammo_type": "energy_cell"},
    "blaster":          {"damage_dice": "2d8",  "damage_type": "energy",     "ranged": True, "ammo_type": "energy_cell"},

    # Real-world firearm brand/model names -- a modern/spy-thriller
    # campaign routinely names a weapon by its actual make rather than a
    # generic category ("Glock 19", not "pistol"). Confirmed real: a
    # player's "Glock 19" matched nothing above at all and silently fell
    # through to GENERIC_WEAPON_FALLBACK's bare 1d6/"physical" -- not just
    # the wrong damage type, but missing `ranged`/`ammo_type` entirely, so
    # it mechanically played as a melee weapon with no ammo requirement
    # (and, in the same pass, never triggered the gunshot sound effect --
    # see _combatSfxCategory in static/js/app.js, which keys off exactly
    # this damage_type/ranged pair). "colt"/"python" deliberately excluded
    # -- both are common non-weapon words in a fantasy campaign (a young
    # horse; a snake), and this same substring scan runs for every genre.
    "glock":            {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "beretta":          {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "sig sauer":        {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "walther":          {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "makarov":          {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "desert eagle":     {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "1911":             {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "pistol_rounds"},
    "uzi":              {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "smg_rounds"},
    "mp5":              {"damage_dice": "2d6",  "damage_type": "ballistic",  "ranged": True, "ammo_type": "smg_rounds"},
    "ak-47":            {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "ak47":             {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "kalashnikov":      {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "ar-15":            {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},
    "m16":              {"damage_dice": "2d8",  "damage_type": "ballistic",  "ranged": True, "two_handed": True, "ammo_type": "rifle_rounds"},

    # Generic "sword" -- deliberately LAST: infer_item_properties' substring
    # scan returns on first match, so this must sort after every more
    # specific sword variant above (shortsword/rapier/longsword/greatsword)
    # or it would wrongly win over them (e.g. "longsword" contains "sword"
    # too). Confirmed real: an imported story-mode protagonist's signature
    # weapon named "Steel Silver Sword" matches none of the specific
    # variants (no "long"/"short"/"great" in the name) and fell all the way
    # through to GENERIC_WEAPON_FALLBACK's bare 1d6/physical -- mechanically
    # identical to an unarmed strike for a supposedly signature blade.
    # Longsword-tier stats are the least-surprising default for an
    # unqualified "sword".
    "sword":            {"damage_dice": "1d8",  "damage_type": "slashing"},
}

# ---------------------------------------------------------------------------
# Generic fallback stats for a typed-but-unrecognized item -- used only when
# an item's own `properties` are empty AND its name matches nothing above
# (e.g. LLM-imported sci-fi/horror content that names a weapon the catalog
# has never heard of, like "shock baton" or "ion cannon"). Without this,
# _find_equipped_weapon_props/effective_attack_stats silently treated any
# unrecognized weapon as bare fists (1 damage, no ranged/ammo flags) with no
# error surfaced anywhere -- exactly the failure mode a non-fantasy campaign
# would hit hardest, since none of its weapon names are in WEAPON_CATALOG.
# ---------------------------------------------------------------------------
GENERIC_WEAPON_FALLBACK: dict[str, Any] = {"damage_dice": "1d6", "damage_type": "physical"}
GENERIC_ARMOR_FALLBACK: dict[str, Any] = {"armor_class": 11, "armor_type": "light", "max_dex_bonus": None}

# ---------------------------------------------------------------------------
# Ammunition catalog: ammo_type slug -> display item you'd actually find/buy
# ---------------------------------------------------------------------------
AMMO_CATALOG: dict[str, dict[str, Any]] = {
    "arrows":          {"name": "Arrows",           "value_cp": 5,  "weight": 0.05},
    "bolts":           {"name": "Crossbow Bolts",   "value_cp": 5,  "weight": 0.075},
    "sling_bullets":   {"name": "Sling Bullets",    "value_cp": 4,  "weight": 0.075},
    "revolver_rounds": {"name": "Revolver Rounds",  "value_cp": 10, "weight": 0.03},
    "pistol_rounds":   {"name": "Pistol Rounds",    "value_cp": 10, "weight": 0.03},
    "smg_rounds":      {"name": "SMG Rounds",       "value_cp": 10, "weight": 0.03},
    "rifle_rounds":    {"name": "Rifle Rounds",     "value_cp": 15, "weight": 0.05},
    "shotgun_shells":  {"name": "Shotgun Shells",   "value_cp": 20, "weight": 0.1},
    "energy_cell":     {"name": "Energy Cell",      "value_cp": 50, "weight": 0.2},
}

# ---------------------------------------------------------------------------
# Armor catalog: normalised name → {armor_class, armor_type, max_dex_bonus, strength_req}
# max_dex_bonus = None means no cap on DEX modifier
# armor_type: "light" | "medium" | "heavy" | "shield"
# ---------------------------------------------------------------------------
ARMOR_CATALOG: dict[str, dict[str, Any]] = {
    "padded":               {"armor_class": 11, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
    "leather armor":        {"armor_class": 11, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
    "leather":              {"armor_class": 11, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
    "studded leather":      {"armor_class": 12, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
    "hide armor":           {"armor_class": 12, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "hide":                 {"armor_class": 12, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "chain shirt":          {"armor_class": 13, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "scale mail":           {"armor_class": 14, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "breastplate":          {"armor_class": 14, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "half plate":           {"armor_class": 15, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "ring mail":            {"armor_class": 14, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 0},
    "chain mail":           {"armor_class": 16, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 13},
    "splint":               {"armor_class": 17, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 15},
    "plate armor":          {"armor_class": 18, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 15},
    "plate":                {"armor_class": 18, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 15},
    "shield":               {"armor_class": 2,  "armor_type": "shield", "max_dex_bonus": None, "strength_req": 0, "is_bonus": True},
    "wooden shield":        {"armor_class": 2,  "armor_type": "shield", "max_dex_bonus": None, "strength_req": 0, "is_bonus": True},
    "buckler":              {"armor_class": 1,  "armor_type": "shield", "max_dex_bonus": None, "strength_req": 0, "is_bonus": True},

    # Modern/sci-fi armor, scaled onto the same AC ladder as the fantasy
    # entries above (calc_ac_from_armor treats these identically).
    "kevlar vest":          {"armor_class": 12, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
    "flak jacket":          {"armor_class": 13, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "riot armor":           {"armor_class": 15, "armor_type": "medium", "max_dex_bonus": 2,    "strength_req": 0},
    "combat armor":         {"armor_class": 16, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 13},
    "power armor":          {"armor_class": 18, "armor_type": "heavy",  "max_dex_bonus": 0,    "strength_req": 15},
    "hazmat suit":          {"armor_class": 11, "armor_type": "light",  "max_dex_bonus": None, "strength_req": 0},
}

# ---------------------------------------------------------------------------
# Potion catalog: slug → {dice, effect_type}
# ---------------------------------------------------------------------------
POTION_CATALOG: dict[str, dict[str, Any]] = {
    "healing":          {"dice": "2d4+2",    "effect_type": "heal"},
    "greater healing":  {"dice": "4d4+4",    "effect_type": "heal"},
    "superior healing": {"dice": "8d4+8",    "effect_type": "heal"},
    "supreme healing":  {"dice": "10d4+20",  "effect_type": "heal"},
    "cure wounds":      {"dice": "2d4+2",    "effect_type": "heal"},
    "fire breath":      {"dice": "4d6",      "effect_type": "fire_breath"},
    "speed":            {"dice": None,        "effect_type": "speed"},
    "invisibility":     {"dice": None,        "effect_type": "invisible"},
    "heroism":          {"dice": None,        "effect_type": "heroism"},
    "climbing":         {"dice": None,        "effect_type": "climbing"},
    "water breathing":  {"dice": None,        "effect_type": "water_breathing"},
    "resistance":       {"dice": None,        "effect_type": "resistance"},
    "giant strength":   {"dice": None,        "effect_type": "giant_strength"},
}

# ---------------------------------------------------------------------------
# Combat-buff potion effects (PHASES.md Phase 31): every POTION_CATALOG
# effect_type besides "heal" previously only ever produced a flavor-text
# message ("Heroism effect applied.") with zero real stat change, for
# every campaign, not just one -- app/api/characters.py use_item now
# grants these as a real, persisted buff (player_characters.active_effects)
# instead. Deliberately simplified vs. the true SRD spell/potion text
# (e.g. real Heroism grants temp HP + fear immunity, not a flat combat
# bonus) -- flat numeric bonuses are what this engine's combat math
# (app/core/items.effective_attack_stats, CombatManager._resolve_attack)
# can actually apply; climbing/water_breathing/invisible have no combat-
# stat hook to attach to at all and remain flavor-only.
COMBAT_BUFF_EFFECTS: dict[str, dict[str, int]] = {
    "heroism":        {"attack_bonus": 2, "damage_bonus": 2},
    "giant_strength": {"attack_bonus": 2, "damage_bonus": 2},
    "resistance":     {"damage_resistance_pct": 50},
    "speed":          {"ac_bonus": 2},
}

# ---------------------------------------------------------------------------
# Action verb detection
# ---------------------------------------------------------------------------
_USE_RE = re.compile(
    r'\b(drink|quaff|use|consume|eat|apply|smash|open|uncork|swallow)\b',
    re.IGNORECASE,
)
_EQUIP_RE = re.compile(
    r'\b(equip|wield|don|wear|strap|arm|draw|pick up)\b|put on',
    re.IGNORECASE,
)
_UNEQUIP_RE = re.compile(
    r'\b(unequip|remove|stow|sheathe|doff|drop|holster)\b|take off|set down',
    re.IGNORECASE,
)


def detect_item_action(action: str) -> str | None:
    """Return 'use', 'equip', 'unequip', or None based on verb in action text.

    Unequip is checked before use so that 'take off' is not confused with
    single-word 'take'.
    """
    if _UNEQUIP_RE.search(action):
        return "unequip"
    if _USE_RE.search(action):
        return "use"
    if _EQUIP_RE.search(action):
        return "equip"
    return None


def find_item_in_action(action: str, items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first inventory item whose name appears in action text.

    Matches longest name first to avoid partial overlaps (e.g. 'sword' vs 'longsword').
    """
    action_lower = action.lower()
    by_length = sorted(items, key=lambda i: len(i.get("name", "")), reverse=True)
    for item in by_length:
        if item.get("name", "").lower() in action_lower:
            return item
    return None


# ---------------------------------------------------------------------------
# Effect calculations
# ---------------------------------------------------------------------------

def calc_ac_from_armor(armor_props: dict[str, Any], dex_score: int) -> int:
    """Return the new AC when wearing (not shield-bonus) armor.

    Shields are additive bonuses handled separately; call calc_shield_bonus().
    """
    dex_mod = ability_modifier(dex_score)
    ac_base = armor_props.get("armor_class", 10)
    max_dex = armor_props.get("max_dex_bonus", None)
    armor_type = armor_props.get("armor_type", "light")

    if armor_type == "shield":
        return 10 + dex_mod  # placeholder; shields add to existing AC

    if max_dex is None:
        return ac_base + dex_mod
    return ac_base + min(dex_mod, max_dex)


def calc_shield_bonus(armor_props: dict[str, Any]) -> int:
    """Return the flat AC bonus from a shield."""
    return armor_props.get("armor_class", 2) if armor_props.get("is_bonus") else 0


def roll_potion_effect(potion_props: dict[str, Any]) -> dict[str, Any]:
    """Roll and return the effect of using a potion.

    Returns {amount: int, effect_type: str, dice: str}.
    """
    effect_type = potion_props.get("effect_type", "heal")
    dice = potion_props.get("dice")
    if dice:
        result = parse_roll(dice)
        amount = result.total
    else:
        amount = 0
    return {"amount": amount, "effect_type": effect_type, "dice": dice or "—"}


def _resolved_props(item: Any) -> dict[str, Any]:
    """An item's properties, falling back to catalog inference by name when
    empty -- same fallback already used by the equip/use endpoints, needed
    here too since items created by the loot/NPC-inventory pipelines (Phase
    5) are stored with only a bare item_type, not pre-computed properties."""
    return item.properties or infer_item_properties(item.name, item.item_type)


def _is_ranged_weapon(item: Any) -> bool:
    props = _resolved_props(item)
    return (
        bool(props.get("ranged"))
        and (props.get("item_type") or getattr(item, "item_type", "")) == "weapon"
    )


def melee_equipped_items(equipped_items: list[Any]) -> list[Any]:
    """`equipped_items` with every ranged weapon removed -- the gear a
    nonlethal ("Subdue") attack is allowed to use. SRD "Knocking a Creature
    Out" is a MELEE-only option: you pull the blow with a fist or the butt
    of the weapon, you don't fire a gun (and spend no round). Armor and
    shields pass through untouched -- effective_attack_stats/identity ignore
    a non-weapon anyway, so an empty list here just yields an unarmed
    strike."""
    return [it for it in equipped_items if not _is_ranged_weapon(it)]


def _avg_weapon_damage(props: dict[str, Any]) -> float:
    """Rough expected damage of a weapon's base dice ("2d6" -> 7.0), only
    used to pick the bigger of two usable equipped weapons. Not a full
    dice parser -- magic +N bonuses are added later by effective_attack_stats
    and don't matter for the comparison."""
    m = re.match(r"\s*(\d+)\s*d\s*(\d+)", str(props.get("damage_dice", "1d1")))
    if not m:
        return 1.0
    n, sides = int(m.group(1)), int(m.group(2))
    return n * (sides + 1) / 2.0


def owned_ammo_count(owned_items: list[Any] | None, ammo_type: str | None) -> int:
    """Total quantity of ammunition the character owns matching `ammo_type`,
    summed across every stack (a split "Pistol Rounds x26" + "x20" counts
    as 46). 0 for no ammo_type, no owned_items, or nothing matching."""
    if not ammo_type or not owned_items:
        return 0
    total = 0
    for it in owned_items:
        props = _resolved_props(it)
        if ((props.get("item_type") or it.item_type) == "ammunition"
                and props.get("ammo_type") == ammo_type
                and (it.quantity or 0) > 0):
            total += it.quantity
    return total


def select_equipped_weapon(
    equipped_items: list[Any], owned_items: list[Any] | None = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """(item, resolved_props) of the equipped weapon combat should actually
    use, or (None, None) for unarmed.

    With `owned_items` given, a ranged weapon whose ammunition is exhausted
    is skipped in favour of another equipped weapon -- a melee sidearm, or a
    still-loaded ranged weapon -- so the party auto-switches instead of
    burning a turn firing an empty gun for no damage. Among the weapons that
    *can* be used, the highest-average-damage one wins (ties: equip order).
    Only when every equipped weapon is dry does it fall back to the first
    dry one (so "out of ammunition" can still be reported). `owned_items`
    omitted keeps the old "first non-broken equipped weapon" behaviour."""
    weapons: list[tuple[Any, dict[str, Any]]] = []
    for item in equipped_items:
        props = _resolved_props(item)
        if props.get("broken"):
            continue
        if (props.get("item_type") or item.item_type) == "weapon":
            weapons.append((item, props))
    if not weapons:
        return None, None
    if owned_items is None:
        return weapons[0]

    usable: list[tuple[Any, dict[str, Any]]] = []
    dry: list[tuple[Any, dict[str, Any]]] = []
    for item, props in weapons:
        ammo_type = props.get("ammo_type")
        if ammo_type and owned_ammo_count(owned_items, ammo_type) <= 0:
            dry.append((item, props))
        else:
            usable.append((item, props))
    pool = usable or dry
    return max(pool, key=lambda wp: _avg_weapon_damage(wp[1]))


def off_hand_equipped_weapon(
    equipped_items: list[Any], primary_item: Any | None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """(item, resolved_props) of the second weapon an opt-in two-weapon-
    fighting ("dual wield") attack should use, or (None, None) if no
    eligible second weapon is equipped.

    This engine has no SRD "light" weapon property at all (WEAPON_CATALOG
    carries none), and the real-world case this exists for -- Alden's
    Silver Sword + Steel Sword -- wouldn't qualify as "light" under strict
    RAW anyway. So the bar here is deliberately looser than RAW: any
    second equipped, non-broken, ONE-HANDED (not two_handed), MELEE (not
    ranged) weapon other than `primary_item` qualifies, regardless of
    "light". Among multiple candidates, the highest-average-damage one
    wins (ties: equip order) -- same tie-break as select_equipped_weapon.

    `primary_item` is the item select_equipped_weapon already chose for
    this character's normal attack(s). A two-handed or ranged primary
    weapon leaves no hand free for a second weapon, so this returns
    (None, None) immediately in that case."""
    if primary_item is None:
        return None, None
    primary_props = _resolved_props(primary_item)
    if primary_props.get("two_handed") or primary_props.get("ranged"):
        return None, None

    candidates: list[tuple[Any, dict[str, Any]]] = []
    for item in equipped_items:
        if item is primary_item:
            continue
        props = _resolved_props(item)
        if props.get("broken"):
            continue
        if (props.get("item_type") or item.item_type) != "weapon":
            continue
        if props.get("two_handed") or props.get("ranged"):
            continue
        candidates.append((item, props))
    if not candidates:
        return None, None
    return max(candidates, key=lambda wp: _avg_weapon_damage(wp[1]))


def _find_equipped_weapon_props(
    equipped_items: list[Any], owned_items: list[Any] | None = None,
) -> dict[str, Any] | None:
    """Resolved properties of the equipped weapon combat should use, or None
    (unarmed). See select_equipped_weapon for the ammo-aware auto-switch."""
    return select_equipped_weapon(equipped_items, owned_items)[1]


def equipped_weapon_ammo_type(
    equipped_items: list[Any], owned_items: list[Any] | None = None,
) -> str | None:
    """The ammo_type (PHASES.md Phase 32) the weapon combat will use requires
    to fire, or None for a melee weapon / unarmed / a ranged weapon that
    self-consumes (a thrown dart)."""
    weapon_props = _find_equipped_weapon_props(equipped_items, owned_items)
    return weapon_props.get("ammo_type") if weapon_props else None


def effective_weapon_identity(
    equipped_items: list[Any], owned_items: list[Any] | None = None,
) -> tuple[str | None, str | None, bool]:
    """(weapon_name, damage_type, ranged) for the same equipped, non-broken
    weapon effective_attack_stats/equipped_weapon_ammo_type already resolve
    -- (None, None, False) for unarmed. Mirrors _find_equipped_weapon_props's
    own "first non-broken equipped weapon" selection loop exactly (rather
    than calling it and losing the item's own name, which it doesn't
    return) so this can never disagree with which weapon those functions
    picked.

    Used to give combat narration something real to name-check (a
    "Pistol" vs a "Longsword") instead of inferring purely from genre
    context -- see app/combat/encounter.py's Combatant.from_player /
    TurnResult.to_narration_hint. `ranged` specifically exists so a MISS
    can be narrated as a shot going wide rather than "a parry" or "a
    dodge" -- confirmed real: the combat narrator's only miss instruction
    offered exactly those two options with no weapon-type conditioning at
    all, so a firearm miss could be narrated as if the bullet were
    physically deflected."""
    item, props = select_equipped_weapon(equipped_items, owned_items)
    if item is None:
        return None, None, False
    return item.name, props.get("damage_type"), bool(props.get("ranged"))


def effective_attack_stats(
    str_score: int, dex_score: int, proficiency_bonus: int,
    equipped_items: list[Any], owned_items: list[Any] | None = None,
) -> tuple[int, str]:
    """(attack_bonus, damage_dice) from the character's equipped, non-broken
    weapon. Falls back to an unarmed strike (STR mod + proficiency, "1d1"
    damage -- always exactly 1, matching 5e's flat unarmed-strike damage,
    but expressed as real dice notation since app.core.dice.parse_roll
    doesn't accept a bare "1") if nothing is equipped or the equipped
    weapon is broken -- this is what makes a broken or stolen weapon
    actually matter in combat, instead of every player using a hardcoded
    "1d8" regardless of gear. Confirmed live: a bare "1" here crashed the
    entire turn the moment the roll was actually needed (a hit, not a
    miss), with "Cannot parse dice notation: '1'" -- a fresh/unarmed
    character's very first successful attack in any encounter."""
    weapon_props = _find_equipped_weapon_props(equipped_items, owned_items)

    str_mod = ability_modifier(str_score)
    dex_mod = ability_modifier(dex_score)
    if weapon_props and weapon_props.get("ranged"):
        atk_mod = dex_mod + proficiency_bonus  # ranged weapons always use DEX
    elif weapon_props and weapon_props.get("finesse"):
        atk_mod = max(str_mod, dex_mod) + proficiency_bonus  # finesse: better of the two
    else:
        atk_mod = str_mod + proficiency_bonus
    damage_dice = weapon_props.get("damage_dice", "1d1") if weapon_props else "1d1"

    # Magic weapon bonus (e.g. a "Longsword +1" from app/core/loot.py) --
    # an explicit numeric bonus on the item's own properties, not inferred
    # from its name, so it applies regardless of what the weapon is called.
    if weapon_props:
        atk_mod += int(weapon_props.get("attack_bonus", 0))
        dmg_bonus = int(weapon_props.get("damage_bonus", 0))
        if dmg_bonus:
            damage_dice = f"{damage_dice}+{dmg_bonus}"
    return atk_mod, damage_dice


def effective_ac(dex_score: int, equipped_items: list[Any]) -> int:
    """AC computed fresh from currently equipped, non-broken armor/shield --
    deliberately does not trust any previously-persisted armor_class value,
    so unequipping or breaking an item can't leave a stale bonus behind."""
    ac = 10 + ability_modifier(dex_score)
    for item in equipped_items:
        props = _resolved_props(item)
        if props.get("broken"):
            continue
        if (props.get("item_type") or item.item_type) != "armor":
            continue
        if props.get("is_bonus"):
            ac += calc_shield_bonus(props)
        else:
            ac = calc_ac_from_armor(props, dex_score)
    return ac


def infer_item_properties(name: str, item_type: str = "misc") -> dict[str, Any]:
    """Look up name against standard catalogs and return inferred properties.

    Falls back to a generic stat block when `item_type` is explicitly
    "weapon" or "armor" but the name matches no catalog entry -- e.g.
    LLM-imported or campaign-authored sci-fi/horror gear ("shock baton",
    "ion cannon") the fixed catalogs above have no name for. Without this,
    such an item resolved to {} and combat treated it as bare fists (see
    GENERIC_WEAPON_FALLBACK's docstring) with no visible error. Returns {}
    only when item_type itself is unknown/generic ("misc", "", "potion"
    miss, etc.) -- there's no safe generic guess for an untyped item.
    """
    name_lower = name.lower()

    # Weapons
    if item_type in ("weapon", "misc", ""):
        if name_lower in WEAPON_CATALOG:
            return {**WEAPON_CATALOG[name_lower], "item_type": "weapon"}
        # Substring match for names like "magical longsword +1"
        for weapon_name, props in WEAPON_CATALOG.items():
            if weapon_name in name_lower:
                return {**props, "item_type": "weapon"}
        if item_type == "weapon":
            return {**GENERIC_WEAPON_FALLBACK, "item_type": "weapon"}

    # Armors
    if item_type in ("armor", "misc", ""):
        if name_lower in ARMOR_CATALOG:
            return {**ARMOR_CATALOG[name_lower], "item_type": "armor"}
        for armor_name, props in ARMOR_CATALOG.items():
            if armor_name in name_lower:
                return {**props, "item_type": "armor"}
        if item_type == "armor":
            return {**GENERIC_ARMOR_FALLBACK, "item_type": "armor"}

    # Potions
    if item_type in ("potion", "consumable", "misc", ""):
        for slug, props in POTION_CATALOG.items():
            if slug in name_lower:
                return {**props, "item_type": "potion"}

    return {}
