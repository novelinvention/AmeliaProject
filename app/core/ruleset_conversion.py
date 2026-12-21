"""Convert a monster/NPC's core combat numbers between D&D editions.

See RULESET_CONVERSION.md (repo root) for the full reference this module
implements: sources, exact formulas, and — importantly — which formulas are
**official** (from Wizards of the Coast's own "Conversions to 5th Edition
D&D" guide) versus **derived** (this module algebraically inverting an
official formula to go the opposite direction, since the official guide
only ever converts INTO 5e) versus **approximate** (no single reliable
source agreed on exact numbers, so a documented smooth approximation is
used instead of risking a silently-wrong hardcoded table).

Scope: content/export only, per the decision this was built against — this
never touches the live combat engine (app/core/rules.py, app/combat/),
which stays 5e-shaped regardless of what edition a campaign's paper export
targets. This module exists to generate/format stat blocks in a chosen
edition's own conventions, and to re-express existing narratively-invented
stats (see tools/import_adventure.py's story-mode NPC hp/ac/cr invention)
in a different edition's terms.

Architecture: every conversion routes THROUGH 5e as a canonical pivot
representation (CanonicalStats) rather than needing a separate formula for
every edition pair — same reasoning i18n libraries pivot through one
canonical form instead of an every-language-to-every-language table.
Converting 1e -> 3.5e is `from_canonical(to_canonical(stats, "1e"), "3.5e")`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Ruleset = Literal["1e", "2e", "3.5e", "5e", "5e2024"]
ConversionMethod = Literal["quick", "careful"]

# 1e and 2e are the same mechanical family (RULESET_CONVERSION.md's "1e vs.
# 2e" section) -- 2e just prints THAC0 directly where 1e expects an attack
# matrix lookup. Same for 5e/5e2024: identical math, different stat block
# presentation only (see that section's note). Treating both pairs as one
# family each is what lets this module cover 5 edition *names* with 3
# actually-distinct sets of conversion math.
_THAC0_FAMILY = {"1e", "2e"}
_MODERN_5E_FAMILY = {"5e", "5e2024"}


@dataclass
class CanonicalStats:
    """The 5e-shaped pivot representation every conversion routes through.

    `notes` collects anything a caller should see but that doesn't change
    control flow -- a value that got clamped to an official cap, a field
    that couldn't be derived from what was given, etc. Same "never fail
    silently, never crash on a gap" philosophy as this codebase's other
    fail-open reporting (e.g. app/world/chapters.py's gate functions,
    tools/import_adventure.py's check_story_progression warnings).
    """
    ac: int
    attack_bonus: int
    save_dc: int
    hp: int | None = None
    damage_per_round: int | None = None
    cr: float | None = None
    proficiency_bonus: int | None = None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# CR / proficiency (5e-side only -- 1e/2e/3.5e have no CR concept at all)
# ---------------------------------------------------------------------------

# (official, high confidence) -- identical shape to the character-level
# proficiency table, extremely widely and consistently reproduced.
_PROFICIENCY_BY_CR: list[tuple[float, int]] = [
    (4, 2), (8, 3), (12, 4), (16, 5), (20, 6), (24, 7), (28, 8), (30, 9),
]


def proficiency_bonus_for_cr(cr: float) -> int:
    """5e proficiency bonus for a given Challenge Rating. (official)"""
    for ceiling, bonus in _PROFICIENCY_BY_CR:
        if cr <= ceiling:
            return bonus
    return 9


def parse_cr(cr_str: str) -> float:
    """'1/2' -> 0.5, '3' -> 3.0 -- matches how this codebase already stores
    challenge_rating as a string (see app/campaign_loader/loader.py)."""
    cr_str = (cr_str or "0").strip()
    if "/" in cr_str:
        num, den = cr_str.split("/", 1)
        return float(num) / float(den)
    return float(cr_str)


def format_cr(cr: float) -> str:
    """Inverse of parse_cr -- 0.5 -> '1/2', 3.0 -> '3'."""
    for frac, val in ((0.125, "1/8"), (0.25, "1/4"), (0.5, "1/2")):
        if abs(cr - frac) < 1e-9:
            return val
    return str(int(cr)) if cr == int(cr) else str(cr)


def approximate_cr_stats(cr: float) -> dict[str, Any]:
    """AC / attack bonus / save DC for a given CR. APPROXIMATE, not the DMG
    p.274 table verbatim -- see RULESET_CONVERSION.md's CR caveat: two
    independently-scraped reproductions of that table disagreed with each
    other on the CR 0-1 rows during research for this module, so rather
    than risk a silently-wrong hardcoded transcription, this interpolates
    between anchor points that DID agree across sources. For anything
    balance-critical, read DMG p.274 directly instead of trusting this.
    """
    anchors: list[tuple[float, int, int, int]] = [
        # (cr, ac, attack_bonus, save_dc)
        (0, 12, 2, 12),
        (1, 13, 3, 13),
        (5, 15, 6, 15),
        (10, 17, 7, 16),
        (20, 19, 10, 19),
        (30, 21, 14, 23),
    ]
    if cr <= anchors[0][0]:
        _, ac, atk, dc = anchors[0]
        return {"ac": ac, "attack_bonus": atk, "save_dc": dc, "approximate": True}
    if cr >= anchors[-1][0]:
        _, ac, atk, dc = anchors[-1]
        return {"ac": ac, "attack_bonus": atk, "save_dc": dc, "approximate": True}
    for (cr_lo, ac_lo, atk_lo, dc_lo), (cr_hi, ac_hi, atk_hi, dc_hi) in zip(anchors, anchors[1:]):
        if cr_lo <= cr <= cr_hi:
            t = (cr - cr_lo) / (cr_hi - cr_lo)
            return {
                "ac": round(ac_lo + t * (ac_hi - ac_lo)),
                "attack_bonus": round(atk_lo + t * (atk_hi - atk_lo)),
                "save_dc": round(dc_lo + t * (dc_hi - dc_lo)),
                "approximate": True,
            }
    raise AssertionError("unreachable -- anchors list is sorted and covers cr's range")


# ---------------------------------------------------------------------------
# TO canonical (5e-shaped) FROM a given edition
# ---------------------------------------------------------------------------

def to_canonical(stats: dict[str, Any], source: Ruleset, method: ConversionMethod = "careful") -> CanonicalStats:
    """Convert edition-specific stats into the 5e-shaped pivot.

    Expected `stats` keys depend on `source` and `method` -- see
    RULESET_CONVERSION.md's per-edition sections for exactly which official
    formula each path implements:

    source="1e"/"2e", method="careful": {"thac0": int, "ac": int (descending)}
    source="1e"/"2e", method="quick":   {"hd": float, "ac": int (descending)}
    source="3.5e":                      {"ac": int, "ability_modifier": int}
                                         (optionally "touch_ac"/"flatfooted_ac"
                                         for the touch/full-average form)
    source="5e"/"5e2024":               {"ac": int, "attack_bonus": int,
                                         "save_dc": int, ...} (pass-through)
    """
    notes: list[str] = []

    if source in _THAC0_FAMILY:
        old_ac = stats["ac"]
        # (official) AC formula is the SAME regardless of method -- the
        # WotC guide only ever specifies one descending-to-ascending AC
        # conversion (under "Quick Conversions"), and it doesn't depend on
        # whether THAC0 or HD is what's driving the attack-bonus half; an
        # earlier version of this function used a different, uncited
        # "20 - AC" formula for the THAC0 path specifically, which quietly
        # produced a different AC for the exact same source armor class
        # depending on which method flag was passed -- fixed so both paths
        # agree, since nothing about AC conversion is actually THAC0- vs.
        # HD-specific.
        ac = min(19 - old_ac, 22)
        if method == "careful" and "thac0" in stats:
            # (official for AC; the THAC0-to-attack-bonus step itself is a
            # separately-sourced, non-WotC-document community formula --
            # see RULESET_CONVERSION.md's careful-conversion section) --
            # most natural for 2e, where THAC0 is printed on the stat block
            # directly rather than needing HD.
            thac0 = stats["thac0"]
            attack_bonus = 20 - thac0
            save_dc = 10 + stats.get("ability_modifier", 0)
        else:
            # (official) "quick conversion" -- HD-based, for when only
            # descending AC + Hit Dice are known (typical 1e shorthand,
            # where THAC0 usually isn't printed at all).
            hd = stats.get("hd")
            if hd is None:
                raise ValueError(
                    "1e/2e quick conversion needs 'hd' when 'thac0' isn't given "
                    "-- see RULESET_CONVERSION.md's 1e/2e quick-conversion section"
                )
            attack_bonus = min(hd / 2 + 2, 12)
            save_dc = min(8 + hd / 2, 20)
            if ac == 22 or attack_bonus == 12 or save_dc == 20:
                notes.append("one or more values hit the official conversion's cap")
        return CanonicalStats(
            ac=round(ac), attack_bonus=round(attack_bonus), save_dc=round(save_dc),
            hp=stats.get("hp"), notes=notes,
        )

    if source == "3.5e":
        if "touch_ac" in stats and "flatfooted_ac" in stats:
            ac = (stats["touch_ac"] + stats["flatfooted_ac"]) / 2
        else:
            # (official) "or 20 percent lower than in third edition"
            ac = stats["ac"] * 0.8
        ac = min(ac, 22)
        ability_mod = stats.get("ability_modifier", 0)
        attack_bonus = ability_mod + 3
        save_dc = 10 + ability_mod
        return CanonicalStats(
            ac=round(ac), attack_bonus=round(attack_bonus), save_dc=round(save_dc),
            hp=stats.get("hp"), notes=notes,
        )

    if source in _MODERN_5E_FAMILY:
        # Already canonical -- 5e/5e2024 share math (see module docstring),
        # this is a validated pass-through, not a real conversion.
        cr = stats.get("cr")
        prof = stats.get("proficiency_bonus")
        if prof is None and cr is not None:
            prof = proficiency_bonus_for_cr(cr)
        return CanonicalStats(
            ac=stats["ac"], attack_bonus=stats["attack_bonus"], save_dc=stats["save_dc"],
            hp=stats.get("hp"), damage_per_round=stats.get("damage_per_round"),
            cr=cr, proficiency_bonus=prof, notes=notes,
        )

    raise ValueError(f"unknown source ruleset: {source!r}")


# ---------------------------------------------------------------------------
# FROM canonical (5e-shaped) TO a given edition
# ---------------------------------------------------------------------------

def from_canonical(canonical: CanonicalStats, target: Ruleset) -> dict[str, Any]:
    """Render the pivot's 5e-shaped numbers into a target edition's terms.

    Every non-5e direction here is DERIVED (algebraic inversion of the
    official into-5e formula), not independently sourced -- WotC's guide
    never documents converting OUT of 5e. See RULESET_CONVERSION.md's
    "Reverse (derived, not official)" notes for each edition.
    """
    if target in _THAC0_FAMILY:
        return {
            "ac_descending": 19 - canonical.ac,
            "thac0": 20 - canonical.attack_bonus,
            "hd_estimate": round(2 * (canonical.attack_bonus - 2), 1),
            "hp": canonical.hp,
            "notes": list(canonical.notes) + [
                "hd_estimate and thac0 are two independent derivations of the "
                "same underlying value and won't always agree exactly -- prefer "
                "thac0 if the target is specifically 2e (which prints it), "
                "hd_estimate if the target is 1e (which prints HD)."
            ],
        }

    if target == "3.5e":
        return {
            # Undoing the "20% lower" rule, since the touch/flatfooted-average
            # form isn't cleanly invertible without both those values --
            # RULESET_CONVERSION.md's 3.5e section notes this tool always
            # uses the flat-20% form in both directions for consistency.
            "ac": round(canonical.ac / 0.8),
            "ability_modifier_estimate": canonical.attack_bonus - 3,
            "hp": canonical.hp,
            "notes": list(canonical.notes),
        }

    if target in _MODERN_5E_FAMILY:
        result: dict[str, Any] = {
            "ac": canonical.ac, "attack_bonus": canonical.attack_bonus,
            "save_dc": canonical.save_dc, "hp": canonical.hp,
            "damage_per_round": canonical.damage_per_round,
            "cr": canonical.cr, "proficiency_bonus": canonical.proficiency_bonus,
            "notes": list(canonical.notes),
        }
        if target == "5e2024":
            result["notes"].append(
                "5e2024 stat blocks list initiative explicitly in the header "
                "and ability modifiers before scores -- presentation only, "
                "see RULESET_CONVERSION.md's 5e-2014-vs-2024 section; numbers "
                "here are unchanged from 5e."
            )
        return result

    raise ValueError(f"unknown target ruleset: {target!r}")


def convert(stats: dict[str, Any], source: Ruleset, target: Ruleset, method: ConversionMethod = "careful") -> dict[str, Any]:
    """Convenience wrapper: to_canonical then from_canonical in one call.
    A no-op-shaped pass-through when source and target are the same family
    (e.g. "5e" -> "5e2024"), since both directions still go through the
    pivot -- cheap, and keeps this function's behavior uniform rather than
    special-casing same-family pairs.
    """
    return from_canonical(to_canonical(stats, source, method), target)


# ---------------------------------------------------------------------------
# Traps/hazards (5e only -- official, SRD text; no equivalent framework
# exists in 1e/2e/3.5e, which handle this via pure GM improvisation)
# ---------------------------------------------------------------------------

TrapDanger = Literal["setback", "dangerous", "deadly"]

_TRAP_SAVE_DC_AND_ATTACK: dict[TrapDanger, tuple[tuple[int, int], tuple[int, int]]] = {
    "setback":   ((10, 11), (3, 5)),
    "dangerous": ((12, 15), (6, 8)),
    "deadly":    ((16, 20), (9, 12)),
}

_DAMAGE_SEVERITY_BY_LEVEL: list[tuple[int, int, dict[TrapDanger, str]]] = [
    (1, 4,   {"setback": "1d10", "dangerous": "2d10",  "deadly": "4d10"}),
    (5, 10,  {"setback": "2d10", "dangerous": "4d10",  "deadly": "10d10"}),
    (11, 16, {"setback": "4d10", "dangerous": "10d10", "deadly": "18d10"}),
    (17, 20, {"setback": "10d10", "dangerous": "18d10", "deadly": "24d10"}),
]


def trap_stats(danger: TrapDanger, character_level: int) -> dict[str, Any]:
    """5e trap Save DC / attack bonus range and damage dice for a given
    danger tier and character level. (official, SRD text) -- see
    RULESET_CONVERSION.md's Traps/hazards section."""
    dc_range, attack_range = _TRAP_SAVE_DC_AND_ATTACK[danger]
    damage = None
    for lo, hi, table in _DAMAGE_SEVERITY_BY_LEVEL:
        if lo <= character_level <= hi:
            damage = table[danger]
            break
    if damage is None:
        # Above/below the documented 1-20 range -- fail open with the
        # nearest tier rather than raise, same philosophy as this
        # codebase's other gate functions.
        damage = _DAMAGE_SEVERITY_BY_LEVEL[0 if character_level < 1 else -1][2][danger]
    return {"save_dc_range": dc_range, "attack_bonus_range": attack_range, "damage_dice": damage}


# ---------------------------------------------------------------------------
# Treasure (official)
# ---------------------------------------------------------------------------

def compress_magic_item_bonus(old_bonus: int, legendary: bool = False) -> int:
    """Cap an earlier edition's (often higher) magic item bonus down to 5e's
    range. (official) -- "the highest bonus in fifth edition is usually +3,
    although a particularly mighty legendary item could confer a +4 bonus."
    Deliberately compresses rather than preserves: WotC's own guidance is
    that even a +1 weapon in 5e "makes a similar character better," so a
    high source-edition bonus does not need to survive intact.
    """
    cap = 4 if legendary else 3
    return max(0, min(old_bonus, cap))
