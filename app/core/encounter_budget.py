"""5e encounter difficulty budgeting -- DMG Ch.3 "Building Combat
Encounters" (2014 Basic Rules Ch.13, same official SRD content, verified
against D&D Beyond's own SRD reproduction rather than trusted from memory --
see the CR-table precision lesson in RULESET_CONVERSION.md's caveat for why
that matters here).

Part of the paper-module project's Phase 1 (see UNRESOLVED_ITEMS.md) --
labels an encounter's difficulty on the page so a DM running from paper
knows what they're walking the party into, the same purpose this table
serves at a live table. Reuses app/combat/encounter.py's cr_xp() for
monster XP-by-CR values rather than duplicating that table a third time
(RULESET_CONVERSION.md's CR-stats section already declined to duplicate it
a second time, for the same reason: one source of truth, not three that
can quietly drift apart).
"""

from __future__ import annotations

from typing import Any, Literal

from app.combat.encounter import cr_xp
from app.core.ruleset_conversion import format_cr

Difficulty = Literal["trivial", "easy", "medium", "hard", "deadly"]

# (official, SRD, verified against D&D Beyond's own SRD reproduction of the
# DMG table -- not from memory) -- XP threshold PER CHARACTER at each level,
# for each difficulty tier. Party thresholds are the sum across every
# character's own level, not an average -- a level 3 and a level 7
# character do not have the same threshold.
_XP_THRESHOLDS_PER_CHARACTER: dict[int, dict[Difficulty, int]] = {
    1:  {"easy": 25,   "medium": 50,   "hard": 75,   "deadly": 100},
    2:  {"easy": 50,   "medium": 100,  "hard": 150,  "deadly": 200},
    3:  {"easy": 75,   "medium": 150,  "hard": 225,  "deadly": 400},
    4:  {"easy": 125,  "medium": 250,  "hard": 375,  "deadly": 500},
    5:  {"easy": 250,  "medium": 500,  "hard": 750,  "deadly": 1100},
    6:  {"easy": 300,  "medium": 600,  "hard": 900,  "deadly": 1400},
    7:  {"easy": 350,  "medium": 750,  "hard": 1100, "deadly": 1700},
    8:  {"easy": 450,  "medium": 900,  "hard": 1400, "deadly": 2100},
    9:  {"easy": 550,  "medium": 1100, "hard": 1600, "deadly": 2400},
    10: {"easy": 600,  "medium": 1200, "hard": 1900, "deadly": 2800},
    11: {"easy": 800,  "medium": 1600, "hard": 2400, "deadly": 3600},
    12: {"easy": 1000, "medium": 2000, "hard": 3000, "deadly": 4500},
    13: {"easy": 1100, "medium": 2200, "hard": 3400, "deadly": 5100},
    14: {"easy": 1250, "medium": 2500, "hard": 3800, "deadly": 5700},
    15: {"easy": 1400, "medium": 2800, "hard": 4300, "deadly": 6400},
    16: {"easy": 1600, "medium": 3200, "hard": 4800, "deadly": 7200},
    17: {"easy": 2000, "medium": 3900, "hard": 5900, "deadly": 8800},
    18: {"easy": 2100, "medium": 4200, "hard": 6300, "deadly": 9500},
    19: {"easy": 2400, "medium": 4900, "hard": 7300, "deadly": 10900},
    20: {"easy": 2800, "medium": 5700, "hard": 8500, "deadly": 12700},
}

# (official, SRD) -- encounter multiplier ladder by monster count. Index 1
# is the "normal" (3-5 character party) entry for a single monster; index 0
# (x0.5) is only ever reached via the "6+ characters" adjustment below, and
# is not itself one of the six count-based tiers a normal party ever lands
# on directly -- confirmed by the SRD's own examples for the party-size
# adjustment rule.
_MULTIPLIER_LADDER: list[float] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def _base_multiplier_index(monster_count: int) -> int:
    """Which rung of the ladder a monster count lands on for a normal
    (3-5 character) party. (official, SRD: 1->x1, 2->x1.5, 3-6->x2,
    7-10->x2.5, 11-14->x3, 15+->x4)"""
    if monster_count <= 1:
        return 1
    if monster_count == 2:
        return 2
    if monster_count <= 6:
        return 3
    if monster_count <= 10:
        return 4
    if monster_count <= 14:
        return 5
    return 6


def encounter_multiplier(monster_count: int, party_size: int) -> float:
    """(official, SRD) party-size-adjusted encounter multiplier.

    "Fewer than 3 characters: apply the next highest multiplier."
    "6 or more characters: use the next lowest multiplier."
    Both quoted directly from the SRD's own worked examples (a single foe
    goes from x1 to x1.5 for a small party, or to x0.5 for a large one) --
    this is a ladder shift by one rung, clamped at both ends since the SRD
    text names no multiplier below x0.5 or above x4.
    """
    index = _base_multiplier_index(monster_count)
    if party_size < 3:
        index = min(index + 1, len(_MULTIPLIER_LADDER) - 1)
    elif party_size >= 6:
        index = max(index - 1, 0)
    return _MULTIPLIER_LADDER[index]


def party_thresholds(party_levels: list[int]) -> dict[Difficulty, int]:
    """Sum of each difficulty's per-character threshold across the whole
    party. NOT an average times party size -- a level 3 and a level 7
    character do not have the same threshold, so this sums each
    character's own row rather than assuming a uniform level."""
    totals: dict[Difficulty, int] = {"easy": 0, "medium": 0, "hard": 0, "deadly": 0}
    for level in party_levels:
        clamped = max(1, min(20, level))
        row = _XP_THRESHOLDS_PER_CHARACTER[clamped]
        for tier in totals:
            totals[tier] += row[tier]  # type: ignore[literal-required]
    return totals


def classify_encounter(monster_crs: list[str | float], party_levels: list[int]) -> dict[str, Any]:
    """Classify an encounter's difficulty for the given party.

    `monster_crs` accepts either CR strings ("1/2") or floats (0.5) --
    normalized via app.core.ruleset_conversion's parse_cr/format_cr so this
    stays consistent with how the rest of this codebase already stores CR
    (app/campaign_loader/loader.py keeps it as a string like "1/2").

    Returns the classification plus every intermediate number, so a caller
    building a paper-module encounter table (this function's actual reason
    for existing -- Phase 1 of the paper-module project, see
    UNRESOLVED_ITEMS.md) can show its work on the page rather than just a
    single opaque difficulty word.
    """
    cr_strings = [
        cr if isinstance(cr, str) else format_cr(cr)
        for cr in monster_crs
    ]
    total_xp = sum(cr_xp(cr) for cr in cr_strings)
    multiplier = encounter_multiplier(len(monster_crs), len(party_levels))
    adjusted_xp = round(total_xp * multiplier)
    thresholds = party_thresholds(party_levels)

    if adjusted_xp >= thresholds["deadly"]:
        difficulty: Difficulty = "deadly"
    elif adjusted_xp >= thresholds["hard"]:
        difficulty = "hard"
    elif adjusted_xp >= thresholds["medium"]:
        difficulty = "medium"
    elif adjusted_xp >= thresholds["easy"]:
        difficulty = "easy"
    else:
        # Below the DMG's own lowest named tier. "Trivial" is common,
        # widely-used convention for this case, NOT official DMG wording --
        # the DMG itself simply doesn't name anything below Easy.
        difficulty = "trivial"

    return {
        "difficulty": difficulty,
        "total_xp": total_xp,
        "multiplier": multiplier,
        "adjusted_xp": adjusted_xp,
        "thresholds": thresholds,
        "monster_count": len(monster_crs),
        "party_size": len(party_levels),
    }
