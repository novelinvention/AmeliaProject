"""Deterministic hp/ac/cr assignment for story-mode NPCs -- Phase 2 of
EXTRACTION_REARCHITECTURE_PLAN.md.

Separate from app/core/stat_table.py on purpose: that module renders
already-known stats into a target D&D edition's own column conventions
(the paper-module/ruleset-conversion project, a different concern). This
module INVENTS the stats in the first place, for the story-mode case
where prose fiction never states game mechanics at all -- the same job
`prompts/importer/story_chunk_extract.txt` currently asks an LLM to do
per-NPC ("Invent plausible D&D 5e values from the character's narrative
weight"), replaced here with a keyword-scored lookup table so the result
is reproducible and never blank.

Confirmed real bug this closes: real bakeoff runs against this project's
own source material produced NPCs with AC 0 / CR 0 simply because the
model never emitted a valid value for a particular chunk mentioning them
-- not because CR 0 was the right call, but because nothing was ever
computed at all. A deterministic function of the entity's own text always
returns a complete, in-range triple; it can be a bad GUESS at narrative
weight, but it can never be blank or invalid the way an inconsistent LLM
call can.

Uses the exact 3 tiers already spelled out in story_chunk_extract.txt's
own NPC section, not a fresh judgment call:
  - civilian: hp 4-10, ac 10-12, cr 0-1/8
  - capable:  hp 20-50, ac 12-15, cr 1-3
  - major:    hp 50-150, ac 14-18, cr 4-10
"""

from __future__ import annotations

import re
from typing import Any

# Violence/threat vocabulary used to score narrative danger. Deliberately a
# curated list, same honest-limitation spirit as
# tools/deterministic_extract.py's generic-noun list -- a book using
# unusual danger vocabulary this list doesn't cover will under-score, never
# over-score (an unrecognized word contributes nothing, rather than a
# false positive skewing a harmless character toward "major").
_THREAT_KEYWORDS = {
    "attack", "attacked", "attacks", "attacking",
    "kill", "killed", "kills", "killing",
    "fight", "fought", "fighting",
    "sword", "blade", "dagger", "claws", "fangs",
    "dangerous", "powerful", "feared", "fearsome", "terrifying",
    "monster", "monstrous", "beast", "demon", "creature",
    "warrior", "battle", "strike", "struck", "wound", "wounded",
    "blood", "threat", "threatened", "enemy", "villain",
    "curse", "cursed", "slay", "slain", "deadly", "menacing", "ferocious",
}

_TIER_ORDER = ("civilian", "capable", "major")

_TIER_RANGES: dict[str, dict[str, Any]] = {
    "civilian": {"hp": (4, 10), "ac": (10, 12), "cr_options": ["0", "1/8"]},
    "capable":  {"hp": (20, 50), "ac": (12, 15), "cr_options": ["1", "2", "3"]},
    "major":    {"hp": (50, 150), "ac": (14, 18),
                 "cr_options": ["4", "5", "6", "7", "8", "9", "10"]},
}

# Score thresholds separating the 3 tiers, and the [lo, hi) score band
# each tier occupies -- used to interpolate WITHIN a tier's numeric range
# (see assign_npc_stats) rather than collapsing every NPC in a tier to the
# same flat midpoint, while remaining fully deterministic (no randomness
# anywhere in this module -- same name+text always produces the same
# stats, which is the whole point over an LLM's run-to-run variance).
# Bounds deliberately don't land exactly on either cap used in
# _threat_score below (0.25 frequency cap, 2.0 keyword-component cap) --
# an earlier version used 0.3 here and a 0.3 frequency cap, so a
# frequently-but-harmlessly-mentioned NPC (0 threat keywords, capped
# frequency boost) landed EXACTLY on the civilian/capable boundary and
# tipped into "capable" on a >= comparison. Confirmed real by test.
_TIER_SCORE_BOUNDS: dict[str, tuple[float, float]] = {
    "civilian": (0.0, 0.3),
    "capable": (0.3, 1.0),
    "major": (1.0, 3.0),
}


def _threat_score(entity_name: str, text: str) -> float:
    """A narrative-danger score for `entity_name`: threat-keyword hits
    within a small sentence window around each mention, saturating rather
    than normalized by mention count, plus a small, separately-capped
    boost from raw mention frequency.

    Deliberately NOT "keyword hits divided by mention count" (an earlier
    version did this and it was confirmed too volatile: a single sentence
    packed with 3 threat words and only 1 mention produced a maxed-out
    score, incorrectly landing a merely "capable" character in "major").
    Deliberately NOT same-sentence-only either -- confirmed real against
    this project's own source material that the sentence directly
    naming a character and the sentence describing their violence are
    often adjacent, not the same one (e.g. "The pockmarked man grabbed
    him. The sword hissed in its sheath." -- the weapon draw is a
    separate sentence from the name). A ±1-sentence window catches this
    without requiring every relevant detail to share the exact sentence
    the name appears in.
    """
    if not entity_name.strip():
        return 0.0
    sentences = re.split(r"(?<=[.!?])\s+", text)
    name_lower = entity_name.lower()
    mention_indices = [i for i, s in enumerate(sentences) if name_lower in s.lower()]
    if not mention_indices:
        return 0.0

    counted_sentences: set[int] = set()
    for i in mention_indices:
        counted_sentences.update(range(max(0, i - 1), min(len(sentences), i + 2)))

    keyword_hits = sum(
        1 for j in counted_sentences for kw in _THREAT_KEYWORDS
        if kw in sentences[j].lower()
    )
    mentions = len(mention_indices)
    # Saturating, not normalized by mention count -- see docstring above
    # for why a per-mention density spiked too easily on short, dense text.
    keyword_component = min(keyword_hits / 6.0, 2.0)
    frequency_boost = min(mentions / 20.0, 0.25)
    return min(keyword_component + frequency_boost, 3.0)


def classify_npc_tier(entity_name: str, text: str) -> str:
    """"civilian" | "capable" | "major", from a deterministic threat score
    over every sentence mentioning `entity_name` in `text`. See module
    docstring for the tiers' own hp/ac/cr ranges.
    """
    score = _threat_score(entity_name, text)
    for tier in ("major", "capable"):
        lo, _hi = _TIER_SCORE_BOUNDS[tier]
        if score >= lo:
            return tier
    return "civilian"


def assign_npc_stats(entity_name: str, text: str) -> dict[str, Any]:
    """Deterministically assign {"tier", "hp", "ac", "cr"} for
    `entity_name` based on `text` -- never blank, never out of the tier's
    own documented range, and reproducible (same inputs always give the
    same outputs, unlike an LLM's per-call invention).

    hp/ac are linearly interpolated within the assigned tier's range by
    how strongly the score sits within that tier's own score band (not a
    flat midpoint for everyone in a tier) -- this is still a lookup table,
    just parameterized by the same score used for tier classification,
    not a second independent judgment call.
    """
    score = _threat_score(entity_name, text)
    tier = classify_npc_tier(entity_name, text)
    lo_score, hi_score = _TIER_SCORE_BOUNDS[tier]
    t = (score - lo_score) / (hi_score - lo_score) if hi_score > lo_score else 0.0
    t = max(0.0, min(t, 1.0))

    ranges = _TIER_RANGES[tier]
    hp_lo, hp_hi = ranges["hp"]
    ac_lo, ac_hi = ranges["ac"]
    cr_options: list[str] = ranges["cr_options"]
    cr_idx = min(int(t * len(cr_options)), len(cr_options) - 1)

    return {
        "tier": tier,
        "hp": round(hp_lo + t * (hp_hi - hp_lo)),
        "ac": round(ac_lo + t * (ac_hi - ac_lo)),
        "cr": cr_options[cr_idx],
    }
