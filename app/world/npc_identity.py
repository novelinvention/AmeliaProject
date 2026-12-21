"""Progressive NPC name disclosure -- MODULE MODE ONLY.

A party of fresh adventurers does not know a stranger's name on sight. So
in module-mode campaigns an NPC that carries an `appearance` string ("an
old tinker", "a lean man in dark robes") is shown to the player by that
description -- in the "who's here" panel, the "Also here:" line, and the
narrator's prompt -- until the party learns the name. A name becomes known
when:

  * the NPC is authored `known_from_start: true` (a public figure), or
  * the player types the name (they clearly already know it), or
  * the player has a conversation with them (they would introduce
    themselves).

Story mode is untouched: the protagonist plays an established character in
a world they know, so `resolve_display_names` always returns real names
there, and an NPC with no `appearance` (every NPC before this feature)
always shows its name in either mode.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Iterable

from app.world.story_progress import is_story_mode

logger = logging.getLogger(__name__)

_KEY = "known_npc_names"


async def _campaign_settings(db, campaign_id: int) -> dict:
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row or not row["settings"]:
        return {}
    try:
        return json.loads(row["settings"]) or {}
    except (TypeError, ValueError):
        return {}


async def known_npc_names(db, campaign_id: int) -> set[str]:
    """Names the party has learned so far (lower-cased for comparison)."""
    async with db.execute(
        "SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
        (campaign_id, _KEY),
    ) as cur:
        row = await cur.fetchone()
    if not row or not row["value"]:
        return set()
    try:
        return {str(n).strip().lower() for n in json.loads(row["value"]) if str(n).strip()}
    except (TypeError, ValueError):
        return set()


async def mark_npcs_known(db, campaign_id: int, *names: str) -> None:
    """Add one or more NPC names to the learned set. No-op for blanks.
    Never raises -- a failure here must not break a turn."""
    fresh = {str(n).strip() for n in names if str(n).strip()}
    if not fresh:
        return
    try:
        have = await known_npc_names(db, campaign_id)
        merged = sorted(have | {n.lower() for n in fresh})
        if merged == sorted(have):
            return
        await db.execute(
            "INSERT INTO world_state (campaign_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value",
            (campaign_id, _KEY, json.dumps(merged)),
        )
        await db.commit()
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("mark_npcs_known failed: %s", exc)


async def resolve_display_names(
    db, campaign_id: int, npcs: Iterable[Any], *, settings: dict | None = None,
) -> dict[str, str]:
    """Return {real_name: shown_name} for the given NPCs.

    shown_name == real_name unless ALL of:
      * the campaign is module mode,
      * the NPC has a non-empty `appearance`,
      * the NPC is not `known_from_start`,
      * the name is not in the learned set.
    """
    npcs = list(npcs)
    out = {getattr(n, "name", ""): getattr(n, "name", "") for n in npcs if getattr(n, "name", "")}
    if not out:
        return out
    if settings is None:
        settings = await _campaign_settings(db, campaign_id)
    if is_story_mode(settings):
        return out
    known = await known_npc_names(db, campaign_id)
    for n in npcs:
        name = getattr(n, "name", "")
        appearance = (getattr(n, "appearance", "") or "").strip()
        if not name or not appearance:
            continue
        if getattr(n, "known_from_start", False):
            continue
        if name.strip().lower() in known:
            continue
        out[name] = appearance
    return out


#: Words that never single out one NPC -- dropped when turning an
#: `appearance` string into addressable / attributable phrases. Kept in
#: sync with app/agents/narrator._APPEARANCE_STOPWORDS by intent.
_APPEARANCE_STOPWORDS = frozenset({
    "a", "an", "the", "old", "young", "elderly", "aged", "tall", "short",
    "lean", "stout", "thin", "big", "small", "large", "man", "woman", "men",
    "women", "boy", "girl", "lad", "fellow", "guy", "person", "figure",
    "someone", "stranger", "one", "with", "and", "in", "of", "his", "her",
    "their", "dark", "pale", "grey", "gray", "haired", "eyed", "looking",
    "dressed", "clad", "wearing", "who", "that", "this",
})


def appearance_aliases(appearance: str) -> list[str]:
    """Phrases a player / the narration might use for an NPC known only by
    their `appearance` -- "an old tinker" -> ["old tinker", "tinker",
    "the old tinker", "the tinker"]. Empty for a blank or all-stopword
    descriptor."""
    import re
    app = (appearance or "").strip().lower()
    if not app:
        return []
    toks = [
        t for t in re.findall(r"[a-z][a-z'-]+", app)
        if len(t) >= 4 and t not in _APPEARANCE_STOPWORDS
    ]
    if not toks:
        return []
    out: set[str] = set()
    for t in toks:
        out.add(t)
        out.add(f"the {t}")
    if len(toks) >= 2:
        phrase = f"{toks[-2]} {toks[-1]}"
        out.update({phrase, f"the {phrase}"})
    out.add(app)
    out.add(re.sub(r"^(?:the|a|an)\s+", "", app))
    # The leading noun phrase, stopwords and all -- this is what the
    # narration model actually writes most of the time ("the young woman
    # says", "the old man nods"), and appearance_alias_map's present-scene
    # disambiguation resolves it when several NPCs share the descriptor.
    head = re.sub(r"^(?:the|a|an)\s+", "", app)
    head = re.split(
        r"\s+(?:in|with|wearing|holding|carrying|clad|dressed|and|of)\s+",
        head, maxsplit=1)[0].strip()
    hw = head.split()
    if 2 <= len(hw) <= 4:
        out.update({head, f"the {head}"})
        bigram = " ".join(hw[-2:])
        out.update({bigram, f"the {bigram}"})
    return sorted(a for a in out if a)


def appearance_alias_map(npcs, present: Iterable[str] | None = None) -> dict[str, str]:
    """{alias-phrase (lower) -> canonical NPC name} for every NPC that has
    an `appearance`. A phrase claimed by two NPCs is normally dropped
    (ambiguous) -- but if exactly one of the claimants is `present` in the
    scene, it resolves to them. That is what lets the narration's generic
    "the young woman said" get the right voice when only one woman is in
    the room, even though three women on the roster share that descriptor."""
    present_lc = {str(p).strip().lower() for p in (present or []) if str(p).strip()}
    hits: dict[str, set[str]] = {}
    for n in npcs:
        name = n.get("name") if isinstance(n, dict) else getattr(n, "name", "")
        app = n.get("appearance") if isinstance(n, dict) else getattr(n, "appearance", "")
        if not name or not app:
            continue
        for a in appearance_aliases(app):
            hits.setdefault(a, set()).add(name)
    out: dict[str, str] = {}
    for a, v in hits.items():
        if len(v) == 1:
            out[a] = next(iter(v))
        elif present_lc:
            here = [name for name in v if name.strip().lower() in present_lc]
            if len(here) == 1:
                out[a] = here[0]
    return out


def apply_display(names: list[str], display: dict[str, str]) -> list[str]:
    """Map a list of real names through a {real: shown} dict, de-duplicating
    while preserving order (two 'a guard' entries collapse to one)."""
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        shown = display.get(n, n)
        if shown.lower() in seen:
            continue
        seen.add(shown.lower())
        out.append(shown)
    return out
