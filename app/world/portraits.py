"""Which picture each person or creature shows right now.

Two things are laid over a campaign's art manifest (app/world/scene_art.py):

1. Creature names. The manifest may key a creature's picture by its encounter `ref` ("pale_woman") while the game
   shows its name ("Pale Woman of the Moonlight"); the name is added as a second key.

2. The campaign's second portraits, from an optional top-level block in campaign.yaml:

       portraits:
         Count Dracula:                      # an NPC name, or a creature's ref or name
           - image: npcs/count_fangs.png     # a path inside art/
             when: {from_chapter: The Prisoner}
         pale_woman:
           - image: monsters/pale_fangs.png
             when: {in_combat: true}

   `from_chapter`: the story has reached that chapter. `in_combat`: that person or creature is in a fight that is
   running. Every condition in one `when` must hold; the last entry that holds wins. An entry with no condition,
   an unknown condition or a missing picture is ignored, leaving the ordinary portrait.

Read at play time, so a game already in progress needs no re-import. Fails open, like all art.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from app.world.scene_art import resolve_art_file

_cache: dict[str, tuple[float, dict]] = {}
_CONDITIONS = {"from_chapter", "in_combat"}
_COPY_NUMBER = re.compile(r"\s*\(\d+\)\s*$")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _COPY_NUMBER.sub("", str(name)).lower()).strip("_")


def _campaign_data(template_name: str, campaigns_path: str) -> dict:
    """{"rules": {key: [rule, ...]}, "creatures": [(name, ref), ...], "chapters": [title, ...]}. Never raises."""
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        data = yaml.safe_load(path.read_text()) or {}
        creatures = []
        for loc in data.get("locations") or []:
            for enc in loc.get("encounters") or (loc.get("state") or {}).get("encounters") or []:
                for c in enc.get("creatures") or []:
                    ref = str(c.get("ref") or "").strip()
                    if ref:
                        creatures.append((str(c.get("name") or ref), ref))
        rules = data.get("portraits")
        out = {
            "rules": rules if isinstance(rules, dict) else {},
            "creatures": creatures,
            "chapters": [str(c) for c in data.get("chapters") or []],
        }
    except (OSError, yaml.YAMLError, AttributeError, TypeError):
        return {"rules": {}, "creatures": [], "chapters": []}
    _cache[str(path)] = (mtime, out)
    return out


async def _fighting(db, campaign_id: int) -> set[str]:
    """Slugs of everyone on the other side of a running fight."""
    async with db.execute(
        "SELECT participants FROM combat_encounters WHERE campaign_id = ? AND is_active = 1", (campaign_id,)
    ) as cur:
        rows = await cur.fetchall()
    out: set[str] = set()
    for row in rows:
        try:
            for c in json.loads(row["participants"] or "[]"):
                if c.get("combatant_type") != "player":
                    out.add(_slug(c.get("name") or ""))
        except (TypeError, ValueError, AttributeError):
            continue
    return out


async def apply_portraits(db, campaign_id: int, manifest: dict, template_name: str | None,
                          campaigns_path: str = "campaigns") -> dict:
    """`manifest` with creature names added and the second portraits that apply now swapped in."""
    if not template_name:
        return manifest
    data = _campaign_data(template_name, campaigns_path)
    npcs = dict(manifest.get("npcs") or {})
    monsters = dict(manifest.get("monsters") or {})

    # manifest key -> every slug it answers to, so a swap reaches the creature under its ref and its names
    same: dict[str, set[str]] = {}
    for name, ref in data["creatures"]:
        same.setdefault(ref, {ref}).add(_slug(name))
    for ref, keys in same.items():
        have = next((monsters[k] for k in (ref, *sorted(keys)) if k in monsters), None)
        if have is not None:
            for key in keys:
                monsters.setdefault(key, have)

    if data["rules"]:
        from app.world.chapters import get_current_chapter_index

        chapter = await get_current_chapter_index(db, campaign_id)
        fighting = await _fighting(db, campaign_id)
        for who, rules in data["rules"].items():
            who = str(who)
            keys = next((k for ref, k in same.items() if who == ref or _slug(who) in k), {_slug(who)})
            image = None
            for rule in rules if isinstance(rules, list) else []:
                if not isinstance(rule, dict):
                    continue
                when = rule.get("when")
                if not isinstance(when, dict) or not when or set(when) - _CONDITIONS:
                    continue
                if "from_chapter" in when:
                    title = str(when["from_chapter"])
                    if title not in data["chapters"] or chapter < data["chapters"].index(title):
                        continue
                if "in_combat" in when and bool(when["in_combat"]) != bool((keys | {_slug(who)}) & fighting):
                    continue
                path = str(rule.get("image") or "")
                if path and resolve_art_file(template_name, campaigns_path, path):
                    image = path
            if not image:
                continue
            if who in npcs:
                npcs[who] = {"default": image}
            for key in keys:
                if key in monsters:
                    monsters[key] = image

    out = {**manifest, "npcs": npcs}
    if monsters:
        out["monsters"] = monsters
    return out
