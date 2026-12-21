"""Per-campaign pronunciation lexicon, read from campaign.yaml.

    pronunciations:
      mech: meck                          # a respelling both voice engines can say
      Zayna: ZAY-nuh
      bodega: {piper: "bəʊdˈeɪɡɐ", kokoro: "boh-DAY-guh"}     # exact phonemes for Piper, a respelling for Kokoro

A word may be followed by a plural "s" ("mechs"). Matching is whole-word and case-blind. Read at play time (so a
campaign already loaded needs no re-import) and fails open: a missing file or a bad entry means "no change".
Nothing here is global -- the engine's own list is empty -- so one story's words never leak into another's.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_cache: dict[str, tuple[float, list]] = {}
# (compiled pattern, IPA for Piper or None, respelling, plural ending for Piper's IPA)
Entry = tuple[re.Pattern, "str | None", str, str]


def parse_pronunciations(raw: Any) -> list[Entry]:
    """Entries from a `pronunciations:` mapping; anything unusable is skipped. Never raises."""
    out: list[Entry] = []
    if not isinstance(raw, dict):
        return out
    for word, value in raw.items():
        word = str(word).strip()
        if not word or len(word) > 40 or not re.fullmatch(r"[A-Za-z][A-Za-z'’ -]*", word):
            continue
        ipa = None
        if isinstance(value, dict):
            ipa = str(value.get("piper") or "").strip() or None
            respell = str(value.get("kokoro") or value.get("respell") or "").strip()
        else:
            respell = str(value or "").strip()
        if not respell and not ipa:
            continue
        if not respell:
            respell = word
        if len(respell) > 80:
            continue
        plural = "s" if ipa and ipa.rstrip("ː")[-1:] in "kptfθ" else "z"          # voiceless ending takes /s/, else /z/
        out.append((re.compile(r"\b(" + re.escape(word) + r")(s?)\b", re.IGNORECASE), ipa, respell, plural))
    return out


def load_pronunciations(template_name: str | None, campaigns_path: str = "campaigns") -> list[Entry]:
    if not template_name:
        return []
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    entries = parse_pronunciations(data.get("pronunciations") if isinstance(data, dict) else None)
    _cache[str(path)] = (mtime, entries)
    return entries


async def pronunciations_for_campaign(campaign_id: int | None) -> list[Entry]:
    """The lexicon of the campaign with this id (its template's campaign.yaml). Never raises."""
    if not campaign_id:
        return []
    try:
        from app.config import get_config
        from app.db.database import get_db
        from app.world.scene_art import get_campaign_template_name
        async with get_db() as db:
            template_name = await get_campaign_template_name(db, campaign_id)
        return load_pronunciations(template_name, get_config().campaigns_path)
    except Exception:
        return []
