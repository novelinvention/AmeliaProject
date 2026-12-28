"""Extra "About this book" details read straight from campaign.yaml (so a campaign already loaded shows
them without a re-import): the author's web page (`author_url`) and the music credits (`music.credits`, the
structured list; `music.credit`, the older single line) and a `dedication` shown at the foot of the page.
Same fail-open approach as app/world/campaign_music.py -- anything missing or odd just means "no link"."""

from __future__ import annotations

from pathlib import Path

import yaml

from app.world.music_credits import clean_music_credits
from app.world.safe_url import safe_web_url  # noqa: F401  (re-exported: callers import it from here)

_cache: dict[str, tuple[float, dict]] = {}


def load_about_extras(template_name: str | None, campaigns_path: str = "campaigns") -> dict:
    """{"author_url": str|None, "music_credit": str, "music_credits": [entry, ...], "cover_title": str,
    "cover_author": str, "dedication": str}. cover_title / cover_author are the optional campaign.yaml lines printed on the book cover
    (empty: the game falls back to the campaign name and author). Never raises."""
    empty = {"author_url": None, "music_credit": "", "music_credits": [], "cover_title": "", "cover_author": "", "author_url_label": "", "dedication": ""}
    if not template_name:
        return empty
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return empty
    if not isinstance(data, dict):
        return empty
    music = data.get("music") if isinstance(data.get("music"), dict) else {}
    extras = {
        "author_url": safe_web_url(data.get("author_url")),
        "author_url_label": str(data.get("author_url_label") or "").strip()[:60],
        "music_credit": str(music.get("credit") or ""),
        "music_credits": clean_music_credits(music.get("credits")),
        "cover_title": str(data.get("cover_title") or "").strip()[:80],
        "cover_author": str(data.get("cover_author") or "").strip()[:60],
        "dedication": str(data.get("dedication") or "").strip()[:500],
    }
    _cache[str(path)] = (mtime, extras)
    return extras
