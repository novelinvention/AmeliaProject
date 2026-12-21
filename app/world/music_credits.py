"""Structured music credits, read from campaign.yaml's `music.credits` and shown to the player.

Free music is usually Creative Commons "by": no payment or permission, but the player must be able to see who made
it. A campaign lists one entry per artist, with the titles it actually uses:

    music:
      credits:
        - artist: "Kevin MacLeod"
          url: "https://incompetech.com"                      # optional, plain http(s) only
          license: "CC BY 4.0"
          license_url: "https://creativecommons.org/licenses/by/4.0/"   # optional, plain http(s) only
          tracks: ["Dark Times", "Space Fighter Loop"]

The About window and the Music window both render this list (static/js/credits.js); a campaign with only the older
single-line `music.credit` keeps showing that line. Same fail-open approach as app/world/campaign_music.py: anything
missing or odd just means fewer lines, never an error, and a URL that is not plain http(s) is dropped.
"""

from __future__ import annotations

from typing import Any

from app.world.safe_url import safe_web_url

MAX_ENTRIES = 60
MAX_TRACKS = 60
_TEXT_LIMITS = {"artist": 120, "license": 80}
_TITLE_LIMIT = 120


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    return " ".join(str(value).split())[:limit]


def clean_music_credits(value: Any) -> list[dict]:
    """The list of credit entries, cleaned: [{artist, url, license, license_url, tracks}]. An entry with no artist is
    dropped; unsafe links become None; text is whitespace-collapsed and length-capped. Never raises."""
    if not isinstance(value, list):
        return []
    out: list[dict] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        artist = _text(item.get("artist"), _TEXT_LIMITS["artist"])
        if not artist:
            continue
        raw_tracks = item.get("tracks")
        tracks = []
        if isinstance(raw_tracks, list):
            for t in raw_tracks:
                title = _text(t, _TITLE_LIMIT)
                if title and title not in tracks:
                    tracks.append(title)
        out.append({
            "artist": artist,
            "url": safe_web_url(item.get("url")),
            "license": _text(item.get("license"), _TEXT_LIMITS["license"]),
            "license_url": safe_web_url(item.get("license_url")),
            "tracks": tracks[:MAX_TRACKS],
        })
        if len(out) >= MAX_ENTRIES:
            break
    return out
