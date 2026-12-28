"""Per-campaign scene art -- the manifest tools/scene_art.py writes
(location backgrounds + NPC portrait cutouts, see SCENE_ART.md) and the
lookup this project's engine needs to serve it.

Mirrors app/world/language_settings.py's exact read pattern: campaigns.
settings["template_name"] (app/campaign_loader/loader.py) is the only
link at runtime from a DB campaign_id back to its source folder under
campaigns/ -- that folder is where tools/scene_art.py wrote art/manifest.
json and the actual PNGs.

Everything here fails open, on purpose (see SCENE_ART.md's own rule): a
campaign with no art/ folder, a missing/unreadable manifest.json, or no
template_name at all (a campaign created some other way) all resolve to
"no art for this campaign" rather than an error -- the game must play
identically whether or not this optional art pack exists.
"""

from __future__ import annotations

import json
from pathlib import Path


async def get_campaign_template_name(db, campaign_id: int) -> str | None:
    """The campaigns/<name> folder this campaign was loaded from, or None
    if it wasn't loaded from a template at all (or the row doesn't exist)."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return None
    try:
        settings = json.loads(row["settings"] or "{}")
    except (TypeError, ValueError):
        return None
    name = settings.get("template_name")
    return str(name) if name else None


def art_dir_for(template_name: str | None, campaigns_path: str = "campaigns") -> Path | None:
    """The campaigns/<template_name>/art directory, or None when there's
    no template name to resolve at all. Existence is NOT checked here --
    callers (load_art_manifest, the file-serving endpoint) each handle a
    missing directory as the ordinary "no art yet" case, not an error."""
    if not template_name:
        return None
    return Path(campaigns_path) / template_name / "art"


def load_art_manifest(template_name: str | None, campaigns_path: str = "campaigns") -> dict:
    """The {"locations": {...}, "npcs": {...}} manifest tools/scene_art.py
    wrote, or {"locations": {}, "npcs": {}} for any reason it can't be
    read -- no art pack yet, a run that only got partway through (a
    genuinely partial manifest is still valid and returned as-is), a
    corrupt file. Never raises."""
    empty = {"locations": {}, "npcs": {}}
    art_dir = art_dir_for(template_name, campaigns_path)
    if art_dir is None:
        return empty
    manifest_path = art_dir / "manifest.json"
    try:
        data = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return empty
    if not isinstance(data, dict):
        return empty
    locations = data.get("locations")
    npcs = data.get("npcs")
    monsters = data.get("monsters")
    out = {
        "locations": locations if isinstance(locations, dict) else {},
        "npcs": npcs if isinstance(npcs, dict) else {},
    }
    if isinstance(monsters, dict) and monsters:        # creature pictures, keyed by the creature's name as a slug
        out["monsters"] = monsters
    cover = data.get("cover") if isinstance(data.get("cover"), str) else "cover.png"   # About and ending screens
    if (art_dir / cover).is_file():
        out["cover"] = cover
    return out


def resolve_art_file(template_name: str | None, campaigns_path: str, relative_path: str) -> Path | None:
    """The real, on-disk path for `relative_path` (as it appears in the
    manifest, e.g. "locations/harbor_office.png") inside this campaign's
    art/ folder -- or None if there's no such campaign, the path tries to
    escape the art/ folder (a `..` segment or an absolute path), or the
    file doesn't exist. This is the one security boundary in this module:
    `relative_path` comes straight from an HTTP request, unlike
    `template_name` (always read from our own DB row, never user input)."""
    art_dir = art_dir_for(template_name, campaigns_path)
    if art_dir is None:
        return None
    art_dir = art_dir.resolve()
    candidate = (art_dir / relative_path).resolve()
    if art_dir != candidate and art_dir not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate
