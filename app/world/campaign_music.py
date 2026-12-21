"""Per-campaign background music, read straight from campaign.yaml.

A location may carry `music: "Some Track.mp3"`. An optional top-level block
sets the rest:

    music:
      default: "Floating Cities.mp3"      # before any room's own track applies
      combat: "Eternal Terminal.mp3"      # during a fight (optional)
      credit: "Music by ... (license)"    # older single line, shown when `credits` is absent
      credits: [{artist, url, license, license_url, tracks}]   # shown in the Music and About windows
                                          # (see app/world/music_credits.py)
      locations: {_trading_post: "X.mp3"} # rooms the yaml has no entry for
      tracks: {"X.mp3": {title: "X", artist: "Y"}}

Files are looked up in campaigns/<name>/music/ first, then the shared
static/music/ library. Mirrors app/world/scene_art.py: read at play time
(so a campaign already loaded needs no re-import) and fails open -- no
file, a bad yaml, or no `music:` anywhere means "no music", never an error.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from app.world.music_credits import clean_music_credits

_cache: dict[str, tuple[float, dict]] = {}
EMPTY = {"tracks": {}, "locations": {}, "default": None, "combat": None, "credit": "", "credits": []}


def _title(file: str) -> str:
    return Path(file).stem


def load_music_config(template_name: str | None, campaigns_path: str = "campaigns") -> dict:
    """{"tracks": {file: {title, artist}}, "locations": {location_id: file},
    "default": file|None, "combat": file|None, "credit": str, "credits": [entry, ...]}. Never raises."""
    if not template_name:
        return dict(EMPTY)
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return dict(EMPTY)
    if not isinstance(data, dict):
        return dict(EMPTY)
    block = data.get("music") if isinstance(data.get("music"), dict) else {}
    locations: dict[str, str] = {}
    extra = block.get("locations")
    if isinstance(extra, dict):
        locations.update({str(k): str(v) for k, v in extra.items() if v})
    for loc in data.get("locations") or []:
        if isinstance(loc, dict) and loc.get("id") and loc.get("music"):
            locations[str(loc["id"])] = str(loc["music"])
    tracks: dict[str, dict] = {}
    meta = block.get("tracks") if isinstance(block.get("tracks"), dict) else {}
    used = set(locations.values()) | {str(block[k]) for k in ("default", "combat") if block.get(k)}
    for f in used:
        m = meta.get(f) if isinstance(meta.get(f), dict) else {}
        tracks[f] = {"title": str(m.get("title") or _title(f)), "artist": str(m.get("artist") or "")}
    cfg = {
        "tracks": tracks,
        "locations": locations,
        "default": str(block["default"]) if block.get("default") else None,
        "combat": str(block["combat"]) if block.get("combat") else None,
        "credit": str(block.get("credit") or ""),
        "credits": clean_music_credits(block.get("credits")),
    }
    _cache[str(path)] = (mtime, cfg)
    return cfg


def resolve_music_file(template_name: str | None, campaigns_path: str, relative: str,
                       shared_dir: str = "static/music") -> Path | None:
    """The real audio file for `relative`, or None. `relative` comes from an
    HTTP request, so it may not escape the music folders."""
    roots = []
    if template_name:
        roots.append(Path(campaigns_path) / template_name / "music")
    roots.append(Path(shared_dir))
    for root in roots:
        try:
            root = root.resolve()
            cand = (root / relative).resolve()
        except OSError:
            continue
        if root in cand.parents and cand.is_file() and cand.suffix.lower() in {".mp3", ".ogg", ".wav", ".m4a"}:
            return cand
    return None


# ── Editing: record a track choice back into campaign.yaml ─────────────────────
#
# Done as line edits, not a yaml dump, so the 100 KB of hand-authored prose in
# the file keeps its exact formatting and comments. Every edit is checked by
# parsing the result and comparing it to the old data with only the intended
# change applied; if they differ, nothing is written.

import asyncio
import copy
import json
import os
import re
import time

AUDIO_EXT = {".mp3", ".ogg", ".wav", ".m4a"}
_edit_lock = asyncio.Lock()
_TOP_KEY = re.compile(r"^[A-Za-z_][\w-]*:")


def list_music_files(template_name: str | None, campaigns_path: str = "campaigns",
                     shared_dir: str = "static/music") -> list[str]:
    """Audio file names a campaign may use: its own music/ folder, then the shared one."""
    names: list[str] = []
    roots = ([Path(campaigns_path) / template_name / "music"] if template_name else []) + [Path(shared_dir)]
    for root in roots:
        try:
            for f in sorted(root.iterdir()):
                if f.is_file() and f.suffix.lower() in AUDIO_EXT and f.name not in names:
                    names.append(f.name)
        except OSError:
            continue
    return names


def _section(lines: list[str], key: str) -> tuple[int, int] | None:
    """[start, end) of the top-level `key:` block: the key line to the next top-level key."""
    for i, ln in enumerate(lines):
        if ln.rstrip() == f"{key}:" or ln.startswith(f"{key}: "):
            j = i + 1
            while j < len(lines) and not (_TOP_KEY.match(lines[j]) or lines[j].startswith("---")):
                j += 1
            return i, j
    return None


def _unquote(s: str) -> str:
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'" else s


def _set_line(lines: list[str], lo: int, hi: int, indent: str, key: str, value: str | None,
              insert_at: int) -> bool:
    """Within lines[lo:hi]: replace/remove the `indent+key:` line, or insert it. Returns changed."""
    pat = re.compile(r"^" + re.escape(indent) + re.escape(key) + r"\s*:")
    for i in range(lo, hi):
        if pat.match(lines[i]):
            if value is None:
                del lines[i]
            else:
                lines[i] = f"{indent}{key}: {json.dumps(value)}"
            return True
    if value is None:
        return True
    lines.insert(insert_at, f"{indent}{key}: {json.dumps(value)}")
    return True


def _edit_location_entry(lines: list[str], loc_id: str, file: str | None, whole_file: bool) -> bool:
    """Set `music:` on location `loc_id`'s own entry. False if no such entry here."""
    lo, hi = 0, len(lines)
    if whole_file:
        sec = _section(lines, "locations")
        if not sec:
            return False
        lo, hi = sec
    start = None
    for i in range(lo, hi):
        m = re.match(r"^- id:\s*(.+?)\s*$", lines[i])
        if m and _unquote(m.group(1)) == loc_id:
            start = i
            break
    if start is None:
        return False
    end = start + 1
    while end < hi and not lines[end].startswith("- "):
        end += 1
    if not any(re.match(r"^  connections\s*:", ln) for ln in lines[start:end]):
        return False                                   # not a location entry
    _set_line(lines, start + 1, end, "  ", "music", file, start + 1)
    return True


def _edit_music_block(lines: list[str], target: str, loc_id: str | None, file: str | None) -> bool:
    """Set music.default / music.combat / music.locations[loc_id]. Creates the block if needed."""
    sec = _section(lines, "music")
    if sec is None:
        if file is None:
            return True
        block = ["music:"]
        if target == "location":
            block += ["  locations:", f"    {loc_id}: {json.dumps(file)}"]
        else:
            block += [f"  {target}: {json.dumps(file)}"]
        at = next((i for i, ln in enumerate(lines) if ln.rstrip() == "locations:"), len(lines))
        lines[at:at] = block
        return True
    lo, hi = sec
    if lines[lo].strip() != "music:":
        return False                                   # flow style `music: {...}`: leave to a human
    if target in ("default", "combat"):
        return _set_line(lines, lo + 1, hi, "  ", target, file, lo + 1)
    sub = next((i for i in range(lo + 1, hi) if re.match(r"^  locations\s*:", lines[i])), None)
    if sub is None:
        if file is None:
            return True
        lines[lo + 1:lo + 1] = ["  locations:", f"    {loc_id}: {json.dumps(file)}"]
        return True
    if lines[sub].split(":", 1)[1].strip():
        return False                                   # flow style `locations: {...}`
    end = sub + 1
    while end < hi and (lines[end].startswith("    ") or not lines[end].strip()):
        end += 1
    return _set_line(lines, sub + 1, end, "    ", loc_id, file, sub + 1)


def edit_music_text(text: str, target: str, loc_id: str | None, file: str | None,
                    whole_file: bool = True) -> str | None:
    """campaign.yaml text with the one music choice changed, or None if this text can't take it."""
    lines = text.split("\n")
    if target == "location":
        ok = _edit_location_entry(lines, loc_id, file, whole_file)
        if not ok:
            if file is None and whole_file and _section(lines, "music") is None:
                return text
            if not whole_file:
                return None
            ok = _edit_music_block(lines, "location", loc_id, file)
    else:
        ok = _edit_music_block(lines, target, None, file)
    return "\n".join(lines) if ok else None


def _expected(data: dict, target: str, loc_id: str | None, file: str | None) -> dict:
    """The parsed campaign with the same change applied, for checking the text edit."""
    d = copy.deepcopy(data)
    locs = d.get("locations") or []
    entry = next((l for l in locs if isinstance(l, dict) and str(l.get("id")) == loc_id), None) if target == "location" else None
    if entry is not None:
        entry.pop("music", None)
        if file:
            entry["music"] = file
        return d
    block = d.get("music") if isinstance(d.get("music"), dict) else {}
    if target == "location":
        sub = dict(block.get("locations") or {})
        sub.pop(loc_id, None)
        if file:
            sub[loc_id] = file
        if sub:
            block["locations"] = sub
        else:
            block.pop("locations", None)
    else:
        block.pop(target, None)
        if file:
            block[target] = file
    if block:
        d["music"] = block
    else:
        d.pop("music", None)
    return d


def _loc_ids(data: dict) -> set[str]:
    return {str(l["id"]) for l in (data.get("locations") or []) if isinstance(l, dict) and l.get("id")}


class MusicEditError(Exception):
    pass


async def set_campaign_music(template_name: str, target: str, loc_id: str | None, file: str | None,
                             campaigns_path: str = "campaigns", shared_dir: str = "static/music",
                             backup_dir: str = "logs/music_edit_backups") -> dict:
    """Record one choice in campaigns/<name>/campaign.yaml (and mirror it into the
    hand-authored parts/ it is assembled from, if present). Raises MusicEditError."""
    if target not in ("location", "default", "combat"):
        raise MusicEditError("Unknown target.")
    if file is not None and resolve_music_file(template_name, campaigns_path, file, shared_dir) is None:
        raise MusicEditError("That music file isn't available to this campaign.")
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    async with _edit_lock:
        try:
            old_text = path.read_text()
            data = yaml.safe_load(old_text) or {}
        except (OSError, yaml.YAMLError) as e:
            raise MusicEditError(f"Can't read campaign.yaml: {e}")
        if target == "location":
            if not loc_id or (loc_id not in _loc_ids(data) and not loc_id.startswith("_")):
                raise MusicEditError("Unknown room.")
        new_text = edit_music_text(old_text, target, loc_id, file)
        if new_text is None:
            raise MusicEditError("This campaign's music section is written in a style that must be edited by hand.")
        try:
            new_data = yaml.safe_load(new_text)
        except yaml.YAMLError:
            raise MusicEditError("The edit would have broken campaign.yaml; nothing was changed.")
        if new_data != _expected(data, target, loc_id, file):
            raise MusicEditError("The edit didn't come out as planned; nothing was changed.")
        if new_text != old_text:
            bdir = Path(backup_dir) / template_name
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / f"{time.strftime('%Y%m%d-%H%M%S')}-campaign.yaml").write_text(old_text)
            for old in sorted(bdir.glob("*-campaign.yaml"))[:-30]:
                old.unlink(missing_ok=True)
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(new_text)
            os.replace(tmp, path)
        synced = _mirror_into_parts(path.parent, target, loc_id, file)
    return {"ok": True, "parts_synced": synced}


def _mirror_into_parts(campaign_dir: Path, target: str, loc_id: str | None, file: str | None) -> int:
    """campaign.yaml may be assembled from _claude_import/parts/*.yaml; make the same
    change there too so the next assemble doesn't undo it. Best effort."""
    parts = campaign_dir / "_claude_import" / "parts"
    if not parts.is_dir():
        return 0
    done = 0
    for p in sorted(parts.glob("*.yaml")):
        try:
            text = p.read_text()
            if target == "location" and loc_id and loc_id.startswith("_"):
                # a room the yaml has no entry for (the trading post): it lives in the music: block
                if _section(text.split("\n"), "music") is None:
                    continue
                lines = text.split("\n")
                new = "\n".join(lines) if not _edit_music_block(lines, "location", loc_id, file) else "\n".join(lines)
            elif target == "location":
                new = edit_music_text(text, "location", loc_id, file, whole_file=False)
                if new is None and file is not None:
                    continue
            else:
                if _section(text.split("\n"), "music") is None:
                    continue
                new = edit_music_text(text, target, None, file, whole_file=False)
            if new is not None and new != text:
                yaml.safe_load(new)
                p.write_text(new)
                done += 1
        except (OSError, yaml.YAMLError):
            continue
    return done
