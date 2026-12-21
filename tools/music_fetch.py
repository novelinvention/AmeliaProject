#!/usr/bin/env python3
"""Find free ambient music for a campaign, download it, place it, and credit it.

    python tools/music_fetch.py campaigns/<name>/campaign.yaml            # plan, download, write `music:`
    python tools/music_fetch.py campaigns/<name>/campaign.yaml --plan     # show the plan only (no download, no edit)

What it does
  1. Reads the campaign (name, setting, tone, places) and guesses its genre and each place's mood.
  2. Picks tracks from a free-music catalog (see SOURCES below) whose own "feel" tags and instruments fit.
  3. Downloads them into campaigns/<name>/music/ (a file that is already there is kept).
  4. Writes the campaign's `music:` block (default, combat, per-place tracks, credits) -- the engine's own format,
     see app/world/campaign_music.py and app/world/music_credits.py -- plus music/SOURCES.md and
     music/placement_report.md.

Placement is a BEST GUESS from keywords in each place's name and description. The report lists every guess so a
person can listen and change one in the game's Music window. Nothing here is ever required: a campaign with no music
plays silently.

Licenses. Only music that carries its license with the catalog is used (SOURCES below). Today that is
Kevin MacLeod's incompetech.com catalog, Creative Commons BY 4.0: free to use with credit, and the credit is written into
`music.credits`, which the About and Music windows show. Sources that only *claim* a license through uploader tags
(for example user uploads on archive.org, where non-free recordings are sometimes labelled CC0) are deliberately not used.
To add a source you have checked yourself, add a function to SOURCES that returns catalog entries with a `license`.

Never overwrites a hand-made `music:` block unless --force (the old file is copied to logs/music_edit_backups/).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import yaml

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "data" / "music_cache"
UA = "DND_LLM-music-fetch/1.0"

# ---------------------------------------------------------------------------
# Sources: each returns [{title, file, url, artist, artist_url, license, license_url, seconds, feel[], instruments[],
#                          description}]. Every entry must carry its license.
# ---------------------------------------------------------------------------
_INCOMPETECH_INDEX = "https://incompetech.com/music/royalty-free/pieces.json"
_INCOMPETECH_FILE = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/"


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _seconds(text: str) -> int:
    try:
        h, m, s = (int(x) for x in str(text).split(":"))
        return h * 3600 + m * 60 + s
    except Exception:
        return 0


def source_incompetech(log: Callable[[str], None]) -> list[dict]:
    """Kevin MacLeod, CC BY 4.0. The site publishes its own catalog (feel, instruments, length) as JSON."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "incompetech_pieces.json"
    raw: list | None = None
    if cache.is_file() and time.time() - cache.stat().st_mtime < 7 * 86400:
        try:
            raw = json.loads(cache.read_text("utf-8"))
        except Exception:
            raw = None
    if raw is None:
        try:
            raw = json.loads(_get(_INCOMPETECH_INDEX))
            cache.write_text(json.dumps(raw), "utf-8")
        except Exception as exc:
            log(f"  incompetech catalog unavailable ({exc})")
            try:
                raw = json.loads(cache.read_text("utf-8"))      # an old copy beats nothing
            except Exception:
                return []
    out = []
    for p in raw:
        fn = p.get("filename")
        if not fn or not p.get("title"):
            continue
        out.append({
            "source": "incompetech", "title": p["title"], "file": fn, "url": _INCOMPETECH_FILE + urllib.parse.quote(fn),
            "artist": "Kevin MacLeod", "artist_url": "https://incompetech.com",
            "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "seconds": _seconds(p.get("length", "")),
            "feel": [f.strip() for f in (p.get("feel") or "").split(",") if f.strip()],
            "instruments": [i.strip().lower() for i in (p.get("instruments") or "").split(",") if i.strip()],
            "description": p.get("description") or "",
        })
    return out


SOURCES: list[Callable[[Callable[[str], None]], list[dict]]] = [source_incompetech]
ALLOWED_LICENSES = {"CC0", "CC BY 4.0", "CC BY 3.0", "Public Domain"}


def load_catalog(log: Callable[[str], None] = print) -> list[dict]:
    out: list[dict] = []
    for src in SOURCES:
        try:
            out += [e for e in src(log) if e.get("license") in ALLOWED_LICENSES]
        except Exception as exc:                       # one source failing must not stop the others
            log(f"  source {src.__name__} failed: {exc}")
    return out


# ---------------------------------------------------------------------------
# Genre and mood guesses
# ---------------------------------------------------------------------------
GENRES: dict[str, dict[str, Any]] = {
    "fantasy": {"words": ["dragon", "wizard", "sorcer", "hunter", "magic", "elf", "dwarf", "kingdom", "sword", "demigod",
                          "god", "quest", "castle", "monster", "harrow", "hobbit", "orc", "spell", "knight"],
                "feel": ["Mystical", "Epic", "Mysterious"], "instr": ["lute", "flute", "harp", "recorder", "violin", "cello",
                                                                      "choir", "oboe", "dulcimer"]},
    "horror": {"words": ["horror", "haunt", "ghost", "curse", "vampire", "undead", "grave", "terror", "sinister", "gothic",
                         "ravenloft", "nightmare"],
               "feel": ["Eerie", "Unnerving", "Dark", "Suspenseful"], "instr": ["cello", "piano", "choir", "strings"]},
    "scifi": {"words": ["space", "station", "starship", "ship", "alien", "cyber", "android", "robot", "colony", "planet", "mars",
                        "asteroid", "neural", "matrix", "orbit", "belt", "futur", "hacker", "corporation"],
              "feel": ["Mysterious", "Driving", "Intense", "Dark"], "instr": ["synthesizer", "synth", "drum machine", "bass", "electric"]},
    "mystery": {"words": ["detective", "murder", "mystery", "noir", "spy", "heist", "clue", "investigat", "crime"],
                "feel": ["Suspenseful", "Mysterious", "Somber"], "instr": ["piano", "saxophone", "bass", "strings"]},
    "modern": {"words": ["school", "camp", "college", "teen", "town", "football", "baseball", "coach", "student", "family",
                         "summer", "city", "neighbor", "high school", "classroom"],
               "feel": ["Relaxed", "Bright", "Uplifting", "Calming"], "instr": ["guitar", "piano", "ukulele"]},
    "adventure": {"words": [], "feel": ["Epic", "Mysterious", "Uplifting"], "instr": ["orchestra", "strings"]},
}


def infer_genre(campaign: dict) -> str:
    text = " ".join(str(campaign.get(k) or "") for k in ("name", "description", "setting", "tone", "genre")).lower()
    if campaign.get("genre"):
        g = str(campaign["genre"]).lower()
        for name in GENRES:
            if name in g or (name == "scifi" and ("sci" in g or "cyber" in g)):
                return name
    best, score = "adventure", 0
    for name, prof in GENRES.items():
        s = sum(text.count(w) for w in prof["words"])
        if s > score:
            best, score = name, s
    return best


MOODS: list[tuple[str, list[str], list[str]]] = [
    # (name, keywords in the place's name/type/description, wanted "feel" tags)
    ("danger", ["crypt", "tomb", "cave", "dungeon", "sewer", "grave", "catacomb", "lair", "swamp", "ruin", "mine", "pit", "bog",
                "morgue", "cellar", "dark"], ["Dark", "Eerie", "Unnerving"]),
    ("tense", ["prison", "cell", "laborator", "corridor", "alley", "warehouse", "airlock", "vault", "interrogat", "checkpoint",
               "hideout", "dock", "basement"], ["Suspenseful", "Mysterious", "Unnerving"]),
    ("social", ["tavern", "inn", "market", "village", "festival", "kitchen", "home", "house", "classroom", "school", "cafeteria",
                "bar", "pub", "camp", "shop", "square", "street", "porch", "gym", "field house", "diner"], ["Relaxed", "Bright", "Uplifting"]),
    ("grand", ["castle", "palace", "throne", "temple", "cathedral", "hall", "tower", "citadel", "gate", "fortress", "council", "senate",
               "arena", "bridge"], ["Epic", "Mystical", "Somber"]),
    ("nature", ["forest", "wood", "river", "lake", "meadow", "mountain", "hill", "road", "beach", "garden", "shore", "valley", "trail",
                "pasture", "park", "clearing", "island", "creek"], ["Calming", "Relaxed", "Mystical"]),
    ("voyage", ["ship", "sea", "harbor", "boat", "deck", "orbit", "hangar", "cockpit", "spaceport"], ["Mysterious", "Epic", "Driving"]),
]


def _hit(word: str, text: str) -> bool:
    """Short words (bar, inn, hall) match whole words only, so "Barnaby" is not a bar; longer ones match as a stem
    (crypt -> crypts, laborator -> laboratory)."""
    pat = r"\b" + re.escape(word) + (r"(?:s|es)?\b" if len(word) <= 4 else "")
    return re.search(pat, text) is not None


def location_mood(loc: dict) -> tuple[str, list[str], str]:
    """(mood name, wanted feel tags, the keyword that decided it); mood 'plain' when nothing matched."""
    name = f"{loc.get('name') or ''} {loc.get('type') or ''}".lower()
    desc = str(loc.get("description") or "")[:260].lower()
    # the place's own name outweighs its description (descriptions mention everything nearby)
    for mood, words, feel in MOODS:
        for w in words:
            if _hit(w, name):
                return mood, feel, w
    for mood, words, feel in MOODS:
        for w in words:
            if _hit(w, desc):
                return mood, feel, w
    return "plain", ["Mysterious", "Calming"], ""


# ---------------------------------------------------------------------------
# Choosing tracks
# ---------------------------------------------------------------------------
COMBAT_FEEL = ["Intense", "Aggressive", "Action", "Driving"]


def _score(track: dict, feels: list[str], instr_bonus: list[str], used: dict[str, int]) -> float:
    s = 0.0
    tf = track["feel"]
    for i, f in enumerate(feels):
        if f in tf:
            s += 3.0 - 0.5 * i
    for ins in track["instruments"]:
        if any(b in ins for b in instr_bonus):
            s += 0.4
    s -= 2.5 * used.get(track["file"], 0)               # spread the tracks around
    return s


def _eligible(cat: list[dict]) -> list[dict]:
    # long enough to sit under a scene without constant restarts; "Humorous"/"Bouncy" jingles never fit a story scene
    return [t for t in cat if t["seconds"] >= 100 and "Humorous" not in t["feel"] and "Bouncy" not in t["feel"]]


def plan_music(campaign: dict, catalog: list[dict], max_tracks: int = 14) -> dict:
    """{genre, default, combat, locations: {id: file}, tracks: {file: entry}, reasons: {id: str}}"""
    genre = infer_genre(campaign)
    prof = GENRES[genre]
    pool = _eligible(catalog)
    if not pool:
        return {"genre": genre, "default": None, "combat": None, "locations": {}, "tracks": {}, "reasons": {}}
    used: dict[str, int] = {}
    chosen: dict[str, dict] = {}

    def pick(feels: list[str], exclude_feels: tuple[str, ...] = ()) -> dict | None:
        cands = [t for t in pool if not set(exclude_feels) & set(t["feel"])]
        if not cands:
            return None
        # when the pool of distinct tracks is full, only reuse what is already chosen
        if len(chosen) >= max_tracks:
            cands = [t for t in cands if t["file"] in chosen] or cands
        best = max(cands, key=lambda t: (_score(t, feels, prof["instr"], used), -len(t["title"])))
        used[best["file"]] = used.get(best["file"], 0) + 1
        chosen[best["file"]] = best
        return best

    default = pick(prof["feel"], exclude_feels=("Aggressive", "Action"))
    combat = pick(COMBAT_FEEL + [f for f in prof["feel"] if f in ("Dark", "Epic", "Intense")])
    locations: dict[str, str] = {}
    reasons: dict[str, str] = {}
    for loc in campaign.get("locations") or []:
        if not isinstance(loc, dict) or not loc.get("id"):
            continue
        mood, feels, word = location_mood(loc)
        wanted = feels if mood != "plain" else prof["feel"]
        if genre in ("horror", "scifi", "mystery"):
            # a cheerful tag does not fit a horror or cyberpunk bar: swap it for the campaign's own feel
            wanted = [prof["feel"][0] if f in ("Bright", "Uplifting") else f for f in wanted]
        t = pick(wanted, exclude_feels=("Aggressive", "Action"))
        if t:
            locations[str(loc["id"])] = t["file"]
            reasons[str(loc["id"])] = (f"{mood} (\"{word}\")" if word else "no keyword: campaign's general feel") \
                + f" -> {', '.join(t['feel'][:3]) or '?'}"
    return {"genre": genre, "default": default["file"] if default else None, "combat": combat["file"] if combat else None,
            "locations": locations, "tracks": chosen, "reasons": reasons}


# ---------------------------------------------------------------------------
# Download + write
# ---------------------------------------------------------------------------
def download(track: dict, dest_dir: Path, log: Callable[[str], None]) -> bool:
    dest = dest_dir / track["file"]
    if dest.is_file() and dest.stat().st_size > 100_000:
        return True
    try:
        data = _get(track["url"], timeout=120)
    except Exception as exc:
        log(f"  could not download {track['file']}: {exc}")
        return False
    if len(data) < 100_000 or not (data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        log(f"  {track['file']}: not an MP3 ({len(data)} bytes); skipped")
        return False
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def credits_block(tracks: list[dict]) -> list[dict]:
    by_artist: dict[tuple, dict] = {}
    for t in tracks:
        key = (t["artist"], t["license"])
        e = by_artist.setdefault(key, {"artist": t["artist"], "url": t["artist_url"], "license": t["license"],
                                       "license_url": t["license_url"], "tracks": []})
        if t["title"] not in e["tracks"]:
            e["tracks"].append(t["title"])
    return list(by_artist.values())


def music_block_text(plan: dict, got: dict[str, dict]) -> str:
    files = [f for f in got]
    block = {
        "default": plan["default"] if plan["default"] in got else None,
        "combat": plan["combat"] if plan["combat"] in got else None,
        "credits": credits_block(list(got.values())),
        "locations": {k: v for k, v in plan["locations"].items() if v in got},
        "tracks": {f: {"title": got[f]["title"], "artist": got[f]["artist"]} for f in files},
    }
    block = {k: v for k, v in block.items() if v}
    return yaml.safe_dump({"music": block}, sort_keys=False, allow_unicode=True, width=1000)


def write_campaign_yaml(path: Path, new_block: str, force: bool) -> tuple[bool, str]:
    text = path.read_text("utf-8")
    lines = text.split("\n")
    from app.world.campaign_music import _section
    sec = _section(lines, "music")
    if sec is not None:
        if not force:
            return False, "this campaign already has a `music:` block (use --force to replace it)"
        backup = REPO / "logs" / "music_edit_backups"
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup / f"{path.parent.name}-{int(time.time())}.yaml")
        lo, hi = sec
        lines = lines[:lo] + lines[hi:]
        text = "\n".join(lines)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + new_block, "utf-8")
    return True, ""


def write_reports(mdir: Path, plan: dict, got: dict[str, dict], campaign: dict) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    src = ["# Music sources", "",
           f"Fetched {stamp} by tools/music_fetch.py. Each track's license and the required credit:", ""]
    for t in got.values():
        src.append(f"- **{t['title']}** by {t['artist']} ({t['artist_url']}), {t['license']} ({t['license_url']}). "
                   f"Credit: \"{t['title']} by {t['artist']} ({t['artist_url'].split('//')[-1]}), licensed under "
                   f"Creative Commons: By Attribution 4.0\" (shown in the game's About and Music windows).")
    (mdir / "SOURCES.md").write_text("\n".join(src) + "\n", "utf-8")
    names = {str(l.get("id")): l.get("name") for l in campaign.get("locations") or [] if isinstance(l, dict)}
    rep = ["# Music placement report", "",
           f"Guessed genre: **{plan['genre']}**. Placement is a best guess from keywords in each place's name and description;",
           "listen and change any of them in the game's Music window.", "",
           f"- Default: {plan['default']}", f"- Combat: {plan['combat']}", "", "| place | track | why |", "|---|---|---|"]
    for lid, f in plan["locations"].items():
        if f in got:
            rep.append(f"| {names.get(lid) or lid} | {got[f]['title']} | {plan['reasons'].get(lid, '')} |")
    (mdir / "placement_report.md").write_text("\n".join(rep) + "\n", "utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign_yaml", type=Path)
    ap.add_argument("--plan", action="store_true", help="Show the plan; download nothing, change nothing.")
    ap.add_argument("--force", action="store_true", help="Replace an existing `music:` block.")
    ap.add_argument("--max-tracks", type=int, default=14, help="Most distinct tracks to use (default 14).")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO))
    campaign = yaml.safe_load(args.campaign_yaml.read_text("utf-8")) or {}
    log = print
    print(f"Campaign: {campaign.get('name')}")
    catalog = load_catalog(log)
    if not catalog:
        print("No music catalog could be reached; nothing to do (the game plays silently).")
        return 1
    print(f"Catalog: {len(catalog):,} tracks, all with a license that allows this use.")
    plan = plan_music(campaign, catalog, args.max_tracks)
    print(f"Guessed genre: {plan['genre']}; {len(plan['tracks'])} tracks for {len(plan['locations'])} places.")
    names = {str(l.get("id")): l.get("name") for l in campaign.get("locations") or [] if isinstance(l, dict)}
    print(f"  default: {plan['default']}    combat: {plan['combat']}")
    for lid, f in plan["locations"].items():
        print(f"  {names.get(lid) or lid}: {f}   [{plan['reasons'].get(lid, '')}]")
    if args.plan:
        return 0
    if plan["default"] is None:
        print("Nothing suitable found.")
        return 1

    mdir = args.campaign_yaml.parent / "music"
    mdir.mkdir(exist_ok=True)
    got: dict[str, dict] = {}
    for i, (f, t) in enumerate(plan["tracks"].items(), 1):
        print(f"Downloading {i}/{len(plan['tracks'])}: {t['title']} ({t['seconds'] // 60}:{t['seconds'] % 60:02d})")
        if download(t, mdir, log):
            got[f] = t
    if plan["default"] not in got:
        print("The default track could not be downloaded; the campaign was not changed.")
        return 1
    ok, why = write_campaign_yaml(args.campaign_yaml, music_block_text(plan, got), args.force)
    if not ok:
        print(f"Music files downloaded to {mdir}, but {why}.")
        return 2
    write_reports(mdir, plan, got, campaign)
    print(f"Wrote the music plan into {args.campaign_yaml}")
    print(f"Credits: {', '.join(sorted({t['artist'] + ' (' + t['license'] + ')' for t in got.values()}))}")
    print(f"Manifest: {mdir / 'placement_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
