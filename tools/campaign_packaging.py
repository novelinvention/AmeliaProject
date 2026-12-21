"""Packaging for a finished campaign: the things a hand-authored campaign carries beyond the story itself.

  author_url     only ever taken from the book's own front matter (a link whose address contains the author's name)
  cover          an image the user supplies, wired as the first room's picture (like an example novel's book cover)
  music          a folder of tracks the user supplies becomes a starting `music:` block (nothing is downloaded)
  pronunciations the words a text-to-speech voice would say wrongly, with respellings (the large import model
                 proposes, code checks), saved in the campaign's own `pronunciations:` -- never global
  default class  the story's own class for the protagonist is listed first in `character_classes`

Pure code plus an injected `llm_calls` (same shape as tools/cast_guide.py), so it runs without a model in tests.
Nothing here invents facts: a link that is not in the book is not added, and files are only copied from paths the
user names.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "app" / "llm"))
sys.path.insert(0, str(_REPO / "tools"))

from prompt_loader import load_prompt  # noqa: E402
import cast_guide  # noqa: E402

_URL_RE = re.compile(r"(?:https?://|www\.)[A-Za-z0-9][A-Za-z0-9./_%#?=&~+-]*[A-Za-z0-9/]", re.IGNORECASE)
AUDIO_EXT = {".mp3", ".ogg", ".wav", ".m4a", ".flac"}


# ---------------------------------------------------------------- author link
def find_author_url(source_text: str, author: str, front_pages: int = 12) -> str | None:
    """A web address in the first pages of the book whose host contains the author's surname or full name run together
    (the author's own site). None when the book has no such link -- a link is never guessed."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", author or "")]
    if not words:
        return None
    wanted = {"".join(words), words[-1]}
    seen_pages = 0
    front: list[str] = []
    for raw in (source_text or "").splitlines():
        if re.match(r"^\[PAGE (\d+)\]\s*$", raw.strip()):
            seen_pages += 1
            if seen_pages > front_pages:
                break
            continue
        front.append(raw)
    for m in _URL_RE.finditer("\n".join(front)):
        url = m.group(0).rstrip(".,;)")
        host = re.sub(r"^(?:https?://)?(?:www\.)?", "", url, flags=re.I).split("/")[0].lower()
        if any(w in host.replace("-", "") for w in wanted if len(w) >= 4):
            return url if url.lower().startswith("http") else "https://" + url
    return None


# ---------------------------------------------------------------- cover
def apply_cover(campaign_dir: Path, image: Path) -> str:
    """Copy `image` to art/cover.png and make it the first room's picture. Returns a message."""
    from PIL import Image
    art = Path(campaign_dir) / "art"
    art.mkdir(parents=True, exist_ok=True)
    Image.open(image).convert("RGB").save(art / "cover.png")
    mf = art / "manifest.json"
    try:
        m = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    except ValueError:
        m = {}
    m.setdefault("locations", {})["_trading_post"] = "cover.png"
    m.setdefault("npcs", {})
    mf.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return f"cover wired as the opening room's picture ({art / 'cover.png'})"


# ---------------------------------------------------------------- music
_COMBAT_HINT = re.compile(r"combat|battle|fight|action|terminal|chase|danger|tension|boss", re.IGNORECASE)


def build_music_block(campaign: dict, tracks: list[str], credit: str = "") -> dict:
    """A starting `music:` block: default = the first non-combat track, combat = a track whose name says so (if any),
    and the rooms take the other tracks in story order so neighbouring rooms differ. The in-game music editor
    (PIN-gated) is where a person tunes it."""
    tracks = sorted(tracks)
    combat = next((t for t in tracks if _COMBAT_HINT.search(Path(t).stem)), None)
    calm = [t for t in tracks if t != combat] or tracks
    block: dict[str, Any] = {"default": calm[0] if calm else None}
    if combat:
        block["combat"] = combat
    if credit:
        block["credit"] = credit
    locs = {}
    ordered = [l for l in campaign.get("locations") or [] if l.get("id") and not l.get("music")]
    for i, loc in enumerate(ordered):
        if calm:
            locs[loc["id"]] = calm[i % len(calm)]
    if locs:
        block["locations"] = locs
    return {k: v for k, v in block.items() if v}


def apply_music(campaign: dict, campaign_dir: Path, music_dir: Path) -> str:
    """Copy the tracks from `music_dir` into <campaign>/music/ and set the campaign's `music:` block."""
    src = Path(music_dir)
    files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in AUDIO_EXT]
    if not files:
        return "no audio files found -- music not set"
    dest = Path(campaign_dir) / "music"
    dest.mkdir(parents=True, exist_ok=True)
    for p in files:
        shutil.copy2(p, dest / p.name)
    sources = src / "SOURCES.md"
    credit = ""
    if sources.exists():
        shutil.copy2(sources, dest / "SOURCES.md")
        for line in sources.read_text(encoding="utf-8").splitlines():
            if re.search(r"licen[sc]ed|creative commons|attribution|CC[ -]BY", line, re.IGNORECASE):
                credit = line.strip().lstrip("-*> ").strip()
                break
    campaign["music"] = build_music_block(campaign, [p.name for p in files], credit)
    note = "" if credit else " (no credit line found in SOURCES.md -- add one under music.credit)"
    return f"{len(files)} track(s) copied; music block set{note}"


# ---------------------------------------------------------------- default class
def put_protagonist_class_first(campaign: dict) -> bool:
    """List first the character class whose description names the protagonist ("like Gil Dawson"), so the
    character-creation form offers it as the default. Returns True if the order changed."""
    classes = campaign.get("character_classes")
    protagonist = (campaign.get("protagonist_name") or "").strip()
    if not isinstance(classes, list) or len(classes) < 2 or not protagonist:
        return False
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", protagonist)]
    for i, c in enumerate(classes):
        text = f"{c.get('description', '')} {c.get('name', '')}".lower()
        if protagonist.lower() in text or any(t in re.findall(r"[a-z]+", text) for t in tokens):
            if i == 0:
                return False
            classes.insert(0, classes.pop(i))
            return True
    return False


# ---------------------------------------------------------------- art style
# Starting points taken from the two gold campaigns whose art was tuned by hand (an example novel: painted; an example book: photographic),
# with their genre words (hard science fiction, noir) removed. Untested outside those two stories.
ART_PRESETS = {
    "painted": {
        "art_style": "fully colored hand-painted digital concept art illustration, rich saturated colors, soft painted "
                     "shading, painterly, one single frame, no text, no watermark",
        "art_portrait_style": "fully colored hand-painted digital concept art illustration, rich saturated colors, soft "
                              "painted shading, painterly, one single person, flat even studio lighting, no text, no watermark",
        "art_negative": "(photograph, photorealistic, realistic photo, 3d render)1.5, line art, line drawing, pencil sketch, "
                        "ink sketch, black outlines, monochrome, grayscale, anime, manga, comic panels, collage, split frame, "
                        "diptych, triptych, grid, multiple views, character sheet, text, watermark, logo, blurry, low quality",
    },
    "photoreal": {
        "art_style": "raw photo, hyperrealistic, shot on Arri Alexa, cinematic film still, single frame, practical lighting, "
                     "subtle film grain, no text, no watermark",
        "art_negative": "illustration, drawing, painting, concept art, game art, stylized, anime, manga, comic, cartoon, cel "
                        "shading, flat colors, ink outlines, 3d render, video game screenshot, two panels, split frame, "
                        "collage, multiple views",
    },
}


def apply_art_style(campaign: dict, preset: str | None = None, style: str | None = None,
                    portrait: str | None = None, negative: str | None = None) -> list[str]:
    """Set the campaign's own `art_style` / `art_portrait_style` / `art_negative` (what the scene-art project reads) from
    what the user names: a preset, then any explicit text on top. Never invents a style; an existing value is kept
    unless the user names a new one. Returns the keys set."""
    chosen = dict(ART_PRESETS.get(preset or "", {}))
    explicit = set()
    for key, val in (("art_style", style), ("art_portrait_style", portrait), ("art_negative", negative)):
        if val and val.strip():
            chosen[key] = val.strip()
            explicit.add(key)
    set_keys = []
    for key, val in chosen.items():
        have = (campaign.get(key) or "").strip()
        if val and have != val and (key in explicit or not have):
            campaign[key] = val
            set_keys.append(key)
    return set_keys


# ---------------------------------------------------------------- pronunciations
_PRON_PROMPT = load_prompt("importer/pronunciation.txt")
_LLM_OPTS = {"expect_json": True, "temperature": 0.0}
_COMMON = set("""the and for with that this from they them have has had were was are not but you your his her him she
one all can will would could should there their what when where which who whom how into over under about after before
captain doctor mister mrs miss sir lord lady king queen general sergeant major colonel""".split())


def pronunciation_candidates(campaign: dict, source_text: str, limit: int = 40) -> dict[str, str]:
    """{word: one example sentence from the book} for names and terms worth checking: NPC names, place-name words
    and glossary terms that actually occur in the book, most frequent first."""
    words: dict[str, int] = {}
    pool: list[str] = []
    for n in campaign.get("npcs") or []:
        pool += re.findall(r"[A-Za-z][A-Za-z'’-]{3,}", str(n.get("name") or ""))
    for l in campaign.get("locations") or []:
        pool += [w for w in re.findall(r"[A-Za-z][A-Za-z'’-]{3,}", str(l.get("name") or "")) if w[:1].isupper()]
    glossary = campaign.get("glossary")
    if isinstance(glossary, dict):
        pool += [w for k in glossary for w in re.findall(r"[A-Za-z][A-Za-z'’-]{3,}", str(k))]
    elif isinstance(glossary, list):                      # [{terms: [...], means: ...}], the campaign's real shape
        pool += [w for g in glossary if isinstance(g, dict) for t in g.get("terms") or []
                 for w in re.findall(r"[A-Za-z][A-Za-z'’-]{3,}", str(t))]
    for w in pool:
        if w.lower() not in _COMMON:
            words.setdefault(w, 0)
    text = re.sub(r"^\[PAGE \d+\]\s*$", "", source_text or "", flags=re.M)
    for w in list(words):
        words[w] = len(re.findall(r"\b" + re.escape(w) + r"\b", text))
    ranked = [w for w, c in sorted(words.items(), key=lambda kv: -kv[1]) if c >= 2][:limit]
    out: dict[str, str] = {}
    for w in ranked:
        m = re.search(r"[^.!?\n]*\b" + re.escape(w) + r"\b[^.!?\n]*[.!?]?", text)
        out[w] = " ".join((m.group(0) if m else "").split())[:160]
    return out


def interpret_pronunciations(answer: Any, candidates: dict[str, str]) -> dict[str, str]:
    """Only candidate words, only plain letters/hyphens, not the word itself, short."""
    if not isinstance(answer, dict):
        return {}
    out = {}
    for word, resp in answer.items():
        if word not in candidates or not isinstance(resp, str):
            continue
        resp = resp.strip()
        if (re.fullmatch(r"[A-Za-z][A-Za-z' -]*", resp) and resp.lower() != word.lower()
                and len(resp) <= max(40, 3 * len(word))):
            out[word] = resp
    return out


def run_pronunciations(campaign: dict, source_text: str,
                       llm_calls: Callable[[list[tuple[str, dict]]], Iterable[tuple[int, str | None, Exception | None]]],
                       log: Callable[[str], None] = lambda s: None) -> dict[str, str]:
    """Fill campaign['pronunciations'] with new respellings (existing entries are never changed). Returns the new ones."""
    cands = pronunciation_candidates(campaign, source_text)
    existing = campaign.get("pronunciations") if isinstance(campaign.get("pronunciations"), dict) else {}
    cands = {w: s for w, s in cands.items() if w not in existing and w.lower() not in {str(k).lower() for k in existing}}
    if not cands:
        log("No candidate words to check.")
        return {}
    listing = "\n".join(f"- {w}: \"{s}\"" for w, s in cands.items())
    prompt = _PRON_PROMPT.format(words=listing)
    got = {}
    for _i, raw, exc in llm_calls([(prompt, dict(_LLM_OPTS))]):
        if exc is None and raw is not None:
            got = interpret_pronunciations(cast_guide.parse_json_lenient(raw), cands)
    if got:
        merged = dict(existing)
        merged.update(got)
        campaign["pronunciations"] = merged
    for w, r in got.items():
        log(f"{w} -> {r}")
    return got
