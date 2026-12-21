#!/usr/bin/env python3
"""Read-only checks for a hand-authored (claude-import skill) campaign.

    python tools/claude_import_checks.py campaigns/<name> [--source BOOK] \
        [--start-page N --end-page M] [--out REPORT.md]

Makes no model calls, never modifies the campaign, and never imports
tools/import_adventure.py -- so the claude-import skill can run it without
crossing its own boundary. Checks what a careful read can still miss:

  quotes       every notable_quote and book_excerpt appears word for word in
               the book, on the page its citation names
  cast         stranger risk: an NPC in a chapter's opening scene with the
               protagonist and nothing telling the narrator how they relate
               (the Phase 1 playtest failure); NPCs missing a history, and
               NPCs who speak on the page without a voice
  transitions  chapter jumps that skip chapters with no chapter_transitions
               note (the player sees only "... passes without you")
  missing      names the book repeats that match no cast member, location or
               chapter

--source is the book: a PDF (pages extracted the same way the importer and
the skill do it) or a page-marked text file with `[PAGE N]` / `==========
[PAGE N] ==========` lines. Without it, the first of
<campaign>/_claude_import/fulltext.txt, <campaign>/_fulltext.txt and
<campaign>/_extracts/_source_text.txt that exists is used; with none, only
the checks that don't need the book run.

Exit status 0 when nothing needs attention, 1 otherwise.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "tools"))

import cast_guide  # noqa: E402
import cast_guide_eval  # noqa: E402
import player_orientation  # noqa: E402
import story_shape  # noqa: E402

_PAGE_MARK_RE = re.compile(r"^\s*(?:=+\s*)?\[PAGE (\d+)\](?:\s*=+)?\s*$")
_CITED_PAGES_RE = re.compile(r"\bp{1,2}\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?|\bpages?\s+(\d+)(?:\s*[-–]\s*(\d+))?", re.I)


# ---------------------------------------------------------------------------
# The book
# ---------------------------------------------------------------------------

def _pdf_pages(path: Path) -> list[str]:
    try:
        import pdfplumber  # type: ignore
        with pdfplumber.open(str(path)) as pdf:
            return [p.extract_text(x_tolerance=3, y_tolerance=3) or "" for p in pdf.pages]
    except ImportError:
        pass
    try:
        import pymupdf  # type: ignore
    except ImportError:
        import fitz as pymupdf  # type: ignore
    doc = pymupdf.open(str(path))
    return [doc[i].get_text() for i in range(len(doc))]


def load_book(source: Path, start: int | None = None, end: int | None = None) -> dict[int, str]:
    """{page number: text}. A PDF's pages are numbered from 1 in file order
    (the same numbering as the importer's `[PAGE N]` markers); a text file
    uses its own markers, or is one unnumbered page 0 if it has none."""
    if source.suffix.lower() == ".pdf":
        pages = {i: text for i, text in enumerate(_pdf_pages(source), 1)}
    else:
        pages: dict[int, str] = {}
        current = 0
        buf: list[str] = []
        for line in source.read_text(encoding="utf-8").splitlines():
            m = _PAGE_MARK_RE.match(line)
            if m:
                if buf:
                    pages[current] = pages.get(current, "") + "\n".join(buf)
                current, buf = int(m.group(1)), []
                continue
            buf.append(line)
        if buf:
            pages[current] = pages.get(current, "") + "\n".join(buf)
    if start is not None and end is not None:
        pages = {n: t for n, t in pages.items() if start <= n <= end}
    return pages


def default_source(campaign_dir: Path) -> Path | None:
    for rel in ("_claude_import/fulltext.txt", "_fulltext.txt", "_extracts/_source_text.txt"):
        if (campaign_dir / rel).exists():
            return campaign_dir / rel
    return None


def _normalize(text: str) -> str:
    """Compare text the way a reader would: straight quotes, plain dashes,
    one space, no line-break hyphenation, case-insensitive."""
    t = str(text or "")
    t = t.translate(str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "—": "-",
                                   "–": "-", "…": "...", " ": " "}))
    t = re.sub(r"\s+", " ", t)
    # Dashes and hyphens go entirely, with any space around them: "law --
    # and" == "law—and", and "self-defense" == "self- defense" (a PDF
    # line-break hyphen). Both sides are normalized the same way.
    t = re.sub(r"\s*-+\s*", "", t)
    return t.lower().strip()


class Book:
    def __init__(self, pages: dict[int, str]):
        self.pages = pages
        parts: list[str] = []
        self.starts: list[tuple[int, int]] = []  # (offset in normalized text, page)
        offset = 0
        for n in sorted(pages):
            norm = _normalize(pages[n])
            self.starts.append((offset, n))
            parts.append(norm)
            offset += len(norm) + 1
        self.text = " ".join(parts)

    def page_at(self, offset: int) -> int | None:
        page = None
        for start, n in self.starts:
            if start <= offset:
                page = n
            else:
                break
        return page

    def find(self, text: str) -> tuple[int, int] | None:
        """(first page, last page) where `text` appears, or None."""
        needle = _normalize(text).strip("\"' ").rstrip(",.;:!?-")
        if not needle:
            return None
        at = self.text.find(needle)
        if at < 0:
            return None
        return self.page_at(at), self.page_at(at + len(needle) - 1)

    def find_pieces(self, text: str, window: int = 400) -> tuple[int | None, str]:
        """For a quote that isn't one continuous run of the book: are all
        its pieces (split at sentence/clause punctuation and "...") there,
        in order, each within `window` characters of the last? That is a
        line stitched across a speech tag -- `"I'm not interested in the
        princess," Alden said. "Just in the three thousand."` quoted as
        one line -- every word the book's own. Returns (page of the first
        piece, "") when all are found, else (None, the first piece that
        isn't)."""
        norm = _normalize(text).strip("\"' ")
        pieces = [p.strip("\"' ,.;:!?") for p in re.split(r"(?<=[.!?,;:])\s+|\.\.\.|\"\s*\"", norm)]
        pieces = [p for p in pieces if len(p) >= 3]
        if not pieces:
            return None, ""
        # Try every place the first piece occurs -- a short opening ("then",
        # "i'll come by myself") can occur earlier in the book too.
        worst = pieces[0]
        best_reach = -1
        pos = self.text.find(pieces[0])
        tries = 0
        while pos >= 0 and tries < 200:
            tries += 1
            end = pos + len(pieces[0])
            reached = 0
            for k, piece in enumerate(pieces[1:], 1):
                nxt = self.text.find(piece, end)
                if nxt < 0 or nxt - end > window:
                    break
                end = nxt + len(piece)
                reached = k
            else:
                return self.page_at(pos), ""
            if reached > best_reach:
                best_reach, worst = reached, pieces[reached + 1]
            pos = self.text.find(pieces[0], pos + 1)
        return None, worst

    def find_start(self, text: str, words: int = 4) -> int | None:
        needle = " ".join(_normalize(text).strip("\"' ").split()[:words])
        at = self.text.find(needle) if len(needle) >= 12 else -1
        return self.page_at(at) if at >= 0 else None

    def plain(self) -> str:
        return "\n".join(f"[PAGE {n}]\n{self.pages[n]}" for n in sorted(self.pages))


def cited_pages(citation: Any) -> set[int]:
    pages: set[int] = set()
    for m in _CITED_PAGES_RE.finditer(str(citation or "")):
        a = m.group(1) or m.group(3)
        b = m.group(2) or m.group(4)
        lo, hi = int(a), int(b or a)
        pages.update(range(lo, max(lo, hi) + 1))
    return pages


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

@dataclass
class QuoteResult:
    where: str
    text: str
    citation: str
    status: str   # ok / wrong page / not verbatim / not found / no page cited
    detail: str = ""


#: A notable quote must be MORE than this many words (same threshold as
#: tools/import_adventure.py's _MIN_QUOTE_WORDS): a bare interjection is
#: verbatim but not notable. Applies to notable_quotes, not encounter excerpts.
MIN_QUOTE_WORDS = 6


def check_quotes(campaign: dict, book: Book) -> list[QuoteResult]:
    items: list[tuple[str, str, str]] = []
    for npc in campaign.get("npcs") or []:
        for q in npc.get("notable_quotes") or []:
            if isinstance(q, dict) and q.get("text"):
                items.append((f"{npc.get('name')} quote", str(q["text"]), str(q.get("citation") or "")))
    for loc in campaign.get("locations") or []:
        for enc in (loc.get("encounters") or (loc.get("state") or {}).get("encounters") or []):
            ex = (enc or {}).get("book_excerpt")
            if isinstance(ex, dict) and ex.get("text"):
                items.append((f"encounter {enc.get('id')} excerpt", str(ex["text"]), str(ex.get("citation") or "")))
    for q in campaign.get("quotes") or []:
        if isinstance(q, dict) and q.get("text"):
            items.append((f"{q.get('npc', '?')} quote (top-level)", str(q["text"]), str(q.get("citation") or "")))

    results = []
    for where, text, citation in items:
        if " excerpt" not in where and len(text.split()) <= MIN_QUOTE_WORDS:
            results.append(QuoteResult(where, text, citation, "too short",
                                       f"{len(text.split())} words; a notable quote needs more than {MIN_QUOTE_WORDS}"))
            continue
        found = book.find(text)
        cited = cited_pages(citation)
        if found is None:
            joined_page, bad_piece = book.find_pieces(text)
            if joined_page is not None:
                status = "joined" if (not cited or joined_page in cited or joined_page + 1 in cited) else "wrong page"
                results.append(QuoteResult(where, text, citation, status,
                                           f"pieces found in order from p. {joined_page}"
                                           if status == "joined" else f"found on p. {joined_page}"))
                continue
            start = book.find_start(text)
            if start is not None:
                results.append(QuoteResult(where, text, citation, "not verbatim",
                                           f"starts matching on p. {start}; differs at “{_short(bad_piece, 50)}”"))
            else:
                results.append(QuoteResult(where, text, citation, "not found"))
            continue
        first, last = found
        if not cited:
            results.append(QuoteResult(where, text, citation, "no page cited", f"found on p. {first}"))
        elif first in cited or last in cited or any(first <= c <= last for c in cited):
            results.append(QuoteResult(where, text, citation, "ok"))
        else:
            results.append(QuoteResult(where, text, citation, "wrong page", f"found on p. {first}"))
    return results


def check_cast(campaign: dict) -> dict[str, Any]:
    moments = cast_guide_eval.scene_moments(campaign)
    protagonist = (campaign.get("protagonist_name") or "").strip()
    strangers: list[str] = []
    appearances = 0
    chapters = [str(c) for c in campaign.get("chapters") or []]
    loc_names = {l.get("id"): l.get("name") for l in campaign.get("locations") or []}
    for idx, lid in moments:
        lines, _n = cast_guide_eval.preview_moment(campaign, idx, lid)
        present = cast_guide_eval._present_at(campaign, lid, idx)
        appearances += len(present)
        for line in lines:
            m = re.search(r"⚠ Nothing tells the narrator how (.+) relates to", line)
            if m:
                title = chapters[idx] if chapters else "(no chapters)"
                strangers.append(f"{title} — {loc_names.get(lid, lid)}: **{m.group(1)}**")
    npcs = [n for n in campaign.get("npcs") or []
            if n.get("name") and not n.get("is_protagonist_alias") and n.get("name") != protagonist]
    return {
        "protagonist": protagonist,
        "strangers": strangers,
        "appearances": appearances,
        "no_history": [n["name"] for n in npcs if not str(n.get("history") or "").strip()],
        "speaks_no_voice": [n["name"] for n in npcs
                            if n.get("notable_quotes") and not str(n.get("voice") or "").strip()],
    }


def check_transitions(campaign: dict) -> list[str]:
    """Chapters the story reaches by skipping others (the chapters before
    it carry no quest beat, so progress jumps over them) with no authored
    chapter_transitions note."""
    chapters = [str(c) for c in campaign.get("chapters") or []]
    if not chapters:
        return []
    beats = {str(st.get("chapter")) for q in campaign.get("quests") or []
             for st in q.get("stages") or [] if st.get("chapter")}
    notes = campaign.get("chapter_transitions") or {}
    out = []
    for j, title in enumerate(chapters):
        if j == 0 or title not in beats:
            continue
        skipped = []
        i = j - 1
        while i >= 0 and chapters[i] not in beats:
            skipped.append(chapters[i])
            i -= 1
        if skipped and i >= 0 and not str(notes.get(title) or "").strip():
            out.append(f"Arriving in “{title}” skips {', '.join(f'“{s}”' for s in reversed(skipped))}")
    return out


def check_map_and_cast(campaign: dict, campaign_dir: Path | None = None) -> dict[str, list[str]]:
    """Setting-agnostic placement and packaging checks (ship, castle, town, dungeon alike).
    Every NPC needs a real home; every id an NPC or exit points at must exist; rooms should
    not be hubs with a dozen exits; talk stages want the book's own lines; music and the
    author link, when present, must resolve. All findings are lists of readable strings."""
    locs = {l.get("id") for l in campaign.get("locations") or [] if l.get("id")}
    out: dict[str, list[str]] = {"unplaced": [], "bad_ids": [], "hubs": [], "no_book_dialogue": [], "music": [], "about": [],
                                 "bad_chapters": [], "pinned": [], "one_way": [], "unreachable": [], "observer": [],
                                 "not_a_person": []}
    chapters = [str(c) for c in campaign.get("chapters") or []]
    for n in campaign.get("npcs") or []:
        name = n.get("name", "?")
        if n.get("is_protagonist_alias"):
            continue
        by_ch = n.get("location_by_chapter") or {}
        if not n.get("location") and not by_ch:
            out["unplaced"].append(name)
        for lid in [n.get("location"), *by_ch.values(), *(n.get("scene_locations") or [])]:
            if lid and lid not in locs:
                out["bad_ids"].append(f"NPC {name} -> unknown location {lid}")
    for n in campaign.get("npcs") or []:
        name = n.get("name", "?")
        if n.get("is_protagonist_alias"):
            continue
        by_ch = n.get("location_by_chapter") or {}
        if name == (campaign.get("protagonist_name") or "").strip():
            continue                                    # the player's own character is placed by the player
        if chapters:
            for ch in by_ch:
                if str(ch) not in chapters:
                    out["bad_chapters"].append(f"NPC {name}: location_by_chapter names unknown chapter {ch!r}")
        # an NPC whose own quotes are tagged to a room they are never placed in is pinned to the wrong scene
        reach = {n.get("location"), *by_ch.values(), *(n.get("scene_locations") or [])}
        said_at = {q.get("location") for q in n.get("notable_quotes") or [] if isinstance(q, dict) and q.get("location")}
        for lid in sorted(x for x in said_at if x in locs and x not in reach):
            out["pinned"].append(f"{name} speaks at {lid} but is never placed there")
    by_id = {l.get("id"): l for l in campaign.get("locations") or []}
    start = campaign.get("starting_location")
    if start in by_id:
        # a chapter jump drops the player in that chapter's opening room, so rooms joined to it are reachable too
        jump_roots = [r for r in (campaign.get("chapter_starting_locations") or {}).values() if r in by_id]
        seen, todo = {start, *jump_roots}, [start, *jump_roots]
        while todo:
            for dest in (by_id[todo.pop()].get("connections") or {}).values():
                if dest in by_id and dest not in seen:
                    seen.add(dest)
                    todo.append(dest)
        jump_targets = set((campaign.get("chapter_starting_locations") or {}).values())    # reached by a chapter jump
        out["unreachable"] = [l.get("name") or l.get("id") for l in by_id.values()
                              if l.get("id") not in seen and l.get("id") not in jump_targets]
    for l in by_id.values():
        for label, dest in (l.get("connections") or {}).items():
            if dest in by_id and l.get("id") not in (by_id[dest].get("connections") or {}).values():
                out["one_way"].append(f"{l.get('name') or l.get('id')} -> {by_id[dest].get('name') or dest} (\"{label}\") has no way back")
    # observer scenes: a room tagged to a chapter in which the protagonist has no beat, and that no quest step needs
    for lid in story_shape.observer_room_ids(campaign):
        l = by_id.get(lid) or {}
        out["observer"].append(f"{l.get('name') or lid} (only {l.get('chapter')}, a chapter without you)")
    # a ship, a vehicle, an AI voice: not a person who can stand in a room (an example book: "Echo" is the ship)
    for n in campaign.get("npcs") or []:
        why = _not_a_person(n)
        if why:
            out["not_a_person"].append(f"{n.get('name', '?')}: reads as {why}; unless the book has it stand in a room as "
                                       f"a person, fold it into the room, the lore or the protagonist's own entry")
    for l in campaign.get("locations") or []:
        conns = l.get("connections") or {}
        for label, dest in conns.items():
            if dest not in locs:
                out["bad_ids"].append(f"{l.get('id')} exit \"{label}\" -> unknown location {dest}")
        if len(conns) > 6:
            out["hubs"].append(f"{l.get('name') or l.get('id')}: {len(conns)} exits")
    for q in campaign.get("quests") or []:
        for st in q.get("stages") or []:
            who = (st.get("advance_when") or {}).get("talked_to")
            if who and not str(st.get("book_dialogue") or "").strip():
                out["no_book_dialogue"].append(f"{q.get('name', '?')}: talk to {who}")
    music = campaign.get("music")
    if isinstance(music, dict):
        if not str(music.get("credit") or "").strip():
            out["music"].append("music: block has no `credit` line")
        if not music.get("default"):
            out["music"].append("music: block has no `default` track")
        if campaign_dir:
            names = [music.get("default"), music.get("combat"), *(music.get("locations") or {}).values()]
            for t in {t for t in names if t}:
                if not (campaign_dir / "music" / t).exists():
                    out["music"].append(f"track not found in music/: {t}")
    if campaign.get("author") and not campaign.get("author_url"):
        out["about"].append("author is set but `author_url` is not (the About box link)")
    return out


_NOT_A_PERSON_RACE = re.compile(r"\b(ai|a\.i\.|artificial intelligence|ship|spaceship|starship|vessel|vehicle|computer|"
                                r"program|hologram|voice)\b", re.I)
# About the entry ITSELF ("is the ship", "a voice only"), never a person whose text mentions someone else's ship's AI.
_NOT_A_PERSON_TEXT = re.compile(r"\b(is (?:the ship|a ship'?s ai|an ai|an artificial intelligence|a voice)|voice[- ]only|"
                                r"has no body|no body or face|the ship itself|disembodied voice)\b", re.I)


def _not_a_person(npc: dict) -> str:
    """Why this cast entry is not a person who can stand in a room ("" when it is one)."""
    race = str(npc.get("race") or "")
    m = _NOT_A_PERSON_RACE.search(race)
    if m:
        return f"a {m.group(0).lower()} (race: {race.strip()})"
    text = " ".join(str(npc.get(k) or "") for k in ("role", "personality", "history", "physical_description"))
    m = _NOT_A_PERSON_TEXT.search(text)
    return f"a ship, vehicle or voice ({m.group(0)})" if m else ""


_norm_name = player_orientation.norm_name
_bare = player_orientation.bare


def check_orientation(campaign: dict) -> dict[str, list[str]]:
    """Would a stuck child know where to go? Checks found by watching real players (an example novel's self-improve
    fixes 22-61): an objective that names no place, "the observatory" when three exist, two rooms both called
    "Common Room", an objective that sends you for an item nothing ever supplies, a puzzle room with no plain
    instruction. Pure text rules (shared with tools/player_orientation.py, which fixes the first two in the
    importer); every finding is a readable string. Report only."""
    po = player_orientation
    out: dict[str, list[str]] = {"dup_names": [], "generic_names": [], "no_target": [], "ambiguous": [],
                                 "item_no_source": [], "puzzle_no_nudge": [], "advice": []}
    ctx = po.orientation_context(campaign)
    locs = ctx["locs"]
    seen: dict[str, str] = {}
    for l in locs:
        key = _bare(l["name"])
        if key in seen:
            out["dup_names"].append(f"“{l['name']}” is the name of both {seen[key]} and {l.get('id')}")
        seen.setdefault(key, str(l.get("id")))
        if key in po.GENERIC_ROOM_NAMES:
            out["generic_names"].append(f"“{l['name']}” ({l.get('id')}) says only what kind of room it is; name the place")
    rest = po.supplied_text(campaign)                   # text outside the quests, to find where an item comes from
    for q in campaign.get("quests") or []:
        for i, st in enumerate(q.get("stages") or []):
            tag = f"{q.get('name', '?')} #{i + 1}"
            desc = str(st.get("description") or "")
            if not desc:
                continue
            nd = _norm_name(desc)
            item = (st.get("advance_when") or {}).get("has_item")
            for it in (item if isinstance(item, list) else [item]):
                if it and _norm_name(it) not in rest:
                    out["item_no_source"].append(f"{tag}: needs “{it}” but nothing in the campaign supplies it")
            problem = po.objective_problem(campaign, st, ctx)
            if problem == "no_target":
                out["no_target"].append(f"{tag}: “{_short(desc, 60)}” names no place, person or item")
            elif problem == "ambiguous":
                w = next((w for w in sorted(ctx["shared"]) if re.search(rf"\b{re.escape(w)}\b", nd)), "?")
                out["ambiguous"].append(f"{tag}: says “{w}” but {ctx['tails'].get(w, 2)} rooms end that way; use the full name")
    for l in locs:
        puzzle = po.needs_nudge(l)
        if puzzle and not str(l.get("nudge") or "").strip():
            out["puzzle_no_nudge"].append(f"{l['name']} ({l.get('id')})")
    # advisory (never counted): shape of the story
    stages = [st for q in campaign.get("quests") or [] for st in q.get("stages") or []]
    kinds = {k for st in stages for k in (st.get("advance_when") or {})}
    if len(stages) >= 10 and kinds <= {"talked_to", "location", "chapter"}:
        out["advice"].append("every step is 'go there' or 'talk to someone'; consider evidence steps (`has_item` with a "
                             "`spawn_item` reaction), a countdown, or a case file where the book has them")
    if stages and not any(st.get("staging") for st in stages):
        out["advice"].append("no stage has `staging` (what the scene feels like, and the exact moment it ends)")
    if not campaign.get("glossary"):
        out["advice"].append("no `glossary`; fine only if the book coins no words a child would stop on")
    return out


def definition_of_done(campaign: dict, book: "Book | None" = None,
                       cross_ref_problems: list[str] | None = None) -> list[tuple[str, str, str]]:
    """The claude-import skill's "Definition of done" as [(label, status, detail)], status "ok" | "attention" |
    "skipped". Report only -- nothing here changes the campaign or stops a save. `cross_ref_problems` is the
    result of the importer's check_campaign_yaml (the checker this file may not import itself); None = not run."""
    rows: list[tuple[str, str, str]] = []

    def row(label: str, ok: bool | None, detail: str = "") -> None:
        rows.append((label, "skipped" if ok is None else ("ok" if ok else "attention"), detail))

    if cross_ref_problems is None:
        row("Cross-reference check (--check-campaign) is clean", None, "not run")
    else:
        row("Cross-reference check (--check-campaign) is clean", not cross_ref_problems,
            f"{len(cross_ref_problems)} finding(s)" if cross_ref_problems else "")
    if book:
        results = check_quotes(campaign, book)
        bad = [r for r in results if r.status not in ("ok", "joined", "no page cited")]
        row("Every quote and book excerpt is word for word on its cited page", not bad,
            f"{len(bad)} of {len(results)} not verbatim" if bad else f"{len(results)} checked")
    else:
        row("Every quote and book excerpt is word for word on its cited page", None, "no source text found")
    cast = check_cast(campaign)
    row("Stranger risk is 0", not cast["strangers"],
        f"{len(cast['strangers'])} of {cast['appearances']} appearances" if cast["strangers"] else "")
    row("Every NPC who speaks has a voice", not cast["speaks_no_voice"], ", ".join(cast["speaks_no_voice"][:6]))
    row("Every recurring NPC has a history", not cast["no_history"], f"{len(cast['no_history'])} without" if cast["no_history"] else "")
    trans = check_transitions(campaign)
    row("Every chapter jump has a transition note", not trans, f"{len(trans)} without" if trans else "")
    if book:
        missing = check_missing(campaign, book)
        row("Every repeated name in the book is in the cast, or is a place/organization", not missing,
            ", ".join(m["name"] for m in missing[:6]))
    else:
        row("Every repeated name in the book is in the cast, or is a place/organization", None, "no source text found")

    chapters = campaign.get("chapters") or []
    locs = campaign.get("locations") or []
    if chapters:
        untagged = [l.get("name") or l.get("id") for l in locs if not l.get("chapter")]
        row("Every location has a chapter tag", not untagged, f"{len(untagged)} without" if untagged else "")
    else:
        row("Every location has a chapter tag", None, "the book has no chapters")
    no_prose = [l.get("name") or l.get("id") for l in locs if not (l.get("prose") or {})]
    row("Every location has a prose block", not no_prose, f"{len(no_prose)} without" if no_prose else "")

    mc = check_map_and_cast(campaign, None)
    row("Every NPC has a real starting place; every id points somewhere",
        not (mc["unplaced"] or mc["bad_ids"]), f"{len(mc['unplaced'])} unplaced, {len(mc['bad_ids'])} bad id(s)"
        if (mc["unplaced"] or mc["bad_ids"]) else "")
    row("No room has more than 6 exits", not mc["hubs"], "; ".join(mc["hubs"][:4]))
    row("Every exit has a way back, and every room can be reached from the start",
        not (mc["one_way"] or mc["unreachable"]),
        f"{len(mc['one_way'])} one-way exit(s), {len(mc['unreachable'])} unreachable room(s)"
        if (mc["one_way"] or mc["unreachable"]) else "")
    row("No room exists only for a scene the protagonist is not in (observer scenes)", not mc["observer"],
        "; ".join(mc["observer"][:3]))
    row("Every cast entry is a person who can stand in a room (no ships, vehicles or voices)", not mc["not_a_person"],
        "; ".join(mc["not_a_person"][:3]))
    row("Every NPC timeline names real chapters, and nobody is pinned to a room they have left",
        not (mc["bad_chapters"] or mc["pinned"]),
        f"{len(mc['bad_chapters'])} bad chapter(s), {len(mc['pinned'])} pinned" if (mc["bad_chapters"] or mc["pinned"]) else "")
    row("Every talk stage carries the book's own lines (book_dialogue)", not mc["no_book_dialogue"],
        f"{len(mc['no_book_dialogue'])} without" if mc["no_book_dialogue"] else "")
    if book:
        bad_dlg = check_book_dialogue_lines(campaign, book)
        row("Every spoken line in book_dialogue is word for word in the book", not bad_dlg,
            f"{len(bad_dlg)} not found, e.g. {bad_dlg[0]}" if bad_dlg else "")

    po = check_orientation(campaign)
    row("Room names are unique and say which place it is", not (po["dup_names"] or po["generic_names"]),
        f"{len(po['dup_names'])} duplicate, {len(po['generic_names'])} generic" if (po["dup_names"] or po["generic_names"]) else "")
    row("Every objective names its place, person or item, and none is ambiguous", not (po["no_target"] or po["ambiguous"]),
        f"{len(po['no_target'])} name nothing, {len(po['ambiguous'])} ambiguous" if (po["no_target"] or po["ambiguous"]) else "")
    row("Every item an objective asks for is supplied somewhere", not po["item_no_source"],
        f"{len(po['item_no_source'])} unsupplied" if po["item_no_source"] else "")
    row("Every puzzle, barrier or fight room has a `nudge`", not po["puzzle_no_nudge"],
        f"{len(po['puzzle_no_nudge'])} without" if po["puzzle_no_nudge"] else "")

    protagonist = (campaign.get("protagonist_name") or "").strip()
    pn = next((n for n in campaign.get("npcs") or [] if n.get("name") == protagonist), None) if protagonist else None
    if pn is not None:
        pers = pn.get("personality")
        four = isinstance(pers, dict) and all(k in pers for k in ("traits", "ideals", "bonds", "flaws"))
        row("The protagonist's personality is the four-part mapping with bonds", bool(four and str(pers.get("bonds") or "").strip()))
    else:
        row("The protagonist's personality is the four-part mapping with bonds", None, "no protagonist")
    stages = [(q.get("name"), st) for q in campaign.get("quests") or [] for st in q.get("stages") or []]
    if stages:
        no_trigger = [n for n, st in stages if not st.get("advance_when")]
        row("Every quest stage has an advance_when", not no_trigger, f"{len(no_trigger)} without" if no_trigger else "")
    row("genre is set", bool(campaign.get("genre")), "the engine will guess" if not campaign.get("genre") else "")
    # A link is optional: a long-dead or public-domain author has none, so a
    # missing one is informational, never a problem to fix.
    row("author and author_url are set (About box)",
        True if (campaign.get("author_url") or not campaign.get("author")) else None,
        "no author link (optional)" if campaign.get("author") and not campaign.get("author_url") else "")
    return rows


def render_definition_of_done(rows: list[tuple[str, str, str]]) -> list[str]:
    mark = {"ok": "[x]", "attention": "[ ]", "skipped": "[-]"}
    return [f"- {mark[st]} {label}" + (f" -- {detail}" if detail else "") for label, st, detail in rows]


def check_book_dialogue_lines(campaign: dict, book: "Book") -> list[str]:
    """Quoted speech in a stage's book_dialogue that is not in the book (a tolerant 4-word-run match, as the
    claude-import skill's check_book_dialogue.py does). Returns readable findings."""
    def words(t: str) -> list[str]:
        t = (t or "").lower().replace("-\n", "").replace("’", "'").replace("‘", "'").replace("-", "").replace("'", "")
        return re.findall(r"[a-z0-9à-ÿ]+", t)

    def shingles(ws: list[str]) -> list[tuple]:
        return [tuple(ws[i:i + 4]) for i in range(max(1, len(ws) - 3))]

    from book_dialogue import fix_ocr_slips                      # the same scan-slip repair the importer applies
    have = set(shingles(words(fix_ocr_slips(book.plain()))))
    bad: list[str] = []
    for q in campaign.get("quests") or []:
        for i, st in enumerate(q.get("stages") or []):
            for line in str(st.get("book_dialogue") or "").splitlines():
                if line.startswith("Note:") or ": " not in line:
                    continue
                body = line.split(": ", 1)[1].replace("“", '"').replace("”", '"')
                for k, seg in enumerate(body.split('"')):
                    ws = words(seg)
                    if k % 2 == 1 and len(ws) >= 4:
                        sh = shingles(ws)
                        if sum(1 for x in sh if x in have) / len(sh) < 0.9:
                            bad.append(f"{q.get('name')} #{i + 1}: {seg[:70]}")
    return bad


def check_missing(campaign: dict, book: Book) -> list[dict]:
    index = cast_guide.build_index(campaign, book.plain())
    rows = cast_guide.find_missing_cast(index, campaign)
    firsts = [str(n.get("name") or "").split()[0].lower() for n in campaign.get("npcs") or [] if n.get("name")]
    # a short form of a cast member's first name ("Dom" for Dominic) is that person, not a missing one
    return [r for r in rows if not any(len(f) > len(r["name"]) >= 3 and f.startswith(r["name"].lower()) for f in firsts)]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _short(text: str, n: int = 70) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return (text[: n - 1] + "…") if len(text) > n else text


CAMPAIGN_DIR: list = [None]  # set by main() so the music files can be looked up


def build_report(campaign: dict, book: Book | None, source: Path | None,
                 cross_ref_problems: list[str] | None = None) -> tuple[str, int]:
    problems = 0
    out = [f"# Hand-import checks — {campaign.get('name', '?')}", ""]
    out.append(f"Book: `{source}` ({len(book.pages)} pages)" if book else
               "Book: none found -- quote and missing-cast checks skipped (pass --source).")
    out.append("")

    if book:
        results = check_quotes(campaign, book)
        bad = [r for r in results if r.status != "ok"]
        problems += sum(1 for r in bad if r.status not in ("no page cited", "joined"))
        ok = len(results) - len(bad)
        joined = sum(1 for r in bad if r.status == "joined")
        out += [f"## Quotes and book excerpts: {ok} of {len(results)} verbatim on the cited page", ""]
        if joined:
            out.append(f"{joined} more are stitched across a speech tag or an ellipsis: every word "
                       "is the book's, in order, on the cited page. Acceptable; listed for review.")
            out.append("")
        if bad:
            out += ["| Where | Text | Cited | Result |", "|---|---|---|---|"]
            for r in bad:
                detail = f"{r.status}" + (f" ({r.detail})" if r.detail else "")
                out.append(f"| {r.where} | {_short(r.text).replace('|', '/')} | {r.citation} | {detail} |")
            out.append("")

    cast = check_cast(campaign)
    n_strangers = len(cast["strangers"])
    problems += n_strangers
    out += [f"## Who knows the protagonist: stranger risk {n_strangers} of {cast['appearances']}", ""]
    if cast["protagonist"]:
        out.append(f"NPCs in a chapter's opening scene with {cast['protagonist']} and no "
                   "`known_relationships` entry the narrator would show for them. Each needs one, "
                   "even if it only says they have never met.")
        out.append("")
        out += [f"- {s}" for s in cast["strangers"]] or ["- none"]
    else:
        out.append("No protagonist_name -- nothing to check.")
    out.append("")
    out += ["## Cast fields", ""]
    out.append("- No `history`: " + (", ".join(cast["no_history"]) or "none"))
    out.append("- Speak on the page (have quotes) but no `voice`: " + (", ".join(cast["speaks_no_voice"]) or "none"))
    problems += len(cast["speaks_no_voice"])
    out.append("")

    transitions = check_transitions(campaign)
    out += [f"## Chapter jumps without a transition note: {len(transitions)}", ""]
    if transitions:
        out.append("The player sees only “Chapter N … passes without you.” Author a grounded "
                   "`chapter_transitions` note for each, or confirm the bare line is right.")
        out.append("")
        out += [f"- {t}" for t in transitions]
    else:
        out.append("- none")
    out.append("")

    mc = check_map_and_cast(campaign, CAMPAIGN_DIR[0])
    hard = mc["unplaced"] + mc["bad_ids"]
    problems += len(hard)
    out += ["## Placement and map", ""]
    out.append("- NPCs with no location at all: " + (", ".join(mc["unplaced"]) or "none"))
    out.append("- Ids that point nowhere: " + ("; ".join(mc["bad_ids"]) or "none"))
    out.append("- Rooms with more than 6 exits (a hub is confusing; consider a linear map): "
               + ("; ".join(mc["hubs"]) or "none"))
    out.append("- Exits with no way back: " + ("; ".join(mc["one_way"][:15]) or "none"))
    out.append("- Rooms unreachable from the start: " + (", ".join(mc["unreachable"][:15]) or "none"))
    out.append("- Observer-scene candidates (rooms for chapters without the protagonist): " + ("; ".join(mc["observer"][:15]) or "none"))
    out.append("- Cast entries that are not a person (a ship, a vehicle, an AI voice): " + ("; ".join(mc["not_a_person"][:15]) or "none"))
    out.append("- NPC timelines naming unknown chapters: " + ("; ".join(mc["bad_chapters"][:10]) or "none"))
    out.append("- NPCs pinned to the wrong scene (speak where they are never placed): " + ("; ".join(mc["pinned"][:15]) or "none"))
    out.append("")
    out += ["## Packaging", ""]
    out.append(f"- Talk stages with no `book_dialogue` ({len(mc['no_book_dialogue'])}): "
               + ("; ".join(mc["no_book_dialogue"][:10]) + (" ..." if len(mc["no_book_dialogue"]) > 10 else "")
                  if mc["no_book_dialogue"] else "none"))
    out.append("- Music: " + ("; ".join(mc["music"]) or "ok or not used"))
    out.append("- About box: " + ("; ".join(mc["about"]) or "ok"))
    problems += len(mc["music"])
    out.append("")

    po = check_orientation(campaign)
    out += ["## Player orientation (would a stuck child know where to go?)", ""]
    for label, key in (("Rooms sharing a name", "dup_names"), ("Rooms named only by kind", "generic_names"),
                       ("Objectives naming no place, person or item", "no_target"),
                       ("Objectives that could mean several rooms", "ambiguous"),
                       ("Items an objective asks for that nothing supplies", "item_no_source"),
                       ("Puzzle, barrier or fight rooms with no `nudge`", "puzzle_no_nudge")):
        out.append(f"- {label}: " + ("; ".join(po[key][:12]) + (" ..." if len(po[key]) > 12 else "") if po[key] else "none"))
        problems += len(po[key]) if key != "puzzle_no_nudge" else 0
    for a in po["advice"]:
        out.append(f"- Advice: {a}")
    out.append("")

    if book:
        missing = check_missing(campaign, book)
        out += ["## Names the book repeats that aren't in the cast", ""]
        if missing:
            out.append("A missing character, or a place/organization/demonym -- check each.")
            out.append("")
            for row in missing:
                page = f", first on p. {row['first_page']}" if row.get("first_page") is not None else ""
                out.append(f"- {row['name']} ({row['mentions']} mentions{page}"
                           f"{', speaks' if row.get('speaks') else ''})")
        else:
            out.append("- none")
        out.append("")

    dod = definition_of_done(campaign, book, cross_ref_problems)
    out += ["## Definition of done", "", "[x] holds, [ ] needs attention, [-] could not be checked.", ""]
    out += render_definition_of_done(dod)
    out.append("")
    if cross_ref_problems:
        out += ["## Cross-reference findings", ""] + [f"- {p}" for p in cross_ref_problems] + [""]

    out.insert(3, f"**{problems} problem(s) need attention.**\n")
    return "\n".join(out), problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign_dir")
    parser.add_argument("--source", help="the book: a PDF or page-marked text file")
    parser.add_argument("--start-page", type=int)
    parser.add_argument("--end-page", type=int)
    parser.add_argument("--out", help="also write the report here")
    args = parser.parse_args(argv)

    cdir = Path(args.campaign_dir)
    CAMPAIGN_DIR[0] = cdir
    with open(cdir / "campaign.yaml", encoding="utf-8") as f:
        campaign = yaml.safe_load(f) or {}
    source = Path(args.source) if args.source else default_source(cdir)
    book = Book(load_book(source, args.start_page, args.end_page)) if source else None
    report, problems = build_report(campaign, book, source)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
