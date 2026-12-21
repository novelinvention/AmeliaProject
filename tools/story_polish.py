"""Story polish for an imported campaign: what the an example novel rewrite added by hand to make a story fun to play, not just
completable (the claude-import skill's "Stage variety and scene control").

  min_exchanges   a conversation that lasts: counted from the book's own lines for the step (no model)
  quest order     later quests appear when the one before finishes, only when the quests do not interleave (no model)
  evidence        a document the protagonist reads or is handed becomes a `has_item` step; a `spawn_item` reaction puts
                  it in the scene's room (model finds it, code checks it is in the book)
  case file       with three or more evidence items: each opens a `discovered: false` lore entry, and the narrator's own
                  `reveal_clue` tool is turned off (`narrator_tools_off`)
  countdown       one story-wide deadline: the span comes from the book's sentence, never from the model
  staging         per step: how the scene feels and the exact moment it ends (model drafts, code checks)

The import model drafts; code verifies against the book or drops. Nothing existing is overwritten. Pure code plus an
injected `llm_calls` (same shape as tools/campaign_packaging.py), so it runs without a model in tests.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "app" / "llm"))
sys.path.insert(0, str(_REPO / "tools"))

from prompt_loader import load_prompt  # noqa: E402
import cast_guide  # noqa: E402
from book_dialogue import _window_pages, candidate_passages, fix_ocr_slips, line_is_in  # noqa: E402
from chapter_deaths import chapter_of_page, normalize_ranges, pages_of  # noqa: E402
from source_grounding import PassageRetriever  # noqa: E402
import story_shape  # noqa: E402

LlmCalls = Callable[[list[tuple[str, dict]]], Iterable[tuple[int, "str | None", "Exception | None"]]]
_LLM_OPTS = {"expect_json": True, "temperature": 0.0}
_EVIDENCE_PROMPT = load_prompt("importer/story_evidence.txt")
_COUNTDOWN_PROMPT = load_prompt("importer/story_countdown.txt")
_STAGING_PROMPT = load_prompt("importer/story_staging.txt")

MAX_EVIDENCE = 8
CASE_FILE_MIN = 3
# every message in this list keeps a lasting conversation moving; a narrow topic word would otherwise stall the player
GENERIC_TOPICS = ["hi", "hello", "hey", "what", "why", "how", "who", "ok", "okay", "talk", "tell me", "yes", "?"]
_MECHANICS = re.compile(r"\b(dc|d20|saving throw|skill check|hit points?|hp|armor class)\b|\b\d{2,}\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]{4,}")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40] or "x"


story_stages = story_shape.story_stages


def _add_reaction(campaign: dict, rid: str, when: str, then: list[dict]) -> None:
    reactions = campaign.setdefault("reactions", [])
    if any(isinstance(r, dict) and r.get("id") == rid for r in reactions):
        return
    reactions.append({"id": rid, "when": when, "then": then, "once": True})


def ensure_order_gaps(campaign: dict) -> bool:
    """Stages are often numbered 1, 2, 3 ...; spread every `order` (and every `present_from_order`) by 10 so a step can
    be inserted between two others. Only done when needed; relative order is unchanged."""
    orders = sorted({st["order"] for _q, _i, st in story_stages(campaign) if isinstance(st.get("order"), int)})
    if not any(b - a < 10 for a, b in zip(orders, orders[1:])):
        return False
    for _q, _i, st in story_stages(campaign):
        if isinstance(st.get("order"), int):
            st["order"] *= 10
    for key in ("npcs", "locations"):
        for e in campaign.get(key) or []:
            if isinstance(e.get("present_from_order"), int):
                e["present_from_order"] *= 10
    return True


# ---------------------------------------------------------------- min_exchanges (no model)
def apply_min_exchanges(campaign: dict) -> int:
    """A talk step whose book exchange has the protagonist speaking 3+ times needs 2 matching messages, 6+ needs 3.
    The step's topic list is widened with ordinary conversation words so a player is not stuck on one keyword."""
    prot = (campaign.get("protagonist_name") or "").strip().lower()
    if not prot:
        return 0
    names = {prot, prot.split()[0], prot.split()[-1]}
    n = 0
    for _q, _i, st in story_stages(campaign):
        aw = st.get("advance_when") or {}
        if not aw.get("talked_to") or "min_exchanges" in aw:
            continue
        speakers = [ln.split(": ", 1)[0].strip().lower() for ln in str(st.get("book_dialogue") or "").splitlines()
                    if ": " in ln and not ln.startswith("Note:")]
        said = sum(1 for s in speakers if s in names)
        need = 3 if said >= 6 else 2 if said >= 3 else 0
        if not need:
            continue
        aw["min_exchanges"] = need
        topic = aw.get("topic")
        if topic:
            have = list(topic) if isinstance(topic, list) else [topic]
            aw["topic"] = have + [t for t in GENERIC_TOPICS if t not in have]
        n += 1
    return n


# ---------------------------------------------------------------- one quest at a time (no model)
def apply_quest_visibility(campaign: dict) -> tuple[int, str]:
    """Hide each quest until the one before it is finished, but only when the quests run one after another in story
    order. Interleaved quests would be revealed after their own steps were done, so those are left alone.
    Returns (quests hidden, reason when none)."""
    spans = []
    for q in campaign.get("quests") or []:
        orders = [s["order"] for s in q.get("stages") or [] if isinstance(s.get("order"), (int, float))]
        if orders:
            spans.append((min(orders), max(orders), q))
    spans.sort(key=lambda t: t[0])
    if len(spans) < 2:
        return 0, "fewer than two quests"
    for a, b in zip(spans, spans[1:]):
        if a[1] >= b[0]:
            return 0, f"“{a[2].get('name')}” and “{b[2].get('name')}” interleave in story order"
    revealed = {a.get("quest") for r in campaign.get("reactions") or [] if isinstance(r, dict)
                for a in r.get("then") or [] if isinstance(a, dict) and a.get("type") == "reveal_quest"}
    n = 0
    for (_lo, _hi, prev), (_l2, _h2, q) in zip(spans, spans[1:]):
        if q.get("discovered") is False or q.get("name") in revealed:
            continue
        q["discovered"] = False
        _add_reaction(campaign, f"reveal_{_slug(q.get('name'))}", f"quest_complete:{prev.get('name')}",
                      [{"type": "reveal_quest", "quest": q.get("name")}])
        n += 1
    return n, ""


# ---------------------------------------------------------------- placing a step
stage_location_id = story_shape.stage_location_id


def _loc(campaign: dict, loc_id: str | None) -> dict:
    return next((l for l in campaign.get("locations") or [] if l.get("id") == loc_id), {})


# ---------------------------------------------------------------- the protagonist's character sheet (no model)
_PERSONALITY_KEYS = ("traits", "ideals", "bonds", "flaws")


def _first_sentence(text: str, limit: int = 160) -> str:
    t = " ".join(str(text or "").split())
    t = re.split(r"(?<=[.!?])\s+", t)[0] if t else ""
    return t.rstrip(" .") if len(t) <= limit else t[:limit].rsplit(" ", 1)[0].rstrip(" ,.") + "…"


def apply_protagonist_personality(campaign: dict) -> int:
    """The protagonist's `personality` as the four-part mapping the character sheet is pre-filled from (traits, ideals,
    bonds, flaws), with `bonds` naming their people from their own `known_relationships` as they stand when the story
    opens (never a relationship that forms later). A prose string becomes `traits`; an existing mapping only gets an
    empty `bonds` filled. Returns how many people `bonds` names (0 when nothing changed)."""
    name = (campaign.get("protagonist_name") or "").strip()
    npc = next((n for n in campaign.get("npcs") or [] if n.get("name") == name), None) if name else None
    if npc is None:
        return 0
    pers = npc.get("personality")
    if isinstance(pers, dict):
        four = {k: str(pers.get(k) or "").strip() for k in _PERSONALITY_KEYS}
    else:
        four = {k: "" for k in _PERSONALITY_KEYS}
        four["traits"] = str(pers or "").strip()
    people: list[str] = []
    if not four["bonds"]:
        for r in npc.get("known_relationships") or []:
            if not isinstance(r, dict) or not r.get("npc") or r.get("known_before_story") is False:
                continue
            tie = _first_sentence(r.get("description") or "")
            people.append(f"{r['npc']}: {tie}" if tie else str(r["npc"]))
            if len(people) == 8:
                break
        four["bonds"] = "; ".join(people)
    if four == pers:
        return 0
    npc["personality"] = four
    return len(people)


# ---------------------------------------------------------------- observer scenes (no model)
def _bridge_exits(locs: list[dict], gone: set[str]) -> int:
    """Join the kept rooms on either side of the removed ones so the walk stays unbroken: A -> R1 -> R2 -> B becomes
    A -> B (with the exit label that led into B) and B -> A the same way back. Returns how many exits were added."""
    by_id = {l.get("id"): l for l in locs}
    added = 0
    for a in [l for l in locs if l.get("id") not in gone]:
        for _la, first in list((a.get("connections") or {}).items()):
            if first not in gone or first not in by_id:
                continue
            reach: dict[str, str] = {}                  # kept room -> the label of the exit that enters it
            seen, stack = {first}, [first]
            while stack:
                r = stack.pop()
                for lb, d2 in (by_id.get(r, {}).get("connections") or {}).items():
                    if d2 in gone:
                        if d2 not in seen and d2 in by_id:
                            seen.add(d2)
                            stack.append(d2)
                    elif d2 in by_id and d2 != a.get("id"):
                        reach.setdefault(d2, lb)
            back = next((lb for lb, d2 in (by_id[first].get("connections") or {}).items() if d2 == a.get("id")), None)
            for b, lb in reach.items():
                ac = a.setdefault("connections", {})
                if b not in ac.values():
                    ac[lb if lb not in ac else f"on to {by_id[b].get('name') or b}"] = b
                    added += 1
                bc = by_id[b].setdefault("connections", {})
                if a.get("id") not in bc.values():
                    label = back or f"back to {a.get('name') or a.get('id')}"
                    bc[label if label not in bc else f"back to {a.get('name') or a.get('id')}"] = a.get("id")
                    added += 1
    return added


def remove_observer_rooms(campaign: dict) -> dict[str, list[str]]:
    """Drop every room that exists only for a scene the protagonist is not in (story_shape.observer_room_ids: tagged
    to a chapter with no quest step, needed by no step, not the start), and keep the world consistent: exits on
    either side are joined, a chapter that opened in such a room no longer jumps there, reactions and music stop
    naming it, and the people placed there move to their next real room -- or, when the book never stages them with
    the protagonist and nothing else refers to them, leave the cast (the skill: never a room, or a person, for a scene
    the protagonist is not in). Returns {what: [lines]}; everything is listed so it can be reviewed."""
    rep: dict[str, list[str]] = {"rooms": [], "exits": [], "moved": [], "dropped": [], "scrubbed": [], "skipped": []}
    doomed = story_shape.observer_room_ids(campaign)
    if not doomed:
        return rep
    locs = campaign.get("locations") or []
    chapters = story_shape.chapter_titles(campaign)
    # A chapter with no quest step is read as a chapter without the protagonist. When MOST chapters read that way, or
    # most of the map would go, the chapter tags on the steps are what is broken (one import tagged every step with
    # the same chapter), not the rooms: leave the map alone and say why. Confirmed on example_campaign: 87 of 165 rooms.
    covered = len(story_shape.beat_chapters(campaign) & set(chapters))
    if chapters and covered * 2 < len(chapters):
        rep["skipped"].append(f"quest steps carry a chapter for only {covered} of {len(chapters)} chapters; fix the "
                              "steps' chapter tags before trusting which chapters pass without the protagonist")
        return rep
    if len(doomed) * 4 > len(locs):
        rep["skipped"].append(f"{len(doomed)} of {len(locs)} rooms would go; more than a quarter of the map is not an "
                              "observer-scene problem -- review the chapter tags instead")
        return rep
    by_id = {l.get("id"): l for l in locs}
    gone = set(doomed)
    kept_ids = [l.get("id") for l in locs if l.get("id") not in gone]

    def _real(lid: Any) -> bool:
        return bool(lid) and lid in by_id and lid not in gone

    referenced: set[str] = set()                        # NPC names something outside the doomed rooms needs
    for q in campaign.get("quests") or []:
        for st in q.get("stages") or []:
            who = (st.get("advance_when") or {}).get("talked_to")
            referenced.update(who if isinstance(who, list) else [who])
    for l in locs:
        if l.get("id") in gone:
            continue
        for enc in l.get("encounters") or []:
            if isinstance(enc, dict) and enc.get("npc_participant"):
                referenced.add(enc["npc_participant"])
    for r in campaign.get("reactions") or []:
        for step in (r.get("then") or []) if isinstance(r, dict) else []:
            if isinstance(step, dict) and step.get("npc"):
                referenced.add(step["npc"])
    referenced.discard(None)                            # a relationship entry alone does not keep someone in the cast

    # the people: strip the doomed rooms from every placement, then settle anyone left homeless
    npcs = campaign.get("npcs") or []
    survivors: list[dict] = []
    dropped_names: set[str] = set()
    for n in npcs:
        name = n.get("name") or "?"
        by_ch = {c: lid for c, lid in (n.get("location_by_chapter") or {}).items() if _real(lid)}
        scenes = [lid for lid in (n.get("scene_locations") or []) if _real(lid)]
        if n.get("location_by_chapter") is not None:
            if by_ch:
                n["location_by_chapter"] = by_ch
            else:
                n.pop("location_by_chapter", None)
        if n.get("scene_locations") is not None:
            if scenes:
                n["scene_locations"] = scenes
            else:
                n.pop("scene_locations", None)
        if _real(n.get("location")):
            survivors.append(n)
            continue
        new_home = next((by_ch[c] for c in chapters if c in by_ch), None) or (scenes[0] if scenes else None)
        if new_home:
            n["location"] = new_home
            rep["moved"].append(f"{name} -> {by_id[new_home].get('name') or new_home} (their next real scene)")
            survivors.append(n)
        elif name in referenced or name == campaign.get("protagonist_name") or n.get("is_protagonist_alias"):
            old_pos = next((i for i, l in enumerate(locs) if l.get("id") == n.get("location")), 0)
            fallback = next((l.get("id") for l in reversed(locs[:old_pos]) if l.get("id") not in gone), None) \
                or (kept_ids[0] if kept_ids else None)
            if fallback:
                n["location"] = fallback
                rep["moved"].append(f"{name} -> {by_id[fallback].get('name') or fallback} (nearest kept room; review)")
                survivors.append(n)
            else:
                dropped_names.add(name)
        else:
            dropped_names.add(name)
    for n in survivors:
        for q in n.get("notable_quotes") or []:
            if isinstance(q, dict) and q.get("location") in gone:
                q["location"] = n.get("location")
    if dropped_names:
        for n in survivors:
            rels = n.get("known_relationships") or []
            kept = [r for r in rels if not (isinstance(r, dict) and r.get("npc") in dropped_names)]
            if len(kept) != len(rels):
                n["known_relationships"] = kept
                rep["scrubbed"].append(f"{n.get('name')}: {len(rels) - len(kept)} relationship(s) to a dropped person")
        rep["dropped"].extend(sorted(f"{name} (only ever in a scene without you)" for name in dropped_names))
    campaign["npcs"] = survivors

    # the map: join the rooms on either side of the removed ones, then take them out
    added = _bridge_exits(locs, gone)
    for l in locs:
        if l.get("id") not in gone:
            l["connections"] = {label: dest for label, dest in (l.get("connections") or {}).items() if dest not in gone}
    for rid in doomed:
        room = by_id[rid]
        rep["rooms"].append(f"{room.get('name') or rid} ({room.get('chapter')}, a chapter without you)")
    if added:
        rep["exits"].append(f"{added} exit(s) joined around the removed room(s)")
    campaign["locations"] = [l for l in locs if l.get("id") not in gone]

    # everything else that names a room
    starts = campaign.get("chapter_starting_locations") or {}
    for ch in [c for c, lid in starts.items() if lid in gone]:
        starts.pop(ch, None)
        rep["scrubbed"].append(f"chapter_starting_locations: {ch} no longer opens in a removed room")
    music = campaign.get("music")
    if isinstance(music, dict) and isinstance(music.get("locations"), dict):
        for lid in [k for k in music["locations"] if k in gone]:
            music["locations"].pop(lid, None)
    kept_reactions = []
    for r in campaign.get("reactions") or []:
        if not isinstance(r, dict):
            kept_reactions.append(r)
            continue
        then = [step for step in (r.get("then") or [])
                if not (isinstance(step, dict) and (step.get("location") in gone or step.get("to") in gone))]
        if len(then) != len(r.get("then") or []):
            rep["scrubbed"].append(f"reaction {r.get('id') or '?'}: {len(r.get('then') or []) - len(then)} step(s) into a removed room")
        if then or not r.get("then"):
            r["then"] = then
            kept_reactions.append(r)
    campaign["reactions"] = kept_reactions
    return rep


# ---------------------------------------------------------------- evidence
_DOC = re.compile(r"\b(report|letter|note|message|log|logs|readout|record|records|map|list|tablet|file|diary|journal|"
                  r"transcript|memo|telegram|scroll|document|printout|photograph|ledger|manifest|contract|warrant)\b", re.I)
_SHOWN = re.compile(r"\b(read|reads|reading|handed|hands|passed|slid|shows|showed|displayed|opened|unfolded|"
                    r"scrolled|printed|scanned|wrote|written|pulled up)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?”\"])\s+", re.sub(r"\s+", " ", text)) if s.strip()]


def evidence_candidates(campaign: dict, pages: dict[int, str], ranges: list[dict],
                        renames: dict[str, str] | None = None, limit: int = 20) -> list[dict]:
    """Passages that look like the protagonist reading or being handed a document, in chapters the player plays
    (a chapter with a quest step). Best two per chapter, best `limit` overall."""
    playable = {str(st.get("chapter")) for _q, _i, st in story_stages(campaign) if st.get("chapter")}
    per_chapter: dict[str, list[tuple[int, int, str]]] = {}
    for page, text in pages.items():
        ch = chapter_of_page(page, ranges, renames)
        if not ch or ch not in playable:
            continue
        sents = _sentences(fix_ocr_slips(text))
        for k, s in enumerate(sents):
            score = (2 if _DOC.search(s) else 0) + (2 if _SHOWN.search(s) else 0)
            if score >= 4:
                ctx = " ".join(sents[max(0, k - 1):k + 2])[:700]
                per_chapter.setdefault(ch, []).append((score, page, ctx))
    out = []
    for ch, rows in per_chapter.items():
        for score, page, ctx in sorted(rows, key=lambda r: -r[0])[:2]:
            out.append({"chapter": ch, "page": page, "text": ctx, "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:limit]


def interpret_evidence(answer: Any, cands: list[dict], existing_names: set[str]) -> list[dict]:
    """[{chapter, page, name, description}] -- text word for word in its passage, or a summary made of the passage's
    own words; one per chapter."""
    if isinstance(answer, dict):
        answer = next((v for v in answer.values() if isinstance(v, list)), [])
    if not isinstance(answer, list):
        return []
    out, chapters_used = [], set()
    for item in answer:
        if not isinstance(item, dict):
            continue
        try:
            c = cands[int(item.get("n")) - 1]
        except (TypeError, ValueError, IndexError):
            continue
        name = " ".join(str(item.get("name") or "").split()).strip(" .\"")
        if not 3 <= len(name) <= 60 or _MECHANICS.search(name) or name.lower() in existing_names or c["chapter"] in chapters_used:
            continue
        words = [w.lower() for w in _WORD.findall(name)]
        if words and sum(1 for w in words if w in c["text"].lower()) / len(words) < 0.5:
            continue
        text = " ".join(str(item.get("text") or "").split())
        summary = " ".join(str(item.get("summary") or "").split())
        if text and line_is_in(text, c["text"]) and len(text) <= 420:
            desc = text
        elif not text and summary and len(summary) <= 240:
            content = [w.lower() for w in _WORD.findall(summary)]
            if not content or sum(1 for w in content if w in c["text"].lower()) / len(content) < 0.7:
                continue
            desc = summary
        else:
            continue
        chapters_used.add(c["chapter"])
        existing_names.add(name.lower())
        out.append({"chapter": c["chapter"], "page": c["page"], "name": name, "description": desc})
        if len(out) >= MAX_EVIDENCE:
            break
    return out


def apply_evidence(campaign: dict, items: list[dict]) -> list[dict]:
    """Insert a `has_item` step after the first step of the item's chapter, in that step's quest, and a `spawn_item`
    reaction at `chapter_reached:<chapter>` putting the item in that step's room. Returns the items placed."""
    placed: list[dict] = []
    if not items:
        return placed
    ensure_order_gaps(campaign)
    after_count: dict[int, int] = {}
    for it in items:
        anchor = next(((q, i, st) for q, i, st in story_stages(campaign) if str(st.get("chapter")) == it["chapter"]), None)
        if anchor is None:
            continue
        q, i, st = anchor
        loc_id = stage_location_id(campaign, st)
        if not loc_id or not isinstance(st.get("order"), int):
            continue
        k = after_count.get(id(st), 0) + 1
        if k > 8:
            continue
        after_count[id(st)] = k
        place = _loc(campaign, loc_id)
        new_stage = {
            "description": f"Pick up the {it['name']} lying in {place.get('name') or loc_id}.",
            "completed": False,
            "dm_notes": f"Story evidence: the {it['name']} is put in the room when the story reaches {it['chapter']} "
                        f"(book p. {it['page']}). It is not for the narrator to hand over.",
            "advance_when": {"has_item": it["name"]},
            "order": st["order"] + k,
            "chapter": it["chapter"],
        }
        q["stages"].insert(i + k, new_stage)
        _add_reaction(campaign, f"evidence_{_slug(it['name'])}", f"chapter_reached:{it['chapter']}",
                      [{"type": "spawn_item", "location": loc_id, "name": it["name"], "description": it["description"]}])
        placed.append({**it, "location": loc_id})
    return placed


def apply_case_file(campaign: dict, placed: list[dict]) -> int:
    """With enough evidence, a case file: each item opens a hidden lore entry as it appears, and the narrator's own
    clue tool is turned off. Returns the number of entries."""
    lore = campaign.get("world_lore")
    if len(placed) < CASE_FILE_MIN or not isinstance(lore, list):
        return 0
    have = {e.get("key") for e in lore if isinstance(e, dict)}
    lore.append({"key": "case_file_how_it_works", "discovered": True,
                 "value": "THE CASE FILE. Whatever you learn, from people and from the evidence you pick up and read, is "
                          "written here in the Memory tab as you learn it. Take evidence from the room it is lying in "
                          "(the Items tab), read it, and put it to the people it concerns."})
    n = 0
    for it in placed:
        key = f"case_{_slug(it['name'])}"
        if key in have:
            continue
        lore.append({"key": key, "discovered": False, "value": f"{it['name']}: {it['description']}"})
        for r in campaign.get("reactions") or []:
            if isinstance(r, dict) and r.get("id") == f"evidence_{_slug(it['name'])}":
                r["then"].append({"type": "reveal_lore", "key": key})
        n += 1
    off = [t for t in campaign.get("narrator_tools_off") or []]
    if "reveal_clue" not in off:
        off.append("reveal_clue")
    campaign["narrator_tools_off"] = off
    return n


def run_evidence(campaign: dict, source_text: str, ranges: list[dict], renames: dict[str, str] | None,
                 llm_calls: LlmCalls, log: Callable[[str], None] = lambda s: None) -> list[dict]:
    if len([c for c in campaign.get("chapters") or [] if c]) < 2 or len(set(map(str, campaign.get("chapters") or []))) < 2:
        log("No real chapter list -- evidence steps need chapters; skipped.")
        return []
    cands = evidence_candidates(campaign, pages_of(source_text), ranges, renames)
    if not cands:
        log("No passage looks like a document being read or handed over.")
        return []
    prot = (campaign.get("protagonist_name") or "the player's character").strip()
    body = "\n\n".join(f"[{n}] (page {c['page']}) {c['text']}" for n, c in enumerate(cands, 1))
    existing = {str(n.get("name")).lower() for n in campaign.get("npcs") or []}
    existing |= {str((st.get("advance_when") or {}).get("has_item", "")).lower() for _q, _i, st in story_stages(campaign)}
    got: list[dict] = []
    for _i, raw, exc in llm_calls([(_EVIDENCE_PROMPT.format(protagonist=prot, passages=body), dict(_LLM_OPTS))]):
        if exc is None and raw is not None:
            got = interpret_evidence(cast_guide.parse_json_lenient(raw), cands, existing)
    placed = apply_evidence(campaign, got)
    for it in placed:
        log(f"{it['name']} (p. {it['page']}) in {it['location']}")
    return placed


# ---------------------------------------------------------------- countdown
_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90,
         "a": 1, "an": 1}
_SPAN = re.compile(r"\b(\d+|" + "|".join(_NUMS) + r")[ -](minutes?|hours?|days?)\b", re.I)
_CLOCK = re.compile(r"\b(until|before|left|remain\w*|to go|till|from now|deadline|countdown|within)\b", re.I)
_UNIT = {"minute": 1, "hour": 60, "day": 1440}


def span_minutes(sentence: str) -> int | None:
    m = _SPAN.search(sentence)
    if not m:
        return None
    n = int(m.group(1)) if m.group(1).isdigit() else _NUMS[m.group(1).lower()]
    return n * _UNIT[m.group(2).lower().rstrip("s")]


def countdown_candidates(campaign: dict, pages: dict[int, str], ranges: list[dict],
                         renames: dict[str, str] | None = None, limit: int = 15) -> list[dict]:
    playable = {str(st.get("chapter")) for _q, _i, st in story_stages(campaign) if st.get("chapter")}
    out = []
    for page, text in sorted(pages.items()):
        ch = chapter_of_page(page, ranges, renames)
        if not ch or ch not in playable:
            continue
        for s in _sentences(fix_ocr_slips(text)):
            mins = span_minutes(s)
            if mins and 5 <= mins <= 7 * 1440 and _CLOCK.search(s) and len(s) <= 300:
                out.append({"chapter": ch, "page": page, "sentence": s, "minutes": mins})
    return out[:limit]


def run_countdown(campaign: dict, source_text: str, ranges: list[dict], renames: dict[str, str] | None,
                  llm_calls: LlmCalls, log: Callable[[str], None] = lambda s: None) -> dict | None:
    """At most one `schedule_event` for the story's deadline. The effect is the book's own sentence."""
    if any(isinstance(a, dict) and a.get("type") == "schedule_event" for r in campaign.get("reactions") or []
           if isinstance(r, dict) for a in r.get("then") or []):
        log("The campaign already has a countdown.")
        return None
    cands = countdown_candidates(campaign, pages_of(source_text), ranges, renames)
    if not cands:
        log("No sentence states a deadline.")
        return None
    listing = "\n".join(f"[{n}] (page {c['page']}) {c['sentence']}" for n, c in enumerate(cands, 1))
    pick = 0
    for _i, raw, exc in llm_calls([(_COUNTDOWN_PROMPT.format(candidates=listing), dict(_LLM_OPTS))]):
        ans = cast_guide.parse_json_lenient(raw) if exc is None and raw is not None else None
        try:
            pick = int(ans.get("n")) if isinstance(ans, dict) else 0
        except (TypeError, ValueError):
            pick = 0
    if not 1 <= pick <= len(cands):
        log("The model found no story-wide deadline.")
        return None
    c = cands[pick - 1]
    _add_reaction(campaign, "countdown_start", f"chapter_reached:{c['chapter']}", [
        {"type": "world_event", "effect": f"The clock starts. The book says: “{c['sentence']}”"},
        {"type": "schedule_event", "in_minutes": c["minutes"], "id": "countdown_ends",
         "effect": f"Time has run out. The book says: “{c['sentence']}”"}])
    log(f"{c['minutes']} minutes from {c['chapter']} (p. {c['page']}): {c['sentence'][:100]}")
    return c


# ---------------------------------------------------------------- staging
def interpret_staging(answer: Any, allowed: str, passages_text: str) -> str:
    """The staging text, or "" when it fails any rule."""
    text = " ".join(str(answer.get("staging") if isinstance(answer, dict) else "").split())
    if not text or len(text) > 760 or _MECHANICS.search(text):
        return ""
    sents = _sentences(text)
    if not 2 <= len(sents) <= 5 or not re.match(r"This scene ends the moment\b", sents[-1]):
        return ""
    low = allowed.lower()
    for s in sents:
        for m in re.finditer(r"\b[A-Z][a-zà-ÿ'’-]{2,}", s):
            if m.start() != 0 and m.group(0).lower() not in low:
                return ""
    tail = re.sub(r"^This scene ends the moment\b", "", sents[-1])
    end_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", tail)]
    pl = passages_text.lower()
    if not end_words or sum(1 for w in end_words if w in pl) / len(end_words) < 0.5:
        return ""                                       # the ending must name something the passages actually show
    return text


def run_staging(campaign: dict, source_text: str, ranges: list[dict], renames: dict[str, str] | None,
                llm_calls: LlmCalls, log: Callable[[str], None] = lambda s: None, max_steps: int = 80) -> int:
    """Write `staging` on steps that have none. Returns how many were written."""
    chapters = [str(c) for c in campaign.get("chapters") or []]
    retriever = PassageRetriever.from_source(source_text)
    order = story_stages(campaign)
    todo = [(k, q, i, st) for k, (q, i, st) in enumerate(order)
            if st.get("description") and not str(st.get("staging") or "").strip()][:max_steps]
    if not todo:
        return 0
    cast = [str(n.get("name")) for n in campaign.get("npcs") or [] if n.get("name")]
    jobs, ctx = [], []
    for k, q, i, st in todo:
        window = _window_pages(st, chapters, ranges, renames) if ranges else None
        who = (st.get("advance_when") or {}).get("talked_to")
        who = who[0] if isinstance(who, list) and who else (who or "")
        passages = candidate_passages(retriever, st, str(who), window, budget=4500, k=6)
        if not passages:
            continue
        loc = _loc(campaign, stage_location_id(campaign, st))
        here = [n.get("name") for n in campaign.get("npcs") or []
                if loc and stage_location_id(campaign, {"advance_when": {"talked_to": n.get("name")}, "chapter": st.get("chapter")}) == loc.get("id")]
        body = "\n\n".join(f"[{n}] (page {p.page}) {p.text}" for n, p in enumerate(passages, 1))
        prev_s = order[k - 1][2].get("description") if k else ""
        next_s = order[k + 1][2].get("description") if k + 1 < len(order) else ""
        prompt = _STAGING_PROMPT.format(
            step=st.get("description"), place=f"{loc.get('name', '(unknown)')} -- {str(loc.get('description') or '')[:200]}",
            people=", ".join(str(x) for x in here[:10]) or (str(who) or "(nobody named)"),
            before=prev_s or "(none)", after=next_s or "(none)", passages=body)
        jobs.append((prompt, dict(_LLM_OPTS)))
        ctx.append((st, " ".join([*cast, str(loc.get("name") or ""), str(st.get("description") or ""), body, str(prev_s), str(next_s)]),
                    body))
    n = 0
    for idx, raw, exc in llm_calls(jobs):
        if exc is not None or raw is None:
            continue
        st, allowed, body = ctx[idx]
        text = interpret_staging(cast_guide.parse_json_lenient(raw), allowed, body)
        if text:
            st["staging"] = text
            n += 1
    return n


# ---------------------------------------------------------------- all together
def run_story_polish(campaign: dict, source_text: str, chapter_ranges: list[dict], llm_calls: LlmCalls,
                     renames: dict[str, str] | None = None, log: Callable[[str], None] = lambda s: None,
                     max_staging: int = 80) -> dict[str, str]:
    """Run every part in order. Returns {what: message} for what changed."""
    done: dict[str, str] = {}
    ranges = normalize_ranges(chapter_ranges, source_text) if source_text else []
    p = apply_protagonist_personality(campaign)
    if p:
        done["protagonist"] = f"personality is the four-part mapping; bonds name {p} of their people"
    n = apply_min_exchanges(campaign)
    if n:
        done["min_exchanges"] = f"{n} talk step(s) now last more than one exchange"
    hidden, why = apply_quest_visibility(campaign)
    done["quest_order"] = (f"{hidden} later quest(s) now appear when the one before finishes" if hidden
                           else f"left alone: {why}" if why else "already one at a time")
    if source_text.strip():
        placed = run_evidence(campaign, source_text, ranges, renames, llm_calls, log)
        if placed:
            done["evidence"] = f"{len(placed)} evidence step(s)"
            cf = apply_case_file(campaign, placed)
            if cf:
                done["case_file"] = f"{cf} case-file entr(ies); the narrator's clue tool is off"
        cd = run_countdown(campaign, source_text, ranges, renames, llm_calls, log)
        if cd:
            done["countdown"] = f"{cd['minutes']} minutes, from {cd['chapter']} (review: the effect is the book's own sentence)"
        s = run_staging(campaign, source_text, ranges, renames, llm_calls, log, max_staging)
        if s:
            done["staging"] = f"{s} step(s) have staging"
    else:
        log("No source text -- evidence, countdown and staging skipped.")
    return done
