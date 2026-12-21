"""Player orientation for an imported campaign: the plain "what do I try here?", "where do I go?" and "what does that
word mean?" a child needs and a book never writes down (the claude-import skill's "Player orientation" rules 1, 3, 5
and 6).

  nudge / hint_more   for every puzzle, barrier, trap or fight room that has none: what to try, then the plain answer
  glossary            story words a child would stop on ("Son of the River"), explained from the book's own sentences
  objectives          a quest step that names no place, person or item (or names one ambiguously) is rewritten to
                      name the one its own trigger resolves to; the model drafts, code verifies, and a plain
                      deterministic form ("... -- talk to Tavizel at the Gilded Stag.") is the fallback
  item supply         an item a `has_item` step asks for that nothing supplies is put in the step's room by a
                      `spawn_item` reaction (or the starting room's own inventory), no model involved

The large import model drafts; code checks. A draft is dropped unless it is short, free of game mechanics, and every
capitalised name in it already appears in the room's own material (or, for the glossary, in the term's own example
sentences). Existing `nudge`, `hint_more` and glossary entries are never changed. Pure code plus an injected
`llm_calls` (same shape as tools/campaign_packaging.py), so it runs without a model in tests.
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

import yaml  # noqa: E402

from prompt_loader import load_prompt  # noqa: E402
import cast_guide  # noqa: E402
import story_shape  # noqa: E402

LlmCalls = Callable[[list[tuple[str, dict]]], Iterable[tuple[int, "str | None", "Exception | None"]]]
_LLM_OPTS = {"expect_json": True, "temperature": 0.0}
_NUDGE_PROMPT = load_prompt("importer/orientation_nudge.txt")
_GLOSSARY_PROMPT = load_prompt("importer/orientation_glossary.txt")
_OBJECTIVE_PROMPT = load_prompt("importer/orientation_objective.txt")
_MECHANICS = re.compile(r"\b(dc|d20|roll(?:s|ed)?|saving throw|skill check|hit points?|hp|armor class|ac)\b|\b\d+\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]{3,}")


def needs_nudge(loc: dict) -> bool:
    """A room where a child can get stuck: a barrier, a trap, or an encounter."""
    return bool(loc.get("entry_barrier") or loc.get("traps") or (loc.get("encounters") or []))


def _flat(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(_flat(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_flat(v) for v in value)
    return "" if value is None else str(value)


def room_material(loc: dict, campaign: dict) -> str:
    """The room's own facts a nudge may draw on: its dm_notes, barrier, traps, and each encounter's situation,
    behavior and non-combat approach."""
    lines: list[str] = []
    if loc.get("dm_notes"):
        lines.append(f"- Notes: {_flat(loc['dm_notes'])}")
    if loc.get("entry_barrier"):
        lines.append(f"- Barrier: {_flat(loc['entry_barrier'])}")
    if loc.get("traps"):
        lines.append(f"- Trap: {_flat(loc['traps'])}")
    for enc in loc.get("encounters") or []:
        if not isinstance(enc, dict):
            continue
        for key in ("situation", "behavior", "canon_note"):
            if enc.get(key):
                lines.append(f"- {key.replace('_', ' ').title()}: {_flat(enc[key])}")
        alt = enc.get("alt_approach")
        if isinstance(alt, dict):
            lines.append(f"- Another way: {alt.get('name', '')} ({_flat(alt.get('success', ''))})")
        if enc.get("npc_participant"):
            lines.append(f"- Person involved: {enc['npc_participant']}")
    return "\n".join(l[:600] for l in lines)


def _exit_names(loc: dict, campaign: dict) -> str:
    by_id = {l.get("id"): l.get("name") for l in campaign.get("locations") or []}
    names = [str(by_id.get(dest) or dest) for dest in (loc.get("connections") or {}).values()]
    return ", ".join(names) or "none"


def _names_ok(text: str, allowed: str) -> bool:
    """Every capitalised word that is not the first of a sentence appears in the allowed text."""
    low = allowed.lower()
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for m in re.finditer(r"\b[A-Z][a-zà-ÿ'’-]{2,}", sentence):
            if m.start() == 0:
                continue
            if m.group(0).lower() not in low:
                return False
    return True


def interpret_nudge(answer: Any, allowed: str) -> dict[str, str]:
    """{'nudge': ..., 'hint_more': ...} from a model answer, or {} when it fails any rule."""
    if not isinstance(answer, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("nudge", "hint_more"):
        text = " ".join(str(answer.get(key) or "").split())
        if not text or len(text) > 320 or _MECHANICS.search(text) or "\n" in str(answer.get(key) or ""):
            continue
        if not _names_ok(text, allowed):
            continue
        out[key] = text
    return out if "nudge" in out else {}               # hint_more alone is not useful


def run_nudges(campaign: dict, llm_calls: LlmCalls, log: Callable[[str], None] = lambda s: None,
               source_text: str = "") -> int:
    """Draft `nudge` / `hint_more` for rooms that need one and have none. Returns how many rooms got a nudge."""
    todo = [l for l in campaign.get("locations") or []
            if needs_nudge(l) and not str(l.get("nudge") or "").strip() and room_material(l, campaign)]
    if not todo:
        log("No puzzle, barrier or fight room is missing a nudge.")
        return 0
    prompts, allowed_for = [], []
    for loc in todo:
        material = room_material(loc, campaign)
        allowed = " ".join([str(loc.get("name") or ""), _flat(loc.get("description")), material, _exit_names(loc, campaign)])
        prompts.append((_NUDGE_PROMPT.format(room=loc.get("name") or loc.get("id"), description=_flat(loc.get("description"))[:600],
                                             material=material, exits=_exit_names(loc, campaign)), dict(_LLM_OPTS)))
        allowed_for.append(allowed)
    n = 0
    for i, raw, exc in llm_calls(prompts):
        if exc is not None or raw is None:
            continue
        got = interpret_nudge(cast_guide.parse_json_lenient(raw), allowed_for[i])
        if got:
            todo[i]["nudge"] = got["nudge"]
            if got.get("hint_more"):
                todo[i]["hint_more"] = got["hint_more"]
            n += 1
            log(f"{todo[i].get('name') or todo[i].get('id')}: {got['nudge']}")
    return n


# ---------------------------------------------------------------- glossary
_COMMON_CAPS = set("""the and but for with that this from they them have had were was are not you your his her him she
when where what which who how into over under about after before then there their one all can will would could should
mister miss sir lord lady king queen captain doctor chapter page""".split())


def glossary_candidates(campaign: dict, source_text: str, limit: int = 40) -> dict[str, list[str]]:
    """{term: up to 3 example sentences} for capitalised words and short phrases the book repeats mid-sentence that
    are not a character or a place already in the campaign."""
    known: set[str] = set()
    for n in campaign.get("npcs") or []:
        known.update(w.lower() for w in _WORD.findall(str(n.get("name") or "")))
    for l in campaign.get("locations") or []:
        known.update(w.lower() for w in _WORD.findall(str(l.get("name") or "")))
    have = {t.lower() for g in campaign.get("glossary") or [] if isinstance(g, dict) for t in g.get("terms") or []}
    text = re.sub(r"^=*\s*\[PAGE \d+\]\s*=*\s*$", "", source_text or "", flags=re.M)
    counts: dict[str, int] = {}
    for m in re.finditer(r"(?<=[a-z,;] )((?:[A-Z][a-zà-ÿ'’-]+)(?: (?:of|the) [A-Z][a-zà-ÿ'’-]+|(?: [A-Z][a-zà-ÿ'’-]+)?))", text):
        term = re.sub(r"[’']s$", "", m.group(1).strip())
        if len(term) < 4 or re.search(r"[’'](?:m|ll|re|ve|d|t)\b", term):
            continue
        words = [w.lower() for w in term.split()]
        if any(w in _COMMON_CAPS for w in words[:1]) or any(w in known for w in words) or term.lower() in have:
            continue
        counts[term] = counts.get(term, 0) + 1
    ranked = [t for t, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= 3][:limit]
    out: dict[str, list[str]] = {}
    for t in ranked:
        sents = []
        for m in re.finditer(r"[^.!?\n]*\b" + re.escape(t) + r"\b[^.!?\n]*[.!?]?", text):
            s = " ".join(m.group(0).split())[:200]
            if s and s not in sents:
                sents.append(s)
            if len(sents) == 3:
                break
        out[t] = sents
    return out


def interpret_glossary(answer: Any, candidates: dict[str, list[str]]) -> list[dict]:
    """[{terms, means}] for candidate terms only, short, and sharing a content word with the term's own sentences."""
    if isinstance(answer, dict):                         # a model that wrapped the list in an object
        answer = next((v for v in answer.values() if isinstance(v, list)), [])
    if not isinstance(answer, list):
        return []
    lower = {t.lower(): t for t in candidates}
    out = []
    for item in answer:
        if not isinstance(item, dict):
            continue
        term = lower.get(str(item.get("term") or "").strip().lower())
        means = " ".join(str(item.get("means") or "").split())
        if not term or not means or len(means) > 260 or _MECHANICS.search(means):
            continue
        evidence = " ".join(candidates[term]).lower()
        content = {w.lower() for w in _WORD.findall(means)} - _COMMON_CAPS - {t.lower() for t in term.split()}
        if not any(w in evidence for w in content if len(w) >= 5):
            continue
        terms = {term.lower()} | {str(t).strip().lower() for t in item.get("terms") or []
                                  if isinstance(t, str) and str(t).strip().lower() in evidence}
        out.append({"terms": sorted(terms), "means": means})
    return out


def run_glossary(campaign: dict, source_text: str, llm_calls: LlmCalls,
                 log: Callable[[str], None] = lambda s: None) -> int:
    """Append new entries to campaign['glossary'] (existing ones are never changed). Returns how many were added."""
    cands = glossary_candidates(campaign, source_text)
    if not cands:
        log("No candidate story words to explain.")
        return 0
    listing = "\n".join(f"- {t}:\n" + "\n".join(f"    “{s}”" for s in sents) for t, sents in cands.items())
    got: list[dict] = []
    for _i, raw, exc in llm_calls([(_GLOSSARY_PROMPT.format(terms=listing), dict(_LLM_OPTS))]):
        if exc is None and raw is not None:
            got = interpret_glossary(cast_guide.parse_json_lenient(raw), cands)
    if not got:
        return 0
    existing = campaign.get("glossary") if isinstance(campaign.get("glossary"), list) else []
    campaign["glossary"] = [*existing, *got]
    for g in got:
        log(f"{g['terms'][0]}: {g['means']}")
    return len(got)


# ---------------------------------------------------------------- objectives (orientation rule 1)
# Room names that say what kind of room it is and nothing else. Two of them in one story (or one that a player can't
# tell from the next) is how "go to the Common Room" became unanswerable in play.
GENERIC_ROOM_NAMES = {
    "room", "hall", "hallway", "corridor", "passage", "cave", "cavern", "chamber", "cabin", "office", "kitchen",
    "common room", "main hall", "great hall", "courtyard", "street", "market", "tower", "basement", "cellar",
    "bridge", "deck", "lobby", "temple", "library", "bedroom", "garden", "yard", "dungeon",
}
STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "your", "you", "with", "for", "from", "into"}
_OBJECTIVE_WORDS = re.compile(r"\b(quest|stage|trigger|objective|advance|npc)\b", re.I)


def norm_name(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", str(text or "").lower().replace("’", "'")).strip()


def bare(text: str) -> str:
    n = norm_name(text)
    return n[4:] if n.startswith("the ") else n


def orientation_context(campaign: dict) -> dict[str, Any]:
    """What every objective is judged against: the rooms, the people, the room-name words a step may use, and the
    last words several room names share ("observatory" x3)."""
    locs = [l for l in campaign.get("locations") or [] if l.get("name")]
    tails: dict[str, int] = {}
    for l in locs:
        words = [w for w in bare(l["name"]).split() if w not in STOP]
        if words:
            tails[words[-1]] = tails.get(words[-1], 0) + 1
    generic_words = {w for g in GENERIC_ROOM_NAMES for w in g.split()} | {"room", "rooms", "level", "levels", "area", "place"}
    return {
        "locs": locs,
        "loc_by_id": {l.get("id"): l for l in locs},
        "npcs": [n for n in campaign.get("npcs") or [] if n.get("name")],
        "tails": tails,
        "shared": {w for w, n in tails.items() if n >= 2 and len(w) >= 4 and w not in generic_words},
        "loc_words": {w for l in locs for w in bare(l["name"]).split() if len(w) >= 4 and w not in STOP and w not in generic_words},
    }


def stage_targets(campaign: dict, stage: dict, ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a step is about, from its own trigger: the room it happens in, the person it names (by `appearance` when
    the party does not know the name yet), the item(s) it asks for."""
    ctx = ctx or orientation_context(campaign)
    aw = stage.get("advance_when") or {}
    room_id = story_shape.stage_location_id(campaign, stage)
    if not room_id and (aw.get("has_item")):
        room_id = story_shape.item_room_for_stage(campaign, stage)       # where supply_items puts it
    room = ctx["loc_by_id"].get(room_id) or {}
    who = aw.get("talked_to")
    who = who[0] if isinstance(who, list) and who else who
    npc = next((n for n in ctx["npcs"] if n.get("name") == who), None) if who else None
    label = (str(npc.get("appearance") or "").strip() or npc["name"]) if npc else ""
    item = aw.get("has_item")
    items = [str(i) for i in (item if isinstance(item, list) else [item]) if i]
    return {"room_id": room_id, "room": str(room.get("name") or ""), "room_description": str(room.get("description") or ""),
            "npc": npc["name"] if npc else "", "npc_label": label, "items": items,
            "chapter_only": bool(aw) and set(aw) <= {"chapter"}}


def objective_problem(campaign: dict, stage: dict, ctx: dict[str, Any] | None = None) -> str | None:
    """"no_target" when the step's text names no place, person or item; "ambiguous" when it says "the observatory"
    while several rooms end that way and none is named in full; None when it is fine."""
    ctx = ctx or orientation_context(campaign)
    desc = str(stage.get("description") or "")
    if not desc:
        return None
    nd = norm_name(desc)
    nd_words = set(nd.split())
    named = bool(ctx["loc_words"] & nd_words)
    for n in ctx["npcs"]:
        full = norm_name(n["name"])
        first = full.split()[0] if full else ""
        if full in nd or (first and len(first) > 2 and re.search(rf"\b{re.escape(first)}\b", nd)):
            named = True
        app = norm_name(n.get("appearance") or "")
        if app and app in nd:
            named = True
    aw = stage.get("advance_when") or {}
    item = aw.get("has_item")
    for it in (item if isinstance(item, list) else [item]):
        if it and norm_name(it) in nd:
            named = True
    if not named:
        return "no_target"
    if not any(bare(l["name"]) in nd for l in ctx["locs"]):
        for w in sorted(ctx["shared"]):
            if re.search(rf"\b{re.escape(w)}\b", nd):
                return "ambiguous"
    return None


def objective_fix(desc: str, t: dict[str, Any]) -> str:
    """The plain deterministic rewrite: the step's own words, then where to go / whom to see / what to get."""
    base = " ".join(str(desc or "").split()).rstrip(" .!")
    if t.get("npc_label"):
        tail = f"talk to {t['npc_label']}" + (f" at {t['room']}" if t.get("room") else "")
    elif t.get("items"):
        tail = f"get the {t['items'][0]}" + (f" at {t['room']}" if t.get("room") else "")
    elif t.get("room"):
        tail = f"go to {t['room']}"
    else:
        return desc
    return f"{base} — {tail}."


def _mentions(text: str, name: str) -> bool:
    n = bare(name)
    if not n:
        return False
    low = norm_name(text)
    if n in low:
        return True
    first = n.split()[0]
    return len(first) > 3 and bool(re.search(rf"\b{re.escape(first)}\b", low))


def interpret_objective(answer: Any, t: dict[str, Any], allowed: str, original: str) -> str | None:
    """The model's one-sentence objective, or None when it breaks a rule: long, several lines, game mechanics,
    unchanged, the target not named, or a capitalised name that is not in the material it was given."""
    text = answer.get("objective") if isinstance(answer, dict) else answer
    text = " ".join(str(text or "").split())
    if not (12 <= len(text) <= 200) or "\n" in str(answer.get("objective") if isinstance(answer, dict) else answer or ""):
        return None
    if _MECHANICS.search(text) or _OBJECTIVE_WORDS.search(text) or norm_name(text) == norm_name(original):
        return None
    want = t.get("npc_label") or (t["items"][0] if t.get("items") else "") or t.get("room") or ""
    if not want or not _mentions(text, want):           # naming the person or item is enough; the Hint gives the route
        return None
    if not _names_ok(text, allowed):
        return None
    return text


def _keep_original(stage: dict, original: str) -> None:
    note = f"Book scene: {original}"
    notes = str(stage.get("dm_notes") or "").strip()
    if original and norm_name(original) not in norm_name(notes):
        stage["dm_notes"] = f"{notes}\n{note}".strip()


def run_objectives(campaign: dict, llm_calls: LlmCalls | None, log: Callable[[str], None] = lambda s: None) -> int:
    """Rewrite every quest step whose text names no place, person or item (or names one ambiguously) so it names the
    one its trigger resolves to. The original text is kept in the step's dm_notes. Returns how many steps changed."""
    ctx = orientation_context(campaign)
    todo: list[tuple[dict, dict, dict]] = []
    for q in campaign.get("quests") or []:
        for st in q.get("stages") or []:
            if not objective_problem(campaign, st, ctx):
                continue
            t = stage_targets(campaign, st, ctx)
            if t["chapter_only"] or not (t["room"] or t["npc_label"] or t["items"]):
                continue                                # nothing real to send the player to: leave the words alone
            todo.append((q, st, t))
    if not todo:
        log("Every objective already names its place, person or item.")
        return 0
    drafts: dict[int, str] = {}
    if llm_calls is not None:
        prompts, allowed_for = [], []
        for q, st, t in todo:
            lines = []
            if t["room"]:
                lines.append(f"- Place: {t['room']}")
            if t["npc_label"]:
                lines.append(f"- Person: {t['npc_label']}")
            for it in t["items"]:
                lines.append(f"- Item: {it}")
            original = str(st.get("description") or "")
            prompts.append((_OBJECTIVE_PROMPT.format(quest=q.get("name") or "", original=original, target="\n".join(lines),
                                                     room_description=t["room_description"][:500] or "(not described)"),
                            dict(_LLM_OPTS)))
            allowed_for.append(" ".join([q.get("name") or "", original, t["room"], t["npc_label"], " ".join(t["items"]),
                                         t["room_description"]]))
        for i, raw, exc in llm_calls(prompts):
            if exc is not None or raw is None:
                continue
            got = interpret_objective(cast_guide.parse_json_lenient(raw), todo[i][2], allowed_for[i],
                                      str(todo[i][1].get("description") or ""))
            if got:
                drafts[i] = got
    n = 0
    for i, (q, st, t) in enumerate(todo):
        original = str(st.get("description") or "")
        new = drafts.get(i) or objective_fix(original, t)
        if new == original:
            continue
        _keep_original(st, original)
        st["description"] = new
        n += 1
        log(f"{q.get('name', '?')}: {new}")
    return n


# ---------------------------------------------------------------- item supply (orientation rule 3)
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def supplied_text(campaign: dict) -> str:
    """Everything outside the quests, as text: where an item would be supplied (a spawn_item reaction, a room's
    inventory, an NPC's belongings or lines)."""
    return re.sub(r"\s+", " ", norm_name(yaml.safe_dump({k: v for k, v in campaign.items() if k != "quests"},
                                                         allow_unicode=True, width=10**6)))


def supply_items(campaign: dict, log: Callable[[str], None] = lambda s: None) -> list[str]:
    """Every `has_item` step whose item nothing supplies gets it put in the step's room: by `spawn_item` when the story
    reaches the step's chapter, on first entering the room when the step is in the first chapter (or the book has no
    chapters), or in the starting room's own inventory when that is the room. Returns one line per item supplied."""
    rest = supplied_text(campaign)
    chapters = story_shape.chapter_titles(campaign)
    first = chapters[0] if chapters else ""
    start = campaign.get("starting_location")
    by_id = {l.get("id"): l for l in campaign.get("locations") or []}
    done: list[str] = []
    for q, _i, st in story_shape.story_stages(campaign):
        room = story_shape.item_room_for_stage(campaign, st)
        item = (st.get("advance_when") or {}).get("has_item")
        for it in (item if isinstance(item, list) else [item]):
            if not it or norm_name(it) in rest or not room:
                continue
            chapter = str(st.get("chapter") or "")
            place = by_id[room]
            spec = {"name": str(it), "description": f"The {it}."}
            if chapter and chapter != first and chapter in chapters:
                when = f"chapter_reached:{chapter}"
            elif room == start:
                when = "start"
            else:
                when = f"enter_location:{room}"
            if when == "start":
                place.setdefault("inventory", []).append(spec)
            else:
                reactions = campaign.setdefault("reactions", [])
                rid = f"supply_{_slug(it)}"
                if not any(isinstance(r, dict) and r.get("id") == rid for r in reactions):
                    reactions.append({"id": rid, "when": when, "once": True,
                                      "then": [{"type": "spawn_item", "location": room, **spec}]})
            how = "from the start" if when == "start" else f"when {when.replace('_', ' ').replace(':', ' ')}"
            note = f"The {it} is put in {place.get('name') or room} {how}; it is not for the narrator to hand over."
            notes = str(st.get("dm_notes") or "").strip()
            st["dm_notes"] = f"{notes}\n{note}".strip()
            rest += " " + norm_name(it)
            line = f"{q.get('name', '?')}: {it} put in {place.get('name') or room} ({how})"
            done.append(line)
            log(line)
    return done
