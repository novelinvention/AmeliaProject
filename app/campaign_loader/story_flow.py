"""Story-flow walkthrough: can a player get from the first room to the end?

A campaign.yaml can be well-formed and still unplayable: the opening room has
no exit, the only person who can advance the story is dead, the next beat
sits in a room the chapter lock will not open. Those are show-stoppers, and
the existing checks (references resolve, rooms are connected somewhere) do not
catch them because they never *walk* the story.

This module does the walk, with the engine's own rules (read from
app/world/story_progress.py and app/world/chapters.py):

  * the story is ONE ordered list of beats (quest stages sorted by `order`);
    only the current beat can advance, so one stuck beat blocks everything
    after it;
  * a beat completes when ANY declared trigger holds: arrive at `location`,
    `talked_to` a present, living NPC, hold `has_item`, or be in `chapter`;
  * a room tagged with a chapter later than the story's high-water mark is
    locked, and exits to it are hidden;
  * completing a beat tagged with a later chapter advances the chapter and
    moves the player to that chapter's `chapter_starting_locations` room;
  * NPC presence follows `location_by_chapter`, `present_from_chapter` and
    `present_from_order`;
  * a `talked_to` target that is confirmed dead is auto-satisfied by the
    engine (fail open), so it never blocks, but it is a meaningless beat and
    is reported as a warning.

Barriers (`state.entry_barrier`) are treated as passable: the engine has a
pity rule that opens them. Mandatory encounters are not simulated.

Pure functions over the parsed dict; no I/O, no LLM, no engine imports, so
the importer, the Campaign Doctor, tests and the CLI share one implementation.
"""
from __future__ import annotations

import re
from collections import deque
from typing import Any

# The engine's own gate functions, so this check cannot drift from what
# the game actually enforces (tests/test_story_flow.py pins the parity).
from app.world.chapters import (
    location_chapter_lock, npc_beat_gate_passes, npc_chapter_gate_passes,
)
from app.world.story_progress import ordered_beats

_DEAD = re.compile(r"\b(deceased|dead|killed|slain|sacrificed|murdered|executed)\b", re.I)


def _norm(s: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s or "")).strip().lower()


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    return [str(x) for x in v] if isinstance(v, list) else [str(v)]


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", str(name).lower())
            if len(t) >= 3 and t not in {"the", "and", "van", "von", "der", "mr", "mrs", "dr"}}


class _Story:
    def __init__(self, c: dict):
        self.c = c
        self.chapters = [str(x) for x in c.get("chapters") or []]
        self.locs = {l.get("id"): l for l in c.get("locations") or [] if l.get("id")}
        self.npcs = [n for n in c.get("npcs") or []
                     if not n.get("is_protagonist_alias")]
        self.starts = {str(k): v for k, v in (c.get("chapter_starting_locations") or {}).items()}

    # -- places ----------------------------------------------------------
    def name(self, lid: str) -> str:
        return str((self.locs.get(lid) or {}).get("name") or lid)

    def locked(self, lid: str, ci: int) -> str | None:
        """Title of the chapter still needed to enter, else None."""
        return location_chapter_lock(self.locs.get(lid), self.chapters, ci)

    def reach(self, pos: str, ci: int, honour_locks: bool = True) -> set[str]:
        seen = {pos}
        todo = deque([pos])
        while todo:
            here = todo.popleft()
            for dest in ((self.locs.get(here) or {}).get("connections") or {}).values():
                if dest in self.locs and dest not in seen and not (honour_locks and self.locked(dest, ci)):
                    seen.add(dest)
                    todo.append(dest)
        return seen

    def exits(self, pos: str, ci: int) -> list[str]:
        return [d for d in ((self.locs.get(pos) or {}).get("connections") or {}).values()
                if d in self.locs and not self.locked(d, ci)]

    # -- people ----------------------------------------------------------
    def npc_where(self, n: dict, ci: int) -> str | None:
        by = n.get("location_by_chapter") or {}
        if isinstance(by, dict) and self.chapters:
            for ch in reversed(self.chapters[: ci + 1]):
                if ch in by:
                    return by[ch]
        return n.get("location")

    def npc_present(self, n: dict, ci: int, order: Any) -> bool:
        return (npc_chapter_gate_passes(n.get("present_from_chapter"), self.chapters, ci)
                and npc_beat_gate_passes(n.get("present_from_order"),
                                         order if isinstance(order, int) else None))

    def follows_player(self, n: dict) -> bool:
        """A companion travels with the player until a chapter relocation resets it."""
        return bool(n.get("travels_with_player")) and not n.get("location_by_chapter")

    def moved_by_reaction(self, n: dict) -> bool:
        me = _norm(n.get("name"))
        return any(t.get("type") == "npc_move" and _norm(t.get("npc") or t.get("name")) == me
                   for r in self.c.get("reactions") or [] for t in r.get("then") or [] if isinstance(t, dict))

    @staticmethod
    def dead(n: dict) -> bool:
        return bool(_DEAD.search(str(n.get("fate") or ""))) or n.get("is_alive") is False

    def npcs_named(self, value: Any) -> list[dict]:
        want = {_norm(v) for v in _as_list(value)}
        return [n for n in self.npcs if _norm(n.get("name")) in want]

    # -- items -----------------------------------------------------------
    def item_sources(self, item: str, rooms: set[str]) -> list[str]:
        """Where `item` can be had: room inventory, a secret feature, an
        NPC's pack, or starting gear. Substring match, either direction."""
        want = _norm(item)

        def hit(name: Any) -> bool:
            n = _norm(name)
            return bool(n) and (want in n or n in want)

        out = []
        for e in self.c.get("protagonist_starting_equipment") or []:
            if hit(e.get("name") if isinstance(e, dict) else e):
                out.append("starting gear")
        for lid in rooms:
            loc = self.locs.get(lid) or {}
            if any(hit(i.get("name")) for i in loc.get("inventory") or [] if isinstance(i, dict)):
                out.append(f"{self.name(lid)} (lying there)")
            for f in loc.get("features") or []:
                if isinstance(f, dict) and f.get("kind") == "secret" and (
                        hit(f.get("name")) or hit(f.get("effect"))):
                    out.append(f"{self.name(lid)} (hidden: needs a search)")
        for r in self.c.get("reactions") or []:
            for t in r.get("then") or []:
                if isinstance(t, dict) and t.get("type") == "spawn_item" and hit(t.get("name")):
                    out.append(f"spawned by a story reaction ({r.get('when')})")
        for n in self.npcs:
            if self.npc_where(n, 0) in rooms or n.get("location") in rooms:
                if any(hit(i.get("name") if isinstance(i, dict) else i) for i in n.get("inventory") or []):
                    out.append(f"carried by {n.get('name')}")
        return out


def _beats(c: dict) -> list[tuple[str, int, dict]]:
    """(quest name, stage index, stage) in the engine's own order."""
    quests = [{"name": q.get("name"), "stages": q.get("stages") or [], "current_stage": 0}
              for q in c.get("quests") or []]
    return [(str(q["name"]), i, st) for q, i, st in ordered_beats(quests) if isinstance(st, dict)]


def analyze(campaign: dict) -> dict[str, Any]:
    """{"errors": [...], "warnings": [...], "walkthrough": {...}}.

    errors   -- show-stoppers: a player cannot progress, or the opening is broken
    warnings -- suspicious but the engine copes (or only a person can tell)
    """
    S = _Story(campaign)
    errors: list[str] = []
    warnings: list[str] = []
    start = campaign.get("starting_location")

    # No starting_location declared (fragment campaign): nothing to walk from.
    if not start:
        return {"errors": errors, "warnings": warnings,
                "walkthrough": {"beats": 0, "completed": 0, "stuck_at": None}}

    # ---- the opening --------------------------------------------------
    if start not in S.locs:
        errors.append(f"starting_location {start!r} is not a location in this campaign: "
                      "the player has nowhere to begin")
        return {"errors": errors, "warnings": warnings,
                "walkthrough": {"beats": len(_beats(campaign)), "completed": 0, "stuck_at": None}}

    no_way_out = len(S.locs) > 1 and not S.exits(start, 0)

    author = str(campaign.get("author") or "").strip()
    atoks = _name_tokens(author)
    for n in S.npcs:
        ntoks = _name_tokens(n.get("name"))
        if atoks and ntoks and (ntoks <= atoks or atoks <= ntoks) and len(ntoks & atoks) >= min(2, len(atoks)):
            msg = (f"NPC '{n.get('name')}' has the author's name ({author}) -- the writer of the book is "
                   "not a character; likely a title-page or narrator-frame mis-extraction")
            where = S.npc_where(n, 0)
            (errors if where == start else warnings).append(
                msg + (f", and they are standing in the starting room" if where == start else ""))
    here0 = [n for n in S.npcs if S.npc_where(n, 0) == start and S.npc_present(n, 0, None)]
    dead_here = [n.get("name") for n in here0 if S.dead(n)]
    if dead_here:
        warnings.append(f"The starting room has deceased NPC(s) placed as if present: {', '.join(dead_here)} "
                        "(a body the player finds, or a mis-extracted fate?)")
    if here0 and all(S.dead(n) for n in here0):
        warnings.append("Everyone placed in the starting room is deceased: nobody to talk to at the start")

    # ---- walk the beats ----------------------------------------------
    beats = _beats(campaign)
    if beats and not any(isinstance(st.get("advance_when"), dict) and st["advance_when"]
                         for _, _, st in beats):
        warnings.append("No stage declares an advance_when trigger, so story progress is manual "
                        "(the walkthrough was skipped)")
        beats = []
    pos, ci = start, 0
    completed = 0
    stuck: dict[str, Any] | None = None
    trace: list[str] = []
    for bi, (qname, si, st) in enumerate(beats):
        aw = st.get("advance_when") or {}
        label = f"[{qname}] stage {si + 1}: {str(st.get('description') or '').strip()[:70]}"
        order = st.get("order")
        if not isinstance(aw, dict) or not any(k in aw for k in ("location", "talked_to", "has_item", "chapter")):
            if bi < len(beats) - 1:
                stuck = {"beat": label, "reason": "this stage has no trigger the engine can detect "
                         "(no location / talked_to / has_item / chapter), so it can never complete, "
                         f"and {len(beats) - bi - 1} later beat(s) wait behind it",
                         "pos_id": pos, "ci": ci, "beat_index": bi, "no_trigger": True}
            break_here = stuck is not None
            if break_here:
                break
            completed += 1
            continue

        rooms = S.reach(pos, ci)
        route = None
        why: list[str] = []

        for L in _as_list(aw.get("location")):
            if L not in S.locs:
                why.append(f"location '{L}' does not exist")
            elif L in rooms:
                route = ("location", L)
                break
            else:
                lock = S.locked(L, ci)
                everywhere = S.reach(pos, ci, honour_locks=False)
                if lock and L in everywhere:
                    own = str(st.get("chapter") or "")
                    why.append(
                        f"'{S.name(L)}' is sealed until chapter '{lock}' but the story is only in "
                        f"'{S.chapters[ci] if S.chapters else '?'}'"
                        + ("; this beat is itself tagged with that chapter, so it can only finish by entering "
                           "a room that stays locked until it finishes (a chapter-lock DEADLOCK)"
                           if own == lock else ", and nothing before this beat advances it"))
                elif L in everywhere:
                    why.append(f"'{S.name(L)}' is behind a chapter-locked room")
                else:
                    sample = ", ".join(sorted(S.name(r) for r in rooms)[:6])
                    why.append(f"no walkable path from '{S.name(pos)}' to '{S.name(L)}' "
                               f"(from here the player can reach only: {sample})")
        if not route and aw.get("talked_to"):
            for who in _as_list(aw["talked_to"]):
                found = S.npcs_named(who)
                if not found:
                    why.append(f"NPC '{who}' does not exist")
                    continue
                n = found[0]
                if S.dead(n):
                    warnings.append(f"{label}: needs a conversation with '{n.get('name')}', who is deceased; the "
                                    "engine will auto-complete this beat, which makes it meaningless")
                    route = ("talked_to", pos)
                    break
                where = pos if S.follows_player(n) else S.npc_where(n, ci)
                if S.moved_by_reaction(n) and where not in rooms:
                    warnings.append(f"{label}: '{n.get('name')}' is placed out of reach but a story reaction "
                                    "moves them; not verified")
                    route = ("talked_to", pos)
                    break
                if not S.npc_present(n, ci, order):
                    why.append(f"'{n.get('name')}' is not present yet (present_from_chapter/order)")
                elif where not in S.locs:
                    why.append(f"'{n.get('name')}' has no valid location")
                elif where in rooms:
                    route = ("talked_to", where)
                    break
                else:
                    why.append(f"'{n.get('name')}' is in '{S.name(where)}', which the player cannot reach "
                               f"from '{S.name(pos)}' at this point")
        if not route and aw.get("has_item"):
            for it in _as_list(aw["has_item"]):
                src = S.item_sources(it, rooms)
                if src:
                    route = ("has_item", pos)
                    if all("hidden" in s for s in src):
                        warnings.append(f"{label}: the only source of '{it}' is hidden ({src[0]}); "
                                        "make sure the hint tells the player to search")
                    break
                why.append(f"nothing the player can reach provides '{it}'")
        if not route and aw.get("chapter"):
            ch = str(aw["chapter"])
            if ch in S.chapters and ci >= S.chapters.index(ch):
                route = ("chapter", pos)
            else:
                why.append(f"waiting for chapter '{ch}', which only a stage tagged with it can bring")

        if not route:
            stuck = {"beat": label, "reason": "; ".join(why) or "no trigger can be met",
                     "at": S.name(pos), "chapter": S.chapters[ci] if S.chapters else None,
                     "pos_id": pos, "ci": ci, "beat_index": bi}
            break

        kind, where = route
        if where in S.locs:
            pos = where
        completed += 1
        trace.append(f"{label} -> {kind} @ {S.name(pos)}")
        ch = str(st.get("chapter") or "").strip()
        if ch in S.chapters and S.chapters.index(ch) > ci:
            ci = S.chapters.index(ch)
            jump = S.starts.get(ch)
            if jump in S.locs:
                pos = jump

    if no_way_out:
        trapped = bool(stuck) and stuck.get("at") == S.name(start)
        msg = (f"the starting room '{S.name(start)}' has no usable exit (none, or every exit leads to a "
               f"chapter-locked room) in a campaign of {len(S.locs)} locations")
        if trapped:
            errors.append("OPENING TRAP: " + msg + ", and the story cannot move on from it")
        else:
            warnings.append("Opening room is closed: " + msg + "; the story must advance in place to open it")
    if stuck:
        errors.append(f"STORY BLOCKED after {completed} of {len(beats)} beats. {stuck['beat']} -- {stuck['reason']}"
                      + (f" (player is in '{stuck.get('at')}')" if stuck.get("at") else ""))
    return {"errors": errors, "warnings": warnings,
            "walkthrough": {"beats": len(beats), "completed": completed,
                            "stuck_at": stuck, "trace": trace}}


def problems(campaign: dict) -> list[str]:
    """Errors then warnings as plain strings, for the importer/Doctor lists."""
    r = analyze(campaign)
    return [f"story flow: {m}" for m in r["errors"]] + [f"story flow (warning): {m}" for m in r["warnings"]]


def regressions(before: dict, after: dict) -> list[str]:
    """What an edit made WORSE, given analyze() results from before and after.
    A blocked story that now stops EARLIER, or any new show-stopper other than
    the blocked-beat message itself (whose wording changes with the count).
    Fixing things, or moving the block later, is not a regression."""
    out = []
    if after["walkthrough"]["completed"] < before["walkthrough"]["completed"]:
        out.append(f"story flow: the story now stops after {after['walkthrough']['completed']} beats "
                   f"instead of {before['walkthrough']['completed']}")
    old = {e for e in before["errors"] if not e.startswith("STORY BLOCKED")}
    for e in after["errors"]:
        if not e.startswith("STORY BLOCKED") and e not in old:
            out.append(f"story flow: {e}")
    if after["walkthrough"]["stuck_at"] and not before["walkthrough"]["stuck_at"]:
        out.append("story flow: " + next((e for e in after["errors"] if e.startswith("STORY BLOCKED")),
                                         "the story is now blocked"))
    return out
