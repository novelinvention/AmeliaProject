"""Deterministic auto-repair for the show-stoppers story_flow finds.

story_flow.analyze() walks the story with the engine's own rules and reports
where it stops. This module acts on that: it applies the smallest edit that
lets the walk go further, re-walks, and KEEPS the edit only if the story got
measurably further (more beats completed). Otherwise the edit is reverted and
the problem is left for a person -- a repair that does not provably help is
never kept, and nothing is invented (no new triggers, items or NPCs).

Repairs, in the order they are tried for a blocked beat:

  * a room the story needs is sealed by a chapter lock the story has not
    reached (including the DEADLOCK where the beat's own chapter is the lock):
    re-tag the sealed rooms on the path to the current chapter, so they stay
    tagged but open;
  * a needed room has no walkable path at all: add a connection from where the
    player is, with a reciprocal exit;
  * the person to talk to is present-gated out, or stands somewhere the
    player cannot reach: lift the gate, unlock the path, or (last resort)
    stand them in the player's current room;
  * an NPC bearing the author's name stands in the opening room: removed (the
    writer is not a character) unless a stage depends on them.

Pure dict-in/dict-out like story_flow; the importer, CLI and tests share it.
"""
from __future__ import annotations

import copy
from collections import deque
from typing import Any

from app.campaign_loader import story_flow as sf

_DIRS = ("north", "east", "south", "west", "up", "down")
_OPP = {"north": "south", "south": "north", "east": "west", "west": "east",
        "up": "down", "down": "up"}


def _loc(c: dict, lid: str) -> dict | None:
    return next((l for l in c.get("locations") or [] if l.get("id") == lid), None)


def _path(S: "sf._Story", src: str, dst: str) -> list[str] | None:
    """Shortest room path ignoring chapter locks, [src, ..., dst]."""
    prev: dict[str, str | None] = {src: None}
    todo = deque([src])
    while todo:
        here = todo.popleft()
        if here == dst:
            out = []
            while here is not None:
                out.append(here)
                here = prev[here]
            return out[::-1]
        for nxt in ((S.locs.get(here) or {}).get("connections") or {}).values():
            if nxt in S.locs and nxt not in prev:
                prev[nxt] = here
                todo.append(nxt)
    return None


def _unlock_path(c: dict, S: "sf._Story", pos: str, dst: str, ci: int, log: list[str]) -> bool:
    path = _path(S, pos, dst)
    if not path:
        return False
    changed = False
    for lid in path:
        lock = S.locked(lid, ci)
        if lock:
            loc = _loc(c, lid)
            now = S.chapters[ci] if S.chapters else None
            if loc is not None and now:
                loc["chapter"] = now
                log.append(f"unlocked '{S.name(lid)}': re-tagged chapter '{lock}' -> '{now}' "
                           "so the story can reach it")
                changed = True
    return changed


def _free_dir(loc: dict, other: dict) -> tuple[str, str] | None:
    mine, theirs = loc.get("connections") or {}, other.get("connections") or {}
    for d in _DIRS:
        if d not in mine and _OPP[d] not in theirs:
            return d, _OPP[d]
    return None


def _connect(c: dict, S: "sf._Story", a: str, b: str, log: list[str]) -> bool:
    la, lb = _loc(c, a), _loc(c, b)
    if la is None or lb is None:
        return False
    pair = _free_dir(la, lb)
    if not pair:
        return False
    d, back = pair
    la.setdefault("connections", {})[d] = b
    lb.setdefault("connections", {})[back] = a
    log.append(f"connected '{S.name(a)}' ({d}) <-> '{S.name(b)}' ({back}): "
               "the needed room had no walkable path")
    return True


def _referenced(c: dict, name: str) -> bool:
    n = sf._norm(name)
    for q in c.get("quests") or []:
        for st in q.get("stages") or []:
            aw = st.get("advance_when") if isinstance(st, dict) else None
            if isinstance(aw, dict) and n in {sf._norm(x) for x in sf._as_list(aw.get("talked_to"))}:
                return True
    return False


def _repair_opening(c: dict, log: list[str]) -> bool:
    S = sf._Story(c)
    start = c.get("starting_location")
    atoks = sf._name_tokens(str(c.get("author") or ""))
    changed = False
    for n in list(S.npcs):
        ntoks = sf._name_tokens(n.get("name"))
        if (atoks and ntoks and (ntoks <= atoks or atoks <= ntoks)
                and len(ntoks & atoks) >= min(2, len(atoks))
                and S.npc_where(n, 0) == start and not _referenced(c, n.get("name"))):
            c["npcs"].remove(n)
            log.append(f"removed NPC '{n.get('name')}': the book's author is not a character")
            changed = True
    return changed


def _repair_beat(c: dict, stuck: dict, log: list[str]) -> bool:
    """One edit aimed at the blocked beat. True if something was changed."""
    S = sf._Story(c)
    beats = sf._beats(c)
    bi, pos, ci = stuck["beat_index"], stuck["pos_id"], stuck["ci"]
    if stuck.get("no_trigger") or bi >= len(beats):
        return False
    aw = beats[bi][2].get("advance_when") or {}
    order = beats[bi][2].get("order")

    for L in sf._as_list(aw.get("location")):
        if L not in S.locs:
            continue
        if S.reach(pos, ci, honour_locks=True) & {L}:
            continue
        if _path(S, pos, L):
            if _unlock_path(c, S, pos, L, ci, log):
                return True
        elif _connect(c, S, pos, L, log):
            return True

    for who in sf._as_list(aw.get("talked_to")):
        found = S.npcs_named(who)
        if not found or S.dead(found[0]):
            continue
        n = found[0]
        if not S.npc_present(n, ci, order):
            for k in ("present_from_chapter", "present_from_order"):
                n.pop(k, None)
            log.append(f"'{n.get('name')}' was gated out of the story point where the player must "
                       "talk to them: lifted the presence gate")
            return True
        where = pos if S.follows_player(n) else S.npc_where(n, ci)
        if where in S.locs and where != pos and _path(S, pos, where):
            if _unlock_path(c, S, pos, where, ci, log):
                return True
        if where not in S.reach(pos, ci):
            if S.chapters:
                # only from this chapter on, so earlier beats keep them where they were
                by = n.get("location_by_chapter")
                if not isinstance(by, dict):
                    by = n["location_by_chapter"] = {}
                by[S.chapters[ci]] = pos
                where_msg = f"from chapter '{S.chapters[ci]}' on"
            else:
                n["location"] = pos
                where_msg = "for the whole story"
            log.append(f"'{n.get('name')}' stood somewhere the player could not reach at this beat: "
                       f"placed in '{S.name(pos)}' {where_msg}")
            return True
    return False


def repair(campaign: dict, max_passes: int = 40, max_tries_per_beat: int = 4) -> list[str]:
    """Fix what story_flow can fix, in place. Returns a human-readable log of
    every kept edit (empty if nothing was wrong or nothing safely fixable).

    One blocked beat can need several edits (open a lock, then add a missing
    exit), so an edit is kept as long as the blocker keeps changing; the edits
    for a beat are rolled back together if it is still stuck after
    `max_tries_per_beat` of them, and any edit that makes the story stop
    EARLIER than before is rolled back at once."""
    log: list[str] = []
    if not campaign.get("starting_location"):
        return log

    _repair_opening(campaign, log)   # dropping a non-character can only help

    tries = 0
    anchor_beat = -1
    anchor = copy.deepcopy(campaign)
    anchor_mark = len(log)
    for _ in range(max_passes):
        before = sf.analyze(campaign)
        b = before["walkthrough"]
        stuck = b.get("stuck_at")
        if not stuck or "pos_id" not in stuck:
            break
        if stuck["beat_index"] != anchor_beat:       # progress: new beat, new anchor
            anchor_beat, tries = stuck["beat_index"], 0
            anchor, anchor_mark = copy.deepcopy(campaign), len(log)
        if tries >= max_tries_per_beat or not _repair_beat(campaign, stuck, log):
            if anchor_beat == stuck["beat_index"] and sf.analyze(campaign)["walkthrough"]["completed"] <= b["completed"] \
                    and len(log) > anchor_mark:
                campaign.clear()
                campaign.update(anchor)
                del log[anchor_mark:]
            break
        tries += 1
        if sf.analyze(campaign)["walkthrough"]["completed"] < b["completed"]:
            # the edit broke an earlier beat: undo everything tried for this beat
            campaign.clear()
            campaign.update(anchor)
            del log[anchor_mark:]
            break
    return log
