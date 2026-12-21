"""The shape of a story campaign, read one way by every pass that needs it: where a quest step happens, which chapters
pass without the protagonist, and which rooms exist only for a scene the protagonist is not in.

Shared by tools/story_polish.py, tools/player_orientation.py and tools/claude_import_checks.py. Standard library only:
the hand-import checks may import it without ever touching tools/import_adventure.py.
"""
from __future__ import annotations


def chapter_titles(campaign: dict) -> list[str]:
    return [str(c) for c in campaign.get("chapters") or []]


def first_chapter(campaign: dict) -> str:
    titles = chapter_titles(campaign)
    return titles[0] if titles else ""


def stage_location_id(campaign: dict, stage: dict) -> str | None:
    """Where a step happens: its own `location` trigger, else where the NPC it names is at the step's chapter."""
    chapters = chapter_titles(campaign)
    aw = stage.get("advance_when") or {}
    loc = aw.get("location")
    loc = loc[0] if isinstance(loc, list) and loc else loc
    ids = {l.get("id") for l in campaign.get("locations") or []}
    if loc in ids:
        return str(loc)
    who = aw.get("talked_to")
    who = who[0] if isinstance(who, list) and who else who
    npc = next((n for n in campaign.get("npcs") or [] if n.get("name") == who), None)
    if not npc:
        return None
    place = npc.get("location")
    by_ch = npc.get("location_by_chapter") or {}
    ch = str(stage.get("chapter") or "")
    if by_ch and ch in chapters:
        for c in reversed(chapters[:chapters.index(ch) + 1]):
            if c in by_ch:
                place = by_ch[c]
                break
    return str(place) if place in ids else None


def story_stages(campaign: dict) -> list[tuple[dict, int, dict]]:
    """(quest, index, stage) for every stage, in story order (`order`, then list position)."""
    rows = [(q, i, st) for q in campaign.get("quests") or [] for i, st in enumerate(q.get("stages") or [])]
    return sorted(rows, key=lambda r: (r[2].get("order") if isinstance(r[2].get("order"), (int, float)) else 10 ** 9))


def item_room_for_stage(campaign: dict, stage: dict) -> str | None:
    """Where an item a step asks for belongs: the step's own room, else the room of the nearest earlier step that has
    one, else the starting room."""
    own = stage_location_id(campaign, stage)
    if own:
        return own
    room = campaign.get("starting_location")
    for _q, _i, st in story_stages(campaign):
        if st is stage:
            break
        here = stage_location_id(campaign, st)
        if here:
            room = here
    ids = {l.get("id") for l in campaign.get("locations") or []}
    return str(room) if room in ids else None


def beat_chapters(campaign: dict) -> set[str]:
    """Chapters in which the protagonist has a quest step."""
    return {str(st.get("chapter")) for q in campaign.get("quests") or [] for st in q.get("stages") or []
            if st.get("chapter")}


def skipped_chapters(campaign: dict) -> set[str]:
    """Chapters after the first with no quest step: the story passes them without the player (a chapter from someone
    else's point of view, a time skip). Empty when no step carries a chapter at all."""
    beats = beat_chapters(campaign)
    if not beats:
        return set()
    return {c for i, c in enumerate(chapter_titles(campaign)) if i > 0 and c not in beats}


def anchored_room_ids(campaign: dict) -> set[str]:
    """Rooms a quest step needs: its own `location`, or the room of the NPC it names."""
    npc_home = {n.get("name"): n.get("location") for n in campaign.get("npcs") or []}
    out: set[str] = set()
    for q in campaign.get("quests") or []:
        for st in q.get("stages") or []:
            aw = st.get("advance_when") or {}
            v = aw.get("location")
            out.update(v if isinstance(v, list) else [v])
            who = aw.get("talked_to")
            for w in (who if isinstance(who, list) else [who]):
                out.add(npc_home.get(w))
            out.add(stage_location_id(campaign, st))
    return {x for x in out if x}


def observer_room_ids(campaign: dict) -> list[str]:
    """Rooms that exist only for a scene the protagonist is not in: tagged to a skipped chapter, needed by no quest
    step, and not the starting room. In the order of the locations list."""
    skipped = skipped_chapters(campaign)
    if not skipped:
        return []
    anchored = anchored_room_ids(campaign)
    start = campaign.get("starting_location")
    return [str(l.get("id")) for l in campaign.get("locations") or []
            if l.get("id") and str(l.get("chapter") or "") in skipped and l.get("id") not in anchored
            and l.get("id") != start]
