"""Story-mode chapter progress: lets an NPC (or eventually a location's own
description) declare "not present/not like this until chapter N", answered
against a single, campaign-wide, monotonically-increasing marker instead of
a per-location visit count.

Why a marker, not a visit count: a player can revisit any location as many
times as they like, in any order, more or less often than the book itself
does -- "which of this location's N book-scenes does visit #7 correspond
to" has no good answer. What *does* have a good answer, because these
campaigns are already built by claude-import in strict reading order, is
"how far into the book has the player ever gotten" -- the furthest chapter
whose associated content (currently: a location) has ever actually been
reached. That's a high-water mark: it only ever moves forward, so bouncing
back to an early location later doesn't move it backward, and an NPC's
presence answer is the same on visit 1 or visit 47.

Two pieces of data, both optional and both no-ops for any campaign that
doesn't set them (i.e. every campaign imported before this existed):
  - campaigns.settings["chapters"]: ordered list of chapter title strings,
    reading order (set once, at import, by app/campaign_loader/loader.py).
  - world_state key "current_chapter_index": the high-water mark, an
    integer index into that list (mutable, advances during play).
"""

from __future__ import annotations
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_MARKER_KEY = "current_chapter_index"


async def get_campaign_chapters(db, campaign_id: int) -> list[str]:
    """Ordered chapter titles for this campaign, or [] if it doesn't use
    chapter gating at all (every campaign before this feature existed, and
    any story-mode import that didn't set `chapters:`)."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return []
    try:
        settings = json.loads(row["settings"] or "{}")
    except json.JSONDecodeError:
        return []
    chapters = settings.get("chapters")
    return chapters if isinstance(chapters, list) else []


async def get_campaign_voices(db, campaign_id: int) -> list[dict]:
    """The campaign's voice-only speakers (`voices:` in campaign.yaml), or []."""
    async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    try:
        v = json.loads((row["settings"] if row else None) or "{}").get("voices")
    except json.JSONDecodeError:
        return []
    return v if isinstance(v, list) else []


def progress_notices(step: dict[str, Any]) -> list[str]:
    """What to tell the player after a story beat. Finishing one quest of several is not the end of the story."""
    left = list(step.get("departures") or [])
    if left:
        return left + progress_notices({**step, "departures": []})
    if step.get("next_step"):
        done = [f"Part finished: {step['quest']}."] if step.get("quest_complete") else []
        return done + [f"The story moves forward — next: {step['next_step']}"]
    return [f"Story complete: {step['quest']}."] if step.get("quest_complete") else []


async def walkable_view(db, campaign_id: int, locations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`locations` as the screen and the Hint should read them. Normally unchanged: an exit between two chapters' rooms is
    not shown, because the story moves the player across it. A campaign with `open_chapter_exits: true` wants those walked,
    so the rooms' chapter tags are left out of this copy (call AFTER hide_locked_exits: later chapters stay shut)."""
    async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    try:
        open_exits = bool(json.loads((row["settings"] if row else "") or "{}").get("open_chapter_exits"))
    except (TypeError, ValueError):
        open_exits = False
    if not open_exits:
        return locations
    return [{**l, "state": {k: v for k, v in l["state"].items() if k != "chapter"}}
            if isinstance(l.get("state"), dict) else l for l in locations]


async def get_chapter_starting_locations(db, campaign_id: int) -> dict[str, str]:
    """{chapter_title: location_id} for every declared chapter that has at
    least one location tagged with it -- {} if this campaign doesn't use
    chapters, or (tools/import_adventure.py's scaffold_story_progression)
    couldn't derive a starting location for any of them.

    Used to relocate the character when a chapter transition fires
    (app/world/story_progress.py's advance_story): a book's chapter break
    is often a scene jump to a genuinely different place, not just the
    next stop down the corridor from wherever the previous chapter left
    off, so "unlock the next area" alone isn't enough -- the player needs
    to actually be moved there.
    """
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return {}
    try:
        settings = json.loads(row["settings"] or "{}")
    except json.JSONDecodeError:
        return {}
    starts = settings.get("chapter_starting_locations")
    return starts if isinstance(starts, dict) else {}


async def get_chapter_respawn_locations(db, campaign_id: int) -> dict[str, str]:
    """{chapter_title: location_id} from `chapter_respawn_locations`: where a player beaten in that chapter may wake.
    Unlike `chapter_starting_locations` it never moves anyone when the chapter begins."""
    async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    try:
        wakes = json.loads((row and row["settings"]) or "{}").get("chapter_respawn_locations")
    except json.JSONDecodeError:
        return {}
    return wakes if isinstance(wakes, dict) else {}


async def get_chapter_transitions(db, campaign_id: int) -> dict[str, str]:
    """{chapter_title: authored transition note} -- hand-written, grounded
    in the source material, for a chapter jump the book itself doesn't
    narrate a bridge for. {} for any campaign that doesn't set
    `chapter_transitions:` (every campaign before this existed, and any
    chapter with nothing worth adding beyond the deterministic fallback in
    `chapter_transition_note` below)."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return {}
    try:
        settings = json.loads(row["settings"] or "{}")
    except json.JSONDecodeError:
        return {}
    notes = settings.get("chapter_transitions")
    return notes if isinstance(notes, dict) else {}


def chapter_transition_note(
    chapters: list[str], chapter: str, transitions: dict[str, str],
    from_index: int | None,
) -> str:
    """What to tell the player about the gap since the last chapter they
    were actually in, on a transition INTO `chapter`.

    An authored note (grounded in the source -- see get_chapter_transitions)
    always wins when there is one. Otherwise, a deterministic fallback that
    states only the bare structural fact: which chapter(s), by TITLE, were
    skipped over. Never invents what happened in them -- a title is
    authored fact (from `chapters:`), not new content. "" when nothing was
    actually skipped (a plain sequential advance) or `from_index` is
    unknown, so a campaign with no gaps ever sees an empty note."""
    note = (transitions or {}).get(chapter, "")
    if note:
        return note
    if not chapters or chapter not in chapters or from_index is None:
        return ""
    to_index = chapters.index(chapter)
    skipped = chapters[from_index + 1:to_index]
    if not skipped:
        return ""
    if len(skipped) == 1:
        return f"Chapter {from_index + 2}, “{skipped[0]}”, passes without you."
    return (
        f"Chapters {from_index + 2}–{to_index}, “{skipped[0]}” "
        f"through “{skipped[-1]}”, pass without you."
    )


async def get_current_chapter_index(db, campaign_id: int) -> int:
    """The high-water mark: how far into `chapters` the story has ever
    progressed. 0 (the first chapter) if never explicitly advanced --
    matches the assumption that a campaign starts already in its own first
    chapter, not before it."""
    async with db.execute(
        "SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
        (campaign_id, _MARKER_KEY),
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return 0
    try:
        return int(row["value"])
    except (TypeError, ValueError):
        return 0


def _walks_to(links: dict[str, dict], start: str | None, goal: str) -> bool:
    seen, todo = set(), [start] if start else []
    while todo:
        here = todo.pop()
        if here == goal:
            return True
        if here not in seen:
            seen.add(here)
            todo.extend(links.get(here, {}).values())
    return False


async def get_respawn_candidates(db, campaign_id: int, fell_at: str | None = None) -> dict[str, str | None]:
    """Where a defeated character could wake back up, by id and display
    name: the CURRENT chapter's own starting location (pick up where the
    story is) and the campaign's absolute starting location (return to
    town/base to resupply -- ammo, gear, a shop). User's explicit ask: a
    long linear story can put the current chapter's location and the
    campaign's opening scene a long way apart (see
    CombatManager._respawn_defeated_players' own docstring for the
    stranding bug that motivated always preferring the chapter start), but
    someone who ran out of ammunition mid-story still needs a way back to
    wherever they can buy more, without walking the whole map to get there.

    Either `*_location_id` can be None (no `chapters:` configured, or no
    `starting_location` ever recorded) -- callers decide what a missing
    side means (CombatManager treats it as "no real choice, just use the
    other one").
    """
    from app.db.repositories.world import WorldStateRepository, LocationRepository

    chapter_location_id = None
    try:
        chapters = await get_campaign_chapters(db, campaign_id)
        if chapters:
            idx = await get_current_chapter_index(db, campaign_id)
            if 0 <= idx < len(chapters):
                starts = await get_chapter_starting_locations(db, campaign_id)
                wakes = await get_chapter_respawn_locations(db, campaign_id)
                chapter_location_id = wakes.get(chapters[idx]) or starts.get(chapters[idx])
    except Exception as exc:
        logger.warning("Chapter-start respawn-candidate lookup failed: %s", exc)

    campaign_location_id = await WorldStateRepository(db).get(campaign_id, "starting_location")

    # Never wake someone where the map gives no way back to where they fell (a story that left its opening scene
    # behind: the farmhouse, after the cyclone). With neither start usable, wake them next door to where they fell.
    if fell_at:
        links = {}
        for loc in await LocationRepository(db).list_for_campaign(campaign_id):
            links[loc["location_id"]] = loc.get("connections") or {}
        if not _walks_to(links, chapter_location_id, fell_at):
            chapter_location_id = None
        if not _walks_to(links, campaign_location_id, fell_at):
            campaign_location_id = None
        if not chapter_location_id and not campaign_location_id:
            chapter_location_id = next(
                (n for n in links.get(fell_at, {}).values() if _walks_to(links, n, fell_at)), fell_at)

    async def _name(loc_id: str | None) -> str | None:
        if not loc_id:
            return None
        loc = await LocationRepository(db).get(campaign_id, loc_id)
        return (loc or {}).get("name") or loc_id

    return {
        "chapter_location_id": chapter_location_id,
        "chapter_location_name": await _name(chapter_location_id),
        "campaign_location_id": campaign_location_id,
        "campaign_location_name": await _name(campaign_location_id),
    }


async def sync_npc_locations_for_chapter(
    db, campaign_id: int, chapters: list[str], new_chapter_index: int,
) -> list[str]:
    """For every NPC with a `location_by_chapter` timeline
    (NPCCreate.location_by_chapter, built at import time by
    tools/import_adventure.py's _merge_extracts from every chunk's own
    location mention instead of just the earliest), move them to whichever
    entry corresponds to the LATEST chapter at or before `new_chapter_index`
    that they have one for -- their most recently-known position, same
    high-water-mark reasoning this module's own chapter index already uses.

    Called whenever the campaign's chapter high-water mark advances (see
    app/agents/narrator.py's chapter-transition handling) -- an NPC who's
    genuinely in a different physical place each chapter per the source
    text needs to make that same jump, not just the player character.

    Every other "who's here" check in the codebase (npc_agent.py,
    theft.py, breakage.py, NPCRepository.list_at_location,
    module_document.py) is a plain equality check against the NPC's own
    `location` column, so updating it here is enough to keep all of them
    correct with no changes of their own -- same reasoning as
    app/world/world_engine.py's relocate_traveling_npcs.

    Returns the names of NPCs actually moved (empty if none have a
    timeline, or all are already at their resolved location).
    """
    if not chapters or new_chapter_index < 0:
        return []
    reached = chapters[:new_chapter_index + 1]

    async with db.execute(
        "SELECT id, name, location, location_by_chapter FROM npcs "
        "WHERE campaign_id = ? AND location_by_chapter != '{}'",
        (campaign_id,),
    ) as cur:
        rows = await cur.fetchall()

    moved: list[str] = []
    for row in rows:
        try:
            timeline = json.loads(row["location_by_chapter"] or "{}")
        except json.JSONDecodeError:
            continue
        if not timeline:
            continue
        resolved = None
        for chapter_title in reversed(reached):
            if chapter_title in timeline:
                resolved = timeline[chapter_title]
                break
        if resolved and resolved != row["location"]:
            await db.execute("UPDATE npcs SET location = ? WHERE id = ?", (resolved, row["id"]))
            moved.append(row["name"])
        if resolved:
            # The timeline decides where they are from here: an NPC who followed the player during a
            # chapter (asked to come along) does not keep following into the next one.
            await db.execute("UPDATE npcs SET travels_with_player = 0 WHERE id = ?", (row["id"],))
    return moved


def npc_chapter_gate_passes(
    present_from_chapter: str | None, chapters: list[str], current_index: int
) -> bool:
    """True if an NPC with this `present_from_chapter` restriction should
    count as present given the campaign's current chapter progress.

    Fails open (returns True) whenever the gate can't be evaluated cleanly
    -- no restriction set, the campaign has no `chapters` list, or the
    restriction doesn't match any known chapter (e.g. a typo) -- so a
    misconfigured or absent gate can only ever mean "behaves like every
    NPC before this feature existed", never "silently vanishes an NPC that
    should be there".
    """
    if not present_from_chapter:
        return True
    if not chapters or present_from_chapter not in chapters:
        return True
    return current_index >= chapters.index(present_from_chapter)


def npc_beat_gate_passes(
    present_from_order: int | None, current_beat_order: int | None
) -> bool:
    """True if an NPC with this `present_from_order` restriction should
    count as present given the current global quest-beat.

    Finer-grained sibling to npc_chapter_gate_passes, keyed to the
    quest-beat `order` value rather than a chapter title -- built
    specifically because a strict per-LOCATION lock at this same
    granularity was tested against real campaign data and found to
    deadlock outright (see app/world/story_progress.py's
    get_current_beat_order docstring). Gating NPC presence instead of
    movement sidesteps that: it can never make a location unreachable,
    only make a not-yet-relevant NPC not show up there yet.

    Fails open exactly like npc_chapter_gate_passes: no restriction set,
    or no current beat to compare against at all (nothing authored, or
    every quest already settled), both mean "present," never "vanish."
    """
    if present_from_order is None:
        return True
    if current_beat_order is None:
        return True
    return current_beat_order >= present_from_order


def location_beat_gate_passes(
    present_from_order: int | None, current_beat_order: int | None
) -> bool:
    """True if a location's own description/dm_notes/pre-written prose
    should show their real content given the current global quest-beat,
    rather than a generic stub.

    Same math as npc_beat_gate_passes (fails open identically), applied to
    a location's own narration text instead of an NPC's presence -- closes
    the residual gap that gate leaves open: a stage anchored on a bare
    {location: ...} trigger (no NPC at all) has nothing for the NPC gate
    to hide, so reaching that location early would otherwise still expose
    its real description ahead of the beat that references it (confirmed
    real: 10 of 36 triggered stages in an example novel are location-only).
    Movement itself is still never touched by this -- only the location's
    own narration text is masked, for the same deadlock-safety reason
    documented on get_current_beat_order.
    """
    return npc_beat_gate_passes(present_from_order, current_beat_order)


async def location_beat_gate_open(
    db, campaign_id: int, location_state: dict[str, Any] | None
) -> bool:
    """DB-backed convenience: True if this location's own
    `present_from_order` gate (if any) has been reached, given the
    campaign's current beat -- False if its real text should stay masked.

    Shared by app/agents/narrator.py's _get_location_context (masks
    description/dm_notes) and _get_location_prose (masks pre-written
    narration slots), so both check against the exact same beat rather
    than two independently-fetched ones a turn apart.

    Local import of get_current_beat_order to avoid a circular import,
    same as filter_present_npcs above.
    """
    order = (location_state or {}).get("present_from_order")
    if order is None:
        return True
    from app.world.story_progress import get_current_beat_order
    current_beat_order = await get_current_beat_order(db, campaign_id)
    return location_beat_gate_passes(order, current_beat_order)


def location_chapter_lock(
    location_state: dict[str, Any] | None, chapters: list[str], current_index: int
) -> str | None:
    """None if a player may enter a location with this state right now;
    otherwise the title of the chapter still needed to unlock it.

    Fails open exactly like npc_chapter_gate_passes: a location with no
    `chapter` tag, or a tag that doesn't match a declared chapter, is
    NEVER locked. A gap in tagging means "not protected by the lock", not
    "broken/inaccessible" -- same fail-open philosophy as every other
    gate in this file, and the reason `check_story_progression`
    (tools/import_adventure.py) reports untagged locations instead of
    refusing to import: an incomplete lock is silently permissive, never
    silently stranding.
    """
    tag = (location_state or {}).get("chapter")
    if not tag or not chapters or tag not in chapters:
        return None
    return tag if chapters.index(tag) > current_index else None


def hide_locked_exits(
    locations: list[dict[str, Any]], chapters: list[str], current_index: int
) -> list[dict[str, Any]]:
    """The same locations, with every connection to a room the story has not reached yet taken out.

    A room tagged with a chapter the campaign hasn't got to is refused at the door
    (location_chapter_lock); this also keeps it off the exit list, the mini-map and the narrator's
    list of places to offer, so a player only ever sees the parts of the world that exist for the
    point in the story they are at. A no-op for a campaign with no `chapters:`. Never edits the input."""
    if not chapters:
        return locations
    locked = {
        l["location_id"] for l in locations
        if location_chapter_lock(l.get("state") if isinstance(l.get("state"), dict) else None,
                                 chapters, current_index)
    }
    if not locked:
        return locations
    out = []
    for l in locations:
        conns = l.get("connections") or {}
        if any(t in locked for t in conns.values()):
            l = {**l, "connections": {d: t for d, t in conns.items() if t not in locked}}
        out.append(l)
    return out


async def pending_location_lock(
    db, campaign_id: int, location_state: dict[str, Any] | None
) -> str | None:
    """DB-backed convenience wrapper around location_chapter_lock: fetches
    this campaign's chapters/current high-water mark itself. Used by the
    movement guard in app/api/world.py right before a move is applied."""
    chapters = await get_campaign_chapters(db, campaign_id)
    if not chapters:
        return None
    current_index = await get_current_chapter_index(db, campaign_id)
    return location_chapter_lock(location_state, chapters, current_index)


async def filter_present_npcs(db, campaign_id: int, npcs: list[Any]) -> list[Any]:
    """Given a list of NPC objects/rows already matched on location, drop
    any whose `present_from_chapter` OR `present_from_order` the campaign
    hasn't reached yet. Fetches the campaign's chapter/beat data once
    regardless of how many NPCs are being checked, rather than once per
    NPC. The two gates are independent -- an NPC can use either, both, or
    neither.

    Local import of get_current_beat_order (app/world/story_progress.py)
    to avoid a circular import: story_progress.py already imports FROM
    this module (advance_to_chapter, get_chapter_starting_locations).
    """
    chapters = await get_campaign_chapters(db, campaign_id)
    current_index = await get_current_chapter_index(db, campaign_id) if chapters else 0

    from app.world.story_progress import get_current_beat_order
    current_beat_order = await get_current_beat_order(db, campaign_id)

    if not chapters and current_beat_order is None:
        return npcs  # neither gate is configured/active for this campaign at all

    return [
        n for n in npcs
        if npc_chapter_gate_passes(getattr(n, "present_from_chapter", None), chapters, current_index)
        and npc_beat_gate_passes(getattr(n, "present_from_order", None), current_beat_order)
    ]


async def advance_to_chapter(db, campaign_id: int, chapter: str, defer_reactions: bool = False) -> str | None:
    """Move the campaign's chapter high-water mark to `chapter`.

    Returns the title if the marker moved, else None (unknown chapter, or
    the story is already at or past it). Never moves BACKWARDS -- the mark
    is a high-water mark, so a beat tagged with an earlier chapter cannot
    rewind a story that has already gone further.

    Split out of advance_for_location so progression can be driven by story
    BEATS as well as by arrival somewhere. Chapters are narrative time, not
    place: an example novel returns to the Platform in most of its twelve
    chapters, so a location tag can never express "we are now in Chapter
    Five". Its import tagged 3 of 14 locations, two of them Chapter One,
    which left ten chapters unreachable and the badge stuck on Chapter One
    for an entire playthrough.

    `defer_reactions`: the chapter_reached reactions are NOT fired here (the caller holds the scene and fires them with
    fire_chapter_reactions when the player moves on, so the people who follow the player do not vanish from the room first).

    Does not commit -- same contract as advance_for_location.
    """
    if not chapter:
        return None
    chapters = await get_campaign_chapters(db, campaign_id)
    if chapter not in chapters:
        return None
    new_index = chapters.index(chapter)
    old_index = await get_current_chapter_index(db, campaign_id)
    if new_index <= old_index:
        return None
    await db.execute(
        """INSERT INTO world_state (campaign_id, key, value)
           VALUES (?, ?, ?)
           ON CONFLICT(campaign_id, key) DO UPDATE
           SET value = excluded.value, updated_at = datetime('now')""",
        (campaign_id, _MARKER_KEY, str(new_index)),
    )
    if not defer_reactions:
        try:
            await _fire_chapter_reactions(db, campaign_id, chapters[old_index + 1:new_index + 1])
        except Exception as exc:                       # never block the story on a reaction
            logger.warning("chapter reactions failed: %s", exc)
    return chapter


async def fire_chapter_reactions(db, campaign_id: int, reached: list[str]) -> None:
    """Fire the chapter_reached reactions of `reached` chapters that advance_to_chapter(defer_reactions=True) held back."""
    try:
        await _fire_chapter_reactions(db, campaign_id, [str(t) for t in reached or []])
    except Exception as exc:                           # never block the story on a reaction
        logger.warning("held chapter reactions failed: %s", exc)


async def _fire_chapter_reactions(db, campaign_id: int, reached: list[str]) -> None:
    """Reactions written `when: chapter_reached:<chapter>` fire when the story reaches (or jumps over) that chapter,
    however the player got there. Runs inside the caller's transaction on the same connection, so only the
    deterministic actions that can be done here are supported: npc_death, npc_move, spawn_item, reveal_lore, schedule_event (in_minutes) and world_event."""
    if not reached:
        return
    await fire_db_reactions(db, campaign_id,
                            {"chapter_reached:" + _trigger_slug(t) for t in reached})
    # the suit's safety net: a power whose `unlock.or_chapter` has been reached comes online even if the gauge has not
    from app.world import powers
    await powers.apply_chapters(db, campaign_id, reached)


def _trigger_slug(text: str) -> str:
    return text.strip().lower().replace(" ", "_").replace("-", "_").replace("'", "")


async def fire_db_reactions(db, campaign_id: int, wanted: set[str]) -> None:
    """Fire every unfired reaction whose `when` (slugged) is in `wanted`, on the caller's connection. Used for triggers that
    happen inside a story transaction: chapter_reached:<chapter> and quest_complete:<quest>."""
    if not wanted:
        return
    from app.db.repositories.world import WorldStateRepository
    ws = WorldStateRepository(db)
    raw = await ws.get(campaign_id, "reactions")
    if not raw:
        return
    reactions = json.loads(raw)
    changed = False
    for r in reactions:
        if not isinstance(r, dict) or r.get("fired"):
            continue
        slug = _trigger_slug(str(r.get("when", "")))
        if slug not in wanted:
            continue
        for act in r.get("then", []):
            from app.world.reactions import npc_condition_holds
            if not await npc_condition_holds(db, campaign_id, act.get("if_npc_at")):
                continue
            kind = str(act.get("type", "")).strip().lower()
            if kind == "npc_death":
                await db.execute("UPDATE npcs SET is_alive = 0, hp = 0, travels_with_player = 0 "
                                 "WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                                 (campaign_id, str(act.get("npc", "")).strip()))
            elif kind == "location_text":
                from app.world.reactions import set_location_text
                await set_location_text(db, campaign_id, act)
            elif kind == "npc_move":
                await db.execute("UPDATE npcs SET location = ? WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                                 (str(act.get("to", "")).strip(), campaign_id, str(act.get("npc", "")).strip()))
            elif kind == "reveal_quest" and str(act.get("quest", "")).strip():
                await db.execute("UPDATE quests SET discovered = 1 WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                                 (campaign_id, str(act["quest"]).strip()))
            elif kind == "reveal_lore" and str(act.get("key", "")).strip():
                await db.execute("UPDATE memories SET discovered = 1 WHERE campaign_id = ? AND vector_id = ?",
                                 (campaign_id, f"c{campaign_id}_lore_{str(act['key']).strip()}"))
            elif kind in ("attune", "unlock_power", "damage_system", "repair_system", "fire_power"):
                from app.world import powers          # the suit: app/world/powers.py
                await powers.apply_reaction(db, campaign_id, act)
            elif kind == "spawn_item":
                from app.world.reactions import spawn_item
                await spawn_item(db, campaign_id, str(act.get("location", "")).strip(), str(act.get("name", "")).strip(),
                                 str(act.get("description", "")).strip())
            elif kind == "schedule_event" and str(act.get("effect", "")).strip() and act.get("in_minutes"):
                from app.world.clock import total_minutes, _parse_clock
                now = total_minutes(_parse_clock(await ws.get(campaign_id, "game_clock")))
                traw = await ws.get(campaign_id, "timeline")
                try:
                    timeline = json.loads(traw) if traw else []
                except json.JSONDecodeError:
                    timeline = []
                timeline.append({"id": act.get("id", f"chapter_scheduled_{len(timeline) + 1}"),
                                 "trigger_at": now + int(act["in_minutes"]), "effect": str(act["effect"]).strip(), "fired": False})
                await ws.set(campaign_id, "timeline", json.dumps(timeline))
            elif kind == "world_event" and str(act.get("effect", "")).strip():
                pend = await ws.get(campaign_id, "pending_world_events")
                try:
                    events = json.loads(pend) if pend else []
                except json.JSONDecodeError:
                    events = []
                events.append(str(act["effect"]).strip())
                await ws.set(campaign_id, "pending_world_events", json.dumps(events))
        if r.get("once", True):
            r["fired"] = True
            changed = True
    if changed:
        await ws.set(campaign_id, "reactions", json.dumps(reactions))


async def advance_for_location(db, campaign_id: int, location_state: dict[str, Any]) -> str | None:
    """If this location is tagged with a chapter beyond the campaign's
    current high-water mark, advance it. Returns the new chapter's title
    if the marker moved, else None (already there, no `chapter` tag on
    this location, or this campaign doesn't use chapters at all) -- the
    caller uses a non-None return to surface a one-time "the story moves
    into Chapter X" beat to the player and the event log.

    Does not commit -- callers that are already inside a transaction (e.g.
    world_engine.process_location_entry, which runs several other
    deterministic on-enter effects in the same call) commit once at the
    end; a standalone caller should commit after calling this.
    """
    return await advance_to_chapter(db, campaign_id, location_state.get("chapter"))


async def apply_advance_steps(
    db,
    campaign_id: int,
    character_id: int,
    advanced: list[dict[str, Any]],
    *,
    session_id: int | None = None,
    event_bus: Any = None,
) -> list[str]:
    """Apply the side effects of `advance_story`'s returned step(s): move
    the character to the new chapter's scene, drag traveling companions
    along, place scene NPCs, sync per-chapter NPC locations, log a
    chapter_advance event, and publish the `chapter_transition` event so
    every client (including the acting one -- see app/api/events.py) shows
    the "the story moves on" modal.

    Returns the player-facing notice lines to surface ("── Chapter ──",
    "The story moves forward — next: ..."). Idempotent-ish: a step whose
    relocate_to already equals where the character stands just re-syncs.

    Shared by POST /world/{id}/advance-scene. app/agents/narrator.py,
    app/api/combat.py and app/api/world.py's move endpoint still each
    carry their own copy of this loop for now -- consolidating those is a
    separate cleanup.
    """
    from app.db.repositories.campaign import SessionRepository
    from app.db.repositories.world import LocationRepository
    from app.world.world_engine import (
        WorldEngine, place_scene_npcs_for_location, relocate_traveling_npcs,
    )

    chapters = await get_campaign_chapters(db, campaign_id)
    transitions = await get_chapter_transitions(db, campaign_id) if chapters else {}
    notices: list[str] = []
    for step in advanced or []:
        if not step.get("chapter"):
            notices.extend(progress_notices(step))
            continue
        # `defer_relocate`: the beat/hint/chapter advanced, but the
        # physical teleport + the "you find yourself at X" modal are held
        # for the player's "Continue to the next scene" button (or the narrator's
        # next-turn catch-up). Do everything EXCEPT the move and the
        # modal-driving event.
        deferred = bool(step.get("defer_relocate"))
        location_name = ""
        location_changed = True
        if step.get("relocate_to") and not deferred:
            async with db.execute(
                "SELECT current_location FROM player_characters WHERE id = ?", (character_id,)
            ) as _pc:
                _prev = await _pc.fetchone()
            location_changed = not (_prev and _prev["current_location"] == step["relocate_to"])
            await db.execute(
                "UPDATE player_characters SET current_location = ? WHERE id = ?",
                (step["relocate_to"], character_id),
            )
            await db.execute(      # the story carried the player off: no question left behind was walked out on
                "UPDATE npc_pending_questions SET status = 'dropped' WHERE character_id = ? AND status = 'open'",
                (character_id,),
            )
            await db.execute(      # being carried there counts as having been there (exit colours)
                "UPDATE locations SET is_visited = 1 WHERE campaign_id = ? AND location_id = ?",
                (campaign_id, step["relocate_to"]),
            )
            try:
                await relocate_traveling_npcs(db, campaign_id, step["relocate_to"])
                await place_scene_npcs_for_location(db, campaign_id, step["relocate_to"])
            except Exception as exc:
                logger.warning("advance-steps NPC sync error: %s", exc)
            # A chapter-triggered teleport is a location change like any
            # other -- the raw chat history (a much stronger signal to the
            # model than CURRENT LOCATION/RECENT EVENTS) needs to drop the
            # scene just left, same as app/world/world_engine.py's ordinary
            # move path already does via clear_history_for_character.
            # Confirmed live: without this, a teleport left the previous
            # room's props (an "untouched plate", "bottled water") sitting
            # in history and the model narrated them into the new, unrelated
            # scene several turns later.
            try:
                from app.agents.narrator import clear_history_for_character
                clear_history_for_character(character_id)
            except Exception as exc:
                logger.warning("advance-steps history-clear error: %s", exc)
            dest = await LocationRepository(db).get(campaign_id, step["relocate_to"])
            location_name = dest["name"] if dest else ""
        if chapters and step["chapter"] in chapters and not deferred:
            # Deferred: hold the per-chapter NPC repositioning too, so an
            # NPC doesn't vanish to their next scene while the player is
            # still talking to them here. advance-scene does it on travel.
            await sync_npc_locations_for_chapter(
                db, campaign_id, chapters, chapters.index(step["chapter"]),
            )
        await db.commit()
        # A chapter-triggered teleport used to be the one arrival path that
        # never ran WorldEngine.process_location_entry -- unlike ordinary
        # movement (app/api/world.py's /move) and the narrator's own
        # movement handling, both of which already call it. Any location
        # that's both a chapter_starting_locations target AND has an
        # on_enter combat encounter (a common shape: the chapter jump lands
        # the player directly in an ambush) silently never staged that
        # encounter -- confirmed live: an unconsumed, unresolved on_enter
        # encounter sitting inert forever, no "Begin Encounter" ever
        # offered, the quest stage gating on its resolution permanently
        # stuck. Stage it here too, same as /move does, so the narrator's
        # next turn (which already reads pending_entry_{character_id}
        # regardless of who wrote it) surfaces it normally.
        if step.get("relocate_to") and not deferred and dest:
            try:
                engine = WorldEngine()
                entry_result = await engine.process_location_entry(
                    campaign_id, character_id, dest, event_bus,
                )
                await engine.set_state(
                    campaign_id, f"pending_entry_{character_id}", json.dumps(entry_result),
                )
                _enc = (entry_result or {}).get("encounter")
                await engine.set_state(
                    campaign_id, f"last_encounter_{character_id}",
                    json.dumps(_enc) if _enc and _enc.get("mandatory", True) else "",
                )
            except Exception as exc:
                logger.warning("advance-steps location-entry processing error: %s", exc)
            # A chapter-jump teleport can itself land the party somewhere
            # that immediately satisfies the VERY NEXT quest stage's own
            # location-only trigger (a chain of quiet beats) -- confirmed
            # real: completing "Hold the wraith off through the night" (a
            # chapter-jump into The Sarcophagus) relocated the party into
            # the_crypt, whose own next stage ("See the night through in
            # the crypt") advances on arrival alone -- but nothing
            # re-checked that arrival, leaving the beat stuck forever
            # while its own hint insisted "the story moves on from your
            # next action", even though no typed action could ever
            # satisfy a trigger that only cares about already being
            # there. Same class of bug this file's own history already
            # closed for /move and the narrator's turn handler (see their
            # own comments) -- this closes it for chapter-jump relocation
            # too. Extending `advanced` (not recursing) lets Python's own
            # for-loop-over-a-list pick up the new step(s) on a later
            # iteration for free; capped so a pathological campaign can't
            # chain forever.
            if len(advanced) < 10:
                try:
                    from app.world.story_progress import TurnContext, advance_story as _advance_story
                    _new_ci = chapters.index(step["chapter"]) if step["chapter"] in chapters else 0
                    chained = await _advance_story(
                        db, campaign_id, TurnContext(
                            location_id=step["relocate_to"],
                            chapter=chapters[_new_ci] if chapters else "",
                        ),
                    )
                    if chained:
                        await db.commit()
                        advanced.extend(chained)
                except Exception as exc:
                    logger.warning("advance-steps chained advance-story error: %s", exc)
        if session_id is not None:
            try:
                await SessionRepository(db).log_event(
                    session_id=session_id, campaign_id=campaign_id,
                    character_id=character_id, event_type="chapter_advance",
                    description=f"The story moves into {step['chapter']}.",
                    location_id=step.get("relocate_to") or "",
                )
            except Exception as exc:
                logger.warning("advance-steps event log error: %s", exc)
        note = chapter_transition_note(
            chapters, step["chapter"], transitions, step.get("from_chapter_index"),
        )
        if event_bus and not deferred:
            try:
                await event_bus.publish(campaign_id, {
                    "type": "chapter_transition",
                    "chapter": step["chapter"],
                    "index": chapters.index(step["chapter"]) if step["chapter"] in chapters else None,
                    "total": len(chapters),
                    "character_id": character_id,
                    "location_name": location_name or None,
                    "location_changed": location_changed,
                    "transition_note": note or None,
                })
            except Exception as exc:
                logger.warning("advance-steps event publish error: %s", exc)
        line = f"── {step['chapter']} ──"
        if note:
            line += f"\n{note}"
        if location_name:
            line += f"\nYou find yourself at {location_name}."
        elif deferred:
            line += "\nWhen you're finished here, press Continue to the next scene to move on."
        notices.append(line)
        notices.extend(progress_notices(step))
    return notices
