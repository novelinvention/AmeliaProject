"""Jump to a later scene without playing the earlier ones: paste a URL into the browser (localhost only).

    http://localhost:8000/api/dev/jump                         -> a list of every remaining scene (beat) and chapter, as links
    http://localhost:8000/api/dev/jump?beat=12                 -> complete beats 1..11 and stand at beat 12
    ...?quest=<quest name>&stage=<n>&name=<campaign name>      -> a saved link (the game's 📍 button makes these for you)
    http://localhost:8000/api/dev/jump?chapter=Chapter%205     -> play the story forward to the start of that chapter
    add &campaign_id=41 to pick a campaign (default: the newest), &character_id=N to pick the character

It runs the story's own advance logic with every beat forced complete, one after the other, so reactions and chapter changes
fire as usual. What it does NOT do: hand out the items, clues and companions the skipped scenes would have given. Anything a
later scene needs from an earlier one has to be given by hand (/improv, or edit the save).
"""
from __future__ import annotations

import html
import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from urllib.parse import quote

from app.db.database import get_db
from app.world.story_progress import TurnContext, advance_story, ordered_beats, _stage_field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/dev", tags=["dev"])

_LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}
MAX_STEPS = 500


async def _active_quests(db, campaign_id: int) -> list[dict]:
    async with db.execute("SELECT id, name, stages, current_stage FROM quests WHERE campaign_id = ? AND status = 'active' ORDER BY id",
                          (campaign_id,)) as cur:
        rows = await cur.fetchall()
    out = []
    for r in rows:
        try:
            out.append({"id": r["id"], "name": r["name"], "stages": json.loads(r["stages"] or "[]"), "current_stage": r["current_stage"]})
        except (TypeError, ValueError):
            continue
    return out


def _first(v) -> str:
    return str((v[0] if isinstance(v, list) and v else v) or "")


def _satisfying_context(stage) -> TurnContext:
    """A turn that satisfies the beat's own trigger (location, who was talked to and about what, an item held, the chapter), so
    the story's normal advance logic completes it and fires everything a played beat fires."""
    aw = _stage_field(stage, "advance_when", {}) or {}
    if not isinstance(aw, dict):
        return TurnContext()
    wanted = aw.get("has_item")
    return TurnContext(
        location_id=_first(aw.get("location")), talked_to=_first(aw.get("talked_to")), topic=_first(aw.get("topic")),
        items_held=[str(x) for x in (wanted if isinstance(wanted, list) else [wanted]) if x], chapter=_first(aw.get("chapter")))


def _location_of(stage) -> str:
    aw = _stage_field(stage, "advance_when", {}) or {}
    loc = aw.get("location") if isinstance(aw, dict) else ""
    return (loc[0] if isinstance(loc, list) and loc else loc) or ""


async def _relocate(db, campaign_id: int, character_id: int, dest_id: str) -> None:
    await db.execute("UPDATE player_characters SET current_location = ? WHERE id = ?", (dest_id, character_id))
    await db.execute("UPDATE locations SET is_visited = 1 WHERE campaign_id = ? AND location_id = ?", (campaign_id, dest_id))
    try:
        from app.world.chapters import get_campaign_chapters, get_current_chapter_index, sync_npc_locations_for_chapter
        from app.world.world_engine import place_scene_npcs_for_location, relocate_traveling_npcs
        chs = await get_campaign_chapters(db, campaign_id)
        if chs:
            await sync_npc_locations_for_chapter(db, campaign_id, chs, await get_current_chapter_index(db, campaign_id))
        await relocate_traveling_npcs(db, campaign_id, dest_id)
        await place_scene_npcs_for_location(db, campaign_id, dest_id)
    except Exception as exc:
        logger.warning("dev jump NPC sync error: %s", exc)
    try:
        from app.agents.narrator import clear_history_for_character
        clear_history_for_character(character_id)
    except Exception:
        pass


async def _resolve_campaign(db, campaign_id: int | None, name: str | None) -> int:
    """The campaign to act on. A saved link carries the id AND the name: if that id is gone or is another game, the newest
    campaign with that name is used, so a bookmark still works after a new game is started."""
    if campaign_id is not None:
        async with db.execute("SELECT id, name FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
            row = await cur.fetchone()
        if row and (not name or row["name"] == name):
            return row["id"]
    if name:
        async with db.execute("SELECT id FROM campaigns WHERE name = ? ORDER BY id DESC LIMIT 1", (name,)) as cur:
            row = await cur.fetchone()
        if row:
            return row["id"]
    async with db.execute("SELECT id FROM campaigns ORDER BY id DESC LIMIT 1") as cur:
        row = await cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="No campaign")
    return row["id"]


@router.get("/jump-link")
async def jump_link(request: Request, campaign_id: int):
    """The link that returns to the scene the player is at right now (the 📍 button copies it)."""
    async with get_db() as db:
        async with db.execute("SELECT name FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
            c = await cur.fetchone()
        if not c:
            raise HTTPException(status_code=404, detail="No such campaign")
        beats = ordered_beats(await _active_quests(db, campaign_id))
        from app.world.chapters import get_campaign_chapters, get_current_chapter_index
        chs = await get_campaign_chapters(db, campaign_id)
        chapter = chs[await get_current_chapter_index(db, campaign_id)] if chs else ""
    if not beats:
        raise HTTPException(status_code=409, detail="The story has no scene left to link to")
    q, i, st = beats[0]
    base = str(request.base_url).rstrip("/")
    url = (f"{base}/api/dev/jump?campaign_id={campaign_id}&name={quote(c['name'])}&quest={quote(str(q['name']))}&stage={i}")
    label = f"{c['name']}" + (f" - {chapter}" if chapter else "") + f" - {str(_stage_field(st, 'description', '') or '')[:80]}"
    return JSONResponse({"url": url, "label": label})


@router.get("/jump", response_class=HTMLResponse)
async def jump(request: Request, campaign_id: int | None = None, beat: int | None = None, chapter: str | None = None,
               character_id: int | None = None, quest: str | None = None, stage: int | None = None, name: str | None = None):
    if (request.client.host if request.client else "") not in _LOCAL:
        raise HTTPException(status_code=403, detail="The scene jump only works from the machine the game runs on.")
    async with get_db() as db:
        campaign_id = await _resolve_campaign(db, campaign_id, name)
        quests = await _active_quests(db, campaign_id)
        beats = ordered_beats(quests)
        from app.world.chapters import get_campaign_chapters, get_current_chapter_index, get_chapter_starting_locations
        chapters = await get_campaign_chapters(db, campaign_id)

        if beat is None and chapter is None and quest is None:
            rows = "".join(
                f'<tr><td><a href="?campaign_id={campaign_id}&beat={n}">{n}</a></td><td>{html.escape(str(q["name"]))}</td>'
                f'<td>{html.escape(str(_stage_field(st, "description", "") or "")[:140])}</td>'
                f'<td>{html.escape(str(_stage_field(st, "chapter", "") or ""))}</td></tr>'
                for n, (q, _i, st) in enumerate(beats, 1))
            chap = "".join(f'<li><a href="?campaign_id={campaign_id}&chapter={html.escape(c)}">{html.escape(c)}</a></li>' for c in chapters)
            return HTMLResponse(f"<h2>Jump to a scene (campaign {campaign_id})</h2><p>Skipped scenes do not hand out their items "
                                f"or clues.</p><h3>Chapters</h3><ul>{chap}</ul><h3>Beats</h3>"
                                f"<table border=1 cellpadding=4><tr><th>#</th><th>Quest</th><th>Beat</th><th>Chapter after</th></tr>{rows}</table>")

        if character_id is None:
            async with db.execute("SELECT id FROM player_characters WHERE campaign_id = ? ORDER BY id LIMIT 1", (campaign_id,)) as cur:
                crow = await cur.fetchone()
            if not crow:
                raise HTTPException(status_code=404, detail="No character in that campaign")
            character_id = crow["id"]

        target = (quest, stage) if quest is not None and stage is not None else None
        if target:
            if not any(q["name"] == quest and i == stage for q, i, _st in beats):
                return HTMLResponse(f"<h2>Already past it</h2><p>That scene is already done (or does not exist) in this game. "
                                    f"<a href='?campaign_id={campaign_id}'>See the list</a></p>")
            steps, want_idx = MAX_STEPS, None
        elif beat is not None:
            if not 1 <= beat <= len(beats):
                raise HTTPException(status_code=400, detail=f"beat must be 1..{len(beats)}")
            steps = beat - 1
            want_idx = None
        else:
            if chapter not in chapters:
                raise HTTPException(status_code=400, detail=f"unknown chapter; one of {chapters}")
            steps, want_idx = MAX_STEPS, chapters.index(chapter)

        done, dest = 0, ""
        for _ in range(min(steps, MAX_STEPS)):
            if want_idx is not None and await get_current_chapter_index(db, campaign_id) >= want_idx:
                break
            if target:
                head = ordered_beats(await _active_quests(db, campaign_id))
                if head and head[0][0]["name"] == target[0] and head[0][1] == target[1]:
                    break
            quests_now = await _active_quests(db, campaign_id)
            current = ordered_beats(quests_now)
            if not current:
                break
            moved = await advance_story(db, campaign_id, _satisfying_context(current[0][2]), force=True)
            if not moved:
                break
            done += 1
            dest = moved[0].get("relocate_to") or dest
        # a scene a chapter break held back is released: we are going there now
        await db.execute("DELETE FROM world_state WHERE campaign_id = ? AND key LIKE 'scene_held_%'", (campaign_id,))
        quests = await _active_quests(db, campaign_id)
        now = ordered_beats(quests)
        if want_idx is not None:
            dest = (await get_chapter_starting_locations(db, campaign_id)).get(chapters[want_idx], dest)
        elif now:
            dest = _location_of(now[0][2]) or dest
        if dest:
            await _relocate(db, campaign_id, character_id, dest)
        await db.commit()
        goal = str(_stage_field(now[0][2], "description", "") or "") if now else "(the story is finished)"
    return HTMLResponse(f"<h2>Jumped</h2><p>{done} scene(s) completed. Now at <b>{html.escape(dest or 'the same place')}</b>.</p>"
                        f"<p>Current goal: {html.escape(goal)}</p><p>Reload the game page. Items and clues from the skipped "
                        f"scenes were not given.</p><p><a href='/'>Back to the game</a> | <a href='?campaign_id={campaign_id}'>List</a></p>")
