"""World/exploration API — locations, navigation, world state, quest stages."""

from __future__ import annotations
import json
import logging
from typing import Any

import aiosqlite
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.world import party
from app.campaign_loader.loader import _TRADING_POST_LOCATION_ID
from app.core.vendors import is_vendor
from app.db.database import get_db
from app.db.repositories.character import CharacterRepository
from app.db.repositories.world import LocationRepository, WorldStateRepository
from app.models.world import LocationCreate, LocationUpdate
from app.world.world_engine import arrival_context_quotes, arrival_message

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/world", tags=["world"])


# ── Locations ─────────────────────────────────────────────────────────────────

@router.get("/{campaign_id}/story-progress")
async def get_story_progress(campaign_id: int):
    """Story-mode beat progress, for the player-facing progress badge.

    `total` is 0 for anything that isn't a story-mode campaign, and the
    frontend hides the badge entirely in that case -- same contract as the
    chapter badge above, which returns chapter=None for the same reason.
    """
    from app.db.repositories.character import QuestRepository
    from app.world.story_progress import (
        campaign_is_story_mode, story_progress_counts,
    )

    async with get_db() as db:
        if not await campaign_is_story_mode(db, campaign_id):
            return {"done": 0, "total": 0, "story_mode": False}
        # discovered_only=False on purpose: the default hides quests the
        # party hasn't learned about yet, which would make the DENOMINATOR
        # grow during play. "3/12" jumping to "3/38" reads as losing ground.
        # A stable total is the whole point of a progress indicator, and the
        # number alone gives nothing away about what the remaining beats are.
        quests = await QuestRepository(db).list_for_campaign(
            campaign_id, discovered_only=False
        )
    done, total = story_progress_counts(quests)
    return {"done": done, "total": total, "story_mode": True}


@router.get("/{campaign_id}/current-objective")
async def get_current_objective(campaign_id: int, request: Request):
    """The current single story beat, structured for a clickable "why"
    popup (see app/world/story_progress.py's current_objective_detail) --
    the same beat app/agents/narrator.py's automatic arrival/narration
    grounding surfaces every turn, plus the owning quest's own
    description. A stage's `dm_notes` is deliberately NOT included here
    (see current_objective_detail's own docstring) -- checked live and
    it's often just a restatement of the stage description, not real
    motivation, and in general it's the hidden solution text the party is
    meant to discover through play, not read off a popup. The campaign's
    static top-level description was tried here too (a "bigger picture"
    section) and dropped -- the same fixed paragraph on every objective
    wasn't a real answer to "why"; POST .../objective-question's grounded
    Q&A replaced it.

    Returns objective=None for a module-mode campaign or a story with no
    beat currently active, same contract as the chapter/story-progress
    endpoints above; the frontend hides the badge then."""
    from app.db.repositories.character import QuestRepository
    from app.world.story_progress import _stage_field, current_beat, current_objective_detail
    from app.world.story_unstick import unstick_story

    await unstick_story(campaign_id, getattr(request.app.state, "event_bus", None))   # a satisfied step never leaves the player stuck
    async with get_db() as db:
        quests = await QuestRepository(db).list_for_campaign(
            campaign_id, discovered_only=False
        )
    detail = current_objective_detail(quests)
    if not detail:
        return {"objective": None}
    # Is a scene-jumping conversation being held for the player's own
    # "Continue to the next scene" control? (advance_story sets scene_held_<qid>
    # when it declines to auto-advance a talked_to beat that would
    # teleport them -- see that function and POST .../advance-scene.)
    async with get_db() as db:
        async with db.execute(
            "SELECT value FROM world_state WHERE campaign_id = ? AND key LIKE 'scene_held_%' LIMIT 1",
            (campaign_id,),
        ) as cur:
            row = await cur.fetchone()
    # Where the area map puts its star: the room of the step, or of the person it asks you to talk to.
    detail["map_target"] = detail.get("target_location")
    if not detail["map_target"]:
        beat = current_beat([{"stages": q.stages, "current_stage": q.current_stage} for q in quests if q.status == "active"])
        when = (_stage_field(beat[2], "advance_when", {}) or {}) if beat else {}
        detail["map_target"] = when.get("at")
        if not detail["map_target"] and when.get("talked_to"):
            async with get_db() as db:
                async with db.execute("SELECT location FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                                      (campaign_id, when["talked_to"])) as cur:
                    who = await cur.fetchone()
            detail["map_target"] = who["location"] if who else None
    detail["scene_ready"] = row is not None
    detail["scene_held_to"] = None
    if row is not None:
        try:
            detail["scene_held_to"] = (json.loads(row[0]) or {}).get("loc")
        except (ValueError, TypeError):
            pass
    return detail


class ObjectiveQuestionRequest(BaseModel):
    character_id: int
    question: str


def _target_location_context(loc: dict[str, Any] | None, npcs_there: list) -> str:
    """Format the objective's destination location for the Q&A prompt --
    its description/dm_notes, plus a line per NPC actually stationed
    there. Confirmed live: this is where the real answer to "who is the
    lone male?" lived (the cabin location's own dm_notes: "the meeting
    place for the protagonist and a lone male contact... Moscow is taking
    a risk activating the protagonist") -- campaign/quest/stage text alone
    never mentioned it. A stage's own dm_notes stays excluded (see
    current_objective_detail's docstring) but a LOCATION's dm_notes is
    fed to the main narrator every turn already (see narrator_user_turn's
    dm_notes param) -- feeding it to this LLM call, never displaying it
    raw, is the same trust level, not a new one.

    An NPC's `secrets` are deliberately never included -- those exist
    specifically to stay hidden from the player until earned in play."""
    if not loc:
        return "(not yet revealed)"
    lines = [f"{loc['name']}: {loc['description'] or '(no description yet)'}"]
    dm_notes = (loc.get("state") or {}).get("dm_notes")
    if dm_notes:
        lines.append(f"Notes: {dm_notes}")
    if npcs_there:
        lines.append("People there:")
        for npc in npcs_there:
            bits = [npc.name]
            if npc.npc_class:
                bits.append(f"({npc.npc_class})")
            label = " ".join(bits)
            extra = []
            traits = (npc.personality or {}).get("traits", "").strip()
            if traits and traits.lower() not in ("unknown.", "unknown"):
                extra.append(traits)
            if npc.history:
                extra.append(npc.history)
            if npc.goals and [g.strip(".") for g in npc.goals] != ["Unknown"]:
                extra.append("Goals: " + "; ".join(npc.goals))
            if extra:
                label += " -- " + " ".join(extra)
            lines.append(f"- {label}")
    return "\n".join(lines)


@router.post("/{campaign_id}/objective-question")
async def ask_objective_question(campaign_id: int, body: ObjectiveQuestionRequest, request: Request):
    """Answer a player's out-of-character question about their current
    situation -- the Objective popup's "Ask a question" box. Reported live:
    the popup's static campaign-description "bigger picture" wasn't
    enough -- a player wants to ask something SPECIFIC ("who is the lone
    male?", "why does Reed need Owen?") rather than read the same fixed
    paragraph every time.

    First pass at this endpoint only grounded the answer in campaign/
    quest/objective text and recent events -- confirmed live, that gave a
    correct-but-useless "not established" for "who is the lone male?"
    even though the objective's own destination location (see
    current_objective_detail's target_location) had real, relevant
    dm_notes content the prompt never saw. Now included via
    _target_location_context above.

    NOT a narration turn: a single, non-streamed LLM call
    (prompts/objective_question.txt) grounded only in facts already on
    file, with an explicit instruction to say "not established" rather
    than invent an answer the source material doesn't support -- same
    GROUNDING discipline as everywhere else in this app. No chat history,
    no tool calls, nothing narrated to other players -- this is a
    private, out-of-character aside."""
    from app.db.repositories.campaign import CampaignRepository, SessionRepository
    from app.db.repositories.character import QuestRepository, NPCRepository
    from app.db.repositories.world import LocationRepository
    from app.world.story_progress import current_objective_detail
    from app.llm.prompt_loader import load_prompt

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty")

    async with get_db() as db:
        campaign = await CampaignRepository(db).get(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        quests = await QuestRepository(db).list_for_campaign(campaign_id, discovered_only=False)
        detail = current_objective_detail(quests) or {}
        session = await SessionRepository(db).get_active(campaign_id)
        recent_events = []
        if session:
            recent_events = await SessionRepository(db).get_recent_events(
                session.id, limit=10, character_id=body.character_id,
            )
        target_loc = None
        npcs_there: list = []
        target_location_id = detail.get("target_location")
        if target_location_id:
            target_loc = await LocationRepository(db).get(campaign_id, target_location_id)
            npcs_there = await NPCRepository(db).list_at_location(campaign_id, target_location_id)

    events_str = (
        "\n".join(f"- {e['event_type'].upper()}: {e['description']}" for e in recent_events)
        or "(none yet)"
    )
    prompt = load_prompt("objective_question.txt").format(
        campaign_name=campaign.name,
        campaign_description=campaign.description or "(none given)",
        quest_name=detail.get("quest_name") or "(none active)",
        quest_description=detail.get("quest_description") or "(none given)",
        objective=detail.get("objective") or "(nothing currently active)",
        target_location_context=_target_location_context(target_loc, npcs_there),
        recent_events=events_str,
        question=question,
    )
    llm = request.app.state.llm
    answer = await llm.chat([{"role": "user", "content": prompt}], temperature=0.2)
    return {"answer": answer.strip()}


@router.get("/{campaign_id}/locations")
async def list_locations(campaign_id: int, request: Request):
    from app.world.chapters import get_campaign_chapters, get_current_chapter_index, hide_locked_exits, walkable_view
    from app.world.story_unstick import unstick_story
    await unstick_story(campaign_id, getattr(request.app.state, "event_bus", None))     # a satisfied step never leaves an exit locked
    async with get_db() as db:
        locs = await LocationRepository(db).list_for_campaign(campaign_id)
        chapters = await get_campaign_chapters(db, campaign_id)
        idx = await get_current_chapter_index(db, campaign_id) if chapters else 0
        # Wherever a character is standing right now has been visited, however they got there
        # (a new game's starting room, a respawn) -- the exit list colours explored rooms differently.
        async with db.execute(
            "SELECT DISTINCT current_location FROM player_characters WHERE campaign_id = ?", (campaign_id,)
        ) as cur:
            here = {r["current_location"] for r in await cur.fetchall()}
        # Remember it: the starting room (the Salvage Dock) was never "moved into", so without this it
        # read as unexplored again the moment the party walked out of it.
        for loc_id in here:
            await db.execute(
                "UPDATE locations SET is_visited = 1 WHERE campaign_id = ? AND location_id = ? AND is_visited = 0",
                (campaign_id, loc_id))
        await db.commit()
    for l in locs:
        if l["location_id"] in here:
            l["is_visited"] = True
    async with get_db() as db:
        return await walkable_view(db, campaign_id, hide_locked_exits(locs, chapters, idx))


@router.get("/{campaign_id}/chapter")
async def get_chapter_status(campaign_id: int):
    """Story-mode chapter progress (app/world/chapters.py), for the
    player-facing chapter badge. `chapter` is None for a campaign that
    doesn't use chapters at all (every campaign before this feature
    existed) -- the frontend hides the badge entirely in that case rather
    than showing a misleading "Chapter 1 of 0"."""
    from app.world.chapters import get_campaign_chapters, get_current_chapter_index

    async with get_db() as db:
        chapters = await get_campaign_chapters(db, campaign_id)
        if not chapters:
            return {"chapter": None, "index": None, "total": 0}
        index = await get_current_chapter_index(db, campaign_id)
        index = min(index, len(chapters) - 1)  # defensive, in case of stale data
    return {"chapter": chapters[index], "index": index, "total": len(chapters)}


@router.get("/{campaign_id}/theme")
async def get_campaign_theme(campaign_id: int):
    """The page's colours and typeface for this campaign (app/world/themes.py). Always 200."""
    from app.agents.genre_classifier import get_campaign_genre
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name
    from app.world.themes import campaign_theme

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
        genre = await get_campaign_genre(db, campaign_id)
    return campaign_theme(template_name, genre, cfg.campaigns_path)


@router.get("/{campaign_id}/theme/options")
async def get_theme_options(campaign_id: int):
    """What the theme picker offers, and this campaign's current choice."""
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name
    from app.world.themes import FONTS, PRESETS, declared_theme

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    if not template_name:
        raise HTTPException(status_code=400, detail="This campaign has no campaign.yaml to record a theme in.")
    spec = declared_theme(template_name, cfg.campaigns_path)
    colors = spec.get("colors") if isinstance(spec.get("colors"), dict) else {}
    return {"looks": list(PRESETS), "fonts": list(FONTS),
            "current": {"base": spec.get("base") or "", "accent": colors.get("accent") or "",
                        "font": spec.get("font") or ""}}


@router.get("/{campaign_id}/theme/preview")
async def preview_campaign_theme(campaign_id: int, base: str = "", accent: str = "", font: str = ""):
    """The colours a choice in the picker would give. Changes nothing."""
    from app.agents.genre_classifier import get_campaign_genre
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name
    from app.world.themes import ThemeEditError, build_theme, declared_theme, picker_spec

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
        genre = await get_campaign_genre(db, campaign_id)
    old = declared_theme(template_name, cfg.campaigns_path) if template_name else {}
    try:
        return build_theme(picker_spec(old, base, accent, font), genre)
    except ThemeEditError as e:
        raise HTTPException(status_code=400, detail=str(e))


class ThemeSetBody(BaseModel):
    pin: str
    base: str = ""                 # "" = the genre's look
    accent: str = ""               # "" = the look's own; else "#rrggbb"
    font: str = ""                 # "" = the look's own


@router.post("/{campaign_id}/theme/set")
async def set_campaign_theme_choice(campaign_id: int, body: ThemeSetBody):
    """PIN-gated: record the picker's choice in this campaign's campaign.yaml, for every player."""
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name
    from app.world.themes import ThemeEditError, set_campaign_theme

    cfg = get_config()
    if body.pin != cfg.campaigns_pin:
        raise HTTPException(status_code=403, detail="Incorrect PIN.")
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    if not template_name:
        raise HTTPException(status_code=400, detail="This campaign has no campaign.yaml to record a theme in.")
    try:
        return await set_campaign_theme(template_name, body.base, body.accent, body.font,
                                        campaigns_path=cfg.campaigns_path)
    except ThemeEditError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{campaign_id}/scene-art/manifest")
async def get_scene_art_manifest(campaign_id: int):
    """The pre-generated location-background/NPC-portrait manifest (see
    SCENE_ART.md, tools/scene_art.py) for this campaign, or an empty one.

    The frontend asks again whenever it redraws who is in the room, because
    a campaign may swap a portrait as the story goes (app/world/portraits.py).
    Always 200, never 404: a campaign with no art pack at all is the
    ordinary case for nearly every campaign today, not an error, and the
    optional art panel must fail open (no art -> no panel) rather than
    the frontend having to special-case a 404."""
    from app.config import get_config
    from app.world.portraits import apply_portraits
    from app.world.scene_art import get_campaign_template_name, load_art_manifest

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
        return await apply_portraits(db, campaign_id, load_art_manifest(template_name, cfg.campaigns_path),
                                     template_name, cfg.campaigns_path)


@router.get("/{campaign_id}/arrival-message/{location_id}")
async def get_arrival_message(campaign_id: int, location_id: str, character_id: int = 0,
                              request: Request = None):
    """The room's authored `on_arrival` text, once per campaign ("" afterwards). The client asks whenever the player's room
    changes, so it shows however they got there: an exit button, a typed move, a story teleport."""
    async with get_db() as db:
        if character_id and await party.hero_if_follower(db, campaign_id, character_id):
            return {"message": ""}      # written to the protagonist, and shown once: it waits for them
        text = await arrival_message(db, campaign_id, location_id)
        await db.commit()
    if text and character_id:       # the others in the room hear it, and the narrator remembers they did
        from app.db.repositories.campaign import SessionRepository
        async with get_db() as db:
            async with db.execute("SELECT id FROM sessions WHERE campaign_id = ? AND is_active = 1",
                                  (campaign_id,)) as cur:
                session = await cur.fetchone()
            if session:
                await SessionRepository(db).log_event(session["id"], campaign_id, "narration", text, character_id)
        await party.share(getattr(request.app.state, "event_bus", None) if request else None,
                          campaign_id, character_id, text)
    return {"message": text}


@router.get("/{campaign_id}/scene-art/file/{art_path:path}")
async def get_scene_art_file(campaign_id: int, art_path: str):
    """Serves one file out of this campaign's own art/ folder, by the
    relative path the manifest above gives for it (e.g.
    "locations/harbor_office.png"). Deliberately NOT a blanket static
    mount of campaigns/ -- that tree also holds book-derived source text
    (_extracts/) this project never serves over HTTP. `art_path` is the
    one piece of untrusted input here (template_name always comes from
    our own DB row); resolve_art_file rejects anything that would escape
    the art/ directory."""
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name, resolve_art_file

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    file_path = resolve_art_file(template_name, cfg.campaigns_path, art_path)
    if file_path is None:
        raise HTTPException(status_code=404, detail="Art file not found")
    from fastapi.responses import FileResponse
    # no-cache = check with the server each time (FileResponse sends ETag/Last-Modified, so an unchanged picture is a
    # cheap 304): a redrawn portrait shows at once instead of the browser keeping yesterday's copy for a day
    return FileResponse(file_path, headers={"Cache-Control": "no-cache"})


@router.get("/{campaign_id}/music")
async def get_campaign_music(campaign_id: int):
    """This campaign's background-music plan from campaign.yaml (per-room
    tracks, default, combat, credit), or an empty one. Always 200; the music
    player is optional and fails open (see app/world/campaign_music.py)."""
    from app.config import get_config
    from app.world.campaign_music import load_music_config
    from app.world.scene_art import get_campaign_template_name

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    from app.world.campaign_music import list_music_files
    plan = dict(load_music_config(template_name, cfg.campaigns_path))
    plan["library"] = list_music_files(template_name, cfg.campaigns_path)   # every file the editor may offer
    return plan


class MusicSetBody(BaseModel):
    pin: str
    target: str                    # "location" | "default" | "combat"
    location_id: str | None = None
    file: str | None = None        # None clears the choice


@router.post("/{campaign_id}/music/set")
async def set_campaign_music_choice(campaign_id: int, body: MusicSetBody):
    """PIN-gated: record one track choice in this campaign's campaign.yaml (and the
    parts it is assembled from). Takes effect for every player on their next page
    load / campaign reload; see app/world/campaign_music.py."""
    from app.config import get_config
    from app.world.campaign_music import MusicEditError, set_campaign_music
    from app.world.scene_art import get_campaign_template_name

    cfg = get_config()
    if body.pin != cfg.campaigns_pin:
        raise HTTPException(status_code=403, detail="Incorrect PIN.")
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    if not template_name:
        raise HTTPException(status_code=400, detail="This campaign has no campaign.yaml to record music in.")
    try:
        return await set_campaign_music(template_name, body.target, body.location_id, body.file,
                                        campaigns_path=cfg.campaigns_path)
    except MusicEditError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{campaign_id}/music/file/{music_path:path}")
async def get_campaign_music_file(campaign_id: int, music_path: str):
    """One audio file, from campaigns/<name>/music/ or the shared static/music/
    library. Supports range requests so the browser can stream and loop it."""
    from app.config import get_config
    from app.world.campaign_music import resolve_music_file
    from app.world.scene_art import get_campaign_template_name

    cfg = get_config()
    async with get_db() as db:
        template_name = await get_campaign_template_name(db, campaign_id)
    file_path = resolve_music_file(template_name, cfg.campaigns_path, music_path)
    if file_path is None:
        raise HTTPException(status_code=404, detail="Music file not found")
    from fastapi.responses import FileResponse
    return FileResponse(file_path, headers={"Cache-Control": "public, max-age=86400"})


@router.get("/{campaign_id}/locations/{location_id}")
async def get_location(campaign_id: int, location_id: str):
    async with get_db() as db:
        loc = await LocationRepository(db).get(campaign_id, location_id)
    if not loc:
        raise HTTPException(status_code=404, detail="Location not found")
    return loc


@router.get("/{campaign_id}/locations/{location_id}/items")
async def list_location_items(campaign_id: int, location_id: str):
    """Items lying on the ground at this location -- dropped on death or
    dropped by a player -- available for anyone co-located to take."""
    from app.db.repositories.character import ItemRepository
    async with get_db() as db:
        return await ItemRepository(db).list_at_location(campaign_id, location_id)


async def _pending_encounter_combatants(db, campaign_id: int, location_id: str) -> list[dict]:
    """Synthetic "who's here" rows for the creatures of any unresolved
    on_enter encounter sitting at this location -- so a bare bestiary
    creature (which only becomes a real NPC row once combat starts) shows
    up in the room panel BEFORE the fight too, flagged hostile. Keeps the
    room list consistent with the combat tracker and with the "You face:"
    line. npc_participant antagonists already appear via the real-NPC path
    and are not duplicated here."""
    from app.world.bestiary import (
        get_campaign_bestiary, get_monster, resolve_creature_name,
    )
    cb = await get_campaign_bestiary(db, campaign_id)
    async with db.execute(
        "SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?",
        (campaign_id, location_id),
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return []
    try:
        state = json.loads(row["state"] or "{}")
    except (TypeError, ValueError):
        return []
    out: list[dict] = []
    for enc in state.get("encounters") or []:
        if enc.get("trigger", "on_enter") != "on_enter" or enc.get("resolved"):
            continue
        for c in enc.get("creatures") or []:
            ref = str(c.get("ref") or c.get("name") or "").strip()
            if not ref:
                continue
            mon = get_monster(ref, cb) or get_monster(resolve_creature_name(ref, cb) or "", cb)
            hp = int(mon.get("hp", 0)) if mon else 0
            cr = str(mon.get("cr", "")) if mon else str(c.get("cr", "") or "")
            for _ in range(int(c.get("count", 1) or 1)):
                out.append({
                    "id": None,
                    "name": c.get("name") or ref,
                    "race": "",
                    "npc_class": "",
                    "is_alive": True,
                    "hp": hp,
                    "max_hp": hp,
                    "challenge_rating": cr,
                    "has_shop_items": False,
                    "pending_combatant": True,
                })
    return out


@router.get("/{campaign_id}/attitudes")
async def npc_attitudes(campaign_id: int, character_id: int | None = None):
    """How each living NPC feels about the player's character, for the green-to-red indicator beside their name
    (app/world/attitude.py): {"attitudes": {npc id: {score -1..1, label, known, encounters}}}."""
    from app.world.attitude import attitudes_for_campaign
    async with get_db() as db:
        return {"attitudes": await attitudes_for_campaign(db, campaign_id, character_id)}


@router.get("/{campaign_id}/npcs/{npc_id}/mood-history")
async def npc_mood_history(campaign_id: int, npc_id: int, character_id: int):
    """What moved this NPC's mood from neutral to what it is now towards this character (app/world/attitude.py)."""
    from app.world.attitude import mood_history
    async with get_db() as db:
        async with db.execute("SELECT 1 FROM npcs WHERE id = ? AND campaign_id = ?", (npc_id, campaign_id)) as cur:
            if not await cur.fetchone():
                raise HTTPException(404, "No such NPC")
        return await mood_history(db, npc_id, character_id)


@router.post("/{campaign_id}/mood-check")
async def mood_check(campaign_id: int, body: dict, request: Request):
    """Run the model's mood check for the turns waiting since the last one (app/world/mood.py), then return the current
    attitudes. The page calls this only when the game is idle (no action in progress), so it never delays a reply.
    Quick no-op when nothing is waiting; a model failure changes nothing."""
    from app.world.attitude import attitudes_for_campaign
    from app.world.mood import check_pending
    character_id = body.get("character_id")
    if not isinstance(character_id, int):
        raise HTTPException(status_code=422, detail="character_id is required")
    llm = getattr(request.app.state, "llm", None)
    assessed = await check_pending(llm, campaign_id, character_id) if llm is not None else 0
    async with get_db() as db:
        return {"assessed": assessed, "attitudes": await attitudes_for_campaign(db, campaign_id, character_id)}


@router.get("/{campaign_id}/locations/{location_id}/npcs")
async def list_location_npcs(campaign_id: int, location_id: str, character_id: int = 0):
    """NPCs physically at this location, for the player-facing "who's here"
    panel -- includes dead ones (a body left behind is still visibly there,
    not merely absent) so the client can mark them accordingly, plus the
    creatures of any unresolved on_enter encounter here (flagged
    `pending_combatant`) so combatants show consistently before, during,
    and after a fight."""
    from app.db.repositories.character import NPCRepository, ItemRepository
    from app.world.bestiary import pending_hostile_participant_names
    async with get_db() as db:
        npc_repo = NPCRepository(db)
        item_repo = ItemRepository(db)
        npcs = await npc_repo.list_at_location(campaign_id, location_id)

        # A roster NPC who is the antagonist of an unresolved hostile
        # on_enter encounter here is shown hostile in the panel, exactly
        # like that encounter's anonymous creatures already are -- keeps
        # "In this room" consistent with the "You face:" line and the
        # Begin Encounter button (confirmed real: the Pockmarked Man, the
        # named leader of a tavern ambush, showed as a plain neutral NPC
        # while his two thugs showed HOSTILE).
        async with db.execute(
            "SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?",
            (campaign_id, location_id),
        ) as _cur:
            _row = await _cur.fetchone()
        try:
            _loc_state = json.loads(_row["state"] or "{}") if _row else {}
        except (TypeError, ValueError):
            _loc_state = {}
        hostile_participants = pending_hostile_participant_names(_loc_state)

        # Module-mode progressive name disclosure: the panel shows "an old
        # tinker" until the party learns the name (app/world/npc_identity).
        from app.world.npc_identity import resolve_display_names
        try:
            _display = await resolve_display_names(db, campaign_id, npcs)
        except Exception:
            _display = {}

        from app.world.settled_fights import settled_opponents
        _settled = await settled_opponents(db, campaign_id, location_id)

        result = []
        for n in npcs:
            # Trade shows only for a real vendor (app/core/vendors.py). Owning items is
            # not enough: every NPC the narrator touches is given a small kit of
            # everyday belongings, and a person's pockets are not a storefront.
            has_shop_items = bool(
                n.is_alive
                and is_vendor(n.npc_class)
                and await item_repo.list_for_owner("npc", n.id)
            )
            row = {
                "id": n.id,
                "name": _display.get(n.name, n.name),
                "race": n.race,
                "npc_class": n.npc_class,
                "is_alive": n.is_alive,
                "hp": n.hp,
                "max_hp": n.max_hp,
                "challenge_rating": n.challenge_rating,
                "has_shop_items": has_shop_items,
            }
            if n.is_alive and n.name.strip().lower() in hostile_participants:
                row["pending_combatant"] = True
            row["fight_settled"] = str(row.get("name", "")).lower() in _settled
            result.append(row)

        # Pending-encounter creatures not yet materialised as real NPC rows,
        # deduped by name against whatever IS already a real row (during
        # combat they exist for real, and win).
        have = {str(r["name"]).strip().lower() for r in result}
        for combatant in await _pending_encounter_combatants(db, campaign_id, location_id):
            if str(combatant["name"]).strip().lower() not in have:
                result.append(combatant)
        if character_id:        # a lone player does not see who has chosen not to be seen
            unseen = await party.unseen_names(db, campaign_id, character_id, location_id)
            result = [r for r in result if str(r["name"]).strip().lower() not in unseen]
    return result


@router.post("/{campaign_id}/locations")
async def create_location(campaign_id: int, data: LocationCreate):
    if data.campaign_id != campaign_id:
        raise HTTPException(status_code=422, detail="campaign_id mismatch")
    async with get_db() as db:
        try:
            return await LocationRepository(db).create(data)
        except aiosqlite.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail=f"A location with id '{data.location_id}' already exists in this campaign",
            )


@router.patch("/{campaign_id}/locations/{location_id}")
async def update_location(campaign_id: int, location_id: str, data: LocationUpdate):
    async with get_db() as db:
        loc = await LocationRepository(db).update(campaign_id, location_id, data)
    if not loc:
        raise HTTPException(status_code=404, detail="Location not found")
    return loc


@router.delete("/{campaign_id}/locations/{location_id}")
async def delete_location(campaign_id: int, location_id: str):
    async with get_db() as db:
        deleted = await LocationRepository(db).delete(campaign_id, location_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Location not found")
    return {"success": True}


# ── Navigation ────────────────────────────────────────────────────────────────

class MoveRequest(BaseModel):
    character_id: int
    direction: str  # "north", "south", etc. or a location_id


async def _pending_mandatory_encounter(engine, campaign_id: int, character_id: int) -> str:
    """Name of a triggered-but-unfought encounter blocking this character's
    exit, or "" if they are free to go.

    Reads the same pending_entry_<character> key the narrator surfaces from,
    so the thing that blocks movement is exactly the thing the player has
    just been told about -- they can never be held by something invisible.
    """
    if not engine:
        return ""
    import json as _json
    # Two signals, because neither alone covers the whole window:
    #
    #   pending_entry_<char>  exists from the moment of arrival until the
    #                         next narration turn reads and clears it.
    #   owed_encounter_<char> is written when that turn TELLS the player
    #                         about the ambush, and survives until combat
    #                         actually starts.
    #
    # Relying on pending_entry alone left an obvious hole: take any turn at
    # all -- "I look at the ceiling" -- and the key is cleared, the exit
    # opens, and the encounter has already been marked consumed so it never
    # comes back.
    try:
        raw = await engine.get_state(campaign_id, f"owed_encounter_{character_id}")
        if raw:
            owed = _json.loads(raw) or {}
            # Only holds them at the place the fight is. A stale flag can
            # never strand a character somewhere else entirely.
            char_loc = await _character_location(character_id)
            if not owed.get("location") or owed["location"] == char_loc:
                return str(owed.get("name") or "the encounter")
    except Exception as exc:
        logger.warning("Owed-encounter movement check failed: %s", exc)

    try:
        raw = await engine.get_state(campaign_id, f"pending_entry_{character_id}")
        if not raw:
            return ""
        enc = (_json.loads(raw) or {}).get("encounter") or {}
        if not enc or not enc.get("mandatory", True):
            return ""
        creatures = enc.get("creatures") or []
        names = [str(c.get("name") or c.get("ref") or "").strip() for c in creatures]
        names = [n for n in names if n]
        if enc.get("npc_participant"):
            names.insert(0, str(enc["npc_participant"]))
        return ", ".join(names) if names else "the encounter"
    except Exception as exc:
        logger.warning("Pending-encounter movement check failed: %s", exc)
        return ""


async def _unfought_room_encounter(engine, campaign_id: int, character_id: int) -> dict | None:
    """The mandatory on_enter encounter in the room the character stands in that has not been resolved, or None.

    The other checks only see a fight the player was TOLD about this turn; once any turn passed, or a fight was fled,
    nothing held the exit and the story step waiting on that fight was left behind. This looks at the room itself: a
    mandatory encounter that is not resolved holds the exit. `mandatory: false` opts out. It also puts the encounter
    back under the Begin Encounter button so the player is never held with no way to pay it."""
    if not engine:
        return None
    try:
        loc_id = await _character_location(character_id)
        async with get_db() as db:
            if loc_id in await party.fights_at(db, campaign_id):
                return None             # someone is already fighting it: a newcomer may join or leave
        loc = await engine.get_location(campaign_id, loc_id) if loc_id else None
        for enc in ((loc or {}).get("state") or {}).get("encounters") or []:
            if enc.get("resolved") or not enc.get("mandatory", True):
                continue
            if enc.get("trigger", "on_enter") != "on_enter":
                continue
            async with get_db() as db:
                if await party.foe_undecided(db, campaign_id, character_id, enc):
                    continue
            import json as _json
            await engine.set_state(campaign_id, f"last_encounter_{character_id}", _json.dumps(enc))
            await engine.set_state(campaign_id, f"pending_entry_{character_id}",
                                   _json.dumps({"encounter": enc, "mechanics": []}))
            return enc
    except Exception as exc:
        logger.warning("Room-encounter movement check failed: %s", exc)
    return None


async def _character_location(character_id: int) -> str:
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
    return getattr(char, "current_location", "") or ""


class AdvanceSceneRequest(BaseModel):
    character_id: int


async def _only_the_leader(campaign_id: int, character_id: int) -> None:
    async with get_db() as db:
        may, lead = await party.may_lead(db, campaign_id, character_id)
    if not may:
        raise HTTPException(status_code=409, detail=f"{lead} decides when the story moves on.")


@router.post("/{campaign_id}/advance-scene")
async def advance_scene(campaign_id: int, body: AdvanceSceneRequest, request: Request):
    """The player's "Continue to the next scene" control. When a chapter-jumping
    conversation finished, the beat / hint / chapter all advanced but the
    physical teleport + the "you find yourself at X" modal were held back
    (see advance_story's `defer_relocate` and world_state key
    `scene_held_<qid>`). This performs that held move now: relocate the
    character, sync NPCs, fire the `chapter_transition` event so the
    modal shows, and clear the flag. A no-op (advanced: false) if nothing
    is held.
    """
    await _only_the_leader(campaign_id, body.character_id)
    event_bus = getattr(request.app.state, "event_bus", None)
    before = await party.scene(campaign_id, body.character_id)
    result = await _release_held_scene(campaign_id, body.character_id, event_bus)
    await party.follow_scene(campaign_id, body.character_id, before, event_bus)
    return result


async def _release_held_scene(campaign_id: int, character_id: int, event_bus: Any, enter: bool = True) -> dict[str, Any]:
    """Make the held scene change happen. `enter=False` when the player has just walked into the room themselves and the
    move will process their arrival."""
    import json as _json
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
        if not char or char.campaign_id != campaign_id:
            raise HTTPException(status_code=404, detail="Character not found")

        async with db.execute(
            "SELECT key, value FROM world_state "
            "WHERE campaign_id = ? AND key LIKE 'scene_held_%' LIMIT 1",
            (campaign_id,),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return {"advanced": False}
        async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
                              (campaign_id, f"respawn_choice_pending_{character_id}")) as cur:
            _down = await cur.fetchone()
        if _down and _down["value"]:      # no moving on while knocked out; the scene stays held
            raise HTTPException(status_code=400, detail=f"{char.name} is down and needs to choose where to wake up first.")
        try:
            held = _json.loads(row["value"])
        except (TypeError, ValueError):
            held = {}
        dest_id = held.get("loc")
        chapter = held.get("chapter") or ""
        from_chapter_index = held.get("from_chapter_index")
        if not dest_id:
            await db.execute(
                "DELETE FROM world_state WHERE campaign_id = ? AND key = ?",
                (campaign_id, row["key"]),
            )
            await db.commit()
            return {"advanced": False}

        from app.db.repositories.campaign import SessionRepository
        from app.db.repositories.world import LocationRepository
        from app.world.world_engine import (
            place_scene_npcs_for_location, relocate_traveling_npcs,
        )

        location_changed = char.current_location != dest_id
        await db.execute(
            "UPDATE player_characters SET current_location = ? WHERE id = ?",
            (dest_id, character_id),
        )
        await db.execute(
            "UPDATE locations SET is_visited = 1 WHERE campaign_id = ? AND location_id = ?", (campaign_id, dest_id))
        try:
            from app.world.chapters import get_campaign_chapters, sync_npc_locations_for_chapter
            _chs = await get_campaign_chapters(db, campaign_id)
            if _chs and chapter in _chs:
                await sync_npc_locations_for_chapter(db, campaign_id, _chs, _chs.index(chapter))
            await relocate_traveling_npcs(db, campaign_id, dest_id)
            await place_scene_npcs_for_location(db, campaign_id, dest_id)
        except Exception as exc:
            logger.warning("advance-scene NPC sync error: %s", exc)
        # This is a location change like any other -- the raw chat history
        # (a stronger signal to the model than CURRENT LOCATION/RECENT
        # EVENTS) needs to drop the scene just left, same as ordinary
        # movement (app/world/world_engine.py) and the direct chapter-jump
        # path (app/world/chapters.py's apply_advance_steps) already do.
        # Without this, the "Continue to the next scene" button -- the deferred
        # half of a chapter-jumping conversation -- was the one relocation
        # path that left stale scene details in history for the model to
        # narrate into the new, unrelated location.
        try:
            from app.agents.narrator import clear_history_for_character
            clear_history_for_character(character_id)
        except Exception as exc:
            logger.warning("advance-scene history-clear error: %s", exc)
        await db.execute(
            "DELETE FROM world_state WHERE campaign_id = ? AND key = ?",
            (campaign_id, row["key"]),
        )
        # The chapter's reactions were held with the move (people who follow the player, queued events): now they run,
        # so nobody leaves the room before the player does.
        try:
            from app.world.chapters import fire_chapter_reactions
            await fire_chapter_reactions(db, campaign_id, held.get("reactions") or [])
        except Exception as exc:
            logger.warning("advance-scene held reactions error: %s", exc)
        await db.commit()

        # Arriving counts at once: a step that only asks to reach this room must not wait for the next typed turn.
        notices: list[str] = []
        if enter:
            try:
                from app.world.chapters import apply_advance_steps
                from app.world.story_progress import TurnContext, advance_story
                got = await advance_story(db, campaign_id, TurnContext(location_id=dest_id, chapter=chapter))
                if got:
                    await db.commit()
                    _active = await SessionRepository(db).get_active(campaign_id)
                    notices = await apply_advance_steps(db, campaign_id, character_id, got,
                                                        session_id=_active.id if _active else None, event_bus=event_bus)
            except Exception as exc:
                logger.warning("advance-scene story progression error: %s", exc)

        dest = await LocationRepository(db).get(campaign_id, dest_id)
        loc_name = dest["name"] if dest else dest_id
        # Same gap as the direct chapter-jump path had (see
        # app/world/chapters.py's apply_advance_steps): this relocate is a
        # raw DB write, so on_enter encounter detection needs staging here
        # too, or a location that's both a "Continue to the next scene" destination
        # AND has a mandatory on_enter encounter (e.g. the Asheville
        # substation sniper) never surfaces "Begin Encounter" -- a real,
        # confirmed softlock via this specific path (the direct-jump path
        # was fixed first; this deferred path was missed).
        if dest and enter:
            try:
                from app.world.world_engine import WorldEngine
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
                logger.warning("advance-scene location-entry processing error: %s", exc)
        session = await SessionRepository(db).get_active(campaign_id)
        try:
            await SessionRepository(db).log_event(
                session_id=session.id if session else None, campaign_id=campaign_id,
                character_id=character_id, event_type="chapter_advance",
                description=f"You travel on to {loc_name}.",
                location_id=dest_id,
            )
        except Exception as exc:
            logger.warning("advance-scene event log error: %s", exc)

    # Computed once and reused for both the broadcast (other connected
    # clients) and the HTTP response below (the acting client itself) --
    # see that response's own comment for why it can't rely on the
    # broadcast alone.
    chapters = None
    note = ""
    index = None
    total = None
    if chapter:
        try:
            from app.world.chapters import get_campaign_chapters, get_chapter_transitions, chapter_transition_note
            async with get_db() as _db:
                chapters = await get_campaign_chapters(_db, campaign_id)
                transitions = await get_chapter_transitions(_db, campaign_id) if chapters else {}
            note = chapter_transition_note(chapters or [], chapter, transitions, from_chapter_index)
            if chapters and chapter in chapters:
                index = chapters.index(chapter)
                total = len(chapters)
        except Exception:
            chapters = None

    if event_bus and chapter:
        try:
            await event_bus.publish(campaign_id, {
                "type": "chapter_transition",
                "chapter": chapter,
                "index": index,
                "total": total,
                "character_id": character_id,
                "location_name": loc_name,
                "location_changed": location_changed,
                "transition_note": note or None,
            })
        except Exception as exc:
            logger.warning("advance-scene event publish error: %s", exc)

    return {
        "advanced": True,
        "chapter": chapter,
        "relocated_to": dest_id,
        "location_changed": location_changed,
        "location_name": loc_name,
        "notices": notices,
        # The acting client's own modal is built from this response, not
        # the SSE broadcast above -- an event-bus hiccup or a subscription
        # gap used to mean "Continue to the next scene" silently relocated the
        # player with no recap narration ever shown, no error either.
        # Other connected clients still rely on the broadcast.
        "index": index,
        "total": total,
        "transition_note": note or None,
    }


@router.post("/{campaign_id}/move")
async def move_character(campaign_id: int, body: MoveRequest, request: Request):
    """Move a character to an adjacent location.

    In "party" movement mode, every other conscious character who was at the
    same location comes along automatically; in "individual" mode (default),
    only this character moves, and arriving where others already are is
    surfaced as a "party_reunited" event so the client can offer to switch
    modes. See WorldEngine.apply_party_movement_effects.
    """
    engine   = request.app.state.world_engine
    event_bus = getattr(request.app.state, "event_bus", None)

    # Capture state before move for the event payload
    async with get_db() as db:
        char = await CharacterRepository(db).get(body.character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    from_location_id = char.current_location
    char_name        = char.name
    scene_before = await party.scene(campaign_id, body.character_id)

    # Refuse to move a defeated character who still has a respawn choice
    # pending (chapter-start vs. campaign-start wake-up -- see
    # CombatManager._respawn_defeated_players). They stay at 0 HP/
    # unconscious until app/api/characters.py's respawn-choice endpoint
    # resolves it; letting movement through in the meantime would let them
    # walk around defeated with no consequence, the same bug this whole
    # mechanism exists to prevent.
    async with get_db() as db:
        async with db.execute(
            "SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
            (campaign_id, f"respawn_choice_pending_{body.character_id}"),
        ) as cur:
            _pending_row = await cur.fetchone()
    if _pending_row and _pending_row["value"]:
        raise HTTPException(
            status_code=400,
            detail=f"{char_name} is down and needs to choose where to wake up first.",
        )

    # Story-mode chapter lock: refuse to enter a location tagged with a
    # chapter beyond the campaign's current high-water mark. A no-op for
    # any campaign without a `chapters:` list, and for any location with
    # no `chapter` tag at all -- see app/world/chapters.py's
    # location_chapter_lock for the fail-open rules. Deliberately doesn't
    # name the future chapter's title in the message (avoids spoilers).
    #
    # EXCEPT leaving the universal trading post (app/campaign_loader/
    # loader.py's _inject_trading_post) -- every real player-created
    # campaign starts there (load_template always passes add_trading_post
    # =True) and its one connection ("onward") goes straight to the
    # template's own starting_location. That value is never persisted
    # anywhere retrievable at runtime (only read once, at creation time,
    # from the YAML), so there is no reliable way to separately exempt
    # "the real starting location" by id -- but there's no need to: the
    # trading post's own location_id IS namespaced and fixed, and stepping
    # out of it for the first time is definitionally the start of the
    # story, which can never be legitimately "not reached yet". Without
    # this, any campaign whose starting_location doesn't happen to carry
    # chapters[0] (or no tag at all) soft-locks EVERY new character at
    # the very first move -- confirmed real on a live campaign: current_
    # chapter_index defaults to 0, and the starting location's own
    # chapter tag doesn't have to be 0, so the immediate next step out of
    # the trading post was refused before the player could do anything at
    # all.
    dest_peek = await engine.peek_destination(campaign_id, body.character_id, body.direction)
    if dest_peek:
        if from_location_id != _TRADING_POST_LOCATION_ID:
            from app.world.chapters import pending_location_lock
            async with get_db() as db:
                locked_chapter = await pending_location_lock(
                    db, campaign_id, dest_peek.get("state", {})
                )
            if locked_chapter:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{char_name} has no reason to go there yet — "
                        "that part of the story hasn't happened for them."
                    ),
                )

        # Physical barrier: a portcullis / barred gate / stuck door on the
        # destination that has not been forced open, magicked, or unlocked
        # with the right item yet. The player must resolve it with an action
        # ("I force the portcullis") -- app/world/barrier.py.
        from app.world.barrier import blocking_barrier, refusal_message
        async with get_db() as db:
            barrier = await blocking_barrier(
                db, campaign_id, dest_peek, char, from_location=from_location_id)
        if barrier:
            raise HTTPException(status_code=400, detail=refusal_message(barrier, char_name))

    # Refuse to move a character out of an active combat encounter -- this
    # endpoint (and the frontend's exit buttons, which have no combat check
    # either) had no awareness of combat state at all, so a fight could be
    # left mid-round with its monsters simply abandoned wherever the player
    # walked off to, with no flee roll, no consequence, and no way back to
    # it (confirmed live 2026-07-21: a test character walked four locations
    # away from a fully active wraith/wolves fight this way). A real flee
    # attempt already exists and works (CombatManager.resolve_flee, wired
    # through the movement-lockdown path in app/agents/narrator.py) -- this
    # guard just stops the *other*, unguarded door out of the same fight.
    from app.db.repositories.combat import CombatRepository
    from app.db.repositories.campaign import SessionRepository
    async with get_db() as db:
        active_session = await SessionRepository(db).get_active(campaign_id)
        if active_session:
            encounter = await CombatRepository(db).get_active(active_session.id)
            if encounter and any(
                c.combatant_type == "player" and c.db_id == body.character_id
                for c in encounter.combatants
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"{char_name} is in active combat and cannot leave until it's resolved.",
                )

    # Refuse to walk away from an encounter that has been triggered but not
    # yet fought. The active-combat guard above only closes the door once a
    # fight has STARTED; an on-enter ambush sits staged under
    # pending_entry_<character> until the player presses Begin Encounter, and
    # nothing stopped them simply leaving instead. The encounter is not lost
    # (it is only marked consumed when combat actually starts -- PHASES.md
    # Phase 41), so this is not about losing content: it is that walking into
    # an ambush and strolling out unchallenged is not a thing that should be
    # possible.
    #
    # Fleeing is still available and still has a cost: begin the encounter and
    # use the real flee path (CombatManager.resolve_flee), which rolls for it.
    # `mandatory: false` on an encounter opts out, for anything that is meant
    # to be avoidable.
    pending_encounter = await _pending_mandatory_encounter(engine, campaign_id, body.character_id)
    if pending_encounter:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{char_name} cannot slip away from {pending_encounter}. Begin the encounter (fleeing is an option once it "
                "has started)."
            ),
        )

    room_enc = await _unfought_room_encounter(engine, campaign_id, body.character_id)
    if room_enc:
        _names = ", ".join(str(c.get("name") or c.get("ref") or "") for c in room_enc.get("creatures") or []
                           if c.get("name") or c.get("ref")) or str(room_enc.get("npc_participant") or "the encounter")
        raise HTTPException(
            status_code=400,
            detail=(f"{char_name} cannot leave: {_names} still stands between them and the way on. "
                    "Begin the encounter."),
        )

    new_loc = await engine.move_character(
        campaign_id=campaign_id,
        character_id=body.character_id,
        direction_or_location_id=body.direction,
    )
    if not new_loc:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot move '{body.direction}' from current location"
        )

    await engine.apply_party_movement_effects(
        campaign_id, body.character_id, char_name,
        from_location_id, new_loc, body.direction, event_bus,
    )

    # Advance any quest stage whose advance_when is satisfied by simply
    # arriving here. Confirmed live: a stage reading "You are in the right
    # place (Harrow) — act here" never advanced for a player who moved there
    # and used the deterministic "Look Again" button (describe-room -> in
    # app/agents/narrator.py, describe_current_scene() -- a separate,
    # lighter-weight path with no LLM call and no story-progression check
    # at all). advance_story was previously only reached from the main
    # narrator turn handler, which runs on a typed player action -- so a
    # location-only trigger silently required an unrelated extra action
    # after arriving, on top of the arrival the hint already said was
    # sufficient. Only location_id is known here (no player utterance to
    # read talked_to/topic from), so this catches location-only triggers;
    # talked_to/topic triggers still advance from the narrator turn handler
    # as before.
    story_notices: list[str] = []   # what a step completed by arriving has to say: the client shows it
    try:
        from app.world.story_progress import TurnContext, advance_story
        from app.world.chapters import (
            apply_advance_steps, get_campaign_chapters, get_current_chapter_index,
        )
        from app.db.repositories.campaign import SessionRepository
        async with get_db() as db:
            drives = (await party.may_lead(db, campaign_id, body.character_id))[0]
            _chs = await get_campaign_chapters(db, campaign_id)
            _ci = await get_current_chapter_index(db, campaign_id) if _chs else 0
            advanced = await advance_story(
                db, campaign_id, TurnContext(
                    location_id=new_loc.get("location_id", ""),
                    chapter=_chs[_ci] if 0 <= _ci < len(_chs) else "",
                ),
            ) if drives else []
            if advanced:
                await db.commit()
                # A location-triggered beat can itself complete a chapter
                # whose relocate_to is a DIFFERENT room (a scene jump).
                # apply_advance_steps handles the relocation + NPC sync +
                # the chapter_transition modal event -- and honours
                # `defer_relocate` (a quiet chapter-jump beat holds its
                # teleport for the Continue-the-story button), which this
                # path's old hand-rolled loop ignored, silently teleporting
                # the player with no modal (confirmed live: walked into
                # granada_gate, instantly on the plane, no transition).
                _sess = await SessionRepository(db).get_active(campaign_id)
                story_notices = await apply_advance_steps(
                    db, campaign_id, body.character_id, advanced,
                    session_id=_sess.id if _sess else None, event_bus=event_bus,
                )
    except Exception as exc:
        logger.warning("Story progression error on move (non-fatal): %s", exc)
    # If a chapter jump relocated the character, refresh new_loc so the
    # on-enter encounter processing that follows targets the right room.
    try:
        async with get_db() as db:
            _cur = await CharacterRepository(db).get(body.character_id)
        if _cur and _cur.current_location and _cur.current_location != new_loc.get("location_id"):
            _dest = await engine.get_location(campaign_id, _cur.current_location)
            if _dest:
                new_loc = _dest
    except Exception as exc:
        logger.warning("Post-advance location refresh error: %s", exc)

    # Walking to where a held scene change leads is the same as pressing Continue: what was waiting on it happens now.
    try:
        async with get_db() as db:
            async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key LIKE 'scene_held_%' LIMIT 1",
                                  (campaign_id,)) as cur:
                _held = await cur.fetchone()
        async with get_db() as db:
            leading = (await party.may_lead(db, campaign_id, body.character_id))[0]
        if leading and _held and (json.loads(_held["value"]) or {}).get("loc") == new_loc.get("location_id"):
            await _release_held_scene(campaign_id, body.character_id, event_bus, enter=False)
    except Exception as exc:
        logger.warning("Held-scene release on move failed: %s", exc)

    # Resolve on-enter encounters/traps for the mover and stash the result
    # for the narrator's next turn to surface (app/agents/narrator.py
    # already reads world_state key f"pending_entry_{character_id}" and
    # has for a while -- process_location_entry was fully implemented but
    # never actually called from anywhere in the real button-based move
    # flow, so every on_enter encounter and trap in every campaign was
    # silently inert; confirmed live via a report of the narrator
    # inventing an entirely made-up combat encounter (complete with fake
    # stat blocks) instead, since nothing real was ever there to narrate.
    try:
        entry_result = await engine.process_location_entry(
            campaign_id, body.character_id, new_loc, event_bus
        )
        await engine.set_state(
            campaign_id, f"pending_entry_{body.character_id}", json.dumps(entry_result)
        )
        # Keep last_encounter_ -- the stable key POST /combat/start-
        # location-encounter (the Begin Encounter button) reads -- in sync
        # with the room the character is now in: set it to this room's
        # mandatory encounter, or clear it if there is none. The narrator's
        # process_action sets it when it surfaces an encounter, but arrival
        # itself is silent (no narrator turn), so without this a player who
        # walks into an ambush -- or walks BACK into one after dying to it
        # and respawning -- sees "Begin Encounter" but the click 404s until
        # they take an unrelated turn first. Clearing on a clean room stops
        # a stale entry from starting the wrong fight in the wrong place.
        _enc = (entry_result or {}).get("encounter")
        await engine.set_state(
            campaign_id, f"last_encounter_{body.character_id}",
            json.dumps(_enc) if _enc and _enc.get("mandatory", True) else "",
        )
    except Exception as exc:
        logger.warning("Location-entry processing error: %s", exc)

    # Tell the client immediately whether a mandatory encounter just staged
    # here, reusing the exact same check the /move guard above enforces --
    # the same threat name it would report if they tried to leave. Without
    # this, the player's only way to learn about the ambush was to click
    # Look Around or type something first: arrival itself is deliberately
    # silent (moveCharacter's comment in app.js) to avoid spending an LLM
    # call describing a room they might walk straight through, but a staged
    # mandatory fight isn't optional the way an ordinary room description
    # is -- they can't safely stay ignorant of it, since the very next /move
    # attempt would already refuse to let them leave.
    try:
        new_loc["pending_encounter"] = await _pending_mandatory_encounter(
            engine, campaign_id, body.character_id
        )
    except Exception as exc:
        logger.warning("Pending-encounter surface check error: %s", exc)
        new_loc["pending_encounter"] = ""

    # Has this game already shown the room's full description? The client then skips the "click Look Around" nudge.
    try:
        from app.agents.narrator import _room_described_before
        new_loc["described"] = await _room_described_before(campaign_id, new_loc["location_id"])
    except Exception as exc:
        logger.warning("Room-described check error: %s", exc)
        new_loc["described"] = False

    new_loc["notices"] = story_notices
    for line in story_notices:
        await party.share(event_bus, campaign_id, body.character_id, str(line), everyone=True)

    # For a player embodying the story's own protagonist, surface one or two
    # verbatim source-material lines spoken in this room the first time they
    # arrive -- a scene-setting epigraph, shown once per room. Ordinary
    # (non-protagonist) characters don't get it; see world_engine.
    new_loc["context_quotes"] = []
    if char.protagonist_source_name:
        try:
            async with get_db() as db:
                new_loc["context_quotes"] = await arrival_context_quotes(
                    db, campaign_id, new_loc["location_id"]
                )
                await db.commit()
        except Exception as exc:
            logger.warning("Arrival context-quote error: %s", exc)

    # A new chapter or scene takes everyone.
    await party.follow_scene(campaign_id, body.character_id, scene_before, event_bus)

    return new_loc


# ── World state ───────────────────────────────────────────────────────────────

@router.get("/{campaign_id}/state")
async def list_world_state(campaign_id: int):
    async with get_db() as db:
        return await WorldStateRepository(db).list_for_campaign(campaign_id)


class WorldStateSetRequest(BaseModel):
    key: str
    value: str


@router.post("/{campaign_id}/state")
async def set_world_state(campaign_id: int, body: WorldStateSetRequest):
    async with get_db() as db:
        await WorldStateRepository(db).set(campaign_id, body.key, body.value)
    return {"campaign_id": campaign_id, "key": body.key, "value": body.value}


@router.delete("/{campaign_id}/state/{key}")
async def delete_world_state(campaign_id: int, key: str):
    async with get_db() as db:
        await WorldStateRepository(db).delete(campaign_id, key)
    return {"success": True}


# ── Quest stage progression ───────────────────────────────────────────────────

@router.post("/{campaign_id}/quests/{quest_id}/advance")
async def advance_quest_stage(
    campaign_id: int, quest_id: int,
    body: dict[str, Any] = {},
    request: Request = None,
):
    stage_index = body.get("stage_index", 0)
    engine = request.app.state.world_engine
    try:
        result = await engine.advance_quest_stage(quest_id, stage_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result
