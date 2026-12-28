"""API routes for campaigns and sessions."""

from __future__ import annotations
import json
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

from app.db.database import get_db
from app.db.repositories.campaign import CampaignRepository, SessionRepository
from app.db.repositories.character import NPCRepository, CharacterRepository
from app.db.repositories.memory import MemoryRepository, SessionSummaryRepository
from app.models.campaign import CampaignCreate, CampaignUpdate, Campaign, Session, SessionCreate
from app.campaign_loader.tour import create_tour_copy, delete_tour_copies, tour_template
from app.campaign_loader.loader import (
    list_templates, get_template_path, load_campaign_from_yaml, restart_campaign,
    find_existing_campaign_for_template, analyze_vehicle_scenes, analyze_sparse_locations,
)
from app.config import get_config
from app.core.advancement import level_from_npc_hp
from app.world.language_settings import get_campaign_language
from app.world.campaign_rules import get_campaign_rules
from app.core.currency import currency_labels
from app.agents.genre_classifier import get_campaign_genre

router = APIRouter(prefix="/api/campaigns", tags=["campaigns"])


async def _attach_currency_labels(db, campaign) -> None:
    """Fill Campaign.genre and Campaign.currency_labels from the campaign's
    (cached) genre -- fantasy keeps cp/sp/gp/pp, everything else relabels to
    decimal place values. Client uses genre to hide magic-only UI and the
    labels to label the coin display."""
    try:
        genre = await get_campaign_genre(db, campaign.id)
    except Exception:  # pragma: no cover - never block a campaign load over this
        genre = "fantasy"
    campaign.genre = genre or "fantasy"
    campaign.currency_labels = currency_labels(genre)

# Template names become filesystem path segments (campaigns/<name>/campaign.yaml)
# -- reject anything that isn't a plain slug before ever building a Path from
# one, to block path traversal (e.g. "../../etc").
_TEMPLATE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def _template_yaml_path(template_name: str) -> Path:
    if not _TEMPLATE_NAME_RE.match(template_name):
        raise HTTPException(status_code=422, detail="Invalid template name")
    cfg = get_config()
    return Path(cfg.campaigns_path) / template_name / "campaign.yaml"


@router.get("/{campaign_id}/language")
async def get_campaign_language_endpoint(campaign_id: int):
    """Cheap, no-LLM read of a campaign's configured language -- lets the
    frontend show an accurate "this will take a while, translation is on"
    message before hitting an endpoint that actually does the (potentially
    slow, local-model) translating, e.g. the Quests/Memory panels' first
    load. See app/world/language_settings.py."""
    async with get_db() as db:
        lang = await get_campaign_language(db, campaign_id)
    return {
        "input": lang.input,
        "output": lang.output,
        "debug_translation": lang.debug_translation,
        "translate_input": lang.translate_input,
        "translate_output": lang.translate_output,
    }


def _race_label(race: str) -> str:
    """'Water rat' -> 'Water Rat'; 'Field-mouse' stays as written."""
    return " ".join(w[:1].upper() + w[1:] for w in str(race or "").split())


async def _story_races(db, campaign_id: int, protagonist_name: str) -> tuple[list[str], str]:
    """(races, the protagonist's race) for a campaign made from a book: the races of the book's own characters, read
    from the campaign's template (the protagonist's record leaves the world once someone plays them). A top-level
    `races:` list in campaign.yaml says it outright. Falls back to the characters in the game."""
    npcs, listed = [], []
    try:
        from pathlib import Path
        import yaml
        from app.world.scene_art import get_campaign_template_name
        template = await get_campaign_template_name(db, campaign_id)
        if template:
            data = yaml.safe_load((Path(get_config().campaigns_path) / template / "campaign.yaml")
                                  .read_text(encoding="utf-8")) or {}
            npcs = [(n.get("name"), n.get("race")) for n in data.get("npcs") or [] if isinstance(n, dict)]
            listed = list(data.get("races") or [])
    except Exception:
        logger.warning("Campaign %s: story races unreadable from its template", campaign_id, exc_info=True)
    if not npcs:
        async with db.execute("SELECT name, race FROM npcs WHERE campaign_id = ? AND COALESCE(is_combat_temp, 0) = 0",
                              (campaign_id,)) as cur:
            npcs = [(r["name"], r["race"]) for r in await cur.fetchall()]
    own = next((_race_label(r) for n, r in npcs if n == protagonist_name and r), "")
    races = [_race_label(r) for r in (listed or [own, *(r for _, r in npcs)]) if r]
    return list(dict.fromkeys(races)), own


@router.get("/{campaign_id}/character-options")
async def get_character_options(campaign_id: int):
    """This campaign's genre plus the race/class lists character creation
    should offer for it (app/core/genre_catalog.py) -- keeps magic a
    fantasy-only feature end to end: a non-fantasy campaign never even
    shows a caster class as an option, rather than silently accepting one
    that then just doesn't work (see app/agents/spell_agent.py's own
    genre gate for the mechanical half of that guarantee). Cheap, no-LLM
    read -- genre is already resolved and cached at campaign-creation time
    (app/agents/genre_classifier.py).

    Each class entry is {"value": <real archetype, e.g. "Wizard">, "label":
    <what to show the player>} -- "value" is always the archetype name
    every mechanical lookup (is_caster, HIT_DICE, spell slots) keys off,
    and is what create_character's own class validation checks against.
    "label" prefers this campaign's own story-specific display name
    (tools/import_adventure.py's generate_story_character_classes,
    campaigns.settings["character_classes"]) when one was extracted for
    that archetype, falling back to the bare archetype name otherwise --
    e.g. a hand-authored campaign, or one imported before this feature
    existed, still works exactly as before with no special-casing needed
    by the caller."""
    from app.agents.genre_classifier import get_campaign_genre
    from app.core.genre_catalog import races_for_genre, classes_for_genre

    async with get_db() as db:
        genre = await get_campaign_genre(db, campaign_id)
        async with db.execute(
            "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()
    settings = json.loads(row["settings"] or "{}") if row else {}
    # A campaign made from a book (it names a protagonist) offers that book's races, starting on the protagonist's;
    # any other campaign keeps the genre's list.
    races, default_race = list(races_for_genre(genre)), ""
    if settings.get("protagonist_name"):
        async with get_db() as db:
            story_races, own = await _story_races(db, campaign_id, settings["protagonist_name"])
        if story_races:
            races, default_race = story_races, own
    display_names = {
        entry.get("archetype"): entry.get("name")
        for entry in settings.get("character_classes") or []
        if isinstance(entry, dict) and entry.get("archetype") and entry.get("name")
    }
    classes = [
        {"value": archetype, "label": display_names.get(archetype) or archetype}
        for archetype in classes_for_genre(genre)
    ]
    return {
        "genre": genre,
        "races": races,
        "default_race": default_race,
        "classes": classes,
        # The class the creation form starts on: the campaign's protagonist_class when it names one of the classes offered.
        "default_class": _protagonist_class_value(settings, classes),
    }


def _protagonist_class_value(settings: dict, classes: list[dict]) -> str:
    """The offered class (its archetype value) that `settings.protagonist_class` names, by archetype or display name; '' if none."""
    want = str(settings.get("protagonist_class") or "").strip().lower()
    if not want:
        return ""
    for c in classes:
        if want in (str(c.get("value", "")).lower(), str(c.get("label", "")).lower()):
            return c["value"]
    return ""


@router.get("/active", response_model=Campaign)
async def get_active_campaign():
    """Return the single currently active campaign, or 404 if none is set."""
    async with get_db() as db:
        campaign = await CampaignRepository(db).get_active()
    if not campaign:
        raise HTTPException(status_code=404, detail="No active campaign")
    async with get_db() as db:
        await _attach_currency_labels(db, campaign)
    return campaign


@router.post("/{campaign_id}/activate", response_model=Campaign)
async def activate_campaign(campaign_id: int, request: Request):
    """Set a campaign as the single active campaign and broadcast the change."""
    async with get_db() as db:
        campaign = await CampaignRepository(db).set_active(campaign_id)
        if campaign:
            await _attach_currency_labels(db, campaign)
    if not campaign:
        raise HTTPException(status_code=404, detail="Campaign not found")
    # Notify all connected clients via the event bus (channel 0 = global)
    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(0, {
            "type": "campaign_activated",
            "campaign_id": campaign.id,
            "campaign_name": campaign.name,
        })
    return campaign


@router.get("/tour")
async def tour_available():
    """Whether any campaign here ships a guided tour (campaigns/<name>/tour.json); the page shows its button only then."""
    found = tour_template(get_config().campaigns_path)
    return {"available": bool(found), "template": found[0] if found else ""}


@router.post("/tour")
async def start_tour_copy():
    """A fresh practice copy of the campaign that ships the tour, for the tour to play in. It is not made the active
    campaign, so nobody's own game changes; earlier practice copies are removed first."""
    cfg = get_config()
    found = tour_template(cfg.campaigns_path)
    if not found:
        raise HTTPException(status_code=404, detail="No campaign here has a tour")
    name, script = found
    await delete_tour_copies()
    campaign = await create_tour_copy(get_template_path(name, cfg.campaigns_path))
    async with get_db() as db:
        await _attach_currency_labels(db, campaign)
    return {"campaign": campaign, "steps": script["steps"]}


@router.get("/templates")
async def list_campaign_templates():
    """List available YAML campaign templates."""
    cfg = get_config()
    return list_templates(cfg.campaigns_path)


@router.get("/load-template/{template_name}/existing")
async def get_existing_campaign_for_template(template_name: str):
    """Whether loading this template would silently resume an in-progress
    campaign rather than starting a new one -- the frontend checks this
    before POSTing so it can ask the player to choose, instead of the
    reuse happening invisibly (see load_campaign_from_yaml's force_new)."""
    cfg = get_config()
    yaml_path = get_template_path(template_name, cfg.campaigns_path)
    if not yaml_path:
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    campaign = await find_existing_campaign_for_template(yaml_path)
    if not campaign:
        return {"exists": False}
    return {"exists": True, "campaign": campaign}


@router.get("/load-template/{template_name}/analyze-vehicles")
async def analyze_template_vehicle_scenes(template_name: str):
    """Read-only preview of what the "eliminate vehicle scenes" checkbox
    would do to this template -- app/campaign_loader/loader.py's
    analyze_vehicle_scenes, which never touches the DB or the template
    file on disk. The frontend calls this before the actual load so the
    player can review any vehicle location that has real content (an NPC,
    an encounter, a quest reference) and choose per-location whether to
    keep it or remove it outright, instead of the load silently deciding
    for them."""
    cfg = get_config()
    yaml_path = get_template_path(template_name, cfg.campaigns_path)
    if not yaml_path:
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    return await analyze_vehicle_scenes(yaml_path)


@router.get("/load-template/{template_name}/analyze-sparse-locations")
async def analyze_template_sparse_locations(template_name: str):
    """Read-only preview of what the "prune sparse locations" checkbox
    would do to this template -- app/campaign_loader/loader.py's
    analyze_sparse_locations, which never touches the DB or the template
    file on disk. Fully deterministic (no LLM call, unlike vehicle-scene
    detection): every location with zero interaction content -- no NPC,
    no encounter, no secrets/features/inventory, no notable quote, no
    quest reference, not a chapter start -- and exactly two neighbors
    (a clean pass-through, safe to bridge) lands in "auto_collapse".
    Anything skipped (the starting location, a dead end, or a junction)
    is left alone regardless of content, for the player to review."""
    cfg = get_config()
    yaml_path = get_template_path(template_name, cfg.campaigns_path)
    if not yaml_path:
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    return await analyze_sparse_locations(yaml_path)


@router.post("/load-template/{template_name}", response_model=Campaign)
async def load_template(template_name: str, body: dict = {}, request: Request = None):
    """Load a YAML campaign template and immediately activate it."""
    cfg = get_config()
    yaml_path = get_template_path(template_name, cfg.campaigns_path)
    if not yaml_path:
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    overwrite_name = body.get("name")
    # Chosen once here, at creation -- see app/world/language_settings.py
    # for the read side and why there is no update endpoint for these.
    input_language = str(body.get("input_language") or "en")
    output_language = str(body.get("output_language") or "en")
    debug_translation = bool(body.get("debug_translation", False))
    force_new = bool(body.get("force_new", False))
    narrator_check_ins = bool(body.get("narrator_check_ins", False))
    # See app/campaign_loader/loader.py's _collapse_vehicle_scenes:
    # vehicle_decisions only matters for a location the analyze-vehicles
    # preview flagged as needing one (has real content); anything else is
    # either auto-collapsed (nothing to lose) or left alone entirely (a
    # junction, or the starting location).
    eliminate_vehicle_scenes = bool(body.get("eliminate_vehicle_scenes", False))
    vehicle_decisions = body.get("vehicle_decisions") or {}
    # See app/campaign_loader/loader.py's _prune_sparse_locations -- fully
    # deterministic, so unlike vehicle scenes there's no decisions dict:
    # a location either has real content (always kept) or it doesn't
    # (always auto-collapsed if it's also a clean pass-through).
    prune_sparse_locations = bool(body.get("prune_sparse_locations", False))
    # The universal trading post (a genre-flavoured shop the campaign opens in, so a new character can buy gear
    # first) is on unless the person turns it off here. Not every story wants it: with it off the campaign opens
    # in the template's own starting location. Chosen once, at creation.
    want_trading_post = bool(body.get("trading_post", True))
    # Off = match the book: nothing invented, no stopping the book's events (app/world/improvisation.py). Chosen once.
    improvisation = bool(body.get("improvisation", True))
    # The slider (0 Match the book ... 4 Wild); absent for older clients, which send only the on/off above.
    improvisation_level = body.get("improvisation_level")
    improvisation_level = int(improvisation_level) if isinstance(improvisation_level, (int, float, str)) and str(improvisation_level).strip().lstrip("-").isdigit() else None
    try:
        campaign = await load_campaign_from_yaml(
            yaml_path, overwrite_name=overwrite_name,
            input_language=input_language, output_language=output_language,
            debug_translation=debug_translation, force_new=force_new,
            narrator_check_ins=narrator_check_ins,
            # The real player-facing entry point -- every template loaded
            # this way gets the universal trading post (see
            # app/campaign_loader/loader.py's _inject_trading_post and
            # load_campaign_from_yaml's own docstring for why this
            # defaults to False at the function level instead).
            add_trading_post=want_trading_post,
            eliminate_vehicle_scenes=eliminate_vehicle_scenes,
            vehicle_decisions=vehicle_decisions,
            prune_sparse_locations=prune_sparse_locations,
            improvisation=improvisation,
            improvisation_level=improvisation_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load template: {exc}")
    async with get_db() as db:
        campaign = await CampaignRepository(db).set_active(campaign.id)
        # Fill campaign.genre / currency_labels from the (now cached)
        # resolved genre -- without this the response carries the model
        # default ("fantasy"), and the client caches that as state.genre,
        # leaving the Spells tab shown on a modern/sci-fi/horror campaign
        # until the next full campaign fetch.
        await _attach_currency_labels(db, campaign)
    if request:
        event_bus = getattr(request.app.state, "event_bus", None)
        if event_bus:
            await event_bus.publish(0, {
                "type": "campaign_activated",
                "campaign_id": campaign.id,
                "campaign_name": campaign.name,
            })
    return campaign


@router.get("/templates/{template_name}/raw")
async def get_template_raw(template_name: str):
    """Raw campaign.yaml text for the template editor -- editing happens as
    plain text (not round-tripped through a parser) so the file's comments
    and formatting survive a save. Also returns the folder it lives in and
    the file's own last-modified time, so the editor can show the player
    exactly which file on disk they're changing and how stale it might be
    -- useful once several similarly-named templates exist side by side."""
    path = _template_yaml_path(template_name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    stat = path.stat()
    return {
        "yaml": path.read_text(encoding="utf-8"),
        "folder": str(path.parent),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


@router.put("/templates/{template_name}/raw")
async def put_template_raw(template_name: str, body: dict[str, str]):
    """Save raw campaign.yaml text, creating the template if it doesn't
    exist yet. Validates the YAML parses before writing anything, and backs
    up the previous version to campaign.yaml.bak (one generation, not
    versioned history) so a bad edit is still recoverable."""
    text = body.get("yaml", "")
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid YAML: {exc}")
    path = _template_yaml_path(template_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copyfile(path, path.with_suffix(".yaml.bak"))
    path.write_text(text, encoding="utf-8")
    return {"success": True}


@router.delete("/templates/{template_name}")
async def delete_template(template_name: str):
    """Permanently delete a campaign template's directory from disk (the
    campaign.yaml, its .bak if any, and any import extracts alongside it)
    -- AND every DB campaign still running from it (settings.template_name
    -- see app/campaign_loader/loader.py), since deleting the template
    itself is the deliberate "this is gone for good" action: nothing
    should be left pointing at a template that no longer exists. This is
    the ONLY delete path that touches the filesystem. Deleting a single
    campaign (DELETE /{campaign_id} below) never does -- it only removes
    that one DB row, leaving the template (and any other campaign still
    using it) completely alone."""
    path = _template_yaml_path(template_name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    async with get_db() as db:
        async with db.execute("SELECT id, settings FROM campaigns") as cur:
            rows = await cur.fetchall()
        for row in rows:
            try:
                if json.loads(row["settings"] or "{}").get("template_name") == template_name:
                    await CampaignRepository(db).delete(row["id"])
            except json.JSONDecodeError:
                continue
    shutil.rmtree(path.parent)
    return {"success": True}


@router.post("/", response_model=Campaign)
async def create_campaign(data: CampaignCreate, request: Request):
    async with get_db() as db:
        repo = CampaignRepository(db)
        campaign = await repo.create(data)
        campaign = await repo.set_active(campaign.id)
    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(0, {
            "type": "campaign_activated",
            "campaign_id": campaign.id,
            "campaign_name": campaign.name,
        })
    return campaign


@router.get("/", response_model=list[Campaign])
async def list_campaigns():
    async with get_db() as db:
        repo = CampaignRepository(db)
        return await repo.list_all()


@router.get("/{campaign_id}", response_model=Campaign)
async def get_campaign(campaign_id: int):
    async with get_db() as db:
        repo = CampaignRepository(db)
        campaign = await repo.get(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        campaign.campaign_rules = await get_campaign_rules(db, campaign_id)
        await _attach_currency_labels(db, campaign)
    return campaign


async def _spared_fights(db, campaign_id: int, record: list[dict], alive: set[str]) -> set[str]:
    """Ids of the fights that were fought and won with the named opponent left alive (not talked through)."""
    from app.db.repositories.world import WorldStateRepository

    talked = {r.get("id") for r in record}
    async with db.execute("SELECT state FROM locations WHERE campaign_id = ?", (campaign_id,)) as cur:
        rows = await cur.fetchall()
    out = set()
    for row in rows:
        state = json.loads(row["state"] or "{}")
        for enc in state.get("encounters") or []:
            if (enc.get("resolved") and enc.get("id") not in talked
                    and str(enc.get("npc_participant") or "").lower() in alive):
                out.add(enc.get("id"))
    return out


@router.get("/{campaign_id}/ending")
async def get_ending(campaign_id: int):
    """The wrap-up screen. `complete` once every step of a story is settled; the finale is only sent then, so it cannot
    be read ahead."""
    from app.core.update_check import REPO_URL
    from app.db.repositories.character import QuestRepository
    from app.world.ending import load_ending
    from app.world.story_progress import campaign_is_story_mode, story_progress_counts

    async with get_db() as db:
        campaign = await CampaignRepository(db).get(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        done = total = 0
        if await campaign_is_story_mode(db, campaign_id):
            done, total = story_progress_counts(
                await QuestRepository(db).list_for_campaign(campaign_id, discovered_only=False))
        if not total or done < total:
            return {"complete": False}
        from app.world.settled_fights import settled
        record = await settled(db, campaign_id)
        async with db.execute("SELECT name FROM npcs WHERE campaign_id = ? AND is_alive = 1", (campaign_id,)) as cur:
            alive = {str(r["name"]).lower() for r in await cur.fetchall()}
        async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
            row = await cur.fetchone()
        spared = await _spared_fights(db, campaign_id, record, alive)
    settings = json.loads((row["settings"] if row else None) or "{}")
    # A build that turns the update check off has its own stories: do not send its player to the public page.
    return {"complete": True, "repo_url": REPO_URL if get_config().check_for_updates else "",
            **load_ending(settings.get("template_name"), get_config().campaigns_path, record, spared)}


@router.get("/{campaign_id}/book-info")
async def get_book_info(campaign_id: int):
    """Real-world book title/author/foreword for a story-mode campaign's
    player-facing title/info page (see story_chunk_extract.txt's
    BOOK_INFO block, app/campaign_loader/loader.py's settings.author/
    foreword). author/foreword are None for a campaign that never
    captured them -- every campaign before this existed, module-mode
    campaigns, and any story import whose source had no stated author or
    no foreword at all (most books don't). The frontend hides the title
    page entirely when both are None."""
    async with get_db() as db:
        campaign = await CampaignRepository(db).get(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        async with db.execute(
            "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()
    settings = json.loads(row["settings"] or "{}") if row else {}
    from app.world.book_about import load_about_extras
    extras = load_about_extras(settings.get("template_name"), get_config().campaigns_path)
    return {
        "title": campaign.name,
        "author": settings.get("author"),
        "foreword": settings.get("foreword"),
        "description": campaign.description or "",
        "author_url": extras["author_url"],      # campaign.yaml `author_url`
        "author_url_label": extras["author_url_label"],   # campaign.yaml `author_url_label`: the link's own words
        "music_credit": extras["music_credit"],
        "music_credits": extras["music_credits"],   # campaign.yaml `music.credits`, links already checked
        "cover_title": extras["cover_title"],       # campaign.yaml `cover_title` / `cover_author`: the cover lettering
        "cover_author": extras["cover_author"],
        "dedication": extras["dedication"],         # campaign.yaml `dedication`: the last lines of the page
    }


@router.patch("/{campaign_id}", response_model=Campaign)
async def update_campaign(campaign_id: int, data: CampaignUpdate):
    async with get_db() as db:
        campaign = await CampaignRepository(db).update(campaign_id, data)
    if not campaign:
        raise HTTPException(status_code=404, detail="Campaign not found")
    return campaign


@router.delete("/{campaign_id}")
async def delete_campaign(campaign_id: int):
    """Delete the campaign row (cascading to its locations/NPCs/quests/
    memories/characters). Never touches the filesystem -- the source
    template (if this campaign came from one) is left completely alone,
    so deleting a campaign you're done playing can never take the reusable
    template, or a sibling campaign still using it, down with it. Template
    deletion is a separate, explicit, filesystem-touching action (see
    DELETE /templates/{template_name} above)."""
    async with get_db() as db:
        repo = CampaignRepository(db)
        deleted = await repo.delete(campaign_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Campaign not found")
    return {"success": True}


@router.get("/{campaign_id}/protagonist-suggestion")
async def get_protagonist_suggestion(campaign_id: int):
    """Story-mode-only (PHASES.md Phase 12.2/12.4, revised Phase 38). If
    this campaign's importer detected a single clear protagonist:
    - Their NPC record still exists (nobody has ever embodied them yet --
      see /api/npcs/{id}/absorb-into-character) -> {"mode": "create", ...}
      full detail to pre-fill the character-creation form, same as before.
    - The NPC record is gone (someone already created the stand-in
      character) but that character is not currently claimed by anyone
      (its claim expired or was released -- app/db/repositories/character.py
      CLAIM_STALE_SECONDS) -> {"mode": "claim", "character_id": ...}, so a
      *different* player can pick up the exact same character rather than
      the role being permanently used up by whoever claimed it first.
      User's explicit requirement: only one ACTIVE Alden at a time, but
      the option should return to the pool the moment nobody is playing
      him -- exactly the same "one active operator" guarantee already
      enforced for every other character (claim/release/in_use), not a
      special one-shot case.
    - That character is currently in active use by someone -> None (don't
      offer it while it's genuinely taken).
    Returns None otherwise: module-mode campaigns, ensemble/multi-POV
    stories with no detected protagonist, or no protagonist NPC/character
    can be found at all (shouldn't normally happen once one exists).
    """
    async with get_db() as db:
        async with db.execute(
            "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")

        settings = json.loads(row["settings"] or "{}")
        protagonist_name = settings.get("protagonist_name", "")
        if not protagonist_name:
            return None

        npc = await NPCRepository(db).get_by_name(campaign_id, protagonist_name)
        if not npc:
            existing = await CharacterRepository(db).get_protagonist(campaign_id, protagonist_name)
            if not existing or existing.in_use:
                return None
            return {
                "mode": "claim",
                "character_id": existing.id,
                "name": existing.name,
            }

    # Character.background is a short D&D archetype label (Acolyte, Folk
    # Hero, ...) picked from a fixed dropdown -- not free text, so an NPC's
    # prose history/goals/secrets can't go there. personality_traits *is*
    # free text and has no dedicated form field of its own, so everything
    # that doesn't fit personality.traits/ideals/bonds/flaws folds in here
    # instead, appended after the NPC's own stated personality.
    traits_parts = []
    if npc.personality.get("traits"):
        traits_parts.append(npc.personality["traits"])
    if npc.history:
        traits_parts.append(npc.history)
    if npc.goals:
        traits_parts.append("Goals: " + "; ".join(npc.goals))
    if npc.secrets:
        traits_parts.append("Secrets: " + "; ".join(npc.secrets))

    default_class = ""
    try:
        opts = await get_character_options(campaign_id)
        default_class = opts.get("default_class", "")
    except Exception:
        pass
    return {
        "mode": "create",
        "character_class": default_class,
        "npc_id": npc.id,
        "name": npc.name,
        "race": npc.race,
        "personality_traits": "  ".join(traits_parts),
        "ideals": npc.personality.get("ideals", ""),
        "bonds": npc.personality.get("bonds", ""),
        "flaws": npc.personality.get("flaws", ""),
        "suggested_level": level_from_npc_hp(npc.max_hp),
        "suggested_attributes": settings.get("protagonist_suggested_attributes") or None,
    }


@router.post("/{campaign_id}/restart", response_model=Campaign)
async def restart_campaign_endpoint(campaign_id: int, request: Request):
    """Reset a campaign back to its just-imported state. NPCs, locations,
    quests, world lore/state, and session/event history are wiped and
    re-populated from the original template; player characters are kept
    but reset to full health at the starting location."""
    async with get_db() as db:
        existing = await CampaignRepository(db).get(campaign_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Campaign not found")
    cfg = get_config()
    try:
        campaign = await restart_campaign(campaign_id, cfg.campaigns_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    event_bus = getattr(request.app.state, "event_bus", None)

    # Run the same on-enter processing a real move into a location would
    # (app/api/world.py's move_character), for every character restart_
    # campaign just reset to the starting location -- without this, the
    # starting location never counts as "entered" after a restart either:
    # a mandatory on_enter encounter staged there silently never
    # triggers, while the location-only quest-stage advance_when check
    # (which runs on every narrator turn, not just movement) still
    # matches on location alone and marks the stage complete regardless.
    # Same fix as app/api/characters.py's create_character, for the other
    # place a character's location gets set without ever "arriving"
    # there. Best-effort/non-fatal -- a failure here shouldn't block the
    # restart itself.
    try:
        engine = request.app.state.world_engine
        async with get_db() as db:
            characters = await CharacterRepository(db).list_for_campaign(campaign_id)
        for char in characters:
            loc = await engine.get_location(campaign_id, char.current_location)
            if loc:
                entry_result = await engine.process_location_entry(
                    campaign_id, char.id, loc, event_bus
                )
                await engine.set_state(
                    campaign_id, f"pending_entry_{char.id}", json.dumps(entry_result)
                )
    except Exception as exc:
        logger.warning("Location-entry processing error at campaign restart: %s", exc)

    if event_bus:
        await event_bus.publish(campaign.id, {
            "type": "campaign_restarted",
            "campaign_id": campaign.id,
            "campaign_name": campaign.name,
        })
    async with get_db() as db:
        await _attach_currency_labels(db, campaign)
    return campaign


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
sessions_router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@sessions_router.post("/", response_model=Session)
async def create_session(data: SessionCreate):
    async with get_db() as db:
        repo = SessionRepository(db)
        return await repo.create(data.campaign_id)


@sessions_router.get("/{session_id}", response_model=Session)
async def get_session(session_id: int):
    async with get_db() as db:
        repo = SessionRepository(db)
        session = await repo.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@sessions_router.get("/campaign/{campaign_id}", response_model=list[Session])
async def list_sessions(campaign_id: int):
    async with get_db() as db:
        repo = SessionRepository(db)
        return await repo.list_for_campaign(campaign_id)


@sessions_router.post("/{session_id}/end")
async def end_session(session_id: int, body: dict[str, Any] = {}):
    summary = body.get("summary", "")
    async with get_db() as db:
        repo = SessionRepository(db)
        session = await repo.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        await repo.end_session(session_id, summary)
    return {"success": True}


@sessions_router.get("/{session_id}/events")
async def get_events(session_id: int, limit: int = 50):
    async with get_db() as db:
        repo = SessionRepository(db)
        events = await repo.get_recent_events(session_id, limit)
    return events


# ---------------------------------------------------------------------------
# Campaign memories
# ---------------------------------------------------------------------------

#: How many scene-relevant memories to promote to the top of the Memory
#: tab. Independent of the display `limit` on purpose -- see
#: _reorder_memories_by_scene_relevance's docstring for why.
_SCENE_RELEVANCE_TOP_K = 8


async def _reorder_memories_by_scene_relevance(
    request: Request, db, campaign_id: int, location_id: str, memories: list[dict],
    memory_type: str | None = None,
) -> list[dict]:
    """Move memories relevant to the CURRENT SCENE to the front, using the
    same vector-similarity search app/agents/narrator.py's memory
    retrieval already relies on (app/memory/campaign_memory.py). The
    `memories` table has no location_id column -- a real schema change,
    skipped -- so relevance is inferred from a query built off the
    destination location's own name/description rather than an
    exact-match filter.

    Deliberately does NOT look for the relevant vector_ids inside
    `memories` itself. First cut of this function did exactly that (find
    the relevant ones among the already-fetched, already importance/
    recency-limited rows) and it was wrong -- confirmed live on a large
    campaign: the actually-relevant memories were ordinary `event`
    entries (importance 5), while the campaign had far more importance-8
    `lore` entries than any reasonable candidate-pool size, so the
    relevant ones could never be reached by growing the pool. Instead,
    the top-K relevant vector_ids are fetched from Chroma directly, then
    looked up by id via MemoryRepository.get_by_vector_ids -- independent
    of importance or recency entirely, so a genuinely relevant row is
    always found regardless of how it would otherwise have ranked.

    Stable: anything not promoted keeps its existing importance/recency
    order, and a row present in both groups appears only once (at its
    promoted position). Never raises -- a vector-store hiccup here must
    not break the Memory tab, the same fallback philosophy
    CampaignMemory.retrieve() itself already follows."""
    vector_store = getattr(request.app.state, "vector_store", None)
    if not vector_store or not getattr(vector_store, "available", False) or not memories:
        return memories
    try:
        from app.db.repositories.world import LocationRepository
        from app.db.repositories.memory import MemoryRepository

        loc = await LocationRepository(db).get(campaign_id, location_id)
        if not loc:
            return memories
        scene_query = f"{loc['name']}: {loc['description']}"
        col = vector_store.campaign_memories(campaign_id)
        hits = await col.query_with_ids(scene_query, n_results=_SCENE_RELEVANCE_TOP_K)
        if not hits:
            return memories
        rows_by_vector_id = await MemoryRepository(db).get_by_vector_ids(
            campaign_id, [vid for vid, _ in hits]
        )
        relevant = [rows_by_vector_id[vid] for vid, _ in hits if vid in rows_by_vector_id]
        # The vector search is type-agnostic, but the caller's `memory_type`
        # filter still has to hold -- otherwise a scene-relevant `event` gets
        # promoted into a list the player explicitly narrowed to `lore`.
        if memory_type:
            relevant = [m for m in relevant if m.get("memory_type") == memory_type]
        if not relevant:
            return memories
        relevant_ids = {m["id"] for m in relevant}
        rest = [m for m in memories if m["id"] not in relevant_ids]
        return relevant + rest
    except Exception as exc:
        logger.warning("Memory scene-relevance reorder error (non-fatal): %s", exc)
        return memories


@router.get("/{campaign_id}/memories")
async def list_memories(
    campaign_id: int,
    request: Request,
    memory_type: str | None = None,
    limit: int = 50,
    min_importance: int = 1,
    translate: bool = True,
    location_id: str | None = None,
):
    """Player-facing Memory tab listing. translate=True (the default)
    shows content in the campaign's output language, same as the Quests
    panel (see _translate_quests_batch in app/api/characters.py) -- the
    World Editor's Lore tab passes translate=false so campaign authors
    always edit the real stored English, never a translation of it.

    `location_id`, when given, brings memories relevant to that scene to
    the front -- see _reorder_memories_by_scene_relevance above, which
    fetches its candidates by a direct vector_id lookup (independent of
    this endpoint's own `limit`), so a relevant row is found regardless
    of how it would otherwise rank by importance/recency. Reported live:
    the Memory tab's importance/recency sort had no notion of scene
    relevance at all, so a memory tied to exactly where the player just
    walked could sit buried below several unrelated ones."""
    async with get_db() as db:
        repo = MemoryRepository(db)
        memories = await repo.list_for_campaign(
            campaign_id, memory_type=memory_type, limit=limit, min_importance=min_importance
        )
        if location_id:
            memories = (await _reorder_memories_by_scene_relevance(
                request, db, campaign_id, location_id, memories, memory_type
            ))[:limit]
        if not translate:
            return memories
        lang = await get_campaign_language(db, campaign_id)
    if not lang.translate_output:
        return memories
    # One batched call for every memory's content instead of one call per
    # entry -- confirmed real: a full 30-entry Memory tab took minutes to
    # load on a fresh non-English campaign when each was its own call.
    from app.agents.translation import translate_batch_from_english
    llm = request.app.state.llm
    translated = await translate_batch_from_english(
        [m["content"] for m in memories], lang.output, llm,
    )
    for memory, content in zip(memories, translated):
        memory["content"] = content
    return memories


@router.delete("/{campaign_id}/memories/{memory_id}")
async def delete_memory(campaign_id: int, memory_id: int):
    async with get_db() as db:
        repo = MemoryRepository(db)
        deleted = await repo.delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"success": True}


@router.post("/{campaign_id}/memories")
async def create_memory(campaign_id: int, body: dict[str, Any]):
    content = (body.get("content") or "").strip()
    if not content:
        raise HTTPException(status_code=422, detail="content is required")
    importance = body.get("importance", 8)
    memory_type = body.get("memory_type", "lore")
    async with get_db() as db:
        repo = MemoryRepository(db)
        return await repo.create(campaign_id, content, importance, memory_type)


@router.patch("/{campaign_id}/memories/{memory_id}")
async def update_memory(campaign_id: int, memory_id: int, body: dict[str, Any]):
    async with get_db() as db:
        repo = MemoryRepository(db)
        memory = await repo.update(
            memory_id, content=body.get("content"), importance=body.get("importance")
        )
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@router.get("/{campaign_id}/summaries")
async def list_summaries(campaign_id: int, limit: int = 20):
    async with get_db() as db:
        repo = SessionSummaryRepository(db)
        return await repo.list_for_campaign(campaign_id, limit=limit)


# ---------------------------------------------------------------------------
# NPC encounters (read-only; writes happen via NPCAgent after each action)
# ---------------------------------------------------------------------------

@router.get("/{campaign_id}/npcs/{npc_id}/encounters")
async def list_npc_encounters(campaign_id: int, npc_id: int, limit: int = 20):
    async with get_db() as db:
        async with db.execute(
            """SELECT ne.*, pc.name AS character_name
               FROM npc_encounters ne
               LEFT JOIN player_characters pc ON pc.id = ne.character_id
               WHERE ne.npc_id = ? AND ne.campaign_id = ?
               ORDER BY ne.timestamp DESC LIMIT ?""",
            (npc_id, campaign_id, limit),
        ) as cur:
            rows = await cur.fetchall()
    return [
        {
            "id": r["id"],
            "npc_id": r["npc_id"],
            "character_id": r["character_id"],
            "character_name": r["character_name"],
            "session_id": r["session_id"],
            "description": r["description"],
            "sentiment": r["sentiment"],
            "timestamp": r["timestamp"],
        }
        for r in rows
    ]
