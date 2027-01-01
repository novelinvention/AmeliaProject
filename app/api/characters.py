"""API routes for player characters, NPCs, items, and quests."""

from __future__ import annotations
import json
import logging
from typing import Any

import aiosqlite
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)

from app.core.vendors import is_vendor
from app.db.database import get_db
from app.db.repositories.character import (
    CharacterRepository, NPCRepository, ItemRepository, QuestRepository,
)
from app.models.character import (
    Character, CharacterCreate,
    NPC, NPCCreate, NPCUpdate,
    Item, ItemCreate, ItemUpdate,
    Quest, QuestCreate, QuestUpdate,
)
from app.core.dice import generate_ability_scores, STANDARD_ARRAY, ability_modifier
from app.core.advancement import level_for_xp, xp_to_next_level, hp_gain_for_level
from app.core.spells import (
    normalise_spell_state, restore_slots_long, restore_slots_short,
    recalculate_max_slots,
)
from app.core.items import infer_item_properties, effective_ac, MAX_INVENTORY_ITEMS, AMMO_CATALOG
from app.core.loot import fallback_protagonist_weapon, fallback_protagonist_armor
from app.core.rules import attacks_per_turn, currency_to_cp, cp_to_currency
from app.world.language_settings import get_campaign_language
from app.world import party
from app.agents.genre_classifier import get_campaign_genre
from app.agents.item_classifier import classify_unrecognized_weapon
from app.core.genre_catalog import classes_for_genre

router = APIRouter(prefix="/api/characters", tags=["characters"])
npc_router = APIRouter(prefix="/api/npcs", tags=["npcs"])
item_router = APIRouter(prefix="/api/items", tags=["items"])
quest_router = APIRouter(prefix="/api/quests", tags=["quests"])


# ---------------------------------------------------------------------------
# Player Characters
# ---------------------------------------------------------------------------

#: Granted to every newly-created character (protagonist or not) so
#: anyone -- not just whoever plays a story-mode protagonist and gets
#: protagonist_starting_equipment below -- can afford at least the
#: cheapest weapon at the universal trading post (see
#: app/campaign_loader/loader.py's _inject_trading_post). 500 cp comfortably
#: covers the cheapest common-tier weapon in every genre catalog (Dagger/
#: Combat Knife/Kitchen Knife, all 200 cp -- see app/core/loot.py) with
#: change left over, without being generous enough to trivialize the shop.
NEW_CHARACTER_STARTING_CURRENCY = {"gp": 5}

#: Starting supply granted alongside an auto-filled ammo stack (see
#: create_character's ammo backfill below) -- sits in the middle of the
#: (10, 30) common-tier range app/core/loot.py already uses for the same
#: ammo types found as loot, a plausible "a couple of spare mags" amount
#: for a protagonist's own signature weapon.
STARTING_AMMO_QUANTITY = 20


@router.post("/", response_model=Character)
async def create_character(data: CharacterCreate, request: Request):
    async with get_db() as db:
        # Keep magic a fantasy-only feature at the source: reject a class
        # this campaign's genre doesn't offer (app/core/genre_catalog.py)
        # before ever writing the character row, rather than letting a
        # caster class in through the API and relying only on
        # SpellAgent's own genre gate to make it inert at cast time. Race
        # is intentionally NOT validated here -- it carries no mechanical
        # weight anywhere in this engine, so a mismatched race is purely a
        # flavor inconsistency, not a magic-system leak.
        genre = await get_campaign_genre(db, data.campaign_id)
        allowed_classes = classes_for_genre(genre)
        if data.character_class not in allowed_classes:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"'{data.character_class}' isn't available for a {genre} campaign. "
                    f"Choose one of: {', '.join(allowed_classes)}"
                ),
            )
        repo = CharacterRepository(db)
        if data.client_id:
            refusal = await party.creation_refusal(
                db, data.campaign_id, data.name, data.protagonist_source_name, data.client_id)
            if refusal:
                raise HTTPException(status_code=409, detail=refusal)
        character = await repo.create(data)

        # Signature starting gear (PHASES.md Phase 30) -- only for someone
        # explicitly embodying the story's detected protagonist
        # (protagonist_source_name set at creation, PHASES.md Phase 12.4),
        # never for an ordinary new-arrival character, who has no
        # narrative claim to it. Declared once in the campaign's own YAML
        # (protagonist_starting_equipment:) and stashed in campaigns.settings
        # by the loader alongside protagonist_name.
        # A player joining a party is not the story's hero, but must not face its fights bare-handed either.
        later_player = bool(data.client_id) and not data.protagonist_source_name \
            and len(await repo.list_for_campaign(data.campaign_id)) > 1
        if data.protagonist_source_name or later_player:
            async with db.execute(
                "SELECT settings FROM campaigns WHERE id = ?", (data.campaign_id,)
            ) as cur:
                row = await cur.fetchone()
            settings = json.loads(row["settings"] or "{}") if row else {}
            starting_equipment = [] if later_player else \
                list(settings.get("protagonist_starting_equipment") or [])

            # A story whose hero carries no weapon or armour says so (`protagonist_fallback_gear: false`).
            add_fallback = settings.get("protagonist_fallback_gear") is not False

            # Genre-appropriate fallback weapon when nothing usable came out
            # of import-time generation (tools/import_adventure.py's
            # generate_protagonist_starting_equipment can legitimately
            # return an empty/weaponless list) or a hand-authored campaign
            # never set this field at all -- guarantees a protagonist is
            # never stuck fighting bare-handed (app/core/items.py's
            # "unarmed" entry, 1d1, always exactly 1 damage). This used to
            # be a hardcoded import-time fallback ("Traveler's Shortsword")
            # that couldn't know the campaign's genre; genre IS known here,
            # at character-creation time (app/agents/genre_classifier.py's
            # cached settings["genre"]), so the fallback can actually match
            # a modern/sci-fi/horror campaign instead of always being a
            # fantasy blade.
            if add_fallback and not any(
                isinstance(spec, dict) and spec.get("item_type") == "weapon"
                for spec in starting_equipment
            ):
                genre = await get_campaign_genre(db, data.campaign_id)
                fallback = fallback_protagonist_weapon(genre, data.campaign_id)
                if fallback:
                    starting_equipment.append(fallback)

            # Same reasoning for armour: a story's own hero is a seasoned
            # figure (level_from_npc_hp), and encounters are power-scaled to
            # match -- starting them unarmoured at AC 10+DEX is what got a
            # level-11 protagonist killed by tavern thugs in a playtest.
            # generate_protagonist_starting_equipment rarely returns armour
            # (the source text names a signature blade far more often than a
            # cuirass), so fall back to class/genre-appropriate protection.
            if add_fallback and not any(
                isinstance(spec, dict) and spec.get("item_type") == "armor"
                for spec in starting_equipment
            ):
                genre = await get_campaign_genre(db, data.campaign_id)
                starting_equipment.extend(
                    fallback_protagonist_armor(genre, data.character_class, data.campaign_id)
                )

            if starting_equipment:
                item_repo = ItemRepository(db)
                # ammo_type -> already covered by an explicit ammunition
                # entry somewhere in this same starting_equipment list, so
                # the backfill below never double-grants a stack a
                # hand-authored or generated list already thought of.
                covered_ammo_types: set[str] = {
                    at for spec in starting_equipment
                    if isinstance(spec, dict) and spec.get("item_type") == "ammunition"
                    and (at := (spec.get("properties") or {}).get("ammo_type"))
                }
                needed_ammo_types: set[str] = set()
                for spec in starting_equipment:
                    if not isinstance(spec, dict) or not spec.get("name"):
                        continue
                    item_type = spec.get("item_type", "misc")
                    inferred = infer_item_properties(spec["name"], item_type)
                    # A weapon name the deterministic catalog has never
                    # heard of (a real-world brand like "Glock 19", or a
                    # campaign-invented one) falls through to
                    # GENERIC_WEAPON_FALLBACK ("physical" damage, no
                    # `ranged` flag) -- confirmed real, live: that's not
                    # just a flavor mismatch, a firearm with no
                    # `ranged`/`ammo_type` mechanically fires as a melee
                    # weapon with no ammo requirement. Ask the LLM once,
                    # here at creation time, rather than leaving every
                    # unrecognized weapon stuck that way for its whole
                    # lifetime (see app/agents/item_classifier.py).
                    if (item_type == "weapon" and not spec.get("properties")
                            and inferred.get("damage_type") == "physical"):
                        genre = await get_campaign_genre(db, data.campaign_id)
                        classified = await classify_unrecognized_weapon(spec["name"], genre)
                        if classified:
                            inferred = {**classified, "item_type": "weapon"}
                    # Backfill missing damage_dice/armor_class the same way
                    # ordinary loot already gets it -- confirmed real: the
                    # Hunter import's protagonist_starting_equipment carries
                    # "Steel Silver Sword" with properties: {} (no stats at
                    # all), which combat then silently treated as bare fists
                    # (GENERIC_WEAPON_FALLBACK's own docstring describes
                    # exactly this failure mode) for a level-11 protagonist's
                    # supposedly signature weapon, with no error anywhere.
                    # Authored properties still win over the inferred ones --
                    # this only fills in what's missing.
                    properties = {
                        **inferred,
                        **(spec.get("properties") or {}),
                    }
                    item = await item_repo.create(ItemCreate(
                        campaign_id=data.campaign_id,
                        name=spec["name"],
                        description=spec.get("description", ""),
                        item_type=item_type,
                        properties=properties,
                        weight=float(spec.get("weight", 0.0)),
                        value_cp=int(spec.get("value_cp", 0)),
                        owner_type="player",
                        owner_id=character.id,
                        quantity=int(spec.get("quantity", 1)),
                        is_magical=bool(spec.get("is_magical", False)),
                        attunement_required=bool(spec.get("attunement_required", False)),
                    ))
                    # Starting gear is assumed worn/wielded, not just carried
                    # -- a book/show's "signature sword and armor" framing
                    # means nothing mechanically until it's actually equipped.
                    if item.item_type in ("weapon", "armor"):
                        await item_repo.equip(item.id)
                    ammo_type = properties.get("ammo_type")
                    if ammo_type and ammo_type not in covered_ammo_types:
                        needed_ammo_types.add(ammo_type)

                # A ranged weapon (bow, pistol, rifle, ...) granted with no
                # matching ammunition anywhere in starting_equipment would
                # otherwise leave the protagonist permanently unable to fire
                # their own signature weapon: combat's ammo tracking (PHASES.md
                # Phase 32) refuses an attack outright once owned ammo hits
                # zero, and unlike a missing WEAPON entirely (the genre-
                # appropriate fallback above), there was never an equivalent
                # fallback for missing ammo. Confirmed real via an automated
                # playthrough of a modern-thriller campaign: Sam Reed's Glock 19 was
                # granted alone, so every attack in a mandatory encounter
                # failed with "no ammunition left" -- an unwinnable fight.
                for ammo_type in needed_ammo_types:
                    catalog_entry = AMMO_CATALOG.get(ammo_type)
                    if not catalog_entry:
                        continue
                    await item_repo.create(ItemCreate(
                        campaign_id=data.campaign_id,
                        name=catalog_entry["name"],
                        description="",
                        item_type="ammunition",
                        properties={"ammo_type": ammo_type},
                        weight=float(catalog_entry.get("weight", 0.0)),
                        value_cp=int(catalog_entry.get("value_cp", 0)),
                        owner_type="player",
                        owner_id=character.id,
                        quantity=STARTING_AMMO_QUANTITY,
                        is_magical=False,
                        attunement_required=False,
                    ))

                # Recompute AC from everything just equipped. repo.create
                # wrote a bare 10+DEX value, and the auto-equip above
                # (item_repo.equip) never touched armor_class -- unlike the
                # /equip endpoint, which does. So a protagonist granted
                # armour here (or via protagonist_starting_equipment) still
                # walked around at unarmoured AC. Confirmed real: a playtest
                # Fighter in imported gear sat at AC 13.
                equipped = await item_repo.get_equipped_for_owner("player", character.id)
                new_ac = effective_ac(character.dex_score, equipped)
                if new_ac != character.armor_class:
                    await db.execute(
                        "UPDATE player_characters SET armor_class = ? WHERE id = ?",
                        (new_ac, character.id),
                    )

        # Universal starting purse -- every character, protagonist or not
        # (see NEW_CHARACTER_STARTING_CURRENCY above).
        await repo.update_currency(character.id, NEW_CHARACTER_STARTING_CURRENCY)
        character = await repo.get(character.id)

    # Run the same on-enter processing a real move into this location
    # would (app/api/world.py's move_character) -- without this, a
    # character's own STARTING location never counts as "entering" it at
    # all: a mandatory on_enter encounter staged there silently never
    # triggers, while the location-only quest-stage advance_when check
    # (which runs on every narrator turn, not just movement) still
    # matches on location alone and marks the stage complete regardless
    # -- so the story looked like it had resolved a beat the player was
    # never actually given a chance to play out. Confirmed real via a
    # live report: a mandatory tavern-brawl encounter's own quest stage
    # showed as already complete the moment a fresh campaign started,
    # with no combat ever offered. Best-effort/non-fatal, same as move_
    # character's own equivalent block -- a failure here shouldn't block
    # character creation itself.
    try:
        engine = request.app.state.world_engine
        event_bus = getattr(request.app.state, "event_bus", None)
        loc = await engine.get_location(data.campaign_id, character.current_location)
        async with get_db() as db:      # a later joiner goes to the party on claiming, and does not open a scene
            in_progress = bool(data.client_id and await party.active_players(db, data.campaign_id))
        if loc and not in_progress:
            entry_result = await engine.process_location_entry(
                data.campaign_id, character.id, loc, event_bus
            )
            await engine.set_state(
                data.campaign_id, f"pending_entry_{character.id}", json.dumps(entry_result)
            )
    except Exception as exc:
        logger.warning("Location-entry processing error at character creation: %s", exc)

    return character


@router.get("/campaign/{campaign_id}", response_model=list[Character])
async def list_characters(campaign_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        return await repo.list_for_campaign(campaign_id)


@router.delete("/{character_id}")
async def delete_character(character_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        if char.in_use:
            raise HTTPException(
                status_code=409,
                detail="Cannot delete a character that is currently in a game",
            )
        await repo.delete(character_id)
    return {"success": True}


@router.post("/{character_id}/claim")
async def claim_character(character_id: int, body: dict[str, Any], request: Request = None):
    """Claim a character for this browser session before entering the game.
    Rejects with 409 if another still-active session already holds it --
    this is what stops two players from ending up in control of the same
    character at once."""
    client_id = body.get("client_id")
    if not client_id:
        raise HTTPException(status_code=422, detail="client_id required")
    async with get_db() as db:
        repo = CharacterRepository(db)
        character = await repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        async with party.seat_lock(character.campaign_id):
            refusal = await party.claim_refusal(db, character, client_id)
            if refusal:
                raise HTTPException(status_code=409, detail=refusal)
            rejoining = character.in_use and character.claimed_by == client_id
            claimed = await repo.claim(character_id, client_id)
            if claimed:
                await party.release_other_seats(db, character.campaign_id, character_id, client_id)
                await party.note_joined(db, character_id, client_id, rejoining)
    if not claimed:
        raise HTTPException(
            status_code=409,
            detail="This character is currently being played by someone else",
        )
    await party.join_party(character.campaign_id, character_id,
                           getattr(request.app.state, "event_bus", None) if request else None)
    return {"success": True}


@router.post("/{character_id}/release")
async def release_character(character_id: int, body: dict[str, Any]):
    """Release this session's claim (idempotent -- a no-op if it isn't held
    by this client_id, e.g. it was already reclaimed elsewhere)."""
    client_id = body.get("client_id")
    if not client_id:
        raise HTTPException(status_code=422, detail="client_id required")
    async with get_db() as db:
        await CharacterRepository(db).release(character_id, client_id)
    return {"success": True}


@router.get("/roll-stats")
async def roll_ability_scores():
    """Roll a fresh set of ability scores using 4d6-drop-lowest."""
    return generate_ability_scores()


@router.get("/standard-array")
async def get_standard_array():
    return {"array": STANDARD_ARRAY}


@router.get("/{character_id}", response_model=Character)
async def get_character(character_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    return char


@router.patch("/{character_id}/hp")
async def update_hp(character_id: int, body: dict[str, Any]):
    hp = body.get("hp")
    temp_hp = body.get("temp_hp")
    if hp is None:
        raise HTTPException(status_code=422, detail="hp is required")
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        await repo.update_hp(character_id, hp, temp_hp)
        return await repo.get(character_id)


@router.get("/{character_id}/spells")
async def get_spells(character_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        raw = await repo.get_spell_state(character_id)
        genre = await get_campaign_genre(db, char.campaign_id)
    state = normalise_spell_state(raw, char.character_class, char.level)
    return {
        "character_id": character_id,
        "character_class": char.character_class,
        "level": char.level,
        "is_caster": genre == "fantasy" and any(s > 0 for s in state["max_slots"]),
        "spell_state": state,
        "xp": char.xp,
        "xp_to_next_level": xp_to_next_level(char.xp),
    }


async def _long_rest_chapter_gate(db, campaign_id: int, character_id: int):
    """Story-mode (a campaign with a `chapters:` list) allows ONE long
    rest per chapter -- a long rest heals to full, and there is no
    in-world day/time clock, so the chapter is the coarsest "the story has
    moved on" unit available. A short rest is NOT gated: it restores some
    spell slots but no HP, so it can't be abused for healing. A campaign
    with no chapters is unrestricted, exactly as before.

    Returns (allowed: bool, current_chapter_index: int | None). The index
    is None when the campaign isn't chapter-gated, so the caller knows not
    to record anything.
    """
    from app.world.chapters import get_campaign_chapters, get_current_chapter_index
    chapters = await get_campaign_chapters(db, campaign_id)
    if not chapters:
        return True, None
    ci = await get_current_chapter_index(db, campaign_id)
    async with db.execute(
        "SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
        (campaign_id, f"rest_taken_long_{character_id}"),
    ) as cur:
        row = await cur.fetchone()
    last = -1
    if row and str(row["value"]).lstrip("-").isdigit():
        last = int(row["value"])
    return ci > last, ci


@router.get("/{character_id}/rest-status")
async def rest_status(character_id: int):
    """Whether a long rest is available right now -- drives the Rest
    button enabled state in the client. Short rest is always available
    (no HP restore). See _long_rest_chapter_gate."""
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        long_ok, ci = await _long_rest_chapter_gate(db, char.campaign_id, character_id)
    return {
        "short_available": True,
        "long_available": long_ok,
        "chapter_gated": ci is not None,
    }


@router.post("/{character_id}/rest/{rest_type}")
async def take_rest(character_id: int, rest_type: str):
    if rest_type not in ("short", "long"):
        raise HTTPException(status_code=422, detail="rest_type must be 'short' or 'long'")
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")

        # No resting mid-fight -- a long rest heals to full, which would be an
        # obvious combat exploit. Same active-encounter check the movement
        # guard in app/api/world.py uses; the frontend blocks this too, but
        # the endpoint is the real enforcement point.
        from app.db.repositories.combat import CombatRepository
        from app.db.repositories.campaign import SessionRepository
        active_session = await SessionRepository(db).get_active(char.campaign_id)
        if active_session:
            encounter = await CombatRepository(db).get_active(active_session.id)
            if encounter and any(
                c.combatant_type == "player" and c.db_id == character_id
                for c in encounter.combatants
            ):
                raise HTTPException(status_code=400, detail="You can't rest during combat.")

        # Story-mode: one LONG rest per chapter (see
        # _long_rest_chapter_gate). Short rest is never gated -- no HP.
        # No-op for a campaign without chapters.
        chapter_idx = None
        if rest_type == "long":
            rest_ok, chapter_idx = await _long_rest_chapter_gate(
                db, char.campaign_id, character_id
            )
            if not rest_ok:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "You've already taken a long rest this chapter — the story "
                        "has to move forward before you can rest again."
                    ),
                )

        raw = await repo.get_spell_state(character_id)
        state = normalise_spell_state(raw, char.character_class, char.level)

        if rest_type == "long":
            state = restore_slots_long(state)
            # Long rest: restore all HP
            await repo.update_hp(character_id, char.max_hp)
        else:
            state = restore_slots_short(state, char.character_class)

        await repo.set_spell_state(character_id, state)

        if rest_type == "long" and chapter_idx is not None:
            await db.execute(
                "INSERT INTO world_state (campaign_id, key, value) VALUES (?, ?, ?) "
                "ON CONFLICT(campaign_id, key) DO UPDATE "
                "SET value = excluded.value, updated_at = datetime('now')",
                (char.campaign_id, f"rest_taken_long_{character_id}", str(chapter_idx)),
            )
            await db.commit()
    char = await _reload(character_id)
    label = "Long rest" if rest_type == "long" else "Short rest"
    return {
        "rest_type": rest_type,
        "message": f"{label} taken. HP and spell slots restored." if rest_type == "long" else f"{label} taken.",
        "spell_state": state,
        "character": char,
    }


class RespawnChoiceRequest(BaseModel):
    choice: str  # "chapter" or "campaign"


@router.get("/{character_id}/respawn-choice-pending")
async def get_respawn_choice_pending(character_id: int, request: Request):
    """The pending "where do you want to wake up" choice for this
    character, or null. Persisted in world_state so it survives a page
    reload -- an ordinary combat loss already surfaces its choice
    immediately in that action's own response (app.js's
    handleRespawnChoicePending), but a trap or a chapter-jump landing on
    one only stages the world_state entry with no matching structured
    response field, and a page refresh has no in-memory response to read
    at all -- this is what the client checks on load/reconnect instead."""
    engine = request.app.state.world_engine
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    raw = await engine.get_state(char.campaign_id, f"respawn_choice_pending_{character_id}")
    if not raw:
        return None
    try:
        pending = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(pending, dict):
        return None
    return {
        "character_id": character_id,
        "character_name": char.name,
        "chapter_location_name": pending.get("chapter_location_name"),
        "campaign_location_name": pending.get("campaign_location_name"),
    }


@router.post("/{character_id}/respawn-choice")
async def resolve_respawn_choice(character_id: int, body: RespawnChoiceRequest, request: Request):
    """Resolve a pending "where do you want to wake up" choice.

    A defeated (0 HP) character isn't healed/relocated immediately when two
    real wake-up locations exist and differ (CombatManager.
    _respawn_defeated_players and the trap-damage path in
    app/world/world_engine.py both stage a `respawn_choice_pending_
    {character_id}` world_state entry instead of respawning outright) --
    user's explicit ask: someone who ran out of ammunition wants the option
    to go back to the campaign's own starting location (a shop) rather than
    always being forced back into the current chapter. This is the one
    place that actually performs the heal + relocate once the player picks.

    Until this resolves, the character stays at 0 HP/unconscious --
    app/agents/narrator.py's process_action and app/api/world.py's /move
    both refuse to act for a character with a pending choice, so there's no
    window where they're stuck at 0 HP with nothing to do (the original
    Phase 37 bug this whole mechanism is careful not to reopen).
    """
    if body.choice not in ("chapter", "campaign"):
        raise HTTPException(status_code=422, detail="choice must be 'chapter' or 'campaign'")

    engine = request.app.state.world_engine
    event_bus = getattr(request.app.state, "event_bus", None)

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        char = await char_repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")

        key = f"respawn_choice_pending_{character_id}"
        raw = await engine.get_state(char.campaign_id, key)
        if not raw:
            raise HTTPException(status_code=400, detail="No respawn choice is pending for this character.")
        try:
            pending = json.loads(raw)
        except (TypeError, ValueError):
            raise HTTPException(status_code=500, detail="Corrupt pending respawn choice.")

        loc_id = pending.get(f"{body.choice}_location_id")
        loc_name = pending.get(f"{body.choice}_location_name") or loc_id
        if not loc_id:
            raise HTTPException(status_code=400, detail="That wake-up location is not available.")

        scene_before = await party.scene(char.campaign_id, character_id)
        await char_repo.respawn(character_id, loc_id)
        await engine.set_state(char.campaign_id, key, "")

    # The protagonist waking elsewhere takes the party; anyone else goes back to it.
    await party.follow_scene(char.campaign_id, character_id, scene_before, event_bus)
    char = await _reload(character_id)
    if event_bus:
        await event_bus.publish(char.campaign_id, {
            "type": "player_respawned",
            "character_name": char.name,
            "location_name": loc_name,
        })
    return {"character": char, "location_name": loc_name}


def _item_offer_key(character_id: int) -> str:
    return f"pending_item_offer_{character_id}"


async def _load_item_offer(engine, campaign_id: int, character_id: int) -> dict | None:
    raw = await engine.get_state(campaign_id, _item_offer_key(character_id))
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) and data.get("items") else None


@router.get("/{character_id}/item-offer")
async def get_item_offer(character_id: int, request: Request):
    """The pending "an NPC handed you something" offer for this character,
    or null. Persisted in world_state so it survives a page reload -- see
    app/agents/narrator.py's item-handover detection."""
    engine = request.app.state.world_engine
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    return await _load_item_offer(engine, char.campaign_id, character_id)


@router.post("/{character_id}/item-offer/accept")
async def accept_item_offer(character_id: int, request: Request):
    """Materialise the pending item offer into real inventory rows owned by
    the player, charge any stated price, then clear it. This is the ONLY
    place a narration-described handover actually grants an item or moves
    coin."""
    engine = request.app.state.world_engine
    async with get_db() as db:
        char_repo = CharacterRepository(db)
        item_repo = ItemRepository(db)
        char = await char_repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        offer = await _load_item_offer(engine, char.campaign_id, character_id)
        if not offer:
            raise HTTPException(status_code=404, detail="No pending item offer")

        # Price is stated in the setting's main coin (orens / hundred / gp);
        # this engine's gameplay currency treats that as gp -- 100 cp each.
        coin = str(offer.get("currency_label") or "gp")
        price_gp = sum(max(0, int(i.get("price", 0) or 0)) for i in offer["items"])
        price_cp = price_gp * 100
        balance_cp = currency_to_cp(char.currency)
        if price_cp > balance_cp:
            raise HTTPException(
                status_code=400,
                detail=f"{char.name} can't afford that ({price_gp} {coin}).",
            )

        held = await item_repo.count_non_currency_for_owner("player", character_id)
        created: list[str] = []
        skipped: list[str] = []
        for spec in offer["items"]:
            name = str(spec.get("name", "")).strip()
            if not name:
                continue
            if held >= MAX_INVENTORY_ITEMS:
                skipped.append(name)
                continue
            await item_repo.create(ItemCreate(
                campaign_id=char.campaign_id,
                name=name,
                description=str(spec.get("description", "")).strip(),
                item_type="misc",
                properties=infer_item_properties(name, "misc"),
                owner_type="player",
                owner_id=character_id,
                quantity=1,
            ))
            created.append(name)
            held += 1

        # Only charge for what actually made it into the pack.
        if created and price_cp:
            charged_cp = price_cp if not skipped else round(price_cp * len(created) / len(offer["items"]))
            await char_repo.set_currency(character_id, cp_to_currency(balance_cp - charged_cp))
        else:
            charged_cp = 0

    await engine.set_state(char.campaign_id, _item_offer_key(character_id), "")
    msg = f"Added to inventory: {', '.join(created)}." if created else "Nothing added."
    if charged_cp:
        msg += f" Paid {charged_cp // 100} {coin}."
    if skipped:
        msg += f" No room for: {', '.join(skipped)}."
    return {"added": created, "skipped": skipped, "paid_cp": charged_cp, "message": msg}


@router.post("/{character_id}/item-offer/decline")
async def decline_item_offer(character_id: int, request: Request):
    """Dismiss the pending item offer without taking anything."""
    engine = request.app.state.world_engine
    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")
    await engine.set_state(char.campaign_id, _item_offer_key(character_id), "")
    return {"declined": True}


@router.post("/{character_id}/levelup")
async def level_up_character(character_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        if char.level >= 20:
            raise HTTPException(status_code=400, detail="Already at maximum level")
        required_xp = xp_to_next_level(char.xp - 1)  # current level threshold
        next_level_xp = xp_to_next_level(char.xp)
        if next_level_xp > 0 and char.xp < next_level_xp:
            # Only enforce if not at max
            new_level = level_for_xp(char.xp)
            if new_level <= char.level:
                raise HTTPException(status_code=400, detail="Not enough XP to level up")

        hp_gain = hp_gain_for_level(char.character_class, char.con_score)
        updated = await repo.level_up(character_id, hp_gain)

        # Update spell slots
        raw = await repo.get_spell_state(character_id)
        state = normalise_spell_state(raw, char.character_class, char.level)
        state = recalculate_max_slots(state, char.character_class, updated.level)
        await repo.set_spell_state(character_id, state)

    return {
        "character": updated,
        "hp_gain": hp_gain,
        "level": updated.level,        # JS expects result.level
        "new_level": updated.level,    # keep for backwards compat
        "spell_state": state,
    }


async def _reload(character_id: int):
    async with get_db() as db:
        repo = CharacterRepository(db)
        return await repo.get(character_id)


@router.patch("/{character_id}/currency")
async def update_currency(character_id: int, body: dict[str, int]):
    """Add or subtract currency. Use negative values to spend. Keys: cp, sp, ep, gp, pp."""
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        valid = {k: v for k, v in body.items() if k in ("cp", "sp", "ep", "gp", "pp")}
        if not valid:
            raise HTTPException(status_code=422, detail="Provide at least one of: cp, sp, ep, gp, pp")
        await repo.update_currency(character_id, valid)
    return await _reload(character_id)


@router.patch("/{character_id}/location")
async def update_location(character_id: int, body: dict[str, str], request: Request):
    location = body.get("location")
    if not location:
        raise HTTPException(status_code=422, detail="location is required")
    async with get_db() as db:
        repo = CharacterRepository(db)
        char = await repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        from_location_id = char.current_location
        await repo.update_location(character_id, location)

    # Relocating a character outside its own action (admin tools, external
    # drivers, companions) previously left any open browser tab for that
    # character with no signal to refresh -- it silently showed the old
    # location until a hard reload. Publish the same event shape a normal
    # move uses so that tab picks it up live.
    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(char.campaign_id, {
            "type": "player_move",
            "character_id": character_id,
            "character_name": char.name,
            "direction": "",
            "from_location_id": from_location_id,
            "to_location_id": location,
            "to_location_name": location,
        })
    return {"success": True}


# ---------------------------------------------------------------------------
# NPCs
# ---------------------------------------------------------------------------
@npc_router.post("/", response_model=NPC)
async def create_npc(data: NPCCreate):
    async with get_db() as db:
        repo = NPCRepository(db)
        try:
            return await repo.create(data)
        except aiosqlite.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="An NPC with that name already exists in this campaign",
            )


@npc_router.get("/campaign/{campaign_id}", response_model=list[NPC])
async def list_npcs(campaign_id: int, present: bool = False):
    """`present=true` hides story characters the story has not reached yet (the player-facing NPCs tab); the
    World Editor and other callers still get everyone."""
    async with get_db() as db:
        repo = NPCRepository(db)
        npcs = await repo.list_for_campaign(campaign_id)
        if present:
            from app.world.chapters import filter_present_npcs
            npcs = await filter_present_npcs(db, campaign_id, npcs)
        # Module-mode name disclosure: the NPC browser shows "an old tinker"
        # until the party has learned the name (app/world/npc_identity.py).
        from app.world.npc_identity import resolve_display_names
        try:
            display = await resolve_display_names(db, campaign_id, npcs)
        except Exception:
            display = {}
        return [
            n.model_copy(update={"name": display[n.name]})
            if display.get(n.name, n.name) != n.name else n
            for n in npcs
        ]


@npc_router.get("/{npc_id}", response_model=NPC)
async def get_npc(npc_id: int):
    async with get_db() as db:
        repo = NPCRepository(db)
        npc = await repo.get(npc_id)
    if not npc:
        raise HTTPException(status_code=404, detail="NPC not found")
    return npc


@npc_router.patch("/{npc_id}/hp")
async def update_npc_hp(npc_id: int, body: dict[str, int]):
    hp = body.get("hp")
    if hp is None:
        raise HTTPException(status_code=422, detail="hp is required")
    async with get_db() as db:
        repo = NPCRepository(db)
        await repo.update_hp(npc_id, hp)
    return {"success": True}


@npc_router.post("/{npc_id}/absorb-into-character")
async def absorb_npc_into_character(npc_id: int, body: dict[str, int]):
    """A player has accepted the story-mode "play as the protagonist"
    stand-in (PHASES.md Phase 12.4): remove this NPC's record now that a
    player character embodies the same identity, so the DM has one source
    of truth instead of two. See NPCRepository.absorb_into_character for
    why this is required rather than optional.

    2026-08-16, user-directed after a real report: also absorb every
    OTHER NPC in the same campaign flagged is_protagonist_alias (see
    tools/import_adventure.py's consolidate_protagonist_aliases) --
    a protagonist's pre-reveal identity ("Valish Outsider") is kept as
    its own NPC record through import specifically so other NPCs'
    triggers can still resolve it by that name, but nothing previously
    removed it once a player actually started embodying the real
    protagonist, so it lingered as a second, separately-interactable
    copy of the player standing in the same room as them. Absorbing it
    here, at the same moment the canonical protagonist NPC is absorbed,
    means the alias is gone before the player ever reaches a location
    where it would otherwise show up.
    """
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id is required")
    async with get_db() as db:
        npc_repo = NPCRepository(db)
        npc = await npc_repo.get(npc_id)
        if not npc:
            raise HTTPException(status_code=404, detail="NPC not found")
        char = await CharacterRepository(db).get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        if char.campaign_id != npc.campaign_id:
            raise HTTPException(status_code=400, detail="Character and NPC belong to different campaigns")
        await npc_repo.absorb_into_character(npc_id)
        for alias in await npc_repo.list_protagonist_aliases(npc.campaign_id):
            if alias.id != npc_id:
                await npc_repo.absorb_into_character(alias.id)
    return {"success": True}


@npc_router.patch("/{npc_id}", response_model=NPC)
async def update_npc(npc_id: int, data: NPCUpdate):
    async with get_db() as db:
        repo = NPCRepository(db)
        if not await repo.get(npc_id):
            raise HTTPException(status_code=404, detail="NPC not found")
        try:
            return await repo.update(npc_id, data)
        except aiosqlite.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="An NPC with that name already exists in this campaign",
            )


@npc_router.delete("/{npc_id}")
async def delete_npc(npc_id: int):
    async with get_db() as db:
        repo = NPCRepository(db)
        if not await repo.get(npc_id):
            raise HTTPException(status_code=404, detail="NPC not found")
        await repo.delete(npc_id)
    return {"success": True}


class NpcQuestionRequest(BaseModel):
    character_id: int
    question: str


def _npc_facts_block(npc: NPC) -> str:
    """Format an NPC's own player-facing facts for the grounded Q&A prompt
    below, skipping anything empty or the literal placeholder "Unknown."
    (a common under-specified-import shape, e.g. a "Lone Male" NPC whose
    every other field is blank).

    Surfaces every authored, player-facing signal the campaign carries for
    this character: race/class/faction/alignment, the full personality
    block (traits/ideals/bonds/flaws -- each is something the source text
    *shows*, not a hidden motive), history, goals, and their `notable_
    quotes` -- verbatim, cited lines the character actually spoke in the
    source, which is the richest read on "how are they portrayed" without
    ever leaving the book (user ask 2026-09-07: make the Ask box worth
    having by drawing broadly on the character -- from the campaign's own
    material, not an outside web search / other books in a series, which
    would spoiler and contradict what these pages establish).

    `secrets` and `dm_notes` are deliberately never included -- those
    exist specifically to stay hidden from the player until earned in
    play, same rule app/api/world.py's _target_location_context already
    enforces for the Objective popup's own NPC formatting."""
    def _real(text: str | None) -> bool:
        t = (text or "").strip()
        return bool(t) and t.lower() not in ("unknown.", "unknown")

    lines = [f"Name: {npc.name}"]
    bits = [b for b in (npc.race, npc.npc_class) if b]
    if bits:
        lines.append(f"Race/class: {' '.join(bits)}")
    if npc.faction:
        lines.append(f"Faction: {npc.faction}")
    if npc.alignment and npc.alignment != "True Neutral":
        lines.append(f"Alignment: {npc.alignment}")
    for label, key in (("Personality", "traits"), ("Ideals", "ideals"),
                       ("Bonds", "bonds"), ("Flaws", "flaws")):
        val = (npc.personality or {}).get(key, "")
        if _real(val):
            lines.append(f"{label}: {val}")
    if _real(npc.history):
        lines.append(f"History: {npc.history}")
    real_goals = [g for g in (npc.goals or []) if _real(g)]
    if real_goals:
        lines.append("Goals: " + "; ".join(real_goals))
    quotes = [q for q in (npc.notable_quotes or []) if _real(getattr(q, "text", ""))]
    if quotes:
        lines.append("Things they have said (verbatim, from the source):")
        for q in quotes[:8]:
            cite = f" ({q.citation})" if _real(getattr(q, "citation", "")) else ""
            lines.append(f'  - "{q.text.strip().strip(chr(34))}"{cite}')
    if not npc.is_alive:
        lines.append("(This character is dead.)")
    return "\n".join(lines)


@npc_router.post("/{npc_id}/question")
async def ask_npc_question(npc_id: int, body: NpcQuestionRequest, request: Request):
    """Answer a player's out-of-character question about one NPC -- the
    NPC info popup's "Ask a question" box. Mirrors app/api/world.py's
    ask_objective_question exactly: a single, non-streamed LLM call
    (prompts/npc_question.txt) grounded only in this NPC's own facts (see
    _npc_facts_block -- never `secrets`) plus the current story objective
    and recent session events, with an explicit instruction to say "not
    established" rather than invent. Not a narration turn, not that NPC
    speaking in character, nothing shown to other players."""
    from app.db.repositories.campaign import CampaignRepository, SessionRepository
    from app.db.repositories.character import QuestRepository as _QuestRepository
    from app.world.story_progress import current_objective_detail
    from app.llm.prompt_loader import load_prompt

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty")

    async with get_db() as db:
        npc = await NPCRepository(db).get(npc_id)
        if not npc:
            raise HTTPException(status_code=404, detail="NPC not found")
        campaign = await CampaignRepository(db).get(npc.campaign_id)
        quests = await _QuestRepository(db).list_for_campaign(npc.campaign_id, discovered_only=False)
        detail = current_objective_detail(quests) or {}
        session = await SessionRepository(db).get_active(npc.campaign_id)
        recent_events = []
        if session:
            recent_events = await SessionRepository(db).get_recent_events(
                session.id, limit=10, character_id=body.character_id,
            )

    events_str = (
        "\n".join(f"- {e['event_type'].upper()}: {e['description']}" for e in recent_events)
        or "(none yet)"
    )
    prompt = load_prompt("npc_question.txt").format(
        campaign_name=campaign.name if campaign else "this campaign",
        npc_name=npc.name,
        npc_facts=_npc_facts_block(npc),
        objective=detail.get("objective") or "(nothing currently active)",
        recent_events=events_str,
        question=question,
    )
    llm = request.app.state.llm
    answer = await llm.chat([{"role": "user", "content": prompt}], temperature=0.2)
    return {"answer": answer.strip()}


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
@item_router.post("/", response_model=Item)
async def create_item(data: ItemCreate):
    async with get_db() as db:
        repo = ItemRepository(db)
        return await repo.create(data)


@item_router.get("/owner/{owner_type}/{owner_id}", response_model=list[Item])
async def list_items_for_owner(owner_type: str, owner_id: int):
    async with get_db() as db:
        repo = ItemRepository(db)
        return await repo.list_for_owner(owner_type, owner_id)


@item_router.get("/campaign/{campaign_id}", response_model=list[Item])
async def list_items_for_campaign(campaign_id: int):
    async with get_db() as db:
        repo = ItemRepository(db)
        return await repo.list_for_campaign(campaign_id)


@item_router.patch("/{item_id}/transfer")
async def transfer_item(item_id: int, body: dict[str, Any]):
    owner_type = body.get("owner_type")
    owner_id = body.get("owner_id")
    if not owner_type or owner_id is None:
        raise HTTPException(status_code=422, detail="owner_type and owner_id required")
    async with get_db() as db:
        repo = ItemRepository(db)
        await repo.transfer(item_id, owner_type, owner_id)
    return {"success": True}


async def _advance_on_pickup(character_id: int, event_bus: Any) -> list[str]:
    """Taking a thing can complete a `has_item` story step. Move the story on here, so the player isn't left on the
    old objective (and refused at the next door) until they happen to type something."""
    try:
        from app.db.repositories.campaign import SessionRepository
        from app.world.chapters import apply_advance_steps, get_campaign_chapters, get_current_chapter_index
        from app.world.story_progress import TurnContext, advance_story

        async with get_db() as db:
            character = await CharacterRepository(db).get(character_id)
            campaign_id = character.campaign_id
            chapters = await get_campaign_chapters(db, campaign_id)
            index = await get_current_chapter_index(db, campaign_id) if chapters else 0
            held = [it.name for it in await ItemRepository(db).list_for_owner("player", character_id)]
            advanced = await advance_story(db, campaign_id, TurnContext(
                location_id=character.current_location or "", items_held=held,
                chapter=chapters[index] if 0 <= index < len(chapters) else ""))
            if not advanced:
                return []
            await db.commit()
            session = await SessionRepository(db).get_active(campaign_id)
            return await apply_advance_steps(db, campaign_id, character_id, advanced,
                                             session_id=session.id if session else None, event_bus=event_bus)
    except Exception as exc:
        logger.warning("Story progression error on take (non-fatal): %s", exc)
        return []


@item_router.post("/{item_id}/take")
async def take_item(item_id: int, body: dict[str, Any], request: Request):
    """Pick up an item lying at the requesting character's current
    location. Validated: the item must actually be on the ground
    (owner_type='location') at the same location the character is in --
    you can't take an item from a location you aren't at."""
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id required")

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        item_repo = ItemRepository(db)

        character = await char_repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")

        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")

        location_row_id = await item_repo.resolve_location_row_id(
            character.campaign_id, character.current_location
        )
        if item.owner_type != "location" or item.owner_id != location_row_id:
            raise HTTPException(
                status_code=400,
                detail="Item is not lying at your current location",
            )

        # Coins don't take up a slot (MAX_INVENTORY_ITEMS' own docstring),
        # so a coin purse is always pickupable regardless of how full the
        # rest of the inventory is.
        if item.item_type != "currency":
            carried = await item_repo.count_non_currency_for_owner("player", character_id)
            if carried >= MAX_INVENTORY_ITEMS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{character.name}'s inventory is full "
                        f"({MAX_INVENTORY_ITEMS} items) -- drop or give something away first."
                    ),
                )

        await item_repo.transfer(item_id, "player", character_id)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(character.campaign_id, {
            "type": "item_taken",
            "character_id": character_id,
            "character_name": character.name,
            "location_id": character.current_location,
            "item_id": item_id,
            "item_name": item.name,
        })

    return {"success": True, "notices": await _advance_on_pickup(character_id, event_bus)}


@item_router.post("/{item_id}/drop")
async def drop_item(item_id: int, body: dict[str, Any], request: Request):
    """Drop an owned item onto the ground at the character's current
    location. Must currently be owned by the requesting character --
    tighter than the generic transfer endpoint, which has no ownership
    check at all."""
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id required")

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        item_repo = ItemRepository(db)

        character = await char_repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")

        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        if item.owner_type != "player" or item.owner_id != character_id:
            raise HTTPException(status_code=400, detail="You do not own this item")

        location_row_id = await item_repo.resolve_location_row_id(
            character.campaign_id, character.current_location
        )
        if location_row_id is None:
            raise HTTPException(status_code=400, detail="Current location has no map entry")

        await item_repo.transfer(item_id, "location", location_row_id)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(character.campaign_id, {
            "type": "item_dropped",
            "character_id": character_id,
            "character_name": character.name,
            "location_id": character.current_location,
            "item_id": item_id,
            "item_name": item.name,
        })

    return {"success": True}


@item_router.post("/{item_id}/give")
async def give_item(item_id: int, body: dict[str, Any], request: Request):
    """Give an owned item directly to another co-located player or NPC."""
    character_id = body.get("character_id")
    to_type = body.get("to_type")  # "player" or "npc"
    to_id = body.get("to_id")
    if not character_id or to_type not in ("player", "npc") or to_id is None:
        raise HTTPException(
            status_code=422,
            detail="character_id, to_type ('player'|'npc'), and to_id are required",
        )

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        npc_repo = NPCRepository(db)
        item_repo = ItemRepository(db)

        character = await char_repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")

        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        if item.owner_type != "player" or item.owner_id != character_id:
            raise HTTPException(status_code=400, detail="You do not own this item")

        recipient = await char_repo.get(to_id) if to_type == "player" else await npc_repo.get(to_id)
        if not recipient:
            raise HTTPException(status_code=404, detail="Recipient not found")

        recipient_location = (
            recipient.current_location if to_type == "player" else recipient.location
        )
        if recipient_location != character.current_location:
            raise HTTPException(status_code=400, detail="Recipient is not at your current location")

        if to_type == "player" and item.item_type != "currency":
            carried = await item_repo.count_non_currency_for_owner("player", to_id)
            if carried >= MAX_INVENTORY_ITEMS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{recipient.name}'s inventory is full "
                        f"({MAX_INVENTORY_ITEMS} items) -- they need to drop or give "
                        "something away first."
                    ),
                )

        await item_repo.transfer(item_id, to_type, to_id)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(character.campaign_id, {
            "type": "item_given",
            "character_id": character_id,
            "character_name": character.name,
            "location_id": character.current_location,
            "item_id": item_id,
            "item_name": item.name,
            "to_type": to_type,
            "to_id": to_id,
            "to_name": recipient.name,
        })

    return {"success": True}


@npc_router.post("/{npc_id}/shop/buy")
async def shop_buy(npc_id: int, body: dict[str, Any], request: Request):
    """Buy an item a VENDOR owns (app/core/vendors.py: class Merchant,
    Shopkeeper, ...). An ordinary NPC's pockets are not a storefront, so
    anyone else is refused. Price is the item's full
    value_cp times its quantity, paid as one stack -- there's no partial
    purchase of a stacked item."""
    character_id = body.get("character_id")
    item_id = body.get("item_id")
    if not character_id or not item_id:
        raise HTTPException(status_code=422, detail="character_id and item_id are required")

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        npc_repo = NPCRepository(db)
        item_repo = ItemRepository(db)

        character = await char_repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        npc = await npc_repo.get(npc_id)
        if not npc:
            raise HTTPException(status_code=404, detail="NPC not found")
        if not is_vendor(npc.npc_class):
            raise HTTPException(status_code=400, detail=f"{npc.name} is not a vendor")
        if npc.location != character.current_location:
            raise HTTPException(status_code=400, detail="You are not at this NPC's location")

        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        if item.owner_type != "npc" or item.owner_id != npc_id:
            raise HTTPException(status_code=400, detail="This NPC does not have that item")

        if item.item_type != "currency":
            carried = await item_repo.count_non_currency_for_owner("player", character_id)
            if carried >= MAX_INVENTORY_ITEMS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{character.name}'s inventory is full "
                        f"({MAX_INVENTORY_ITEMS} items) -- drop or give something away first."
                    ),
                )

        price_cp = item.value_cp * item.quantity
        total_cp = currency_to_cp(character.currency)
        if total_cp < price_cp:
            raise HTTPException(status_code=400, detail=f"{character.name} cannot afford this.")

        await char_repo.set_currency(character_id, cp_to_currency(total_cp - price_cp))
        await item_repo.transfer(item_id, "player", character_id)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(character.campaign_id, {
            "type": "item_bought",
            "character_id": character_id,
            "character_name": character.name,
            "npc_id": npc_id,
            "item_id": item_id,
            "item_name": item.name,
            "price_cp": price_cp,
        })

    return {"success": True, "price_cp": price_cp}


@npc_router.post("/{npc_id}/shop/sell")
async def shop_sell(npc_id: int, body: dict[str, Any], request: Request):
    """Sell an owned item to a co-located VENDOR, at half its value_cp
    (rounded down) -- standard shop-buys-at-a-discount convention, and
    prevents a buy-then-resell profit loop."""
    character_id = body.get("character_id")
    item_id = body.get("item_id")
    if not character_id or not item_id:
        raise HTTPException(status_code=422, detail="character_id and item_id are required")

    async with get_db() as db:
        char_repo = CharacterRepository(db)
        npc_repo = NPCRepository(db)
        item_repo = ItemRepository(db)

        character = await char_repo.get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        npc = await npc_repo.get(npc_id)
        if not npc:
            raise HTTPException(status_code=404, detail="NPC not found")
        if not is_vendor(npc.npc_class):
            raise HTTPException(status_code=400, detail=f"{npc.name} is not a vendor")
        if npc.location != character.current_location:
            raise HTTPException(status_code=400, detail="You are not at this NPC's location")

        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        if item.owner_type != "player" or item.owner_id != character_id:
            raise HTTPException(status_code=400, detail="You do not own this item")

        price_cp = (item.value_cp * item.quantity) // 2
        if price_cp <= 0:
            # A zero-value item (a keepsake, an improvised object, a broken
            # trinket) -- don't let the player hand it over for nothing and
            # wonder where their coin went. Refuse the sale outright.
            raise HTTPException(
                status_code=400,
                detail=f"The vendor won't give you anything for the {item.name}.",
            )
        total_cp = currency_to_cp(character.currency)

        await char_repo.set_currency(character_id, cp_to_currency(total_cp + price_cp))
        await item_repo.transfer(item_id, "npc", npc_id)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus:
        await event_bus.publish(character.campaign_id, {
            "type": "item_sold",
            "character_id": character_id,
            "character_name": character.name,
            "npc_id": npc_id,
            "item_id": item_id,
            "item_name": item.name,
            "price_cp": price_cp,
        })

    return {"success": True, "price_cp": price_cp}


@item_router.post("/{item_id}/equip")
async def equip_item(item_id: int, body: dict[str, Any]):
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id required")
    async with get_db() as db:
        item_repo = ItemRepository(db)
        char_repo = CharacterRepository(db)
        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        char = await char_repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")

        # A weapon only actually swings if there's an attack left to swing
        # it with -- combat only ever uses one PRIMARY equipped weapon's
        # stats per normal attack (effective_attack_stats takes the best
        # non-broken one), plus optionally one more as an off-hand weapon
        # for the opt-in "attack_dual" two-weapon-fighting action
        # (app.core.items.off_hand_equipped_weapon) -- so a level-1
        # character with 3+ equipped weapons still got no benefit from the
        # third, just a UI lie that they were "wielding" more than they
        # could ever actually use. Capped at max(2, attacks_per_turn) --
        # attacks_per_turn is 1 normally (2+ for an Extra-Attack class at
        # level 5+), but true two-weapon fighting is a level-1 option in
        # 5e (not gated behind Extra Attack), so the floor of 2 is what
        # lets a fresh character equip a genuine second weapon (e.g.
        # Alden's Silver Sword + Steel Sword) at all.
        item_props = item.properties or infer_item_properties(item.name, item.item_type)
        if (item_props.get("item_type") or item.item_type) == "weapon":
            equipped_now = await item_repo.get_equipped_for_owner("player", character_id)
            equipped_weapons = [
                i for i in equipped_now
                if i.id != item_id
                and (
                    (i.properties or infer_item_properties(i.name, i.item_type)).get("item_type")
                    or i.item_type
                ) == "weapon"
            ]
            max_weapons = max(2, attacks_per_turn(char.character_class, char.level))
            if len(equipped_weapons) >= max_weapons:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{char.name} can only wield {max_weapons} weapon"
                        f"{'s' if max_weapons != 1 else ''} at once "
                        f"({max_weapons} attack{'s' if max_weapons != 1 else ''} per round). "
                        "Unequip another weapon first."
                    ),
                )

        await item_repo.equip(item_id)
        # Recompute AC from ALL currently-equipped, non-broken armor/shields
        # (app.core.items.effective_ac -- the same helper combat uses) rather
        # than just adding this one item's bonus, so multiple pieces and
        # broken items are handled consistently in exactly one place.
        equipped = await item_repo.get_equipped_for_owner("player", character_id)
        new_ac = effective_ac(char.dex_score, equipped)
        await db.execute(
            "UPDATE player_characters SET armor_class = ? WHERE id = ?",
            (new_ac, character_id),
        )
        await db.commit()

    return {"success": True, "message": f"{item.name} equipped (AC → {new_ac})", "new_ac": new_ac}


@item_router.post("/{item_id}/unequip")
async def unequip_item(item_id: int):
    async with get_db() as db:
        item_repo = ItemRepository(db)
        char_repo = CharacterRepository(db)
        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        await item_repo.unequip(item_id)

        # Recompute and persist AC from whatever's still equipped -- this
        # was previously missing entirely, so unequipping armor left the
        # character's AC permanently inflated by the removed item's bonus.
        new_ac = None
        if item.owner_type == "player":
            char = await char_repo.get(item.owner_id)
            if char:
                equipped = await item_repo.get_equipped_for_owner("player", item.owner_id)
                new_ac = effective_ac(char.dex_score, equipped)
                await db.execute(
                    "UPDATE player_characters SET armor_class = ? WHERE id = ?",
                    (new_ac, item.owner_id),
                )
                await db.commit()

    msg = f"{item.name} unequipped"
    if new_ac is not None:
        msg += f" (AC → {new_ac})"
    return {"success": True, "message": msg, "new_ac": new_ac}


@item_router.post("/{item_id}/use")
async def use_item(item_id: int, body: dict[str, Any]):
    """Use a consumable item (e.g. potion). Applies effect and decrements quantity."""
    from app.core.items import roll_potion_effect, COMBAT_BUFF_EFFECTS
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id required")
    async with get_db() as db:
        item_repo = ItemRepository(db)
        char_repo = CharacterRepository(db)
        item = await item_repo.get(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        char = await char_repo.get(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")

        props = item.properties or infer_item_properties(item.name, item.item_type)
        resolved_type = props.get("item_type") or item.item_type or "misc"

        hp_change = 0
        already_removed = False
        message = f"{item.name} used."
        if resolved_type == "currency":
            # A picked-up stack of coins just sat in the inventory list as
            # an inert item -- its value never actually reached the "Coin"
            # summary line, which reads only from player_characters.currency.
            # Opening it here adds the full pp/gp/ep/sp/cp breakdown (not
            # just gp) to that balance, for the WHOLE stack at once.
            #
            # value_cp is a PER-UNIT price (same convention as every other
            # item -- app/core/loot.py's "Gold Coins" template is value_cp=
            # 100, quantity_range=(5,30)), so crediting value_cp alone and
            # then consume()'s ordinary decrement-by-1 undercounted a
            # stack's value by a factor of its quantity AND required
            # opening it once per coin to fully cash in. Confirmed real:
            # picking up 20 gold coins and having to click Open 20 times.
            # A coin stack has no reason to be partially opened, so this
            # always removes the whole item regardless of quantity
            # (ItemRepository.delete, not consume).
            from app.core.rules import cp_to_currency
            gained = cp_to_currency(item.value_cp * item.quantity)
            await char_repo.update_currency(character_id, gained)
            await item_repo.delete(item_id)
            already_removed = True
            # Highest denomination first (pp > gp > ep > sp > cp), not
            # dict-insertion order, so the message reads the way currency
            # is normally listed everywhere else in the UI.
            parts = [f"{gained[k]}{k}" for k in ("pp", "gp", "ep", "sp", "cp") if gained[k]]
            message = f"Opened {item.name}: +{', '.join(parts) or '0 cp'}."
        elif resolved_type == "potion":
            effect = roll_potion_effect(props)
            if effect["effect_type"] == "heal":
                new_hp = min(char.max_hp, char.hp + effect["amount"])
                hp_change = new_hp - char.hp
                await char_repo.update_hp(character_id, new_hp)
                message = f"Healed {hp_change} HP (rolled {props.get('dice', '?')})"
            elif effect["effect_type"] in COMBAT_BUFF_EFFECTS:
                buff = dict(COMBAT_BUFF_EFFECTS[effect["effect_type"]])
                buff["name"] = item.name
                await char_repo.add_active_effect(character_id, buff)
                parts = []
                if buff.get("attack_bonus"):
                    parts.append(f"+{buff['attack_bonus']} attack")
                if buff.get("damage_bonus"):
                    parts.append(f"+{buff['damage_bonus']} damage")
                if buff.get("ac_bonus"):
                    parts.append(f"+{buff['ac_bonus']} AC")
                if buff.get("damage_resistance_pct"):
                    parts.append(f"{buff['damage_resistance_pct']}% damage resistance")
                message = (
                    f"{item.name}: {', '.join(parts)} until the end of the next encounter."
                )
            else:
                message = f"{effect['effect_type'].replace('_', ' ').title()} effect applied."
        elif props.get("cures_creature_name_contains"):
            # A curse-breaking item (PHASES.md Phase 40, e.g. a Remove
            # Curse scroll) only does anything through CombatManager.
            # _resolve_use_item, which needs a live combatant target_id --
            # this endpoint has no such concept at all. Without this
            # check, this generic "use" path fell through to the else
            # branch below: a plain "X used." message plus consume(),
            # silently wasting the item's one real use with zero effect
            # -- the exact kind of trap a single-use quest item must
            # never be allowed to fall into.
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{item.name} only works used against a specific creature in "
                    "combat -- select it as a combat action, not from here."
                ),
            )
        if not already_removed:
            await item_repo.consume(item_id)

    char = await _reload(character_id)
    return {"success": True, "message": message, "hp_change": hp_change, "character": char}


@item_router.delete("/{item_id}")
async def delete_item(item_id: int):
    async with get_db() as db:
        repo = ItemRepository(db)
        await repo.delete(item_id)
    return {"success": True}


@item_router.patch("/{item_id}", response_model=Item)
async def update_item(item_id: int, data: ItemUpdate):
    async with get_db() as db:
        repo = ItemRepository(db)
        item = await repo.update(item_id, data)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return item


# ---------------------------------------------------------------------------
# Quests
# ---------------------------------------------------------------------------

async def _translate_quests_batch(quests: list[Quest], target_lang: str, llm) -> list[Quest]:
    """Translate every quest's player-facing text (name/description/
    world_consequences/stage descriptions) for display, across the WHOLE
    list in as few LLM calls as possible (see translate_batch_from_english)
    -- translating each field with its own live call made a fresh
    non-English campaign's Quests panel take minutes to load (confirmed
    real: one call per quest name, per description, per stage...). The
    stored quest rows are left untouched -- only the response the player
    sees is translated, same translate-at-the-boundary rule as everywhere
    else (see app/agents/narrator.py's process_action)."""
    from app.agents.translation import translate_batch_from_english

    # Flatten every translatable field across every quest into one list,
    # remembering where each entry came from so the results can be
    # rebuilt per-quest afterward. Empty fields are skipped entirely --
    # translate_batch_from_english would pass them through untranslated
    # anyway, but there's no reason to give them a slot at all.
    slots: list[tuple[int, str, int | None]] = []  # (quest_index, field, stage_index)
    texts: list[str] = []

    def _add(qi: int, field: str, text: str, stage_i: int | None = None) -> None:
        if text:
            slots.append((qi, field, stage_i))
            texts.append(text)

    for qi, q in enumerate(quests):
        _add(qi, "name", q.name)
        _add(qi, "description", q.description)
        _add(qi, "world_consequences", q.world_consequences)
        for si, stage in enumerate(q.stages):
            _add(qi, "stage", stage.description, si)

    translated = await translate_batch_from_english(texts, target_lang, llm)

    updates: list[dict] = [{"stages": list(q.stages)} for q in quests]
    for (qi, field, stage_i), value in zip(slots, translated):
        if field == "stage":
            stages = updates[qi]["stages"]
            stages[stage_i] = stages[stage_i].model_copy(update={"description": value})
        else:
            updates[qi][field] = value

    return [q.model_copy(update=updates[qi]) for qi, q in enumerate(quests)]


@quest_router.post("/", response_model=Quest)
async def create_quest(data: QuestCreate):
    async with get_db() as db:
        repo = QuestRepository(db)
        try:
            return await repo.create(data)
        except aiosqlite.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="A quest with that name already exists in this campaign",
            )


@quest_router.get("/campaign/{campaign_id}", response_model=list[Quest])
async def list_quests(
    campaign_id: int,
    request: Request,
    status: str | None = None,
    include_undiscovered: bool = False,
):
    """List quests. By default only quests the party has discovered are
    returned (matching what the Quests panel should show players); pass
    include_undiscovered=true for admin/debug tooling that needs everything.

    Player-facing quest text is translated to the campaign's output
    language here (see _translate_quests_batch) -- the
    include_undiscovered=true path (the world editor) deliberately skips
    this so the campaign creator always edits the authored English, never
    a translation."""
    async with get_db() as db:
        repo = QuestRepository(db)
        quests = await repo.list_for_campaign(
            campaign_id, status, discovered_only=not include_undiscovered
        )
        if include_undiscovered:
            return quests
        lang = await get_campaign_language(db, campaign_id)
    if not lang.translate_output:
        return quests
    llm = request.app.state.llm
    return await _translate_quests_batch(quests, lang.output, llm)


@quest_router.get("/{quest_id}", response_model=Quest)
async def get_quest(quest_id: int):
    async with get_db() as db:
        repo = QuestRepository(db)
        quest = await repo.get(quest_id)
    if not quest:
        raise HTTPException(status_code=404, detail="Quest not found")
    return quest


@quest_router.post("/{quest_id}/complete")
async def complete_quest(quest_id: int):
    async with get_db() as db:
        repo = QuestRepository(db)
        await repo.complete(quest_id)
    return {"success": True}


@quest_router.post("/{quest_id}/fail")
async def fail_quest(quest_id: int):
    async with get_db() as db:
        repo = QuestRepository(db)
        await repo.fail(quest_id)
    return {"success": True}


@quest_router.patch("/{quest_id}", response_model=Quest)
async def update_quest(quest_id: int, data: QuestUpdate):
    async with get_db() as db:
        repo = QuestRepository(db)
        if not await repo.get(quest_id):
            raise HTTPException(status_code=404, detail="Quest not found")
        try:
            return await repo.update(quest_id, data)
        except aiosqlite.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="A quest with that name already exists in this campaign",
            )


@quest_router.delete("/{quest_id}")
async def delete_quest(quest_id: int):
    async with get_db() as db:
        repo = QuestRepository(db)
        if not await repo.get(quest_id):
            raise HTTPException(status_code=404, detail="Quest not found")
        await repo.delete(quest_id)
    return {"success": True}
