"""Combat encounter API."""

from __future__ import annotations
import asyncio
import json
import logging
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.world import party
from app.config import get_config
from app.core.dice import ability_check
from app.core.items import infer_item_properties
from app.db.database import get_db
from app.db.repositories.combat import CombatRepository
from app.db.repositories.campaign import SessionRepository
from app.db.repositories.character import CharacterRepository, ItemRepository, NPCRepository
from app.db.repositories.world import LocationRepository
from app.models.combat import StartEncounterRequest, CombatActionRequest
from app.agents.narrator import strip_narration_markup
from app.llm.prompts import combat_narrator_system, combat_turn_context
from app.agents.genre_classifier import get_campaign_genre

logger = logging.getLogger(__name__)

from app.world.settled_fights import settle, settled_opponents

router = APIRouter(prefix="/api/combat", tags=["combat"])

# ---------------------------------------------------------------------------
# Combat-turn narration guard (PHASES.md Phase 57)
# ---------------------------------------------------------------------------
# A separate LLM call from app/agents/narrator.py's process_action (which
# has five deterministic guards of its own) -- confirmed live, this path had
# none: a combat-turn narration hallucinated a full defeat/respawn sequence
# ("you collapse... wake up back where the adventure began") including a
# fabricated damage number ("21 points of damage"), on a round where the
# character was never actually defeated (no TurnResult this round had
# respawned_players set). Same "check the actual output against real data"
# principle as every other guard in this codebase.

# COMBAT_NARRATOR_SYSTEM's own rule: "Do NOT add dice rolls, HP values, or
# numbers -- those are already resolved." A well-formed response should
# never need digits at all for prose narration, but a bare digit alone is
# too broad a check on its own -- a combatant's own display name can
# legitimately contain one (Phase 39's NPC-collision fix disambiguates
# same-named monsters as "bandit 2", "wraith (3)", etc.), so this looks for
# damage/HP/dice-roll phrasing specifically instead of any digit anywhere.
_STATED_NUMBER_RE = re.compile(
    r"\b\d+\s*(?:points?\s+of\s+)?(?:damage|hp|hit points?)\b|"
    r"\bhp\s*:?\s*\d+|\bd20\b|\b\d+d\d+\b|\bdc\s*\d+\b|\bac\s*\d+\b",
    re.IGNORECASE,
)

# A real defeat/respawn is narrated with a specific, distinctive concept:
# returning to the adventure's actual starting point (COMBAT_NARRATOR_SYSTEM's
# own instructions tell the model to say the character "wakes up back where
# the adventure began" for a genuine one, and -- confirmed live -- the model
# reaches for that same "adventure began/start" framing even when
# hallucinating a fake one, just phrased differently each time: "you wake up
# back where the adventure began" one turn, "you find yourself back at the
# start of the adventure" the next). Earlier drafts tried combining generic
# unconsciousness words instead ("collapse" near "consciousness"/"darkness")
# and missed the second phrasing entirely, since the words didn't appear in
# the expected order/proximity -- the "adventure began/start" reference
# itself is the reliable signal: it is not something ordinary hit/miss/near-
# death combat prose would ever say on its own, unlike "collapse" or
# "darkness", which show up in plenty of legitimate dramatic-but-not-a-
# defeat text.
_FALSE_DEFEAT_CUE_RE = re.compile(
    r"\badventure\s+(?:began|begins|beginning|started|starting)\b|"
    r"\b(?:start|beginning)\s+of\s+(?:the\s+|this\s+)?adventure\b|"
    r"\bback\s+(?:at|to)\s+where\s+(?:you|the\s+\w+)\s+(?:started|began)\b",
    re.IGNORECASE,
)


def detect_combat_narration_hallucination(hints: list[str], full_response: str) -> str | None:
    """Returns a short reason string if this turn's combat narration
    violates its own no-numbers rule, or claims a defeat/respawn that this
    turn's real TurnResult hints don't actually support. None if the
    narration looks fine."""
    if _STATED_NUMBER_RE.search(full_response):
        return "stated a bare damage/HP/dice number despite the no-numbers rule"
    # A pending-choice DEFEATED hint ("must choose where to wake up") is
    # NOT an already-resolved respawn -- the character hasn't woken up
    # anywhere yet, so "adventure began/started" phrasing is just as false
    # here as when there was no DEFEATED hint at all. Only an immediate-
    # respawn hint (the old "wakes up back... where the adventure began"
    # wording) actually earns that phrasing.
    real_defeat = any("DEFEATED:" in h and "must choose" not in h for h in hints)
    if not real_defeat and _FALSE_DEFEAT_CUE_RE.search(full_response):
        return "narrated a defeat/respawn that did not actually happen this turn"
    return None


def _deterministic_combat_narration(turn_results: list) -> str:
    """Plain, code-built description of this turn's real combat outcomes --
    used in place of the LLM's own text when the guard above catches a
    violation, matching the same pattern as every other deterministic
    guard fallback in this codebase (e.g. app/agents/narrator.py's
    _deterministic_encounter_onset). Built entirely from the real
    TurnResult data already resolved this turn -- no numbers, so it can't
    itself restate one, and no defeat is ever claimed unless
    respawned_players actually says so."""
    sentences: list[str] = []
    for r in turn_results:
        if r.action_type == "use_item":
            if r.cured_target_name:
                item = r.cure_item_name or "the item"
                sentences.append(f"{r.actor_name} uses {item} on {r.cured_target_name}, breaking the curse.")
            else:
                item = r.cure_item_name or "the item"
                sentences.append(f"{r.actor_name} tries to use {item}, but nothing happens.")
        elif r.action_type == "disengage":
            sentences.append(f"{r.actor_name} breaks off from the fight and pulls back. The enemies do not pursue.")
        elif r.action_type != "attack":
            sentences.append(f"{r.actor_name} takes an action.")
        elif r.target_name == "(out of ammo)":
            sentences.append(f"{r.actor_name} is out of ammunition and cannot fire.")
        elif r.target_name == "(no target)":
            sentences.append(f"{r.actor_name} has no target to attack.")
        elif r.hit is False:
            sentences.append(f"{r.actor_name} attacks {r.target_name}, but misses.")
        else:
            verb = "lands a solid hit on" if not r.critical else "lands a devastating blow on"
            sentences.append(f"{r.actor_name} {verb} {r.target_name}.")
            if r.target_died:
                sentences.append(f"{r.target_name} falls, dead.")
            elif r.target_unconscious:
                sentences.append(f"{r.target_name} drops, unconscious.")
        if r.respawned_players:
            where = f" at {r.respawn_location_name}" if r.respawn_location_name else ""
            verb = "is" if len(r.respawned_players) == 1 else "are"
            sentences.append(
                f"{', '.join(r.respawned_players)} {verb} defeated and wake up{where}, wounds healed."
            )
        if r.respawn_choice_pending:
            names = ", ".join(p["character_name"] for p in r.respawn_choice_pending)
            verb = "is" if len(r.respawn_choice_pending) == 1 else "are"
            sentences.append(f"{names} {verb} defeated and must choose where to wake up.")
    return " ".join(sentences) or "The fight continues."


async def _publish_respawns(
    event_bus: Any, campaign_id: int | None, names: list[str], location_name: str | None
) -> None:
    """Broadcast a defeated character's respawn to every other connected
    client in the campaign -- user's explicit ask: anyone else playing
    needs to know a party member was defeated and woke up back at the
    start, not just the acting player's own client. Campaign-wide rather
    than location-scoped (unlike player_move's arrival/departure messages)
    since a character vanishing from wherever they were and reappearing at
    the start is relevant regardless of where another player currently is.
    """
    if not (event_bus and campaign_id is not None and names):
        return
    for name in names:
        await event_bus.publish(campaign_id, {
            "type": "player_respawned",
            "character_name": name,
            "location_name": location_name,
        })


async def _publish_respawn_choice_pending(
    event_bus: Any, campaign_id: int | None, pending: list[dict],
) -> None:
    """Broadcast that a defeated character is awaiting a respawn choice --
    the pending-choice counterpart to _publish_respawns above, same
    "everyone in the campaign should know" reasoning. Fires once here
    (when the choice is staged), not again when it's resolved -- the actual
    wake-up still gets its own player_respawned broadcast from
    app/api/characters.py's respawn-choice endpoint once they pick."""
    if not (event_bus and campaign_id is not None and pending):
        return
    for p in pending:
        await event_bus.publish(campaign_id, {
            "type": "player_defeated_awaiting_respawn_choice",
            "character_name": p["character_name"],
        })


def _first_respawn_location_name(results: list[Any]) -> str | None:
    return next((r.respawn_location_name for r in results if r.respawn_location_name), None)


def _roll_details(results: list[Any]) -> list[dict[str, Any]]:
    """Per-attack dice breakdown for the frontend's optional (default-hidden)
    dice-log pane. The combat narrator never sees numbers (see
    COMBAT_NARRATOR_SYSTEM), so this quantitative view is carried in the
    structured response instead. Non-attack turns (dodge, dash, ...) and
    turns with no roll are skipped."""
    out: list[dict[str, Any]] = []
    for r in results:
        if r.action_type not in ("attack", "attack_nonlethal") or r.attack_d20 is None:
            continue
        out.append({
            "actor": r.actor_name,
            "actor_type": r.actor_type,
            "target": r.target_name,
            "weapon": r.weapon_name,
            # Carried so the frontend can pick a hit/miss sound effect that
            # actually matches the weapon in hand (a blade's clang vs. a
            # mace's thud vs. a bow's twang) instead of one generic sound --
            # see playCombatSoundsForRolls() in static/js/app.js.
            "damage_type": r.damage_type,
            "weapon_ranged": r.weapon_ranged,
            "d20": r.attack_d20,
            "attack_mod": r.attack_mod,
            "attack_total": r.attack_roll,
            "vs_ac": r.attack_vs_ac,
            "hit": r.hit,
            "critical": r.critical,
            "fumble": r.fumble,
            "damage_dice": r.damage_dice_notation,
            "damage_rolls": list(r.damage_dice_rolls or []),
            "damage_bonus": r.damage_flat_bonus,
            "damage": r.damage,
            "damage_before_reduction": r.damage_before_reduction,
            "target_hp_before": r.target_hp_before,
            "target_hp_after": r.target_hp_after,
        })
    return out


async def _advance_story_after_encounter_resolution(
    campaign_id: int, character_id: int, *,
    event_bus: Any = None, session_id: int | None = None,
) -> list[str]:
    """Run advance_story right after an encounter is resolved (a combat
    win, app/api/combat.py's combat_action, or a successful alt_approach,
    attempt_alt_approach) so a quest stage gated on that encounter
    completes immediately -- instead of only whenever some LATER,
    unrelated turn happens to call advance_story next (process_action or
    move_character, the only other two call sites). Confirmed real: a
    mandatory tavern-brawl fight was won, its encounter correctly marked
    resolved (WorldEngine.mark_encounter_resolved), but the quest stage
    stayed incomplete -- "the quest did not complete after I won the
    battle" -- because nothing here had ever run advance_story to notice.

    Best-effort/non-fatal, same as every other post-combat side effect in
    this module -- a failure here shouldn't break the response the player
    is waiting on.

    Returns the player-facing notice lines from any chapter jump (the
    "── Chapter ──" / "the story moves forward" text), for the caller to
    stream. When `event_bus` is passed, a stage completed by this fight
    that jumps a chapter also publishes the `chapter_transition` event, so
    the player gets the "the story moves on" modal + relocation the same
    way a talked-to beat does -- rather than being silently teleported to
    the next scene with no explanation (confirmed real in a playtest: the
    diner firefight ended and Reed was on the capital carpet with no
    transition at all).
    """
    async with get_db() as db:
        if not await party.with_leader(db, campaign_id, character_id):
            return []
    from app.world.story_progress import TurnContext, advance_story
    from app.world.chapters import (
        apply_advance_steps, get_campaign_chapters, get_current_chapter_index,
    )

    async with get_db() as db:
        character = await CharacterRepository(db).get(character_id)
        if not character:
            return []
        campaign_chapters = await get_campaign_chapters(db, campaign_id)
        current_chapter_index = (
            await get_current_chapter_index(db, campaign_id) if campaign_chapters else 0
        )
        advanced = await advance_story(
            db, campaign_id,
            TurnContext(
                location_id=character.current_location or "",
                chapter=(
                    campaign_chapters[current_chapter_index]
                    if 0 <= current_chapter_index < len(campaign_chapters) else ""
                ),
            ),
        )
        await db.commit()
        if not advanced:
            return []
        # Shared with the narrator + advance-scene paths: applies the
        # relocation, drags companions along, syncs per-chapter NPCs, logs
        # the chapter_advance event, and (with event_bus) publishes
        # chapter_transition so the client shows the modal + auto-Look.
        return await apply_advance_steps(
            db, campaign_id, character_id, advanced,
            session_id=session_id, event_bus=event_bus,
        )


async def _resolve_matching_location_encounter(
    world: Any, campaign_id: int, character_id: int, defeated_names: set[str]
) -> None:
    """Fallback for a fight started via the generic POST /api/combat/start
    (enemy_npc_ids -- the "Start Combat" button letting a player pick any
    co-located NPC to fight) rather than start-location-encounter (the
    "Begin Encounter" button offered for a triggered on_enter encounter).

    Confirmed real: a player facing a visible, quest-relevant NPC (e.g.
    the wraith in the crypt, already visible in the room since nothing
    gates her presence at that point) via the generic Start Combat flow
    defeated her just as genuinely as fighting through Begin Encounter
    would have -- but active_encounter_outcomes_ was never stashed
    (that only happens in start-location-encounter), so
    _queue_encounter_outcome's own `if not raw_stashed: return` silently
    no-ops, and the encounter's `resolved` flag -- and the quest stage
    gated on it ("Attend to the subdued wraith...") -- never updates,
    even though she's already been dealt with.

    Matches by npc_participant name at the character's CURRENT location
    against the set of NPCs actually defeated/subdued this fight, and
    resolves the first still-unresolved on_enter encounter that matches.
    Deliberately does nothing when no match is found -- an unrelated
    fight (a wandering encounter, an NPC with no on_enter encounter tied
    to them at all) must never touch any location's encounter data.
    """
    async with get_db() as db:
        character = await CharacterRepository(db).get(character_id)
    if not character:
        return
    loc = await world.get_location(campaign_id, character.current_location)
    if not loc:
        return
    for enc in (loc.get("state") or {}).get("encounters", []):
        if enc.get("resolved"):
            continue
        participant = (enc.get("npc_participant") or "").strip()
        if participant and participant in defeated_names:
            try:
                await world.mark_encounter_resolved(
                    campaign_id, character.current_location, enc.get("id"),
                )
            except Exception as exc:
                logger.warning("Fallback encounter-resolved marking error: %s", exc)
            break


async def _queue_encounter_outcome(
    world: Any, campaign_id: int, character_id: int, victor: str | None,
    defeated_names: set[str] | None = None,
) -> None:
    """Surface an encounter's authored `outcomes` text (decisive_win/
    merciful_or_partial_win/loss_or_flight, from the Encounter Branches
    enrichment pass) once combat concludes, by queuing it as a world_event
    for the narrator's next turn (app/world/reactions.py's
    queue_world_event/drain_world_events -- already wired end-to-end into
    app/agents/narrator.py's process_action, just never fed anything from
    combat before this).

    Confirmed real: `outcomes` was loaded into the DB by
    app/campaign_loader/loader.py and then never read by anything at
    runtime -- a real fight's authored story consequence (e.g. an ally
    NPC's reaction once the encounter's actual threat is defeated) was
    silently discarded every time.

    Reads the copy start-location-encounter stashes under
    active_encounter_outcomes_<character_id> (last_encounter_<character_id>
    is already cleared by the time combat ends, so it can't be read here)
    and clears it regardless of whether a matching category was found, so
    a stale outcome can never leak into a later, unrelated fight.

    `defeated_names`, when given, is used ONLY as a fallback when no
    stash exists at all -- see _resolve_matching_location_encounter for
    why that path is needed (a fight started via the generic Start
    Combat button rather than Begin Encounter still needs to resolve the
    matching location encounter, just with no authored outcomes text to
    surface, since that text only ever comes from the stash).

    merciful_or_partial_win vs decisive_win, on a "players" victory, is
    decided by checking whether the encounter's own npc_participant is
    still alive -- true only when the fight ended via a nonlethal
    "attack_nonlethal" (app/combat/manager.py's _resolve_attack), which is
    the only way an npc target survives a fight the player won. Never
    guessed at from `victor` alone: a missed authored line costs nothing,
    a wrongly-surfaced one claiming the enemy was spared when they were
    actually killed (or vice versa) would contradict what really happened.

    Also marks the encounter genuinely RESOLVED (WorldEngine.
    mark_encounter_resolved) on a "players" victory -- the signal a quest
    stage's `location` trigger actually needs (see
    app/world/story_progress.py's _location_has_unresolved_mandatory_
    encounter), as opposed to `consumed`, which was already set back when
    the fight was merely narrated. Deliberately NOT marked resolved on a
    loss: the encounter is still genuinely unresolved then, and marking it
    otherwise would let the same location trigger fire for a fight the
    player never actually won. On a loss (or a flee -- both share the
    "loss_or_flight" category), the encounter IS un-consumed instead
    (WorldEngine.reopen_encounter_after_loss), so a future visit offers it
    again rather than leaving it permanently un-fightable -- see that
    method's own docstring for the real incident (a lost mandatory fight
    permanently blocking the rest of the quest chain) this closes.
    """
    # Once combat concludes -- win OR loss/flee -- this character is no
    # longer "held" by the location encounter, so drop the movement debt
    # it was carrying (owed_encounter_ / last_encounter_ / pending_entry_).
    #
    # On a loss: without this a defeated player who respawns and later
    # wanders back to that room is blocked from leaving by a debt for a
    # fight they can't restart. reopen_encounter_after_loss (below)
    # un-consumes the encounter so a fresh visit re-stages it cleanly.
    #
    # On a win: pending_entry_ still holds the (now-resolved) encounter
    # dict -- _pending_mandatory_encounter reads it and does NOT check
    # `resolved`, so the winner stays movement-locked at the room until an
    # unrelated narrator turn happens to clear pending_entry_. The
    # party-wide release (_release_other_characters_from_resolved_encounter,
    # via mark_encounter_resolved below) can't help here: it keys off
    # last_encounter_, which start-location-encounter already wiped.
    # Confirmed real in a Hunter playtest: won the tavern brawl, then
    # every exit refused with "Pockmarked Man is already upon them".
    for suffix in ("owed_encounter", "last_encounter", "pending_entry"):
        try:
            await world.set_state(campaign_id, f"{suffix}_{character_id}", "")
        except Exception as exc:
            logger.warning("Post-combat %s clear failed: %s", suffix, exc)

    key = f"active_encounter_outcomes_{character_id}"
    raw_stashed = await world.get_state(campaign_id, key)
    if not raw_stashed:
        if victor == "players" and defeated_names:
            await _resolve_matching_location_encounter(
                world, campaign_id, character_id, defeated_names,
            )
        return
    stashed = json.loads(raw_stashed)
    outcomes = stashed.get("outcomes") or {}
    npc_participant = (stashed.get("npc_participant") or "").strip()

    if victor == "players":
        category = "decisive_win"
        if npc_participant:
            async with get_db() as db:
                async with db.execute(
                    "SELECT is_alive FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                    (campaign_id, npc_participant),
                ) as cur:
                    row = await cur.fetchone()
            if row and row["is_alive"]:
                category = "merciful_or_partial_win"
        # "he cannot be killed here": the fight is won, but the story leaves no body behind
        if stashed.get("foes_survive") and stashed.get("location_id"):
            async with get_db() as db:
                await db.execute(
                    "DELETE FROM npcs WHERE campaign_id = ? AND location = ? AND is_combat_temp = 1 AND is_alive = 0",
                    (campaign_id, stashed["location_id"]))
                await db.commit()
        encounter_id = stashed.get("id")
        location_id = stashed.get("location_id")
        if encounter_id and location_id:
            try:
                await world.mark_encounter_resolved(campaign_id, location_id, encounter_id)
            except Exception as exc:
                logger.warning("Encounter-resolved marking error: %s", exc)
    else:
        category = "loss_or_flight"
        encounter_id = stashed.get("id")
        location_id = stashed.get("location_id")
        if encounter_id and location_id:
            try:
                await world.reopen_encounter_after_loss(campaign_id, location_id, encounter_id)
            except Exception as exc:
                logger.warning("Encounter-reopen-after-loss error: %s", exc)

    text = (outcomes.get(category) or "").strip()
    if text:
        from app.world.reactions import ReactionEngine
        await ReactionEngine().queue_world_event(campaign_id, text)
    await world.set_state(campaign_id, key, "")


@router.post("/start")
async def start_encounter(body: StartEncounterRequest, request: Request):
    """Roll initiative and create a new combat encounter."""
    mgr = request.app.state.combat_manager
    event_bus = getattr(request.app.state, "event_bus", None)
    async with get_db() as db:
        character = await CharacterRepository(db).get(body.character_id)
        done = await settled_opponents(db, body.campaign_id, character.current_location) if character else set()
        for npc_id in body.enemy_npc_ids:
            npc = await NPCRepository(db).get(npc_id)
            if npc and npc.name.lower() in done:
                raise HTTPException(status_code=400, detail=f"You already settled that with {npc.name} without a fight.")
    try:
        state, leading_results = await mgr.start(
            session_id=body.session_id,
            campaign_id=body.campaign_id,
            character_id=body.character_id,
            enemy_npc_ids=body.enemy_npc_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    result = state.to_api_dict()
    # If initiative rolled an NPC to act before the player's first turn,
    # those turns were already resolved (see CombatManager._auto_resolve_npc_turns)
    # so the encounter isn't stuck -- but the player still needs to know
    # what happened, deterministically, not silently via an HP number
    # changing with no explanation.
    result["leading_npc_hints"] = [r.to_narration_hint() for r in leading_results]
    result["rolls"] = _roll_details(leading_results)
    # Structural, not narration-dependent (same reasoning as combat_action's
    # respawned_players below): possible even here if a leading NPC turn
    # one-shots the player before they ever get to act.
    respawned = [n for r in leading_results for n in r.respawned_players]
    respawn_loc = _first_respawn_location_name(leading_results)
    result["respawned_players"] = respawned
    result["respawn_location_name"] = respawn_loc
    result["respawn_choice_pending"] = [
        p for r in leading_results for p in r.respawn_choice_pending
    ]
    await _publish_respawns(event_bus, body.campaign_id, respawned, respawn_loc)
    return result


@router.post("/start-location-encounter")
async def start_location_encounter(body: dict, request: Request):
    """Start combat from the character's current location's pending encounter.

    Body: {session_id, campaign_id, character_id}
    Uses the last triggered location encounter (stashed by the world engine),
    instantiating creatures from the bestiary.
    """
    mgr = request.app.state.combat_manager
    world = request.app.state.world_engine
    event_bus = getattr(request.app.state, "event_bus", None)

    session_id   = int(body.get("session_id", 0))
    campaign_id  = int(body.get("campaign_id", 0))
    # Paying the debt: from here the active-combat guard on /move takes over,
    # and fleeing goes through CombatManager.resolve_flee, which rolls for it.
    try:
        if world:
            await world.set_state(
                campaign_id, f"owed_encounter_{int(body.get('character_id', 0))}", ""
            )
    except Exception as exc:
        logger.warning("Could not clear owed encounter: %s", exc)
    character_id = int(body.get("character_id", 0))

    async with get_db() as db:
        character = await CharacterRepository(db).get(character_id)

    # The world engine stashes the triggered encounter; the narrator clears the
    # pending key after narration, so keep a copy under a stable key too.
    raw = await world.get_state(campaign_id, f"last_encounter_{character_id}")
    if not raw:
        raise HTTPException(status_code=404, detail="No triggered encounter for this character")
    encounter = json.loads(raw)

    try:
        state, leading_results = await mgr.start_from_bestiary(
            session_id=session_id,
            campaign_id=campaign_id,
            character_id=character_id,
            encounter=encounter,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    await world.set_state(campaign_id, f"last_encounter_{character_id}", "")
    # Stash the encounter's authored outcomes (decisive_win/
    # merciful_or_partial_win/loss_or_flight text, from the Encounter
    # Branches enrichment pass), plus its own id and originating location,
    # under its own stable key -- last_encounter_ is cleared above and
    # won't survive to combat_action's own end-of-fight check, but this
    # needs to. Without this, a campaign's authored post-combat
    # consequences (e.g. an ally NPC's reaction once the encounter's real
    # threat is defeated) were loaded into the DB by the importer and then
    # never read by anything at runtime. Always overwritten, never left
    # conditional, so a stale outcome from an earlier fight can never leak
    # into this one's resolution. npc_participant rides along so
    # _queue_encounter_outcome can tell a nonlethal ("merciful") win from
    # a decisive one by checking whether that specific NPC survived; id +
    # location_id ride along so it can also mark this encounter genuinely
    # RESOLVED on a win (WorldEngine.mark_encounter_resolved) -- distinct
    # from `consumed`, which was already set back when this fight was
    # merely narrated, not fought.
    await world.set_state(
        campaign_id, f"active_encounter_outcomes_{character_id}",
        json.dumps({
            "id": encounter.get("id") or "",
            "location_id": character.current_location if character else "",
            "outcomes": encounter.get("outcomes") or {},
            "npc_participant": encounter.get("npc_participant") or "",
            "foes_survive": bool(encounter.get("foes_survive")),
        }),
    )
    result = state.to_api_dict()
    result["leading_npc_hints"] = [r.to_narration_hint() for r in leading_results]
    result["rolls"] = _roll_details(leading_results)
    respawned = [n for r in leading_results for n in r.respawned_players]
    respawn_loc = _first_respawn_location_name(leading_results)
    result["respawned_players"] = respawned
    result["respawn_location_name"] = respawn_loc
    result["respawn_choice_pending"] = [
        p for r in leading_results for p in r.respawn_choice_pending
    ]
    await _publish_respawns(event_bus, campaign_id, respawned, respawn_loc)
    # The enemy's opening blow can end the fight before the player ever acts, so the usual end-of-fight handling in
    # combat_action never runs: the room's encounter stayed used up, and its other way out was gone on the next visit.
    last = leading_results[-1] if leading_results else None
    if last and last.combat_over and last.victor != "disengaged":
        await _queue_encounter_outcome(world, campaign_id, character_id, last.victor)
    return result


async def _record_alt_outcome(session_id: int | None, campaign_id: int, character_id: int, text: str | None) -> None:
    """What happened is narration like any other: keep it in the session log and in the storyteller's memory."""
    if not session_id or not text:
        return
    try:
        from app.agents.narrator import _session_histories
        _session_histories.setdefault((session_id, character_id), []).append({"role": "assistant", "content": text})
        async with get_db() as db:
            await SessionRepository(db).log_event(session_id, campaign_id, "narration", text, character_id)
    except Exception as exc:
        logger.warning("Could not record the alt-approach outcome: %s", exc)


@router.post("/attempt-alt-approach")
async def attempt_alt_approach(body: dict, request: Request):
    """Attempt an encounter's non-combat alt_approach (e.g. a Persuasion
    check against Corvin instead of fighting him) in place of starting
    combat. Body: {session_id, campaign_id, character_id}.

    User-directed (2026-08-14): "allow the user to choose diplomacy via a
    skill roll... do not tell them the DC." The DC is rolled entirely
    server-side and never appears anywhere in this response -- a
    deliberate, new exception to how every OTHER roll-result string in
    this codebase works (e.g. app/agents/narrator.py's own _execute_roll
    embeds "vs DC {dc}" directly in its output); confirmed via this
    session's own research that no hidden-DC convention existed
    anywhere before this.

    On success: clears owed_encounter_ (same call start-location-encounter
    already makes) so the player isn't blocked from moving, and combat
    never starts. On failure: leaves owed_encounter_/last_encounter_
    untouched by default, so start-location-encounter is still fully
    usable afterward as the "forced into it" consequence, reusing that
    route instead of duplicating it -- UNLESS the encounter's own
    alt_approach sets `failure_forces_combat: false` (defaults true,
    preserving this for every encounter authored before the field
    existed), in which case owed_encounter_ is cleared on failure too.

    Confirmed real, 2026-08-16: corvins_outburst's failure text was
    rewritten so a failed Persuasion check no longer has Corvin order
    guards to attack (its own canon_note only supports escalation "if
    Alden pushes the issue", not an unprompted assault) -- but movement
    still locked the player into "Begin the encounter" exactly as before,
    since this whole function still treated failure as combat regardless
    of what the rewritten text actually said. A failure whose own prose
    doesn't depict the NPC using force must not still mechanically force
    the player into one.
    """
    world = request.app.state.world_engine
    event_bus = getattr(request.app.state, "event_bus", None)
    campaign_id  = int(body.get("campaign_id", 0))
    character_id = int(body.get("character_id", 0))
    scene_before = await party.scene(int(body.get("campaign_id", 0)), character_id)
    session_id   = int(body.get("session_id", 0)) or None

    raw = await world.get_state(campaign_id, f"last_encounter_{character_id}")
    if not raw:
        raise HTTPException(status_code=404, detail="No triggered encounter for this character")
    encounter = json.loads(raw)
    alt = encounter.get("alt_approach") or {}
    if not (alt.get("skill") and alt.get("ability") and alt.get("dc")):
        raise HTTPException(status_code=404, detail="This encounter has no alternative approach")

    async with get_db() as db:
        character = await CharacterRepository(db).get(character_id)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found")

    from app.agents.narrator import _get_attr  # local import: avoids a module-load-order dependency on narrator.py
    # The suit (app/world/powers.py): `requires_power` makes the approach unavailable without that power; `power_bonus`
    # ({power id: bonus}) and any pending check bonus raise the roll.
    from app.world import powers as _powers
    async with get_db() as db:
        _help = await _powers.check_help(db, campaign_id, alt["ability"], alt.get("power_bonus"),
                                         alt.get("requires_power"))
    if _help["missing"]:
        raise HTTPException(status_code=400, detail=f"You cannot try that right now: {_help['missing']}.")
    score = _get_attr(character, alt["ability"])
    roll = ability_check(score, max(1, int(alt["dc"]) - int(_help["bonus"])))
    await _record_alt_outcome(session_id, campaign_id, character_id, alt.get("success" if roll["success"] else "failure"))
    await party.share(getattr(request.app.state, "event_bus", None), campaign_id, character_id,
                      alt.get("success" if roll["success"] else "failure") or "")

    # Settled without a fight (a success, or a failure that ends the scene): this fight can no longer be started.
    settled = bool(roll["success"] or alt.get("failure_forces_combat", True) is False)
    if settled:
        async with get_db() as db:
            await settle(db, campaign_id, character_id, encounter, character.current_location,
                         alt.get("success" if roll["success"] else "failure") or "")

    if roll["success"]:
        # Fire the same "this encounter is resolved" signal combat's own
        # npc_death reaction gives a campaign author for the fight-it-out
        # branch (app/combat/manager.py's _fire_npc_death_reactions), so a
        # reaction authored for "what happens once this encounter is over"
        # (e.g. guards arriving after a tavern brawl) fires regardless of
        # which branch the player took. Without this, a reaction keyed to
        # the encounter's own id would only ever fire for the combat
        # outcome, never the diplomatic one, even though alt_approach's own
        # authored success text can promise the same consequence.
        encounter_id = encounter.get("id")
        if encounter_id:
            try:
                from app.world.reactions import ReactionEngine, make_trigger
                await ReactionEngine().fire(
                    campaign_id, make_trigger("encounter_resolved", encounter_id)
                )
            except Exception as exc:
                logger.warning("encounter_resolved reaction error: %s", exc)
            # Same signal a combat win gives (see _queue_encounter_outcome)
            # -- a quest stage's `location` trigger must unblock on a
            # successful diplomatic resolution too, not just a fight won.
            try:
                await world.mark_encounter_resolved(
                    campaign_id, character.current_location, encounter_id,
                )
            except Exception as exc:
                logger.warning("Encounter-resolved marking error (alt-approach): %s", exc)
            try:
                await _advance_story_after_encounter_resolution(
                    campaign_id, character_id,
                    event_bus=event_bus, session_id=session_id,
                )
            except Exception as exc:
                logger.warning("Story progression error after alt-approach (non-fatal): %s", exc)
        return {"success": True, "settled": True, "narration": alt.get("success", "")}

    if alt.get("failure_forces_combat", True) is False:
        # `failure_forces_combat: false` means the failure branch IS a real,
        # terminal resolution of the scene (a worse outcome, a rebuff, an
        # ugly-but-effective method) -- not a prelude to a fight. So it must
        # conclude the encounter exactly the way success does: clear the
        # owed debt, fire the encounter_resolved reaction, mark the
        # encounter resolved, and advance any quest stage gated on it.
        # Without this, a `{location, encounter}` story beat sits stuck
        # forever the moment the roll comes up short.
        encounter_id = encounter.get("id")
        if encounter_id:
            try:
                from app.world.reactions import ReactionEngine, make_trigger
                await ReactionEngine().fire(
                    campaign_id, make_trigger("encounter_resolved", encounter_id)
                )
            except Exception as exc:
                logger.warning("encounter_resolved reaction error (non-forcing failure): %s", exc)
            try:
                await world.mark_encounter_resolved(
                    campaign_id, character.current_location, encounter_id,
                )
            except Exception as exc:
                logger.warning("Encounter-resolved marking error (non-forcing failure): %s", exc)
            try:
                await _advance_story_after_encounter_resolution(
                    campaign_id, character_id,
                    event_bus=event_bus, session_id=session_id,
                )
            except Exception as exc:
                logger.warning("Story progression error after non-forcing alt-approach failure (non-fatal): %s", exc)
    await party.follow_scene(campaign_id, character_id, scene_before, getattr(request.app.state, "event_bus", None))

    return {"success": False, "settled": settled, "narration": alt.get("failure", "")}


@router.get("/active/{session_id}")
async def get_active_encounter(session_id: int, request: Request):
    """Return the active encounter for a session, or 404."""
    mgr = request.app.state.combat_manager
    state = await mgr.get_active(session_id)
    if state:
        async with party.combat_lock(state.campaign_id):
            await mgr.skip_absent_turn(state.encounter_id)
            state = await mgr.get_active(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="No active encounter")
    async with get_db() as db:
        where = await party.fight_location(db, [c.to_dict() for c in state.combatants])
    return {**state.to_api_dict(), "location": where}


@router.post("/{encounter_id}/join")
async def join_encounter(encounter_id: int, body: dict, request: Request):
    """Step into a fight going on where this character is."""
    async with get_db() as db:
        character = await CharacterRepository(db).get(int(body.get("character_id") or 0))
    if not character:
        raise HTTPException(status_code=404, detail="Character not found")
    if party.held_by_another(character, body.get("client_id")):
        raise HTTPException(status_code=409, detail="Someone else is playing this character")
    async with party.combat_lock(character.campaign_id):
        try:
            state = await request.app.state.combat_manager.join(encounter_id, character.id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    return {**state.to_api_dict(), "location": character.current_location}


@router.get("/{encounter_id}")
async def get_encounter(encounter_id: int, request: Request):
    mgr = request.app.state.combat_manager
    state = await mgr.get_state(encounter_id)
    if not state:
        raise HTTPException(status_code=404, detail="Encounter not found")
    return state.to_api_dict()


@router.post("/{encounter_id}/action")
async def combat_action(
    encounter_id: int, body: CombatActionRequest, request: Request
):
    """One combat action at a time per campaign, and only by whoever is playing that character."""
    async with get_db() as db:
        character = await CharacterRepository(db).get(body.character_id)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found")
    if party.held_by_another(character, body.client_id):
        raise HTTPException(status_code=409, detail="Someone else is playing this character")
    async with party.combat_lock(character.campaign_id):
        return await _combat_action(encounter_id, body, request)


async def _combat_action(encounter_id: int, body: CombatActionRequest, request: Request):
    """Resolve a player combat action and stream narration for all resulting turns."""
    mgr = request.app.state.combat_manager
    llm = request.app.state.llm
    world = request.app.state.world_engine
    event_bus = getattr(request.app.state, "event_bus", None)

    async with get_db() as db:
        character = await CharacterRepository(db).get(body.character_id)
    if not character:
        raise HTTPException(status_code=404, detail="Character not found")

    # "use_item" (PHASES.md Phase 40, e.g. a Remove Curse item) needs the
    # item's own name/properties resolved here -- CombatManager stays
    # campaign-agnostic and never queries the items table itself.
    item_name: str | None = None
    item_properties: dict[str, Any] | None = None
    if body.action_type == "use_item" and body.item_id:
        async with get_db() as db:
            item = await ItemRepository(db).get(body.item_id)
        if not item or item.owner_type != "player" or item.owner_id != body.character_id:
            raise HTTPException(status_code=400, detail="You don't have that item")
        item_name = item.name
        item_properties = item.properties or infer_item_properties(item.name, item.item_type)

    # A suit power (app/world/powers.py): check it is the player's turn BEFORE any cost is paid, then pay for it and
    # turn its combat effects into an ordinary attack (with the power's own dice), or a stun / buff on the live fight.
    eff_action_type = body.action_type
    eff_weapon_dice = body.weapon_dice
    power_effects: list[dict[str, Any]] = []
    power_note = ""
    power_block = ""
    if body.action_type == "power":
        from app.world import powers as _powers
        st0 = await mgr.get_state(encounter_id)
        if not st0 or not st0.is_active:
            raise HTTPException(status_code=400, detail="No active encounter found")
        cur = st0.current_combatant
        if not cur or cur.combatant_type != "player":
            raise HTTPException(status_code=400, detail="It is not the player's turn")
        if cur.db_id != body.character_id:
            raise HTTPException(status_code=400, detail=f"It is {cur.name}'s turn")
        async with get_db() as db:
            cfg, pstate = await _powers.load(db, st0.campaign_id)
            if not cfg:
                raise HTTPException(status_code=400, detail="This campaign has no suit.")
            view, why = _powers.power_available(cfg, pstate, body.power_id or "")
            if not view:
                raise HTTPException(status_code=400, detail=f"You cannot use that now: {why}.")
            if not any(e.get("kind") in _powers.COMBAT_EFFECTS for e in view.get("effects") or []):
                raise HTTPException(status_code=400, detail=f"{view.get('name', 'That')} is not a fighting power.")
            pres = _powers.use(cfg, pstate, view, True, in_combat=True)
            if not pres.ok:
                raise HTTPException(status_code=400, detail=pres.reason[:1].upper() + pres.reason[1:] + ".")
            await _powers._apply_character_effects(db, character, pres)
            await _powers.save(db, st0.campaign_id, pstate)
        atk = next((e for e in pres.combat_effects if e.get("kind") == "attack"), None)
        eff_action_type = ("attack_nonlethal" if atk and atk.get("nonlethal") else "attack") if atk else "power"
        eff_weapon_dice = (atk or {}).get("dice") or None
        power_effects = [e for e in pres.combat_effects if e.get("kind") in ("stun", "buff")]
        power_block = pres.to_context_block()
        power_note = power_block

    scene_before = await party.scene(character.campaign_id, body.character_id)
    try:
        turn_results, xp_result = await mgr.resolve_player_action(
            encounter_id=encounter_id,
            character_id=body.character_id,
            action_type=eff_action_type,
            target_id=body.target_id,
            weapon_dice=eff_weapon_dice,
            item_id=body.item_id,
            item_name=item_name,
            item_properties=item_properties,
            power_effects=power_effects or None,
            power_note=power_note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Load final state for round number
    final_state = await mgr.get_state(encounter_id)
    round_num = final_state.round_number if final_state else 1
    campaign_id = final_state.campaign_id if final_state else None

    # Disengage ended the fight without resolving it -- clear the movement
    # block so the player can actually leave (the encounter's `resolved`
    # flag stays untouched, so the threat re-triggers if they return).
    if body.action_type == "disengage" and world and campaign_id is not None:
        try:
            await world.set_state(campaign_id, f"owed_encounter_{body.character_id}", "")
        except Exception as exc:
            logger.warning("Could not clear owed encounter after disengage: %s", exc)

    # Combat has no player-typed free text (action_type/target_id are
    # structured, see app/models/combat.py) -- only combat narration
    # OUTPUT needs translating, via the same boundary approach as
    # app/agents/narrator.py's process_action. See
    # app/world/language_settings.py for where this comes from.
    from app.world.language_settings import LanguageSettings, get_campaign_language
    lang = LanguageSettings()
    genre = ""
    if campaign_id is not None:
        async with get_db() as db:
            lang = await get_campaign_language(db, campaign_id)
            genre = await get_campaign_genre(db, campaign_id)

    # Where the fight is + who's in it -- grounds the combat narrator so
    # it stops inventing terrain ("a cavern", "the muddy ground" indoors)
    # and narrating downed/absent combatants as still acting. Confirmed
    # real in a Hunter playtest: a disengage from two wraiths in a
    # courtyard was narrated as fleeing "harpies on rocky perches".
    location_name = ""
    roster = ""
    if campaign_id is not None and character:
        try:
            async with get_db() as db:
                loc_row = await LocationRepository(db).get(campaign_id, character.current_location)
            location_name = (loc_row or {}).get("name") or character.current_location
        except Exception:
            location_name = character.current_location
    if final_state:
        roster = ", ".join(
            f"{c.name}{' (you)' if c.combatant_type == 'player' else ''}"
            f"{' [down]' if (c.hp <= 0 or not getattr(c, 'is_conscious', True)) else ''}"
            for c in final_state.combatants
        )

    # Build ordered list of mechanical hints for LLM narration. Story
    # fallout (e.g. a quest whose giver just died) rides along here too --
    # same channel as hit/miss/death -- so the narrator can't skip it.
    # Leaving, dodging, helping and drinking are said by the game itself: the model turned them into attacks that
    # never happened. It narrates only what the others then did.
    own = turn_results[0] if turn_results[0].action_type in ("disengage", "dodge", "help", "use_item") \
        and turn_results[0].power_note else None
    own_line = own.power_note if own else ""
    hints = [r.to_narration_hint() for r in turn_results if r is not own]
    if power_block and eff_action_type != "power":
        hints.insert(0, power_block)          # an attacking power: the cost and MICA's words ride with the attack
    quests_failed: list[str] = []
    respawned_players: list[str] = []
    respawn_choice_pending: list[dict] = []
    for r in turn_results:
        hints.extend(r.quest_consequences)
        quests_failed.extend(r.quest_consequences)
        respawned_players.extend(r.respawned_players)
        respawn_choice_pending.extend(r.respawn_choice_pending)
    respawn_location_name = _first_respawn_location_name(turn_results)

    # Same visibility rule as narrative actions: an invisible actor's combat
    # turn is not broadcast to co-located party members. (No persistent
    # "hidden" state is tracked yet, so "invisible" is the only gate today.)
    witnessed = "invisible" not in (character.conditions or [])
    first = turn_results[0]
    action_desc = f"attacks {first.target_name}" if first.target_name else body.action_type

    async def event_stream():
        if event_bus and witnessed and campaign_id is not None:
            await event_bus.publish(campaign_id, {
                "type": "party_action_start",
                "character_id": body.character_id,
                "character_name": character.name,
                "location_id": character.current_location,
                "action": action_desc,
            })

        context = combat_turn_context(hints, round_num, location_name=location_name, roster=roster)
        if campaign_id is not None:
            try:
                from app.world.witness import forced_fight_note, story_fight_enemies
                forced = await story_fight_enemies(campaign_id, body.character_id)
                if forced:
                    context += "\n\n" + forced_fight_note(character.name, forced)
            except Exception:
                logger.debug("forced-fight note skipped", exc_info=True)
        messages = [
            {"role": "system", "content": combat_narrator_system(genre)},
            {"role": "user", "content": context},
        ]
        # Output translation needs the complete response as one coherent
        # unit, same reasoning as process_action's own guards_active
        # extension -- force buffering rather than live chunk streaming
        # whenever a non-English output language is configured.
        guard_enabled = get_config().enable_combat_narration_guard or lang.translate_output

        async def _emit(text: str) -> str:
            text = strip_narration_markup(text)
            yield_data = f"data: {json.dumps({'text': text})}\n\n"
            if event_bus and witnessed and campaign_id is not None:
                await event_bus.publish(campaign_id, {
                    "type": "party_action_chunk",
                    "character_id": body.character_id,
                    "location_id": character.current_location,
                    "text": text,
                })
            return yield_data

        try:
            if own_line:
                said = own_line
                if lang.translate_output:
                    from app.agents.translation import translate_notice
                    said = await translate_notice(said, lang.output, llm)
                yield await _emit(said + (" " if hints else ""))
            if own_line and not hints:
                pass
            elif not guard_enabled:
                # Unguarded path, unchanged from before Phase 57: stream
                # each chunk live the moment it arrives.
                async for chunk in llm.stream_chat(messages):
                    yield await _emit(chunk)
            else:
                # Buffer the full response first so it can be checked
                # against the real turn_results before anything reaches
                # the player -- same "buffer while a guard is active, only
                # stream live otherwise" pattern as
                # app/agents/narrator.py's process_action. A short combat
                # narration (1-3 sentences per COMBAT_NARRATOR_SYSTEM)
                # makes the added latency negligible.
                full_response = ""
                async for chunk in llm.stream_chat(messages):
                    full_response += chunk
                violation = detect_combat_narration_hallucination(hints, full_response)
                if violation:
                    logger.warning(
                        "Detected combat-narration hallucination for encounter=%s "
                        "character=%s -- %s; replacing with a safe description",
                        encounter_id, body.character_id, violation,
                    )
                    full_response = _deterministic_combat_narration([r for r in turn_results if r is not own])
                display_text = full_response
                if lang.translate_output:
                    # Combat's SSE stream previously had no phase-progress
                    # concept at all -- translation adds a real wait on top
                    # of the narration LLM call already made above, so
                    # without this the player sees nothing move for the
                    # whole extra stretch (same gap process_action had
                    # before its own "translating" status was added).
                    yield f"data: {json.dumps({'status': 'translating'})}\n\n"
                    from app.core.translated_speech import translate_narration
                    display_text, _ = await translate_narration(
                        full_response, lang.output, llm, campaign_id=campaign_id,
                        location_id=character.current_location)
                    if lang.debug_translation:
                        # Raw SSE line, not routed through _emit -- this is
                        # a structured signal for the acting player only,
                        # not narration to mirror to co-located party
                        # members (same reasoning as app/api/sessions.py's
                        # debug_translation branch).
                        yield f"data: {json.dumps({'debug_translation': {'narrated_english': full_response}})}\n\n"
                words = display_text.split(" ")
                for i, word in enumerate(words):
                    yield await _emit(word if i == 0 else " " + word)
                    await asyncio.sleep(0.03)
        except Exception as exc:
            logger.error("Combat narration error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        if event_bus and witnessed and campaign_id is not None:
            await event_bus.publish(campaign_id, {
                "type": "party_action_done",
                "character_id": body.character_id,
                "location_id": character.current_location,
            })
        # Broadcast regardless of `witnessed` -- unlike ordinary combat
        # narration, a party member being defeated and respawning is
        # something every other player should learn about even if this
        # fight itself was invisible to them.
        await _publish_respawns(event_bus, campaign_id, respawned_players, respawn_location_name)
        await _publish_respawn_choice_pending(event_bus, campaign_id, respawn_choice_pending)

        # Surface the encounter's authored outcome text -- see
        # _queue_encounter_outcome's own docstring.
        last = turn_results[-1]
        # A disengage ends combat but resolves nothing -- no authored
        # outcome text, no story advance (the enemies were evaded, not beaten).
        if last.combat_over and last.victor != "disengaged" and world and campaign_id is not None:
            try:
                # The whole fight's NPC combatants, not just this turn's
                # slice -- a multi-round fight's killing blow on the
                # quest-relevant NPC may not be in the SAME action call
                # that finally ends combat against other, unrelated
                # enemies. Used only as _queue_encounter_outcome's own
                # fallback, when no start-location-encounter stash exists.
                defeated_names = {
                    c.name for c in final_state.combatants
                    if c.combatant_type == "npc" and (not c.is_alive or not c.is_conscious)
                } if final_state else set()
                fighters = [c.db_id for c in final_state.combatants if c.combatant_type == "player"] if final_state else []
                starter = body.character_id
                for fighter in fighters:
                    if await world.get_state(campaign_id, f"active_encounter_outcomes_{fighter}"):
                        starter = fighter
                        break
                await _queue_encounter_outcome(world, campaign_id, starter, last.victor, defeated_names)
                if last.victor == "players":    # a fight the others won: those knocked down get back up
                    await party.revive_downed(campaign_id, fighters)
                for fighter in fighters:        # nobody who fought stays held by it
                    for key in ("owed_encounter", "last_encounter", "pending_entry"):
                        await world.set_state(campaign_id, f"{key}_{fighter}", "")
            except Exception as exc:
                logger.warning("Encounter-outcome queue error: %s", exc)

            try:
                _adv_notices = await _advance_story_after_encounter_resolution(
                    campaign_id, body.character_id,
                    event_bus=event_bus,
                    session_id=final_state.session_id if final_state else None,
                )
                for _line in _adv_notices:
                    await party.share(event_bus, campaign_id, body.character_id, _line, everyone=True)
                    yield f"data: {json.dumps({'text': chr(10) + _line})}\n\n"
            except Exception as exc:
                logger.warning("Story progression error after combat (non-fatal): %s", exc)

        # Append mechanical state update at end of stream
        state_update: dict[str, Any] = {
            "combat_over": last.combat_over,
            "victor": last.victor,
            "level_up": xp_result.get("level_up", False),
            "xp_gained": xp_result.get("xp_gained", 0),
            # Structural, not narration-dependent: the frontend can surface
            # this even if the LLM's prose never mentions it.
            "quests_failed": quests_failed,
            "respawned_players": respawned_players,
            "respawn_location_name": respawn_location_name,
            "respawn_choice_pending": respawn_choice_pending,
            # Per-attack dice breakdown for the optional dice-log pane.
            "rolls": _roll_details(turn_results),
        }
        if final_state:
            state_update["state"] = final_state.to_api_dict()
        if campaign_id is not None:      # the fight may have moved the story to a new scene
            await party.follow_scene(campaign_id, body.character_id, scene_before, event_bus)
        yield f"data: {json.dumps({'state_update': state_update})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{encounter_id}/end")
async def end_encounter(encounter_id: int, body: dict = {}, request: Request = None):
    """Manually end an encounter."""
    character_id = body.get("character_id", 0)
    mgr = request.app.state.combat_manager
    try:
        result = await mgr.end_encounter(encounter_id, character_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return result
