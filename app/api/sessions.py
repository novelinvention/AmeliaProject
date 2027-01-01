"""Session play API — including the SSE streaming action endpoint."""

from __future__ import annotations
import asyncio
import time
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.db.database import get_db
from app.world import party
from app.db.repositories.campaign import SessionRepository
from app.db.repositories.character import CharacterRepository
from app.db.repositories.memory import SessionSummaryRepository
from app.models.campaign import ActionRequest
from app.core.dice import parse_roll
from app.llm.prompts import QUEST_SUMMARISER_SYSTEM
from app.agents.narrator import strip_narration_markup

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/play", tags=["play"])

# Strong refs to fire-and-forget TTS pre-warm tasks so the event loop
# doesn't garbage-collect one mid-flight.
_tts_prewarm_tasks: set = set()


@router.post("/{session_id}/action")
async def process_action(session_id: int, body: ActionRequest, request: Request):
    """Stream the DM's response to a player action via Server-Sent Events."""

    # Validate session and character exist
    async with get_db() as db:
        session_repo = SessionRepository(db)
        char_repo = CharacterRepository(db)

        session = await session_repo.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        if not session.is_active:
            raise HTTPException(status_code=400, detail="Session has ended")

        character = await char_repo.get(body.character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        if character.campaign_id != session.campaign_id:
            raise HTTPException(status_code=400, detail="Character does not belong to this campaign")
        if party.held_by_another(character, body.client_id):
            raise HTTPException(status_code=409, detail="Someone else is playing this character")

    # Grab shared services from app state
    narrator  = request.app.state.narrator
    event_bus = getattr(request.app.state, "event_bus", None)
    tts       = getattr(request.app.state, "tts", None)
    llm       = getattr(request.app.state, "llm", None)

    # A hidden/invisible character's actions are not witnessed by anyone
    # else in the room -- only "invisible" is currently a tracked condition
    # (there is no persistent "hidden" state yet), so that is the only gate
    # available today.
    witnessed = "invisible" not in (character.conditions or [])

    async def event_stream():
        from app.core import turn_timing
        _timer = turn_timing.start(session_id)
        full_narration: list[str] = []
        mirrored: list[str] = []        # what the others in the room were sent, to tidy once it is whole

        def _mirror(text: str) -> str:
            mirrored.append(text)
            return party.as_heard(text, character.name)
        tts_prewarmed = False
        # Set by the "speaker_map" event (app/agents/narrator.py's inline
        # ⟦NAME⟧ markers, config narration.enable_speaker_markers) just
        # before the "narration_full" event for the SAME turn -- so by
        # the time _prewarm_tts_now fires below, this already holds the
        # narrator's own attribution for that exact text, in time to be
        # baked into the very first (and only, once cached) synthesis.
        pending_forced_speakers: dict[str, str] = {}

        def _prewarm_tts_now(text: str) -> None:
            nonlocal tts_prewarmed
            if tts_prewarmed or not text:
                return
            if tts is None or not getattr(tts, "available", False) or not body.tts_voice:
                return
            tts_prewarmed = True
            forced = dict(pending_forced_speakers)

            async def _run():
                _t_tts = time.monotonic()
                try:
                    # Multi-voice: pre-warm the exact cache key the client's
                    # /api/tts/speak (with campaign_id) will ask for.
                    from app.api.tts import _cast_npcs
                    npcs = await _cast_npcs(
                        session.campaign_id, character.current_location)
                    from app.core.tts import use_pronunciations
                    from app.world.campaign_pronunciations import pronunciations_for_campaign
                    with use_pronunciations(await pronunciations_for_campaign(session.campaign_id)):
                        await tts.synthesize_narration(
                            text, narrator_voice=body.tts_voice, speed=body.tts_speed,
                            npcs=npcs, campaign_id=session.campaign_id, llm=llm,
                            forced=forced,
                        )
                except Exception as exc:  # pragma: no cover
                    logger.debug("TTS pre-warm failed: %s", exc)
                finally:
                    try:
                        _timer.note("tts_prewarm", seconds=round(time.monotonic() - _t_tts, 2),
                                    chars=len(text), started_at_s=round(_t_tts - _timer.t0, 2))
                    except Exception:
                        pass

            t = asyncio.create_task(_run())
            _tts_prewarm_tasks.add(t)
            t.add_done_callback(_tts_prewarm_tasks.discard)

        # Tell co-located players an action has started so they can display
        # the player's question and open a streaming DM response div.
        if event_bus and witnessed:
            await event_bus.publish(session.campaign_id, {
                "type": "party_action_start",
                "character_id": body.character_id,
                "character_name": character.name,
                "location_id": character.current_location,
                "action": body.action,
            })

        # The acting client drives its own audio-paced reveal when auto-read
        # is on, so drop the artificial per-word delay and don't forward the
        # word stream to it (co-located players still get it mirrored).
        defer_reveal = bool(body.tts_autoread and tts is not None
                            and getattr(tts, "available", False))

        # Speech starts sooner when its rendering overlaps the model writing the reply: the cast's voices are loaded
        # now (not at the first line), and each finished paragraph is rendered while the next is still being written.
        _speech = bool(defer_reveal and body.tts_voice and hasattr(tts, "warm_draft"))
        _draft = {"text": None, "busy": False}

        async def _speech_prepare():
            try:
                from app.api.tts import _cast_npcs
                npcs = await _cast_npcs(session.campaign_id, character.current_location)
                await tts.preload_voices(session.campaign_id, npcs, body.tts_voice)
                while _draft["text"] is not None and not tts_prewarmed:
                    text, _draft["text"] = _draft["text"], None
                    from app.agents.narrator import strip_protocol_leaks
                    await tts.warm_draft(strip_narration_markup(strip_protocol_leaks(text)),
                                         narrator_voice=body.tts_voice, speed=body.tts_speed,
                                         npcs=npcs, campaign_id=session.campaign_id)
            finally:
                _draft["busy"] = False

        def _on_draft(text: str) -> None:
            _draft["text"] = text                    # only the newest draft matters
            if not _draft["busy"] and not tts_prewarmed:
                _draft["busy"] = True
                t = asyncio.create_task(_speech_prepare())
                _tts_prewarm_tasks.add(t)
                t.add_done_callback(_tts_prewarm_tasks.discard)

        if _speech:
            _draft["busy"] = True
            _t0 = asyncio.create_task(_speech_prepare())
            _tts_prewarm_tasks.add(_t0)
            _t0.add_done_callback(_tts_prewarm_tasks.discard)

        try:
            async for kind, value in narrator.process_action(
                session_id=session_id,
                campaign_id=session.campaign_id,
                character_id=body.character_id,
                player_action=body.action,
                model_override=body.model,
                skip_input_translation=body.is_system_action,
                is_system_action=body.is_system_action,
                fast_reveal=defer_reveal,
                **({"on_draft": _on_draft} if _speech else {}),
            ):
                if kind in ("text", "narration_full", "notice") and isinstance(value, str):
                    value = strip_narration_markup(value)
                if kind == "text" and isinstance(value, str) and value:
                    _timer.mark("first_text")
                if kind == "narration_full":
                    _timer.mark("narration_full")
                if kind == "status":
                    # Phase-progress update (sending/waiting/processing) --
                    # a local model's turn can take many seconds with
                    # nothing else visible, so both the acting player and
                    # anyone watching get told which phase it's in rather
                    # than staring at what looks like a hung request.
                    yield f"data: {json.dumps({'status': value})}\n\n"
                    if event_bus and witnessed:
                        await event_bus.publish(session.campaign_id, {
                            "type": "party_action_status",
                            "character_id": body.character_id,
                            "character_name": character.name,
                            "location_id": character.current_location,
                            "status": value,
                        })
                    continue
                if kind == "narration_after":
                    # A further bit of narration once the reply is done (someone walks out): its own block on screen.
                    yield f"data: {json.dumps({'after_narration': value})}\n\n"
                    if event_bus and witnessed:
                        await event_bus.publish(session.campaign_id, {
                            "type": "party_action_chunk",
                            "character_id": body.character_id,
                            "location_id": character.current_location,
                            "text": _mirror("\n\n" + value),
                        })
                    continue
                if kind == "notice":
                    # A private system message -- movement/item pickup-drop
                    # is buttons-only now, and typed phrasing for either
                    # gets this instead of reaching the LLM at all. Not
                    # narration (not appended to full_narration) and not
                    # broadcast to co-located players -- it's an aside to
                    # the acting player only.
                    yield f"data: {json.dumps({'notice': value})}\n\n"
                    if witnessed and party.is_story_notice(value):
                        await party.share(event_bus, session.campaign_id, body.character_id, value,
                                          everyone=not value.rstrip().endswith("has died."))
                    continue
                if kind == "web_search_ask":
                    # The narrator wants a web lookup and is waiting: the client shows the query and asks the player.
                    yield f"data: {json.dumps({'web_search_ask': value})}\n\n"
                    continue
                if kind == "encounter_pending":
                    # Structured signal, not narration text -- must not
                    # fall through to the text branch below (which would
                    # wrongly append this bool to full_narration and send
                    # it as {"text": true}).
                    yield f"data: {json.dumps({'encounter_pending': value})}\n\n"
                    continue
                if kind == "repeat_offer":
                    # The description was suppressed as a repeat and the
                    # player offered the full text on demand. Structured so
                    # the client can make the offer clickable; the sentence
                    # is also in the narration text, so an old client still
                    # shows it.
                    yield f"data: {json.dumps({'repeat_offer': value})}\n\n"
                    continue
                if kind == "item_offer":
                    # An NPC handed the player something in the prose --
                    # surfaced as an Accept card; nothing is in inventory
                    # until POST /api/characters/{id}/item-offer/accept.
                    yield f"data: {json.dumps({'item_offer': value})}\n\n"
                    continue
                if kind == "dice":
                    # The mechanical result of a roll this turn -- shown to
                    # the player as its own callout, verbatim, never left to
                    # the prose. Structured, not narration text. Broadcast
                    # to co-located players too: the roll is part of the
                    # shared scene, same as the narration that follows it.
                    yield f"data: {json.dumps({'dice': value})}\n\n"
                    if event_bus and witnessed:
                        await event_bus.publish(session.campaign_id, {
                            "type": "party_dice",
                            "character_id": body.character_id,
                            "character_name": character.name,
                            "location_id": character.current_location,
                            "dice": value,
                        })
                    continue
                if kind == "followups":
                    # Which subjects the NPC being spoken to has authored
                    # lines for, so the client can offer them as clickable
                    # follow-ups. Structured, not narration -- same reason
                    # as encounter_pending above. Private to the acting
                    # player: it reflects what THEY just asked, and
                    # broadcasting it would put another player's
                    # conversation options on a bystander's screen.
                    yield f"data: {json.dumps({'followups': value})}\n\n"
                    continue
                if kind == "debug_translation":
                    # Only ever yielded when the campaign's debug_translation
                    # setting is on (app/world/language_settings.py) -- the
                    # English text the game actually understood/narrated,
                    # for the player to verify translation is working.
                    # Structured, not narration -- same reason as
                    # encounter_pending above, and private to the acting
                    # player for the same reason followups is.
                    yield f"data: {json.dumps({'debug_translation': value})}\n\n"
                    continue
                if kind == "display_action":
                    # Only yielded for the client's own system-generated
                    # action text (ActionRequest.is_system_action) on a
                    # non-English-input campaign -- the input language
                    # translation of that text, so the client can show its
                    # own "You: ..." bubble consistently instead of the
                    # hardcoded English it actually sent. Structured, not
                    # narration -- same reasons as the branches above.
                    yield f"data: {json.dumps({'display_action': value})}\n\n"
                    continue
                if kind == "speaker_map":
                    # Server-internal only -- never sent to the client.
                    # Captured here so the "narration_full" event for this
                    # SAME turn, handled right below, can pass it straight
                    # into the TTS pre-warm.
                    pending_forced_speakers = value
                    # Remember it at once, whatever happens next: a voice request that arrives before (or instead of) the
                    # server's own pre-warm, or one that misses the audio cache, then still knows who says each book line
                    # instead of guessing from tags the text no longer carries.
                    try:
                        from app.core.forced_speaker_memory import remember as _remember_forced
                        _remember_forced(session.campaign_id, value)
                    except Exception:
                        logger.debug("could not remember the speaker map", exc_info=True)
                    continue
                if kind == "narration_full":
                    # The complete, validated narration -- sent before the
                    # cosmetic word-by-word reveal so the client's auto-read
                    # TTS can synthesise and start speaking in parallel with
                    # the reveal. Start the server-side pre-warm now too, so
                    # the synth overlaps the ~7s typewriter instead of only
                    # starting at [DONE]. Not appended to full_narration
                    # (the word stream that follows rebuilds the same text).
                    yield f"data: {json.dumps({'tts_text': value})}\n\n"
                    _prewarm_tts_now(value)
                    # Deferring means the per-word mirror below is skipped,
                    # so hand co-located players the whole narration once.
                    if defer_reveal and event_bus and witnessed:
                        await event_bus.publish(session.campaign_id, {
                            "type": "party_action_chunk",
                            "character_id": body.character_id,
                            "location_id": character.current_location,
                            "text": _mirror(value),
                        })
                    continue
                full_narration.append(value)
                if not defer_reveal:
                    yield f"data: {json.dumps({'text': value})}\n\n"
                    # Mirror each chunk to co-located players in real time.
                    # Skipped when deferring: the words arrive here in one
                    # burst (no typewriter delay), which would overflow the
                    # party event queue -- those players get the whole
                    # narration as a single chunk at [DONE] instead.
                    if event_bus and witnessed:
                        await event_bus.publish(session.campaign_id, {
                            "type": "party_action_chunk",
                            "character_id": body.character_id,
                            "location_id": character.current_location,
                            "text": _mirror(value),
                        })
        except Exception as exc:
            logger.error("Streaming error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            _timer.mark("done")
            _timer.finish()
            yield "data: [DONE]\n\n"
            if event_bus and witnessed:
                whole = "".join(mirrored)
                await event_bus.publish(session.campaign_id, {
                    "type": "party_action_done",
                    **({"text": party.as_heard(whole, character.name)}      # words streamed one by one can't be tidied singly
                       if party.as_heard(whole, character.name) != whole else {}),
                    "character_id": body.character_id,
                    "character_name": character.name,
                    "location_id": character.current_location,
                })
            # Pre-synthesise this turn's narration in the acting player's
            # chosen voice so their "Read to me" click is instant. Normally
            # already fired above on the "narration_full" event (guards-on
            # path); this covers the guards-off path, where narration only
            # ever arrives as the live token stream. Idempotent.
            if full_narration:
                # "" join, not "\n\n": each chunk already carries its own
                # leading space (guards-on words) or is a raw LLM token
                # (guards-off) -- concatenating reproduces the real text.
                _prewarm_tts_now("".join(full_narration))
                await _record_turn_safely("".join(full_narration))

    async def _record_turn_safely(narration_text: str) -> None:
        # Durable play log (app/core/session_recorder.py) -- fail-open.
        try:
            from app.core.session_recorder import record_turn
            from app.db.repositories.campaign import CampaignRepository
            from app.db.repositories.character import QuestRepository
            from app.world.story_progress import current_objective_detail
            async with get_db() as db:
                campaign = await CampaignRepository(db).get(session.campaign_id)
                quests = await QuestRepository(db).list_for_campaign(
                    session.campaign_id, discovered_only=False)
            detail = current_objective_detail(quests) or {}
            record_turn(
                getattr(campaign, "name", "") or f"campaign_{session.campaign_id}",
                session_id=session_id,
                character_name=character.name,
                location_id=character.current_location,
                action=body.action,
                narration=narration_text,
                objective=str(detail.get("objective") or ""),
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("session record skipped: %s", exc)

    async def queued_stream():
        """One action at a time per campaign (app/world/party.py): the model tells one thing at once, and a second
        player's action waits its turn. If it changed the chapter or scene, everyone goes with it."""
        nonlocal character, witnessed
        campaign_id = session.campaign_id
        if not party.queue_action(campaign_id, body.character_id):
            yield f"data: {json.dumps({'notice': 'Your last action is still being answered.'})}\n\n"
            yield "data: [DONE]\n\n"
            return
        try:
            lock = party.turn_lock(campaign_id)
            if lock.locked():
                yield f"data: {json.dumps({'status': 'queued'})}\n\n"
            async with lock:
                async with get_db() as db:      # the party may have moved while this waited
                    character = await CharacterRepository(db).get(body.character_id) or character
                witnessed = "invisible" not in (character.conditions or [])
                async with get_db() as db:
                    hero = await party.protagonist(db, campaign_id)
                if hero and hero.id == body.character_id:       # a search may turn up what another player took
                    await party.hand_over_story_items(campaign_id, body.action, event_bus)
                before = await party.scene(campaign_id, body.character_id)
                try:
                    async for chunk in event_stream():
                        yield chunk
                finally:
                    await party.follow_scene(campaign_id, body.character_id, before, event_bus)
        finally:
            party.finish_action(campaign_id, body.character_id)

    return StreamingResponse(
        queued_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{session_id}/retry-last")
async def retry_last(session_id: int, body: dict, request: Request):
    """↻ on a line the player sent: before it is sent again, forget the narrator's last exchange (`forget`, default true: the
    page sends false for an older line), so the new reply replaces the last one instead of following it. Returns the message
    forgotten (or None) and the model that will answer."""
    from app.agents.narrator import forget_last_exchange
    try:
        character_id = int(body.get("character_id"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="character_id is required")
    llm = getattr(request.app.state, "llm", None)
    forgot = forget_last_exchange(session_id, character_id) if body.get("forget", True) else None
    return {"action": forgot, "model": getattr(llm, "model", "")}


@router.get("/web-search/setting")
async def web_search_setting():
    from app.world import web_search_gate
    return {"enabled": web_search_gate.enabled()}


@router.post("/web-search/setting")
async def set_web_search_setting(body: dict[str, Any]):
    """The master switch in the campaign menu: `{"enabled": true}`."""
    from app.world import web_search_gate
    web_search_gate.set_enabled(body.get("enabled") is True)
    return {"enabled": web_search_gate.enabled()}


@router.post("/{session_id}/web-search")
async def web_search_answer(session_id: int, body: dict[str, Any]):
    """The player's answer to one lookup the narrator asked for: `{"id": "...", "allow": true}`."""
    from app.world import web_search_gate
    allow = body.get("allow") is True
    accepted = web_search_gate.answer(session_id, str(body.get("id", "")), allow)
    return {"accepted": accepted, "allowed": accepted and allow}


@router.post("/{session_id}/hint")
async def get_hint(session_id: int, body: dict[str, Any], request: Request):
    """Stream a short, DM-given nudge toward the character's current
    objective. A private, explicit request for help -- unlike /action, it's
    not logged as a session event and not broadcast to other players."""
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id is required")

    async with get_db() as db:
        session = await SessionRepository(db).get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        character = await CharacterRepository(db).get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        if character.campaign_id != session.campaign_id:
            raise HTTPException(status_code=400, detail="Character does not belong to this campaign")

    narrator = request.app.state.narrator

    async def event_stream():
        try:
            async for kind, value in narrator.give_hint(
                campaign_id=session.campaign_id, character_id=character_id,
            ):
                if kind == "debug_translation":
                    # Same reasoning as the /action route's branch: only
                    # ever yielded when debug_translation is on for the
                    # campaign, and structured rather than narration.
                    yield f"data: {json.dumps({'debug_translation': value})}\n\n"
                    continue
                field = "status" if kind == "status" else "text"
                if field == "text" and isinstance(value, str):
                    value = strip_narration_markup(value)
                yield f"data: {json.dumps({field: value})}\n\n"
        except Exception as exc:
            logger.error("Hint streaming error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{session_id}/describe-room")
async def describe_room(session_id: int, body: dict[str, Any], request: Request):
    """Stream a fresh, deterministic description of the character's
    current location and everyone physically here (the "Look Again"
    button / `/look` command) -- no LLM call involved, so it's immune to
    the repeat/drift guards that can trim or replace a model-generated
    re-description of the same scene."""
    character_id = body.get("character_id")
    if not character_id:
        raise HTTPException(status_code=422, detail="character_id is required")

    async with get_db() as db:
        session = await SessionRepository(db).get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        character = await CharacterRepository(db).get(character_id)
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        if character.campaign_id != session.campaign_id:
            raise HTTPException(status_code=400, detail="Character does not belong to this campaign")

    narrator = request.app.state.narrator
    tts = getattr(request.app.state, "tts", None)
    defer_reveal = bool(body.get("tts_autoread") and tts is not None
                        and getattr(tts, "available", False))

    async def event_stream():
        try:
            async for kind, value in narrator.describe_current_scene(
                session_id=session_id, campaign_id=session.campaign_id, character_id=character_id,
                fast_reveal=defer_reveal, auto=bool(body.get("auto")),
            ):
                if kind in ("text", "narration_full", "notice") and isinstance(value, str):
                    value = strip_narration_markup(value)
                if kind == "encounter_pending":
                    # Structured signal, not narration. Collapsing it into the
                    # text branch below would send {"text": true} and the Begin
                    # Encounter button would never appear -- the same trap the
                    # /action route documents.
                    yield f"data: {json.dumps({'encounter_pending': value})}\n\n"
                    continue
                if kind == "debug_translation":
                    # Same reasoning as the /action route's branch: only
                    # ever yielded when debug_translation is on for the
                    # campaign, and structured rather than narration.
                    yield f"data: {json.dumps({'debug_translation': value})}\n\n"
                    continue
                if kind == "narration_full":
                    # Complete text ahead of the word-by-word reveal, for
                    # parallel auto-read TTS. Same as the /action route.
                    yield f"data: {json.dumps({'tts_text': value})}\n\n"
                    continue
                if kind == "text" and defer_reveal:
                    continue   # acting client drives its own audio-paced reveal
                field = "status" if kind == "status" else "text"
                yield f"data: {json.dumps({field: value})}\n\n"
        except Exception as exc:
            logger.error("Describe-room streaming error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/dice")
async def roll_dice_endpoint(body: dict[str, Any]):
    """Roll dice using standard notation (e.g. '2d6+3')."""
    notation = body.get("notation", "1d20")
    try:
        result = parse_roll(notation)
        return {
            "notation": result.notation,
            "rolls": result.dice_groups,
            "modifier": result.modifier,
            "total": result.total,
            "natural": result.natural,
            "is_critical": result.is_critical,
            "is_fumble": result.is_fumble,
            "description": result.describe(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/history/{session_id}")
async def get_session_history(session_id: int, limit: int = 30):
    async with get_db() as db:
        repo = SessionRepository(db)
        return await repo.get_recent_events(session_id, limit)


@router.post("/{session_id}/summarize")
async def summarize_session(session_id: int, request: Request):
    """Generate an LLM summary of a session and persist it."""
    async with get_db() as db:
        session = await SessionRepository(db).get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        events = await SessionRepository(db).get_recent_events(session_id, limit=60)

    if not events:
        raise HTTPException(status_code=400, detail="No events to summarise")

    # Build a compact transcript for the LLM
    lines = []
    for e in events:
        lines.append(f"[{e['event_type'].upper()}] {e['description'][:300]}")
    transcript = "\n".join(lines)

    llm = request.app.state.llm
    messages = [
        {"role": "system", "content": QUEST_SUMMARISER_SYSTEM},
        {"role": "user", "content": f"Session transcript:\n\n{transcript}"},
    ]

    try:
        summary_text = await llm.chat(messages)
    except Exception as exc:
        logger.error("LLM summarise error: %s", exc)
        raise HTTPException(status_code=503, detail="LLM unavailable") from exc

    async with get_db() as db:
        repo = SessionSummaryRepository(db)
        await repo.create(
            session_id=session_id,
            campaign_id=session.campaign_id,
            summary_text=summary_text,
        )
        stored = await repo.get(session_id)

    return stored


@router.get("/{session_id}/summary")
async def get_session_summary(session_id: int):
    """Return the stored summary for a session, if any."""
    async with get_db() as db:
        repo = SessionSummaryRepository(db)
        stored = await repo.get(session_id)
    if not stored:
        raise HTTPException(status_code=404, detail="No summary yet — call POST to generate one")
    return stored
