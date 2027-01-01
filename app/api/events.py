"""Real-time party event stream — SSE endpoint + party chat."""

from __future__ import annotations
import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.db.database import get_db
from app.config import get_config as get_app_config
from app.db.repositories.character import CharacterRepository
from app.db.repositories.world import LocationRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/campaigns", tags=["events"])

_KEEPALIVE_INTERVAL = 20  # seconds between SSE keepalive pings

#: Latest player-mood reading per campaign, so a spectator who opens the page
#: mid-game sees it immediately (see post_player_mood).
_last_mood: dict[int, dict] = {}


class PlayerMood(BaseModel):
    pin: str = ""
    character_name: str = ""
    annoyance: float = 0.0          # 0-20 measured frustration
    threshold: float = 12.0         # where a real player would quit
    rating: int | None = None       # the player's own 0-10 self-rating
    turn: int = 0
    note: str = ""
    delta: float = 0.0              # change in annoyance this turn (positive = mood dropped)
    reasons: list[str] = []         # why, in plain words
    persona: str = ""               # which simulated player this is (wren, adult, careful, reader)
    persona_label: str = ""         # its one-line description, shown under the mood card title


@router.post("/{campaign_id}/mood")
async def post_player_mood(campaign_id: int, body: PlayerMood, request: Request):
    """Publish an automated player's mood to the spectator page.

    The self-improvement loop (tools/self_improve_loop.py) measures a test
    player's annoyance every turn; this lets the developer watch it live on
    /spectate. PIN-gated like the spectator stream; read-only for everyone
    else (it only publishes an event, it never changes game state)."""
    if body.pin != get_app_config().campaigns_pin:
        raise HTTPException(status_code=403, detail="Incorrect PIN")
    event = {"type": "player_mood", "campaign_id": campaign_id, **body.model_dump(exclude={"pin"})}
    _last_mood[campaign_id] = event
    await request.app.state.event_bus.publish(campaign_id, event)
    return {"ok": True}


@router.get("/{campaign_id}/events")
async def campaign_event_stream(
    campaign_id: int,
    character_id: int,
    request: Request,
    client_id: str = "",
):
    """SSE stream of party events.  Filters out the subscriber's own events.

    Also doubles as the heartbeat channel for character claims (see
    CharacterRepository.claim/touch_claim/release): as long as this
    connection is alive, each keepalive tick refreshes the claim so it
    doesn't go stale. The `finally` block also tries to release the claim
    on disconnect, but that's best-effort only -- confirmed via manual
    testing that `request.is_disconnected()` does not reliably fire for a
    long-lived streaming response under plain uvicorn (the polling loop
    can be left suspended indefinitely once the client goes away, with no
    exception and no further iterations). The *actual* guarantee that a
    character frees up again is the claim's staleness timeout
    (CLAIM_STALE_SECONDS in app/db/repositories/character.py) once
    heartbeats stop arriving, plus the frontend's explicit `pagehide` ->
    POST /release call (static/js/app.js) for the common clean-close case.
    """
    bus = request.app.state.event_bus

    async with get_db() as db:
        char = await CharacterRepository(db).get(character_id)

    char_name     = char.name            if char else "Unknown"
    char_location = char.current_location if char else ""

    async def stream():
        q = bus.subscribe(campaign_id)

        # Announce arrival to every other connected player
        await bus.publish(campaign_id, {
            "type": "player_join",
            "character_id": character_id,
            "character_name": char_name,
            "location_id": char_location,
        })

        async def keep_seat():
            # By the clock, not by silence: other players' events must not postpone it until the seat lapses.
            while client_id:
                await asyncio.sleep(_KEEPALIVE_INTERVAL)
                try:
                    async with get_db() as db:
                        await CharacterRepository(db).touch_claim(character_id, client_id)
                except Exception as exc:
                    logger.warning("Claim heartbeat error: %s", exc)

        beat = asyncio.create_task(keep_seat())
        try:
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=_KEEPALIVE_INTERVAL)
                    # Don't echo events back to the character that triggered
                    # them (e.g. a player's own narration streaming back to
                    # their own tab) -- EXCEPT a few the frontend
                    # deliberately relies on receiving for its OWN
                    # character_id:
                    #  - player_move: how a tab notices it was relocated by
                    #    something other than its own typed action.
                    #  - chapter_transition: the acting client is the one
                    #    that just got teleported to a new scene -- it needs
                    #    the blocking "the story moves on" modal MORE than
                    #    the bystanders do. Without this it only ever saw
                    #    the small inline notices and the jump felt
                    #    unannounced (confirmed live).
                    if (
                        event.get("character_id") == character_id
                        and event.get("type") not in ("player_move", "chapter_transition")
                    ):
                        continue
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            beat.cancel()
            bus.unsubscribe(campaign_id, q)
            if client_id:
                try:
                    async with get_db() as db:
                        await CharacterRepository(db).release(character_id, client_id)
                except Exception as exc:
                    logger.warning("Claim release error: %s", exc)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Spectator stream (read-only, invisible)
# ---------------------------------------------------------------------------

@router.get("/{campaign_id}/spectate")
async def spectate_stream(campaign_id: int, request: Request, pin: str = ""):
    """Read-only SSE feed of EVERYTHING happening in a campaign, for the
    /spectate page. Unlike campaign_event_stream above, a spectator is
    invisible: it never publishes player_join, never touches a character
    claim (so no character looks "in use" or appears in the party roster /
    "In This Room"), and receives every event, including each player's own
    narration, which a player's own stream filters out. It only subscribes
    to the bus, so it can't change game state.

    Gated by the campaigns PIN (config.yaml `campaigns_pin`) -- the same one
    the campaign picker uses -- since it reveals every player's private
    narration. Events are passed through unchanged, with `location_name`
    and `character_name` filled in where only ids were published.
    """
    if pin != get_app_config().campaigns_pin:
        raise HTTPException(status_code=403, detail="Incorrect PIN")
    bus = request.app.state.event_bus

    loc_names: dict[str, str] = {}
    char_names: dict[int, str] = {}

    async def _loc_name(loc_id: str) -> str:
        if not loc_id:
            return ""
        if loc_id not in loc_names:
            try:
                async with get_db() as db:
                    loc = await LocationRepository(db).get(campaign_id, loc_id)
                loc_names[loc_id] = (loc.name if loc else "") or loc_id
            except Exception:
                loc_names[loc_id] = loc_id
        return loc_names[loc_id]

    async def _roster() -> list[dict]:
        async with get_db() as db:
            chars = await CharacterRepository(db).list_for_campaign(campaign_id)
        out = []
        for c in chars:
            char_names[c.id] = c.name
            if c.in_use:
                out.append({"id": c.id, "name": c.name, "character_class": c.character_class,
                            "level": c.level, "location_id": c.current_location,
                            "location_name": await _loc_name(c.current_location)})
        return out

    async def stream():
        q = bus.subscribe(campaign_id)
        try:
            yield ": connected\n\n"
            hello = {"type": "spectator_hello", "players": await _roster(), "mood": _last_mood.get(campaign_id)}
            yield f"data: {json.dumps(hello)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=_KEEPALIVE_INTERVAL)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                event = dict(event)
                if event.get("character_name"):
                    char_names[event.get("character_id")] = event["character_name"]
                elif event.get("character_id") in char_names:
                    event["character_name"] = char_names[event["character_id"]]
                for key in ("location_id", "from_location_id", "to_location_id"):
                    if event.get(key):
                        event[key.replace("_id", "_name")] = await _loc_name(event[key])
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            bus.unsubscribe(campaign_id, q)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Party roster
# ---------------------------------------------------------------------------

@router.get("/{campaign_id}/party")
async def get_party(campaign_id: int):
    """Return actively-claimed player characters with their current location.

    Unclaimed character rows (no one has picked them) aren't real party
    members, so they're excluded here -- otherwise they'd show up in the
    "In This Room" panel as a phantom second player.
    """
    async with get_db() as db:
        chars = await CharacterRepository(db).list_for_campaign(campaign_id)
    return [
        {
            "id": c.id,
            "name": c.name,
            "race": c.race,
            "character_class": c.character_class,
            "level": c.level,
            "current_location": c.current_location,
        }
        for c in chars
        if c.in_use
    ]


# ---------------------------------------------------------------------------
# Party chat (room-scoped)
# ---------------------------------------------------------------------------

class PartyChatRequest(BaseModel):
    character_id: int
    message: str


@router.post("/{campaign_id}/party-chat")
async def party_chat(campaign_id: int, body: PartyChatRequest, request: Request):
    """Broadcast an in-room speech message. Recipients filter by location_id."""
    bus = request.app.state.event_bus

    async with get_db() as db:
        char = await CharacterRepository(db).get(body.character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found")

    await bus.publish(campaign_id, {
        "type": "party_chat",
        "character_id": body.character_id,
        "character_name": char.name,
        "location_id": char.current_location,
        "message": body.message,
    })
    return {"ok": True}
