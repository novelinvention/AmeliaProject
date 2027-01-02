"""Speech to text: the page sends a short recording, gets the words back, and puts them on the action line.

Nothing is sent to the narrator from here: the player reads the words and presses Enter. The recording is not saved.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.db.database import get_db
from app.db.repositories.character import NPCRepository
from app.world.language_settings import get_campaign_language

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/stt", tags=["stt"])

MAX_BYTES = 10 * 1024 * 1024


def _engine(request: Request):
    return getattr(request.app.state, "stt", None)


@router.get("/status")
async def status(request: Request):
    engine = _engine(request)
    # https_port: where a browser on another computer must go to be given the microphone (app/core/tls.py).
    return {"available": bool(engine and engine.available),
            "https_port": getattr(request.app.state, "https_port", None)}


async def _names_in_view(db, campaign_id: int, character_id: int) -> list[str]:
    """Names this player can already see: who is in the room and who is playing. Only these, so the recogniser
    cannot put a person the player has not met on their action line."""
    async with db.execute("SELECT name, current_location, id FROM player_characters WHERE campaign_id = ?",
                          (campaign_id,)) as cur:
        players = await cur.fetchall()
    names = [p["name"] for p in players]
    here = next((p["current_location"] for p in players if p["id"] == character_id), None)
    if here:
        names += [n.name for n in await NPCRepository(db).list_at_location(campaign_id, here)]
    return names


@router.post("/transcribe")
async def transcribe(request: Request, campaign_id: int, character_id: int = 0, audio: UploadFile = File(...)):
    engine = _engine(request)
    if not engine or not engine.available:
        raise HTTPException(503, "Speech to text is not installed.")
    data = await audio.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That recording is too long.")
    if not data:
        return {"text": ""}
    async with get_db() as db:
        language = (await get_campaign_language(db, campaign_id)).input
        names = await _names_in_view(db, campaign_id, character_id)
    try:
        text = await asyncio.to_thread(engine.transcribe, data, language, names)
    except Exception:
        logger.exception("Speech to text failed")
        raise HTTPException(500, "Could not make out that recording.")
    return {"text": text}
