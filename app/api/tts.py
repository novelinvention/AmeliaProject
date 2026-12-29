"""Narration text-to-speech API ("Read to me").

All endpoints degrade cleanly: if TTS is disabled or the model files are
missing, /voices reports available=false and the audio routes return 503.
The frontend hides the feature in that case.
"""

from __future__ import annotations

import base64
import json
import logging

from pathlib import Path
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tts", tags=["tts"])

# Audio is content-addressed (cache keyed by voice+speed+text), so it is safe
# for the browser to cache hard -- the same narration never changes.
_AUDIO_HEADERS = {"Cache-Control": "public, max-age=86400"}


def _engine(request: Request):
    return getattr(request.app.state, "tts", None)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    # Silence-pad overrides (ms). The client sends a small lead for
    # mid-stream sentence fragments so queued clips play gap-free; omitted
    # for a whole-turn read, which uses the config default.
    lead_ms: int | None = Field(default=None, ge=0, le=2000)
    tail_ms: int | None = Field(default=None, ge=0, le=2000)
    # When set, quoted dialogue is spoken in each character's own voice
    # (see app/core/voice_cast.py). The response carries an
    # X-Tts-Segments header (base64 JSON) with per-segment char/time spans
    # so the client can pace its text reveal across the voice changes.
    campaign_id: int | None = None
    # The acting character's current location, so the voice cast is scoped
    # to the NPCs physically in the scene -- a bare "she says" then resolves
    # to the one woman present instead of falling to the narrator.
    location_id: str | None = None


def _npc_cast_row(n) -> dict:
    return {
        "name": n.name, "appearance": getattr(n, "appearance", "") or "",
        "race": getattr(n, "race", ""),
        "npc_class": getattr(n, "npc_class", ""),
        "personality": getattr(n, "personality", "") or "",
        "history": getattr(n, "history", "") or "",
        "goals": getattr(n, "goals", "") or "",
        "secrets": getattr(n, "secrets", "") or "",
        "faction": getattr(n, "faction", "") or "",
        "present": True,
    }


def voice_cast_row(v: dict) -> dict:
    """The cast row of a voice-only speaker (campaign `voices:`): never 'present' (a bare "he says" is not about them),
    flagged `effect` so the TTS engines can play the line through the radio filter."""
    words = " ".join(w for w in (v.get("gender"), v.get("tone"), v.get("about")) if w)
    return {"name": v["name"], "appearance": "", "race": "", "npc_class": "", "personality": words,
            "history": "", "goals": "", "secrets": "", "faction": "", "present": False,
            "effect": v.get("effect") or "radio"}


async def _cast_npcs(campaign_id: int, location_id: str | None = None) -> list[dict]:
    """Per-NPC profiles the voice caster needs (name + the gender/tone
    fields it scans). When `location_id` is given, the NPCs physically
    there come first and are flagged `present` -- so a bare "he says" in
    the narration resolves to the man in the scene, not some other man on
    the roster. Fails open to [] on any DB hiccup."""
    try:
        from app.db.database import get_db
        from app.db.repositories.character import CharacterRepository, NPCRepository
        async with get_db() as db:
            repo = NPCRepository(db)
            everyone = await repo.list_for_campaign(campaign_id)
            here_names: set[str] = set()
            if location_id:
                here_names = {
                    n.name for n in await repo.list_at_location(campaign_id, location_id)
                }
            characters = await CharacterRepository(db).list_for_campaign(campaign_id)
        rows: list[dict] = []
        for n in everyone:
            r = _npc_cast_row(n)
            r["present"] = (not here_names) or (n.name in here_names)
            rows.append(r)
        rows.sort(key=lambda r: not r["present"])   # present first
        # The story's own protagonist (a player embodying a book character) speaks in the narration too -- "you ask",
        # a book exchange -- and her lines get her own voice, not the narrator's.
        hero = next((c for c in characters if getattr(c, "protagonist_source_name", None)), None)
        if hero is not None:
            rows.append({
                "name": hero.protagonist_source_name, "appearance": "", "race": getattr(hero, "race", ""),
                "npc_class": getattr(hero, "character_class", ""),
                "personality": " ".join(filter(None, (getattr(hero, k, "") or "" for k in (
                    "personality_traits", "bonds", "ideals", "flaws")))),
                "history": getattr(hero, "background", "") or "", "goals": "", "secrets": "", "faction": "",
                "present": True, "is_protagonist": True,
            })
        try:
            from app.world.chapters import get_campaign_voices
            async with get_db() as db:
                for v in await get_campaign_voices(db, campaign_id):
                    row = voice_cast_row(v)
                    known = next((r for r in rows if r["name"].lower() == row["name"].lower()), None)
                    if known is not None:
                        known["effect"] = row["effect"]     # an NPC given an effect keeps their own profile
                    else:
                        rows.append(row)
        except Exception:  # pragma: no cover
            logger.debug("voice-only speakers not loaded", exc_info=True)
        return rows
    except Exception as exc:  # pragma: no cover - degrade to single voice
        logger.debug("voice-cast NPC load failed for campaign %s: %s", campaign_id, exc)
        return []


def _template_npc(settings: str, name: str, campaigns_path: str = "campaigns") -> dict:
    """This person's entry in the campaign's campaign.yaml, without the name (the name never decides). {} if unreadable."""
    try:
        template = json.loads(settings or "{}").get("template_name")
        if not template:
            return {}
        data = yaml.safe_load((Path(campaigns_path) / template / "campaign.yaml").read_text(encoding="utf-8")) or {}
        for n in data.get("npcs") or []:
            if str(n.get("name", "")).strip().lower() == name:
                return {**n, "name": ""}
    except (OSError, ValueError, yaml.YAMLError, AttributeError, TypeError):
        pass
    return {}


@router.get("/protagonist-gender")
async def protagonist_gender(character_id: int):
    """Is the story's protagonist (the book character this player embodies) a woman? The client uses it to default
    the narrator to a female voice when the player has not picked a voice themselves. Read from the pronouns in
    the character's own profile -- never from the name. 'unknown' for an ordinary new-arrival character."""
    try:
        from app.core.voice_cast import guess_gender
        from app.db.database import get_db
        from app.db.repositories.character import CharacterRepository, NPCRepository
        async with get_db() as db:
            hero = await CharacterRepository(db).get(character_id)
            if hero is None or not getattr(hero, "protagonist_source_name", None):
                return {"gender": "unknown"}
            npcs = await NPCRepository(db).list_for_campaign(hero.campaign_id)
        src = hero.protagonist_source_name.strip().lower()
        gender = "unknown"
        for n in npcs:
            if n.name.strip().lower() == src:
                gender = guess_gender({**_npc_cast_row(n), "name": ""})
                break
        if gender == "unknown":
            # Playing the protagonist removes their entry from the cast, so read it from the campaign file.
            async with get_db() as db:
                async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (hero.campaign_id,)) as cur:
                    row = await cur.fetchone()
            gender = guess_gender(_template_npc((row["settings"] if row else "") or "", src))
        if gender == "unknown":
            gender = guess_gender({
                "name": "", "personality": " ".join(filter(None, (getattr(hero, k, "") or "" for k in (
                    "personality_traits", "bonds", "ideals", "flaws")))),
                "history": getattr(hero, "background", "") or "",
            })
        return {"gender": gender}
    except Exception as exc:  # pragma: no cover - never block play on a voice nicety
        logger.debug("protagonist gender lookup failed for character %s: %s", character_id, exc)
        return {"gender": "unknown"}


@router.get("/voices")
async def list_voices(request: Request):
    eng = _engine(request)
    if eng is None:
        return {"enabled": False, "available": False, "voices": []}
    payload = eng.status()
    payload["voices"] = eng.list_voices() if eng.available else []
    return payload


@router.post("/prefs")
async def set_prefs(request: Request, body: dict):
    """Persist the player's chosen narrator voice + speed server-side so it
    is the game's default on any browser (config.yaml is only the
    fallback). The client still keeps its own localStorage copy for an
    instant first paint."""
    from app.core.tts import save_tts_prefs, load_tts_prefs
    eng = _engine(request)
    voice = (body or {}).get("voice")
    if voice and eng is not None and eng.available:
        known = {v["id"] for v in eng.list_voices()}
        if voice not in known:                    # ignore a voice this engine lacks
            voice = None
    save_tts_prefs(voice=voice, speed=(body or {}).get("speed"))
    return load_tts_prefs()


@router.get("/sample")
async def sample_voice(request: Request, voice: str | None = None, speed: float = 1.0):
    """Speak the configured static sample sentence in one voice -- powers the
    'Sample' button in the voice picker."""
    eng = _engine(request)
    if eng is None or not eng.available:
        raise HTTPException(status_code=503, detail="TTS is not available on this server")
    try:
        audio = await eng.synthesize(eng.cfg.sample_text, voice=voice, speed=speed)
    except Exception as exc:
        logger.warning("TTS sample failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc
    return Response(content=audio, media_type="audio/wav", headers=_AUDIO_HEADERS)


@router.post("/speak")
async def speak(request: Request, body: SpeakRequest):
    """Synthesise narration text. Content-addressed + cached, so repeat plays
    (and other players in the same room) are served from disk."""
    import time as _time
    _t0 = _time.monotonic()
    try:
        return await _speak_impl(request, body)
    finally:
        try:
            from app.core.turn_timing import note_standalone
            note_standalone("tts_speak", seconds=round(_time.monotonic() - _t0, 2), chars=len(body.text or ""))
        except Exception:
            pass


async def _speak_impl(request: Request, body: SpeakRequest):
    eng = _engine(request)
    if eng is None or not eng.available:
        raise HTTPException(status_code=503, detail="TTS is not available on this server")
    headers = {**_AUDIO_HEADERS, "Content-Disposition": 'inline; filename="narration.wav"'}
    # segments' char_start/char_end are offsets into clean_for_speech's
    # OUTPUT, not `body.text` itself -- clean_for_speech can change the
    # character count (the "--"/":" pause-mark substitution isn't
    # length-preserving: " -- " (4 chars) becomes ", <PAUSE_MARK>" (3)).
    # The client's paced text reveal was built against the ORIGINAL text
    # it already had, so any such length delta accumulates and the reveal
    # falls that many characters short of the true end -- confirmed live:
    # a chapter-transition note containing " -- " revealed its full body
    # except the very last character, a closing quotation mark. Handing
    # the client the actual cleaned text (what was really segmented and
    # spoken) instead of trusting its own copy of the raw text closes the
    # gap regardless of how many such substitutions a passage contains.
    from app.core.tts import clean_for_speech, displayable
    headers["X-Tts-Clean-Text"] = base64.b64encode(
        displayable(clean_for_speech(body.text, eng.cfg.max_chars)).encode()
    ).decode()
    headers["Access-Control-Expose-Headers"] = "X-Tts-Clean-Text"
    audio = None
    if body.campaign_id:
        try:
            # The eager pre-warm (app/api/sessions.py) already synthesised
            # this exact clip with a scene-scoped cast and it is served from
            # the content cache here; this whole-roster cast is only the
            # fallback for an uncached call.
            npcs = await _cast_npcs(body.campaign_id, body.location_id)
            from app.core.tts import use_pronunciations
            from app.world.campaign_pronunciations import pronunciations_for_campaign
            with use_pronunciations(await pronunciations_for_campaign(body.campaign_id)):
                audio, segments, name_spans = await eng.synthesize_narration(
                    body.text, narrator_voice=body.voice, speed=body.speed,
                    lead_ms=body.lead_ms, tail_ms=body.tail_ms,
                    npcs=npcs, campaign_id=body.campaign_id,
                    llm=getattr(request.app.state, "llm", None),
                )
            headers["X-Tts-Segments"] = base64.b64encode(
                json.dumps(segments).encode()
            ).decode()
            # Every roster NPC's NAME mentioned in narration (not just where
            # they speak), each tagged with their own already-established
            # voice -- lets the client color a character's name to match
            # their voice everywhere they're mentioned, the same way a
            # reader already associates a color with a character.
            headers["X-Tts-Name-Spans"] = base64.b64encode(
                json.dumps(name_spans).encode()
            ).decode()
            headers["Access-Control-Expose-Headers"] = (
                "X-Tts-Segments, X-Tts-Name-Spans, X-Tts-Clean-Text")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            # Multi-voice is a nice-to-have -- never let it break narration.
            logger.warning("multi-voice narration failed, falling back to single voice: %s", exc)
            audio = None
    if audio is None:
        try:
            from app.core.tts import use_pronunciations
            from app.world.campaign_pronunciations import pronunciations_for_campaign
            with use_pronunciations(await pronunciations_for_campaign(body.campaign_id)):
                audio = await eng.synthesize(body.text, voice=body.voice, speed=body.speed,
                                             lead_ms=body.lead_ms, tail_ms=body.tail_ms)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("TTS speak failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc
    return Response(content=audio, media_type="audio/wav", headers=headers)
