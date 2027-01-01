"""Pydantic models for campaigns and sessions."""

from __future__ import annotations
from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class CampaignCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    setting: str = "Forgotten Realms"
    tone: str = "serious"
    # Chosen once at creation and never changed afterward -- there is no
    # update endpoint for these three fields. "en"/"en"/False (all
    # defaults) is a full no-op: no translation call is ever made and
    # behavior is identical to a campaign created before this existed.
    # See app/world/language_settings.py for how these are read back.
    input_language: str = "en"
    output_language: str = "en"
    debug_translation: bool = False
    # Friendly check-ins ("I can see you are feeling frustrated...", sympathy, reassurance, cheering): OFF by default; for younger players.
    # Chosen once at creation. See app/world/narrator_settings.py.
    narrator_check_ins: bool = False


class CampaignUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = None
    setting: str | None = None
    tone: str | None = None


class Campaign(BaseModel):
    id: int
    name: str
    description: str
    setting: str
    tone: str
    created_at: str
    is_active: bool
    # Populated only by GET /{campaign_id} (app/api/campaigns.py's
    # get_campaign) from app/world/campaign_rules.py's get_campaign_rules --
    # not a real column, so list_all/get_active/create/update leave this at
    # its default rather than each doing an extra settings lookup no caller
    # of those needs.
    campaign_rules: list[str] = []
    # pp/gp/ep/sp/cp -> display label. Populated by the endpoints the client
    # loads on join (get_active / activate / get_campaign); non-fantasy
    # genres relabel the denominations (see app/core/currency.py). Empty
    # elsewhere -- callers of list_all/create/update don't need it.
    currency_labels: dict[str, str] = {}
    # Campaign genre ("fantasy", "modern", "sci-fi", "horror", ...), from the
    # cached classifier result. Populated by the same endpoints as
    # currency_labels (get_active / activate / get_campaign); "fantasy"
    # elsewhere. The client uses it to hide magic-only UI (the Spells tab)
    # and drop race labels for non-fantasy settings.
    genre: str = "fantasy"


class SessionCreate(BaseModel):
    campaign_id: int


class Session(BaseModel):
    id: int
    campaign_id: int
    session_number: int
    started_at: str
    ended_at: str | None
    summary: str
    is_active: bool


class ActionRequest(BaseModel):
    character_id: int
    #: The browser's id; required when someone holds the character (app/world/party.py).
    client_id: str | None = None
    action: str = Field(..., min_length=1, max_length=2000)
    # Overrides which Ollama model the DM uses for this single turn.
    # Unused by real play (always None) -- exists for tools/model_compare.py
    # to exercise the same running server against different models without
    # restarting it.
    model: str | None = None
    # True only for the client's own synthetic "What is visible from X?"
    # auto-look-around (static/js/app.js's autoAction, fired on arrival and
    # on session start/resume) -- that string is always hardcoded English,
    # never something a player typed, so it must skip input translation
    # (see NarratorAgent.process_action's skip_input_translation) or a
    # non-English input campaign would try to translate it FROM that
    # language, which it isn't written in. Output translation still
    # applies normally either way.
    is_system_action: bool = False
    # The acting player's chosen narration voice + speed (static/js/app.js
    # TTS prefs). When set and TTS is enabled, the server pre-synthesises
    # this turn's finished narration in that voice in the background, so the
    # player's "Read to me" click is served instantly from cache. Purely an
    # optimisation -- omitting it just means the first click pays the synth.
    tts_voice: str | None = None
    tts_speed: float | None = Field(default=None, ge=0.5, le=2.0)
    # The acting player has auto-read on, so their client will drive its own
    # word reveal paced to the spoken audio. The server drops the artificial
    # per-word delay (fast_reveal) and stops forwarding the word stream to
    # this client -- co-located party members still get it mirrored.
    tts_autoread: bool = False


class EventOut(BaseModel):
    id: int
    event_type: str
    description: str
    timestamp: str
    data: dict[str, Any] = {}
