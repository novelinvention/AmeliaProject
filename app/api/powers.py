"""The suit tab's data: GET what the player may see, POST a new loadout (app/world/powers.py).

Locked abilities and the Attunement number are never in a response. A campaign with no `powers:` block answers
{"enabled": false} so the page can hide the tab.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.db.database import get_db
from app.world import powers

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/campaigns", tags=["powers"])


class LoadoutBody(BaseModel):
    abilities: list[str]


@router.get("/{campaign_id}/powers")
async def get_powers(campaign_id: int):
    async with get_db() as db:
        cfg, state = await powers.load(db, campaign_id)
        if not cfg:
            return {"enabled": False}
        await powers.save(db, campaign_id, state)      # the tick (recovery since the last look) is kept
        return powers.view_for_player(cfg, state)


@router.post("/{campaign_id}/powers/loadout")
async def set_loadout(campaign_id: int, body: LoadoutBody):
    async with get_db() as db:
        cfg, state = await powers.load(db, campaign_id)
        if not cfg:
            raise HTTPException(status_code=404, detail="This campaign has no suit.")
        ok, why = powers.set_loadout(cfg, state, body.abilities)
        if not ok:
            raise HTTPException(status_code=400, detail=why)
        await powers.save(db, campaign_id, state)
        return powers.view_for_player(cfg, state)
