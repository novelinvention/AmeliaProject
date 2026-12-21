"""PIN gate for the narrator's web lookup (`[[web_search: ...]]`, see game_actions.py).

The lookup sends text off this machine, so it is off until someone enters the server PIN (config.yaml `campaigns_pin`,
the same one that guards the campaign picker). The first time the narrator wants a lookup in a session the player is
asked for the PIN; a right PIN unlocks lookups for that session, Cancel switches the tool off for it. The state is kept per
session in world_state so it survives a reload, and never in the browser: the client only ever learns true or false."""
from __future__ import annotations

from typing import Any

UNLOCKED, DECLINED = "unlocked", "declined"


def _key(session_id: int) -> str:
    return f"web_search_gate_{session_id}"


async def get_state(db: Any, campaign_id: int, session_id: int) -> str:
    """'unlocked', 'declined' or '' (not asked yet)."""
    from app.db.repositories.world import WorldStateRepository
    value = await WorldStateRepository(db).get(campaign_id, _key(session_id))
    return value if value in (UNLOCKED, DECLINED) else ""


async def set_state(db: Any, campaign_id: int, session_id: int, state: str) -> None:
    from app.db.repositories.world import WorldStateRepository
    await WorldStateRepository(db).set(campaign_id, _key(session_id), state)


def pin_matches(submitted: str, configured: str) -> bool:
    import hmac
    return bool(configured) and hmac.compare_digest(str(submitted or ""), str(configured))
