"""Per-campaign narrator style, chosen at campaign creation.

`check_ins` (default False): the narrator reads the feelings a player types ("ugh, this is confusing"), answers the person as well
as the story, and may step out as "Narrator:" to encourage them. That is meant for younger players, so it is opt-in. With it off (the default) the narrator
still answers questions and says exactly what to do next, but never comments on how the player seems to feel.

Stored under campaigns.settings["narrator"] = {"check_ins": false}; absent means off.
"""

from __future__ import annotations

import json


async def get_check_ins(db, campaign_id: int) -> bool:
    async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    try:
        settings = json.loads(row["settings"] or "{}")
    except (TypeError, ValueError):
        return False
    cfg = settings.get("narrator")
    return bool(isinstance(cfg, dict) and cfg.get("check_ins") is True)
