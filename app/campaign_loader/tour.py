"""The guided tour ("Show me how"). A campaign offers one by shipping `tour.json` beside its campaign.yaml (the steps are
read by static/js/tour.js). The tour plays in a throwaway copy of that campaign, so it never touches anyone's own game."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.campaign_loader.loader import load_campaign_from_yaml
from app.db.database import get_db
from app.db.repositories.campaign import CampaignRepository

logger = logging.getLogger(__name__)
COPY_FLAG = "tour_copy"                  # campaign setting that marks a practice copy


def tour_template(campaigns_path: str) -> tuple[str, dict] | None:
    """(template folder name, its tour script) for the first campaign that ships a readable tour.json."""
    for path in sorted(Path(campaigns_path).glob("*/tour.json")):
        try:
            script = json.loads(path.read_text(encoding="utf-8"))
            if script.get("steps") and (path.parent / "campaign.yaml").exists():
                return path.parent.name, script
        except Exception as exc:
            logger.warning("Unreadable tour %s: %s", path, exc)
    return None


async def delete_tour_copies() -> int:
    async with get_db() as db:
        async with db.execute("SELECT id, settings FROM campaigns") as cur:
            rows = await cur.fetchall()
        repo, count = CampaignRepository(db), 0
        for row in rows:
            try:
                settings = json.loads(row["settings"] or "{}")
            except json.JSONDecodeError:
                continue
            if settings.get(COPY_FLAG):
                await repo.delete(row["id"])
                count += 1
    return count


async def create_tour_copy(yaml_path: str | Path):
    """A new campaign from the template, as the book has it (no invention, no trading post), marked as a practice copy.
    Its own name keeps a later "load this story" from resuming it."""
    from app.campaign_loader.loader import _load_yaml
    name = str(_load_yaml(Path(yaml_path)).get("name", "Story")).strip()
    campaign = await load_campaign_from_yaml(yaml_path, overwrite_name=f"{name} (tour)", force_new=True,
                                             add_trading_post=False, improvisation=False, improvisation_level=0)
    async with get_db() as db:
        async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign.id,)) as cur:
            row = await cur.fetchone()
        settings = json.loads(row["settings"] or "{}")
        settings[COPY_FLAG] = True
        await db.execute("UPDATE campaigns SET settings = ? WHERE id = ?", (json.dumps(settings), campaign.id))
        await db.commit()
    return campaign
