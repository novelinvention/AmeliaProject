"""Timeline events the player can stop (NPC_AND_EVENTS_PLAN.md step 2).

An event may carry `requires` (all must hold or it never happens):
  - {alive: "Npc Name"}   that person has not been killed
  - {not_flag: name}      the story flag has not been earned
A flag is described in the campaign's top-level `story_flags`; after a turn with that person present the model is asked
whether it is now true (default: no). `happens_with_chapter` names the chapter by which the story has shown the event,
after which it can no longer be prevented. `if_prevented` is narrated once; `ends_quest` closes that quest, so the story
does not walk on into chapters that assume the event happened. A campaign with none of these behaves as before.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import WorldStateRepository

logger = logging.getLogger(__name__)


async def _load(ws: WorldStateRepository, campaign_id: int, key: str, default: Any) -> Any:
    try:
        return json.loads(await ws.get(campaign_id, key) or "") or default
    except (TypeError, ValueError):
        return default


async def _broken(db, ws, campaign_id: int, conditions: list) -> bool:
    for c in conditions:
        if not isinstance(c, dict):
            continue
        if c.get("not_flag") and await ws.get(campaign_id, f"flag_{c['not_flag']}"):
            return True
        if c.get("alive"):
            async with db.execute("SELECT is_alive FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                                  (campaign_id, str(c["alive"]))) as cur:
                row = await cur.fetchone()
            if row and not row["is_alive"]:
                return True
    return False


async def check_prevented(campaign_id: int) -> list[str]:
    """Settle every conditional event: prevented, or overtaken by the story. Returns the ids newly prevented."""
    from app.world.chapters import get_campaign_chapters, get_current_chapter_index
    from app.world.improvisation import allows_improvisation
    if not await allows_improvisation(campaign_id):
        return []
    prevented: list[dict[str, Any]] = []
    async with get_db() as db:
        ws = WorldStateRepository(db)
        timeline = await _load(ws, campaign_id, "timeline", [])
        pending = [e for e in timeline if isinstance(e, dict) and e.get("requires")
                   and not e.get("fired") and not e.get("overtaken")]
        if not pending:
            return []
        chapters = await get_campaign_chapters(db, campaign_id)
        index = await get_current_chapter_index(db, campaign_id) if chapters else 0
        changed = False
        for event in pending:
            chapter = event.get("happens_with_chapter")
            if chapter in chapters and index >= chapters.index(chapter):
                event["overtaken"] = changed = True
            elif await _broken(db, ws, campaign_id, event["requires"]):
                event["fired"] = event["prevented"] = changed = True
                prevented.append(event)
                if event.get("ends_quest"):
                    await db.execute(
                        "UPDATE quests SET status = 'completed', completed_at = datetime('now') "
                        "WHERE campaign_id = ? AND name = ? AND status = 'active'", (campaign_id, event["ends_quest"]))
        if changed:
            await ws.set(campaign_id, "timeline", json.dumps(timeline))
            endings = [e["if_prevented"] for e in prevented if e.get("if_prevented")]
            if endings:      # shown to the player word for word (take_endings), not left to the narrator to retell
                await ws.set(campaign_id, "pending_endings",
                             json.dumps(await _load(ws, campaign_id, "pending_endings", []) + endings))
            await db.commit()
    for event in prevented:
        logger.info("Campaign %d: event %s was prevented", campaign_id, event.get("id"))
    return [e.get("id", "") for e in prevented]


async def take_endings(campaign_id: int) -> list[str]:
    """The endings not yet shown, each returned once."""
    async with get_db() as db:
        ws = WorldStateRepository(db)
        endings = await _load(ws, campaign_id, "pending_endings", [])
        if endings:
            await ws.set(campaign_id, "pending_endings", "[]")
            await db.commit()
    return endings


async def check_flags(llm: Any, campaign_id: int, turn: dict[str, Any]) -> list[str]:
    """Ask, for each unearned flag about someone present, whether this turn made it true. Returns the flags set."""
    from app.world.improvisation import allows_improvisation
    if not await allows_improvisation(campaign_id):
        return []
    async with get_db() as db:
        ws = WorldStateRepository(db)
        flags = await _load(ws, campaign_id, "story_flags", {})
        open_flags = {k: v for k, v in flags.items() if v.get("about") in turn["present"]
                      and not await ws.get(campaign_id, f"flag_{k}")}
    earned = []
    for name, flag in open_flags.items():
        prompt = (
            f"{turn['character_name']} did or said: \"{turn['action'].strip()[:400]}\"\n\n"
            f"What happened:\n\"\"\"\n{turn['narration'].strip()[:1800]}\n\"\"\"\n\n"
            f"Question: after this, is the following now true? \"{flag['means']}\"\n"
            "Answer true only if the text shows it actually happened. A plan, wish, threat, accusation, question or "
            "attempt is NOT enough. If unsure, false.\n"
            'Reply with ONE short JSON object: {"true": true} or {"true": false}.')
        try:
            raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0, timeout=60)
        except Exception as exc:
            logger.warning("story flag check failed: %s", exc)
            continue
        if re.search(r'"true"\s*:\s*true', raw or "", re.I):
            earned.append(name)
    if earned:
        async with get_db() as db:
            ws = WorldStateRepository(db)
            for name in earned:
                await ws.set(campaign_id, f"flag_{name}", "1")
            await db.commit()
        logger.info("Campaign %d: story flags earned: %s", campaign_id, ", ".join(earned))
    return earned
