"""A safety net so a player cannot be left stuck: if the story's current step is already satisfied (the fight was won, the room
reached) but nothing advanced it, advance it now.

The story normally advances at the moments it is checked (after a narrated turn, after a fight ends, on a move). Any gap in
those moments (a fight ended by a path that missed the check, a step satisfied while the player only used buttons) leaves the
step done but the story still, the next exit locked, and the player with nothing to try. The page asks for the current
objective and the room list all the time, so those requests call this first. It only does what the normal checks would have
done: advance_story with the character's own location and the story's current chapter.
"""
from __future__ import annotations

import logging

from app.db.database import get_db

logger = logging.getLogger(__name__)


async def unstick_story(campaign_id: int, event_bus=None) -> bool:
    """Advance the story for every player character whose current step is already satisfied. True if anything moved.
    Never raises: a failure here must not break the request that called it."""
    try:
        from app.db.repositories.campaign import SessionRepository
        from app.db.repositories.character import CharacterRepository
        from app.world.chapters import apply_advance_steps, get_campaign_chapters, get_current_chapter_index
        from app.world.story_progress import TurnContext, advance_story
        moved = False
        async with get_db() as db:
            chapters = await get_campaign_chapters(db, campaign_id)
            idx = await get_current_chapter_index(db, campaign_id) if chapters else 0
            chapter = chapters[idx] if chapters and 0 <= idx < len(chapters) else ""
            # Only a step decided by an ENCOUNTER's outcome: a won fight or a settled meeting needs no narration to be
            # finished. A step that waits on a scene or a conversation keeps its own pacing (the narrated turn).
            from app.db.repositories.character import QuestRepository
            from app.world.story_progress import _stage_field, current_beat
            beat = current_beat(await QuestRepository(db).list_for_campaign(campaign_id, discovered_only=False))
            when = (_stage_field(beat[2], "advance_when", {}) or {}) if beat else {}
            if not (isinstance(when, dict) and when.get("encounter")):
                return False
            sess = await SessionRepository(db).get_active(campaign_id)
            for char in await CharacterRepository(db).list_for_campaign(campaign_id):
                advanced = await advance_story(
                    db, campaign_id, TurnContext(location_id=char.current_location or "", chapter=chapter))
                await db.commit()
                if advanced:
                    moved = True
                    await apply_advance_steps(db, campaign_id, char.id, advanced,
                                              session_id=sess.id if sess else None, event_bus=event_bus)
                    break                       # the story is shared: one character's advance is the campaign's
        return moved
    except Exception:
        logger.warning("story self-check failed (non-fatal)", exc_info=True)
        return False
