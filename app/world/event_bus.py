"""In-memory broadcast bus for real-time campaign party events."""

from __future__ import annotations
import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


class CampaignEventBus:
    """Broadcast events to all connected players of a campaign.

    Each subscriber gets its own asyncio.Queue.  Events are delivered to every
    queue except the one owned by the character that triggered the event
    (self-filtering is done in the SSE endpoint, not here).
    """

    def __init__(self) -> None:
        self._subs: dict[int, list[asyncio.Queue]] = {}

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------

    def subscribe(self, campaign_id: int) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subs.setdefault(campaign_id, []).append(q)
        logger.debug(
            "Party event subscriber added for campaign %d (%d total)",
            campaign_id, len(self._subs[campaign_id]),
        )
        return q

    def unsubscribe(self, campaign_id: int, q: asyncio.Queue) -> None:
        subs = self._subs.get(campaign_id, [])
        try:
            subs.remove(q)
        except ValueError:
            pass
        logger.debug(
            "Party event subscriber removed for campaign %d (%d remaining)",
            campaign_id, len(subs),
        )

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    async def publish(self, campaign_id: int, event: dict[str, Any]) -> None:
        """Broadcast *event* to every subscriber of *campaign_id*."""
        for q in list(self._subs.get(campaign_id, [])):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Slow subscriber — drop the event rather than block the game loop.
                logger.warning("Party event queue full for campaign %d — event dropped", campaign_id)

    def subscriber_count(self, campaign_id: int) -> int:
        return len(self._subs.get(campaign_id, []))
