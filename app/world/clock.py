"""GameClock — in-game time tracking and timeline event firing.

All deterministic. State lives in world_state:
  key 'game_clock'  → {"day": 1, "minute": 480}          (day 1, 08:00)
  key 'timeline'    → JSON list of scheduled events (loaded from campaign.yaml)
                      one-shot:  {id, trigger_day, effect, fired: false}
                      by the minute: {id, trigger_at, effect, fired: false}  -- trigger_at counts minutes from the
                                     start of day 1 ((day - 1) * 1440 + minute); a reaction's
                                     `schedule_event` with `in_minutes: N` sets it N minutes from now
                                     (a story countdown: air running out, a ship arriving)
                      recurring: {id, every_days, effect, last_fired_day: 0}

Time advancement is conservative so narration never skips absurd spans:
  ordinary action  → 10 minutes
  short rest       → 1 hour
  long rest        → 8 hours
  travel           → computed from hours/days given by the caller
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import WorldStateRepository

logger = logging.getLogger(__name__)

MINUTES_PER_DAY = 24 * 60

ACTION_MINUTES     = 10
SHORT_REST_MINUTES = 60
LONG_REST_MINUTES  = 8 * 60

_SHORT_REST_RE = re.compile(r"\bshort\s+rest\b", re.IGNORECASE)
_LONG_REST_RE  = re.compile(r"\b(long\s+rest|sleep|make\s+camp|camp\s+for\s+the\s+night|rest\s+for\s+the\s+night)\b", re.IGNORECASE)

# (start_minute, phase_name) — phases of the in-game day
_DAY_PHASES = [
    (0,        "deep night"),
    (5 * 60,   "dawn"),
    (7 * 60,   "morning"),
    (11 * 60,  "midday"),
    (13 * 60,  "afternoon"),
    (17 * 60,  "evening"),
    (20 * 60,  "night"),
    (23 * 60,  "deep night"),
]


def phase_of_day(minute: int) -> str:
    phase = _DAY_PHASES[0][1]
    for start, name in _DAY_PHASES:
        if minute >= start:
            phase = name
    return phase


def format_time(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def rest_minutes_for_action(player_action: str) -> int:
    """Time cost of a player action: long rest > short rest > ordinary action."""
    if _LONG_REST_RE.search(player_action):
        return LONG_REST_MINUTES
    if _SHORT_REST_RE.search(player_action):
        return SHORT_REST_MINUTES
    return ACTION_MINUTES


class GameClock:
    """Stateless service — clock and timeline live in world_state per campaign."""

    # ------------------------------------------------------------------
    # Clock state
    # ------------------------------------------------------------------

    async def get(self, campaign_id: int) -> dict[str, Any]:
        """Return {'day': int, 'minute': int, 'time': 'HH:MM', 'phase': str}."""
        async with get_db() as db:
            raw = await WorldStateRepository(db).get(campaign_id, "game_clock")
        state = _parse_clock(raw)
        return _describe(state)

    async def advance(self, campaign_id: int, minutes: int) -> dict[str, Any]:
        """Advance the clock. Returns the new state plus any timeline events fired.

        Result: {'day', 'minute', 'time', 'phase', 'days_passed', 'fired_events': [...]}
        """
        if minutes <= 0:
            state = await self.get(campaign_id)
            state["days_passed"] = 0
            state["fired_events"] = []
            return state

        try:                                   # what the player has stopped must not fire below
            from app.world.conditions import check_prevented
            await check_prevented(campaign_id)
        except Exception:
            logger.warning("event condition check failed", exc_info=True)

        async with get_db() as db:
            ws = WorldStateRepository(db)
            state = _parse_clock(await ws.get(campaign_id, "game_clock"))

            old_day = state["day"]
            total = state["minute"] + minutes
            state["day"] += total // MINUTES_PER_DAY
            state["minute"] = total % MINUTES_PER_DAY
            await ws.set(campaign_id, "game_clock", json.dumps(state))

            fired = await self._fire_timeline(ws, campaign_id, state["day"], total_minutes(state))

        result = _describe(state)
        result["days_passed"] = state["day"] - old_day
        result["fired_events"] = fired
        if fired:
            logger.info(
                "Campaign %d timeline fired %d event(s) on day %d",
                campaign_id, len(fired), state["day"],
            )
        return result

    async def advance_for_action(self, campaign_id: int, player_action: str) -> dict[str, Any]:
        """Advance by the action's time cost (detects short/long rest)."""
        minutes = rest_minutes_for_action(player_action)
        result = await self.advance(campaign_id, minutes)
        result["rest_taken"] = (
            "long" if minutes == LONG_REST_MINUTES
            else "short" if minutes == SHORT_REST_MINUTES
            else ""
        )
        return result

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    async def _fire_timeline(
        self, ws: WorldStateRepository, campaign_id: int, current_day: int, current_total: int | None = None
    ) -> list[dict[str, Any]]:
        """Fire due timeline events; persist updated fired/last_fired state."""
        raw = await ws.get(campaign_id, "timeline")
        if not raw:
            return []
        try:
            timeline = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Campaign %d has malformed timeline JSON", campaign_id)
            return []

        fired: list[dict[str, Any]] = []
        changed = False

        for event in timeline:
            if not isinstance(event, dict):
                continue

            # By-the-minute events (story countdowns)
            trigger_at = event.get("trigger_at")
            if trigger_at is not None:
                if not event.get("fired") and current_total is not None and current_total >= int(trigger_at):
                    event["fired"] = True
                    fired.append({"id": event.get("id", ""), "effect": event.get("effect", "")})
                    changed = True
                continue

            # One-shot events
            trigger_day = event.get("trigger_day")
            if trigger_day is not None:
                if not event.get("fired") and current_day >= int(trigger_day):
                    event["fired"] = True
                    fired.append({"id": event.get("id", ""), "effect": event.get("effect", "")})
                    changed = True
                continue

            # Recurring events
            every = event.get("every_days")
            if every:
                every = int(every)
                last = int(event.get("last_fired_day", 0))
                if current_day - last >= every:
                    event["last_fired_day"] = current_day
                    fired.append({"id": event.get("id", ""), "effect": event.get("effect", "")})
                    changed = True

        if changed:
            await ws.set(campaign_id, "timeline", json.dumps(timeline))
        return fired

    async def get_timeline(self, campaign_id: int) -> list[dict[str, Any]]:
        async with get_db() as db:
            raw = await WorldStateRepository(db).get(campaign_id, "timeline")
        try:
            return json.loads(raw) if raw else []
        except json.JSONDecodeError:
            return []

    # ------------------------------------------------------------------
    # Narrator context
    # ------------------------------------------------------------------

    @staticmethod
    def context_block(clock: dict[str, Any]) -> str:
        """Build the time line for the narrator prompt from a get()/advance() result."""
        line = f"Day {clock['day']}, {clock['phase']} ({clock['time']})"
        rest = clock.get("rest_taken")
        if rest == "long":
            line += " — the party has completed a LONG REST (HP and abilities restored, 8 hours passed)"
        elif rest == "short":
            line += " — the party has completed a SHORT REST (1 hour passed)"
        return line


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def total_minutes(state: dict[str, int]) -> int:
    """Minutes since the start of day 1 -- the unit of a by-the-minute timeline event's `trigger_at`."""
    return (int(state["day"]) - 1) * MINUTES_PER_DAY + int(state["minute"])


def _parse_clock(raw: str | None) -> dict[str, int]:
    if raw:
        try:
            data = json.loads(raw)
            return {"day": int(data.get("day", 1)), "minute": int(data.get("minute", 480))}
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return {"day": 1, "minute": 480}  # campaign starts day 1, 08:00


def _describe(state: dict[str, int]) -> dict[str, Any]:
    return {
        "day": state["day"],
        "minute": state["minute"],
        "time": format_time(state["minute"]),
        "phase": phase_of_day(state["minute"]),
    }
