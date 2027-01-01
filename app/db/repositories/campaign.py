"""Repository for campaigns and sessions."""

from __future__ import annotations
import json
from typing import Any

import aiosqlite

from app.models.campaign import CampaignCreate, CampaignUpdate, Campaign, Session


class CampaignRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: CampaignCreate) -> Campaign:
        # Written once, at creation, into the same settings JSON blob
        # app/campaign_loader/loader.py already uses for chapters/
        # template_name/etc. -- see app/world/language_settings.py for the
        # read side. No endpoint ever updates this key afterward, which is
        # what makes it immutable for the campaign's lifetime.
        settings = {"language": {
            "input": data.input_language,
            "output": data.output_language,
            "debug_translation": data.debug_translation,
        }}
        if data.narrator_check_ins:
            settings["narrator"] = {"check_ins": True}
        async with self.db.execute(
            """INSERT INTO campaigns (name, description, setting, tone, is_active, settings)
               VALUES (?, ?, ?, ?, 0, ?)""",
            (data.name, data.description, data.setting, data.tone, json.dumps(settings)),
        ) as cur:
            campaign_id = cur.lastrowid
        await self.db.commit()
        return await self.get(campaign_id)

    async def get(self, campaign_id: int) -> Campaign | None:
        async with self.db.execute(
            "SELECT id, name, description, setting, tone, created_at, is_active "
            "FROM campaigns WHERE id = ?",
            (campaign_id,),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        return _row_to_campaign(row)

    async def list_all(self) -> list[Campaign]:
        async with self.db.execute(
            "SELECT id, name, description, setting, tone, created_at, is_active "
            "FROM campaigns ORDER BY created_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_campaign(r) for r in rows]

    async def get_active(self) -> Campaign | None:
        """Return the single active campaign, or None if none is set."""
        async with self.db.execute(
            "SELECT id, name, description, setting, tone, created_at, is_active "
            "FROM campaigns WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ) as cur:
            row = await cur.fetchone()
        return _row_to_campaign(row) if row else None

    async def set_active(self, campaign_id: int) -> Campaign | None:
        """Make campaign_id the one active campaign; deactivate all others."""
        await self.db.execute("UPDATE campaigns SET is_active = 0")
        await self.db.execute(
            "UPDATE campaigns SET is_active = 1 WHERE id = ?", (campaign_id,)
        )
        await self.db.commit()
        return await self.get(campaign_id)

    async def delete(self, campaign_id: int) -> bool:
        async with self.db.execute(
            "DELETE FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            changed = cur.rowcount > 0
        await self.db.commit()
        return changed

    async def update(self, campaign_id: int, data: CampaignUpdate) -> Campaign | None:
        fields = data.model_dump(exclude_unset=True)
        if not fields:
            return await self.get(campaign_id)
        set_clauses = ", ".join(f"{col} = ?" for col in fields)
        await self.db.execute(
            f"UPDATE campaigns SET {set_clauses} WHERE id = ?",
            (*fields.values(), campaign_id),
        )
        await self.db.commit()
        return await self.get(campaign_id)


def _row_to_campaign(row: aiosqlite.Row) -> Campaign:
    return Campaign(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        setting=row["setting"],
        tone=row["tone"],
        created_at=row["created_at"],
        is_active=bool(row["is_active"]),
    )


class SessionRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, campaign_id: int) -> Session:
        async with self.db.execute(
            "SELECT COALESCE(MAX(session_number), 0) + 1 FROM sessions WHERE campaign_id = ?",
            (campaign_id,),
        ) as cur:
            row = await cur.fetchone()
            next_num = row[0] if row else 1

        async with self.db.execute(
            "INSERT INTO sessions (campaign_id, session_number) VALUES (?, ?)",
            (campaign_id, next_num),
        ) as cur:
            session_id = cur.lastrowid

        await self.db.commit()
        return await self.get(session_id)

    async def get(self, session_id: int) -> Session | None:
        async with self.db.execute(
            "SELECT id, campaign_id, session_number, started_at, ended_at, summary, is_active "
            "FROM sessions WHERE id = ?",
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        return _row_to_session(row)

    async def get_active(self, campaign_id: int) -> Session | None:
        async with self.db.execute(
            "SELECT id, campaign_id, session_number, started_at, ended_at, summary, is_active "
            "FROM sessions WHERE campaign_id = ? AND is_active = 1 "
            "ORDER BY id DESC LIMIT 1",
            (campaign_id,),
        ) as cur:
            row = await cur.fetchone()
        return _row_to_session(row) if row else None

    async def list_for_campaign(self, campaign_id: int) -> list[Session]:
        async with self.db.execute(
            "SELECT id, campaign_id, session_number, started_at, ended_at, summary, is_active "
            "FROM sessions WHERE campaign_id = ? ORDER BY session_number DESC",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_session(r) for r in rows]

    async def end_session(self, session_id: int, summary: str = "") -> None:
        await self.db.execute(
            "UPDATE sessions SET is_active = 0, ended_at = datetime('now'), summary = ? "
            "WHERE id = ?",
            (summary, session_id),
        )
        await self.db.commit()

    async def log_event(
        self,
        session_id: int,
        campaign_id: int,
        event_type: str,
        description: str,
        character_id: int | None = None,
        data: dict[str, Any] | None = None,
        location_id: str | None = None,
    ) -> int:
        if character_id is not None:
            # Who else was in the room to hear it: they remember it too (get_recent_events).
            async with self.db.execute(
                "SELECT o.id, a.name, a.current_location FROM player_characters a JOIN player_characters o "
                "ON o.campaign_id = a.campaign_id AND o.id != a.id AND o.current_location = a.current_location "
                "WHERE a.id = ? AND o.claimed_by IS NOT NULL AND o.claimed_at > datetime('now', '-60 seconds')",
                (character_id,),
            ) as cur:
                near = await cur.fetchall()
            if near:
                location_id = location_id or near[0][2]
                # who of the story's people were there too: only they can be asked about it later
                async with self.db.execute("SELECT name FROM npcs WHERE campaign_id = ? AND location = ? AND is_alive = 1",
                                           (campaign_id, location_id)) as cur:
                    present = [r[0] for r in await cur.fetchall()]
                data = {**(data or {}), "heard_by": [r[0] for r in near], "actor": near[0][1], "present": present}
        async with self.db.execute(
            "INSERT INTO events (session_id, campaign_id, character_id, event_type, description, data, location_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, campaign_id, character_id, event_type, description,
             json.dumps(data or {}), location_id),
        ) as cur:
            event_id = cur.lastrowid
        await self.db.commit()
        return event_id

    async def get_recent_events(
        self, session_id: int, limit: int = 15, character_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Recent events for a session. Callers building a per-turn LLM
        prompt (narrator.py) should pass character_id so a session shared
        by multiple co-located characters (Party Mode) doesn't mix another
        character's turn-by-turn narrative into this one with no
        attribution -- confirmed live to cause the model to narrate a
        DIFFERENT character's recent scene as if it were the requesting
        character's own current situation. Admin/history/summary callers
        that want the whole session's log regardless of character should
        leave this None (unchanged default behavior)."""
        if character_id is not None:
            query = (
                "SELECT id, character_id, event_type, description, timestamp, data, location_id "
                "FROM events WHERE session_id = ? AND (character_id = ? OR character_id IS NULL "
                "OR EXISTS (SELECT 1 FROM json_each(events.data, '$.heard_by') WHERE value = ?)) "
                "ORDER BY id DESC LIMIT ?"
            )
            params: tuple = (session_id, character_id, character_id, limit)
        else:
            query = (
                "SELECT id, character_id, event_type, description, timestamp, data, location_id "
                "FROM events WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?"
            )
            params = (session_id, limit)
        async with self.db.execute(query, params) as cur:
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "character_id": r["character_id"],
                "event_type": r["event_type"],
                "description": _as_heard(r["description"], json.loads(r["data"]), r["character_id"], character_id),
                "timestamp": r["timestamp"],
                "data": json.loads(r["data"]),
                "location_id": r["location_id"],
            }
            for r in reversed(rows)
        ]


def _as_heard(description: str, data: dict, actor_id: int | None, listener_id: int | None) -> str:
    """Another player's turn, marked as theirs so the narrator does not take it for the listener's own."""
    if listener_id is None or actor_id in (None, listener_id):
        return description
    return f"[{data.get('actor') or 'Another player'}'s turn, heard from nearby] {description}"


def _row_to_session(row: aiosqlite.Row) -> Session:
    return Session(
        id=row["id"],
        campaign_id=row["campaign_id"],
        session_number=row["session_number"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        summary=row["summary"],
        is_active=bool(row["is_active"]),
    )
