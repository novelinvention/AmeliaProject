"""Repository for arch_log -- the persistent, technically-specific record
of every action Arch (app/api/arch.py) has actually applied. Separate
from the ephemeral in-browser chat transcript (which vanishes when the
Arch modal closes or the page reloads) and separate from the `events`
table (the in-fiction story log, not a meta/admin record of database
edits). See app/db/schema.py's arch_log table for the exact column
shapes this reads/writes.
"""

from __future__ import annotations
import json

import aiosqlite

from app.models.arch import ArchAction, ArchActionResult, ArchLogEntry


class ArchLogRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def log(
        self, campaign_id: int, character_id: int | None,
        action: ArchAction, result: ArchActionResult,
    ) -> None:
        """One row per applied action, success or failure alike -- a
        failed action is exactly as much "what Arch did" as a successful
        one, and is what actually explains a confusing "it said it did
        it but didn't" report."""
        target = (action.target_ref or {}).get("name") if action.target_ref else None
        await self.db.execute(
            """INSERT INTO arch_log
               (campaign_id, character_id, tool, args, target, summary,
                success, error, entity)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                campaign_id, character_id, result.tool, json.dumps(action.args),
                target, action.summary, int(result.success), result.error,
                json.dumps(result.entity) if result.entity is not None else None,
            ),
        )
        await self.db.commit()

    async def list_for_campaign(self, campaign_id: int, limit: int = 50) -> list[ArchLogEntry]:
        """Most recent first."""
        async with self.db.execute(
            """SELECT arch_log.*, player_characters.name AS character_name
               FROM arch_log
               LEFT JOIN player_characters ON player_characters.id = arch_log.character_id
               WHERE arch_log.campaign_id = ?
               ORDER BY arch_log.id DESC
               LIMIT ?""",
            (campaign_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_entry(r) for r in rows]


def _row_to_entry(row: aiosqlite.Row) -> ArchLogEntry:
    return ArchLogEntry(
        id=row["id"],
        character_name=row["character_name"],
        tool=row["tool"],
        args=json.loads(row["args"] or "{}"),
        target=row["target"],
        summary=row["summary"],
        success=bool(row["success"]),
        error=row["error"],
        entity=json.loads(row["entity"]) if row["entity"] else None,
        created_at=row["created_at"],
    )
