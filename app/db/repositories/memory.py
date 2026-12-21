"""Repositories for Phase 2 memory tables: session_summaries and memories."""

from __future__ import annotations
from typing import Any
import aiosqlite


class SessionSummaryRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(
        self,
        session_id: int,
        campaign_id: int,
        summary_text: str,
        key_events: list[str] | None = None,
        npcs_encountered: list[str] | None = None,
        quests_advanced: list[str] | None = None,
    ) -> int:
        import json
        async with self.db.execute(
            """INSERT INTO session_summaries
               (session_id, campaign_id, summary_text,
                key_events, npcs_encountered, quests_advanced)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET
                 summary_text    = excluded.summary_text,
                 key_events      = excluded.key_events,
                 npcs_encountered= excluded.npcs_encountered,
                 quests_advanced = excluded.quests_advanced,
                 created_at      = datetime('now')""",
            (
                session_id,
                campaign_id,
                summary_text,
                json.dumps(key_events or []),
                json.dumps(npcs_encountered or []),
                json.dumps(quests_advanced or []),
            ),
        ) as cur:
            row_id = cur.lastrowid
        await self.db.commit()
        return row_id

    async def get(self, session_id: int) -> dict[str, Any] | None:
        import json
        async with self.db.execute(
            "SELECT * FROM session_summaries WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "campaign_id": row["campaign_id"],
            "summary_text": row["summary_text"],
            "key_events": json.loads(row["key_events"] or "[]"),
            "npcs_encountered": json.loads(row["npcs_encountered"] or "[]"),
            "quests_advanced": json.loads(row["quests_advanced"] or "[]"),
            "created_at": row["created_at"],
        }

    async def list_for_campaign(
        self, campaign_id: int, limit: int = 20
    ) -> list[dict[str, Any]]:
        import json
        async with self.db.execute(
            """SELECT ss.*, s.session_number
               FROM session_summaries ss
               JOIN sessions s ON s.id = ss.session_id
               WHERE ss.campaign_id = ?
               ORDER BY ss.created_at DESC LIMIT ?""",
            (campaign_id, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "session_number": r["session_number"],
                "summary_text": r["summary_text"],
                "key_events": json.loads(r["key_events"] or "[]"),
                "npcs_encountered": json.loads(r["npcs_encountered"] or "[]"),
                "quests_advanced": json.loads(r["quests_advanced"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]


class MemoryRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(
        self,
        campaign_id: int,
        content: str,
        importance: int = 8,
        memory_type: str = "lore",
    ) -> dict[str, Any]:
        # vector_id is left NULL for editor-created entries -- the unique
        # index on it only applies where NOT NULL, so this doesn't collide
        # with the loader's deterministic c{id}_lore_{key} ids and doesn't
        # need one of its own (RAG embedding of editor-added lore is out of
        # scope here).
        async with self.db.execute(
            """INSERT INTO memories (campaign_id, memory_type, content, importance)
               VALUES (?, ?, ?, ?)""",
            (campaign_id, memory_type, content, importance),
        ) as cur:
            memory_id = cur.lastrowid
        await self.db.commit()
        return await self.get(memory_id)

    async def get(self, memory_id: int) -> dict[str, Any] | None:
        async with self.db.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ) as cur:
            row = await cur.fetchone()
        return _row_to_memory(row) if row else None

    async def update(
        self, memory_id: int, content: str | None = None, importance: int | None = None
    ) -> dict[str, Any] | None:
        fields: dict[str, Any] = {}
        if content is not None:
            fields["content"] = content
        if importance is not None:
            fields["importance"] = importance
        if not fields:
            return await self.get(memory_id)
        set_clauses = ", ".join(f"{col} = ?" for col in fields)
        await self.db.execute(
            f"UPDATE memories SET {set_clauses} WHERE id = ?",
            (*fields.values(), memory_id),
        )
        await self.db.commit()
        return await self.get(memory_id)

    async def list_for_campaign(
        self,
        campaign_id: int,
        memory_type: str | None = None,
        limit: int = 50,
        min_importance: int = 1,
        include_undiscovered: bool = False,
    ) -> list[dict[str, Any]]:
        """Player-facing Memory tab listing. Excludes discovered=0 rows by
        default -- a `lore` memory can be authored hidden until a
        `reveal_lore` reaction fires (see app/world/reactions.py,
        app/campaign_loader/loader.py's _insert_lore), and
        app/memory/campaign_memory.py's retrieve_lore (what the narrator
        itself is allowed to draw on) already respected that. This method
        didn't -- confirmed real: the Memory tab showed every lore entry
        from the moment a campaign was created, with no progression as the
        story or conversations actually revealed anything, even for
        content authored as a hidden secret. include_undiscovered=True is
        for admin/debug tooling that genuinely wants everything.
        """
        disc_clause = "" if include_undiscovered else "AND discovered = 1 "
        if memory_type:
            async with self.db.execute(
                f"""SELECT * FROM memories
                   WHERE campaign_id = ? AND memory_type = ? AND importance >= ? {disc_clause}
                   ORDER BY importance DESC, created_at DESC LIMIT ?""",
                (campaign_id, memory_type, min_importance, limit),
            ) as cur:
                rows = await cur.fetchall()
        else:
            async with self.db.execute(
                f"""SELECT * FROM memories
                   WHERE campaign_id = ? AND importance >= ? {disc_clause}
                   ORDER BY importance DESC, created_at DESC LIMIT ?""",
                (campaign_id, min_importance, limit),
            ) as cur:
                rows = await cur.fetchall()
        return [_row_to_memory(r) for r in rows]

    async def delete(self, memory_id: int) -> bool:
        async with self.db.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        ) as cur:
            deleted = cur.rowcount > 0
        await self.db.commit()
        return deleted

    async def get_by_vector_ids(
        self, campaign_id: int, vector_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Fetch specific rows by their vector_id, keyed by vector_id for
        easy lookup. Built for the Memory tab's scene-relevance reorder
        (app/api/campaigns.py's _reorder_memories_by_scene_relevance) --
        confirmed live that list_for_campaign's own importance/recency
        LIMIT is the wrong tool for finding a specific relevant row: a
        large campaign can have far more higher-importance rows than any
        reasonable candidate-pool size, so a genuinely relevant but
        lower-importance memory (e.g. an ordinary `event`, importance 5,
        against a campaign full of importance-8 `lore` entries) can never
        be reached by growing the pool. A direct id lookup finds it
        regardless of importance or recency. Still respects `discovered`
        -- a not-yet-discovered memory must not surface here either, same
        rule list_for_campaign's own default already enforces."""
        if not vector_ids:
            return {}
        placeholders = ",".join("?" for _ in vector_ids)
        async with self.db.execute(
            f"""SELECT * FROM memories
               WHERE campaign_id = ? AND discovered = 1 AND vector_id IN ({placeholders})""",
            (campaign_id, *vector_ids),
        ) as cur:
            rows = await cur.fetchall()
        return {row["vector_id"]: _row_to_memory(row) for row in rows}


def _row_to_memory(row: aiosqlite.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "campaign_id": row["campaign_id"],
        "session_id": row["session_id"],
        "memory_type": row["memory_type"],
        "content": row["content"],
        "importance": row["importance"],
        "vector_id": row["vector_id"],
        "discovered": bool(row["discovered"]),
        "created_at": row["created_at"],
    }
