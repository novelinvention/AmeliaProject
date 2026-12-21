"""CampaignMemory — high-level memory manager for a single campaign.

Bridges the SQLite memories table (for persistence and filtering) with the
ChromaDB vector store (for semantic retrieval).  When ChromaDB is unavailable
it falls back to SQLite full-text LIKE search so the app never breaks.
"""

from __future__ import annotations
import logging
import re
import uuid
from typing import Any

from app.db.database import get_db
from app.memory.vector_store import VectorStore

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9']+")
_STOP = frozenset(
    "the and for you your that this with have has had was were are not but "
    "what when where who why how did does can could would should about from "
    "into then than them they their its our out all any".split()
)

MEMORY_TYPES = ("event", "decision", "npc", "lore", "world", "summary", "statement", "npc_said")


class CampaignMemory:
    """Per-campaign interface for storing and retrieving memories."""

    def __init__(self, campaign_id: int, vector_store: VectorStore) -> None:
        self.campaign_id = campaign_id
        self._vs = vector_store

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    async def store(
        self,
        content: str,
        memory_type: str = "event",
        session_id: int | None = None,
        importance: int = 5,
        extra_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist a memory to SQLite and the vector store.  Returns row id."""
        if memory_type not in MEMORY_TYPES:
            memory_type = "event"

        vector_id = f"c{self.campaign_id}_{memory_type}_{uuid.uuid4().hex[:12]}"

        async with get_db() as db:
            async with db.execute(
                """INSERT INTO memories
                   (campaign_id, session_id, memory_type, content, importance, vector_id)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (self.campaign_id, session_id, memory_type, content, importance, vector_id),
            ) as cur:
                row_id = cur.lastrowid
            await db.commit()

        # Async upsert into vector store (non-fatal if unavailable)
        try:
            col = self._vs.campaign_memories(self.campaign_id)
            metadata = {
                "type": memory_type,
                "session_id": session_id or 0,
                "importance": importance,
                **(extra_metadata or {}),
            }
            await col.upsert(vector_id, content, metadata)
        except Exception as exc:
            logger.warning("Vector store upsert failed (non-fatal): %s", exc)

        return row_id

    async def store_lore(self, key: str, content: str) -> None:
        """Store a world-lore entry (keyed, upserted)."""
        vector_id = f"c{self.campaign_id}_lore_{key}"
        async with get_db() as db:
            await db.execute(
                """INSERT OR IGNORE INTO memories (campaign_id, memory_type, content, importance, vector_id)
                   VALUES (?, 'lore', ?, 8, ?)""",
                (self.campaign_id, content, vector_id),
            )
            await db.execute(
                """UPDATE memories SET content = ?
                   WHERE campaign_id = ? AND vector_id = ?""",
                (content, self.campaign_id, vector_id),
            )
            await db.commit()

        try:
            col = self._vs.campaign_lore(self.campaign_id)
            await col.upsert(vector_id, content, {"key": key})
        except Exception as exc:
            logger.warning("Lore vector upsert failed: %s", exc)

    async def index_npc(self, npc_id: int, npc_name: str, description: str) -> None:
        """Index an NPC's description for semantic retrieval."""
        vector_id = f"c{self.campaign_id}_npc_{npc_id}"
        try:
            col = self._vs.campaign_npcs(self.campaign_id)
            await col.upsert(vector_id, description, {"npc_id": npc_id, "name": npc_name})
        except Exception as exc:
            logger.warning("NPC vector upsert failed: %s", exc)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query: str,
        n_results: int = 6,
        memory_type: str | None = None,
    ) -> list[str]:
        """Return the most relevant memories for *query*.

        Tries vector search first; falls back to SQL LIKE search.
        """
        if self._vs.available:
            try:
                col = self._vs.campaign_memories(self.campaign_id)
                where = {"type": memory_type} if memory_type else None
                results = await col.query(query, n_results=n_results, where=where)
                if results:
                    return results
            except Exception as exc:
                self._vs.mark_search_failed(exc)

        return await self._sql_search(query, n_results, memory_type)

    async def retrieve_statements(
        self, query: str, n_results: int = 5, recent: int = 4,
    ) -> list[str]:
        """What the PLAYER has actually said, verbatim (memory_type
        "statement"): the most relevant earlier statements to *query*
        (vector search, else keyword-overlap scoring over the whole
        ledger) plus the last `recent` statements, de-duplicated and in
        chronological order. This is the "remember what I said" channel:
        the general event memories only keep a one-sentence summary of the
        narration, and the 3-exchange chat history forgets in minutes."""
        found: list[str] = []
        if self._vs.available:
            try:
                col = self._vs.campaign_memories(self.campaign_id)
                found = await col.query(query, n_results=n_results, where={"type": "statement"})
            except Exception as exc:
                self._vs.mark_search_failed(exc)
        if not found:
            found = await self._keyword_statements(query, n_results)
        latest = await self._latest_statements(recent)
        # Chronological order: the ledger's own order, relevant ones first
        # only when they are not already among the most recent.
        out: list[str] = []
        for text in [*found, *latest]:
            if text not in out:
                out.append(text)
        return out

    async def recent_npc_lines(self, names: list[str], per_npc: int = 3, scan: int = 80) -> dict[str, list[str]]:
        """What each named NPC last said to the player (memory_type "npc_said"), oldest first: up to `per_npc` turns' worth
        each. Rows read `[(at place) ]Name SAID TO YOU: "words" "more words"`."""
        if not names:
            return {}
        async with get_db() as db:
            async with db.execute(
                """SELECT content FROM memories
                   WHERE campaign_id = ? AND memory_type = 'npc_said'
                   ORDER BY id DESC LIMIT ?""",
                (self.campaign_id, scan),
            ) as cur:
                rows = await cur.fetchall()
        out: dict[str, list[str]] = {n: [] for n in names}
        for r in rows:                                   # newest first
            head, sep, words = r["content"].partition(" SAID TO YOU: ")
            who = re.sub(r"^\(at [^)]*\)\s*", "", head).strip()
            if sep and who in out and len(out[who]) < per_npc:
                out[who].append(words)
        return {n: v[::-1] for n, v in out.items() if v}

    async def _latest_statements(self, limit: int) -> list[str]:
        if limit <= 0:
            return []
        async with get_db() as db:
            async with db.execute(
                """SELECT content FROM memories
                   WHERE campaign_id = ? AND memory_type = 'statement'
                   ORDER BY id DESC LIMIT ?""",
                (self.campaign_id, limit),
            ) as cur:
                rows = await cur.fetchall()
        return [r["content"] for r in reversed(rows)]

    async def _keyword_statements(self, query: str, limit: int) -> list[str]:
        """Keyword-overlap fallback over the last 400 statements (the old
        LIKE search needed the first five words in order, which a recall
        question almost never matches)."""
        words = {w for w in _WORD_RE.findall(query.lower()) if w not in _STOP and len(w) > 2}
        if not words:
            return []
        async with get_db() as db:
            async with db.execute(
                """SELECT content FROM memories
                   WHERE campaign_id = ? AND memory_type = 'statement'
                   ORDER BY id DESC LIMIT 400""",
                (self.campaign_id,),
            ) as cur:
                rows = await cur.fetchall()
        scored = []
        for i, r in enumerate(rows):
            have = set(_WORD_RE.findall(r["content"].lower()))
            hit = len(words & have)
            if hit:
                scored.append((hit, -i, r["content"]))
        scored.sort(reverse=True)
        return [c for _, _, c in scored[:limit]][::-1]

    async def retrieve_lore(self, query: str, n_results: int = 4) -> list[str]:
        """Only lore the player could plausibly already know is returned --
        PHASES.md Phase 13.2. Nothing currently upserts imported lore into
        ChromaDB (store_lore/the `lore` reaction action both only write
        SQLite), so in practice this always falls through to _sql_search
        today; the vector path is still filtered correctly here in case
        that changes, over-fetching candidates since some will be dropped
        by the discovered check.
        """
        if self._vs.available:
            try:
                col = self._vs.campaign_lore(self.campaign_id)
                candidates = await col.query_with_ids(query, n_results=n_results * 3)
                if candidates:
                    discovered_ids = await self._discovered_vector_ids(
                        [vid for vid, _ in candidates]
                    )
                    results = [doc for vid, doc in candidates if vid in discovered_ids]
                    if results:
                        return results[:n_results]
            except Exception as exc:
                self._vs.mark_search_failed(exc)
        return await self._sql_search(query, n_results, "lore", discovered_only=True)

    async def _discovered_vector_ids(self, vector_ids: list[str]) -> set[str]:
        if not vector_ids:
            return set()
        placeholders = ",".join("?" * len(vector_ids))
        async with get_db() as db:
            async with db.execute(
                f"""SELECT vector_id FROM memories
                    WHERE campaign_id = ? AND discovered = 1
                      AND vector_id IN ({placeholders})""",
                (self.campaign_id, *vector_ids),
            ) as cur:
                rows = await cur.fetchall()
        return {r["vector_id"] for r in rows}

    async def retrieve_npcs(self, query: str, n_results: int = 3) -> list[str]:
        if self._vs.available:
            try:
                col = self._vs.campaign_npcs(self.campaign_id)
                return await col.query(query, n_results=n_results)
            except Exception as exc:
                self._vs.mark_search_failed(exc)
        return []

    async def get_recent(self, limit: int = 10) -> list[str]:
        """Return the most recent memories in chronological order."""
        async with get_db() as db:
            async with db.execute(
                """SELECT content FROM memories
                   WHERE campaign_id = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (self.campaign_id, limit),
            ) as cur:
                rows = await cur.fetchall()
        return [r["content"] for r in reversed(rows)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _sql_search(
        self, query: str, limit: int, memory_type: str | None,
        discovered_only: bool = False,
    ) -> list[str]:
        """discovered_only (PHASES.md Phase 13.2) is only ever passed True
        for lore -- ordinary gameplay memories (events/decisions the party
        actually lived through) don't need a "not yet known" state, since
        the party was there when they happened."""
        words = query.split()[:5]
        like = "%" + "%".join(words) + "%"
        disc_clause = " AND discovered = 1" if discovered_only else ""
        async with get_db() as db:
            if memory_type:
                async with db.execute(
                    f"""SELECT content FROM memories
                       WHERE campaign_id = ? AND memory_type = ?
                         AND content LIKE ?{disc_clause}
                       ORDER BY importance DESC, created_at DESC LIMIT ?""",
                    (self.campaign_id, memory_type, like, limit),
                ) as cur:
                    rows = await cur.fetchall()
            else:
                async with db.execute(
                    f"""SELECT content FROM memories
                       WHERE campaign_id = ? AND content LIKE ?{disc_clause}
                       ORDER BY importance DESC, created_at DESC LIMIT ?""",
                    (self.campaign_id, like, limit),
                ) as cur:
                    rows = await cur.fetchall()
        return [r["content"] for r in rows]
