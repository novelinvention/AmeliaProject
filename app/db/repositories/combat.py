"""Repository for combat_encounters table."""

from __future__ import annotations
import aiosqlite

from app.combat.encounter import EncounterState


class CombatRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(
        self,
        session_id: int,
        campaign_id: int,
        state: EncounterState,
    ) -> int:
        d = state.to_db_dict()
        async with self.db.execute(
            """INSERT INTO combat_encounters
               (session_id, campaign_id, participants, initiative_order,
                current_turn_index, round_number, is_active)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                campaign_id,
                d["participants"],
                d["initiative_order"],
                d["current_turn_index"],
                d["round_number"],
                d["is_active"],
            ),
        ) as cur:
            row_id = cur.lastrowid
        await self.db.commit()
        return row_id

    async def get(self, encounter_id: int) -> EncounterState | None:
        async with self.db.execute(
            "SELECT * FROM combat_encounters WHERE id = ?", (encounter_id,)
        ) as cur:
            row = await cur.fetchone()
        return EncounterState.from_row(row) if row else None

    async def get_active(self, session_id: int) -> EncounterState | None:
        async with self.db.execute(
            "SELECT * FROM combat_encounters WHERE session_id = ? AND is_active = 1",
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
        return EncounterState.from_row(row) if row else None

    async def save(self, state: EncounterState) -> None:
        """Persist updated encounter state back to DB."""
        d = state.to_db_dict()
        await self.db.execute(
            """UPDATE combat_encounters SET
                participants        = ?,
                initiative_order    = ?,
                current_turn_index  = ?,
                round_number        = ?,
                is_active           = ?
               WHERE id = ?""",
            (
                d["participants"],
                d["initiative_order"],
                d["current_turn_index"],
                d["round_number"],
                d["is_active"],
                state.encounter_id,
            ),
        )
        await self.db.commit()

    async def end(self, encounter_id: int) -> None:
        await self.db.execute(
            "UPDATE combat_encounters SET is_active = 0 WHERE id = ?",
            (encounter_id,),
        )
        await self.db.commit()
