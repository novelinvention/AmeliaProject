"""Repositories for world state: locations and key-value world flags."""

from __future__ import annotations
import json
from typing import Any

import aiosqlite

from app.models.world import LocationCreate, LocationUpdate


class LocationRepository:
    _JSON_FIELDS = {"connections", "state"}

    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: LocationCreate) -> dict[str, Any]:
        await self.db.execute(
            """INSERT INTO locations
               (campaign_id, location_id, name, description, location_type, connections, region)
               VALUES (?,?,?,?,?,?,?)""",
            (
                data.campaign_id, data.location_id, data.name, data.description,
                data.location_type, json.dumps(data.connections), data.region,
            ),
        )
        await self.db.commit()
        return await self.get(data.campaign_id, data.location_id)

    async def update(
        self, campaign_id: int, location_id: str, data: LocationUpdate
    ) -> dict[str, Any] | None:
        fields = data.model_dump(exclude_unset=True)
        if not fields:
            return await self.get(campaign_id, location_id)
        set_clauses = []
        params: list[Any] = []
        for col, val in fields.items():
            set_clauses.append(f"{col} = ?")
            params.append(json.dumps(val) if col in self._JSON_FIELDS else val)
        params.extend([campaign_id, location_id])
        await self.db.execute(
            f"UPDATE locations SET {', '.join(set_clauses)} "
            "WHERE campaign_id = ? AND location_id = ?",
            params,
        )
        await self.db.commit()
        return await self.get(campaign_id, location_id)

    async def delete(self, campaign_id: int, location_id: str) -> bool:
        """Items lying at this location (owner_type='location') have no real
        FK -- owner_id points at the location's internal integer row id, not
        the string slug -- so they're removed explicitly before the row goes,
        same pattern as ItemRepository.resolve_location_row_id uses to find
        that id in the first place."""
        loc = await self.get(campaign_id, location_id)
        if not loc:
            return False
        await self.db.execute(
            "DELETE FROM items WHERE owner_type = 'location' AND owner_id = ?", (loc["id"],)
        )
        await self.db.execute(
            "DELETE FROM locations WHERE campaign_id = ? AND location_id = ?",
            (campaign_id, location_id),
        )
        await self.db.commit()
        return True

    async def get(self, campaign_id: int, location_id: str) -> dict[str, Any] | None:
        async with self.db.execute(
            "SELECT * FROM locations WHERE campaign_id = ? AND location_id = ?",
            (campaign_id, location_id),
        ) as cur:
            row = await cur.fetchone()
        return _row_to_location(row) if row else None

    async def list_for_campaign(self, campaign_id: int) -> list[dict[str, Any]]:
        async with self.db.execute(
            "SELECT * FROM locations WHERE campaign_id = ? ORDER BY name",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_location(r) for r in rows]

    async def get_connections(
        self, campaign_id: int, location_id: str
    ) -> dict[str, str]:
        """Return {direction: destination_location_id} for a given location."""
        loc = await self.get(campaign_id, location_id)
        return loc["connections"] if loc else {}

    async def mark_visited(self, campaign_id: int, location_id: str) -> None:
        await self.db.execute(
            "UPDATE locations SET is_visited = 1 WHERE campaign_id = ? AND location_id = ?",
            (campaign_id, location_id),
        )
        await self.db.commit()

    async def search_by_name(
        self, campaign_id: int, query: str
    ) -> list[dict[str, Any]]:
        pattern = f"%{query}%"
        async with self.db.execute(
            """SELECT * FROM locations
               WHERE campaign_id = ? AND (name LIKE ? OR location_id LIKE ?)""",
            (campaign_id, pattern, pattern),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_location(r) for r in rows]


class WorldStateRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def get(self, campaign_id: int, key: str) -> str | None:
        async with self.db.execute(
            "SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
            (campaign_id, key),
        ) as cur:
            row = await cur.fetchone()
        return row["value"] if row else None

    async def set(self, campaign_id: int, key: str, value: str) -> None:
        await self.db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, ?, ?)
               ON CONFLICT(campaign_id, key) DO UPDATE
               SET value = excluded.value, updated_at = datetime('now')""",
            (campaign_id, key, value),
        )
        await self.db.commit()

    async def list_for_campaign(self, campaign_id: int) -> list[dict[str, Any]]:
        async with self.db.execute(
            "SELECT key, value, updated_at FROM world_state WHERE campaign_id = ? ORDER BY key",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [{"key": r["key"], "value": r["value"], "updated_at": r["updated_at"]}
                for r in rows]

    async def delete(self, campaign_id: int, key: str) -> None:
        await self.db.execute(
            "DELETE FROM world_state WHERE campaign_id = ? AND key = ?",
            (campaign_id, key),
        )
        await self.db.commit()


def _row_to_location(row: aiosqlite.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "campaign_id": row["campaign_id"],
        "location_id": row["location_id"],
        "name": row["name"],
        "description": row["description"],
        "location_type": row["location_type"],
        "connections": json.loads(row["connections"] or "{}"),
        "state": json.loads(row["state"] or "{}"),
        "region": row["region"],
        "is_visited": bool(row["is_visited"]),
    }
