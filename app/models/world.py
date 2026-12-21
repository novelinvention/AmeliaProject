"""Pydantic models for locations."""

from __future__ import annotations
from pydantic import BaseModel, Field


class LocationCreate(BaseModel):
    campaign_id: int
    location_id: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-z0-9_]+$")
    name: str = Field(..., min_length=1)
    description: str = ""
    location_type: str = "room"
    connections: dict[str, str] = {}
    region: str = ""


class LocationUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    location_type: str | None = None
    connections: dict[str, str] | None = None
    state: dict[str, object] | None = None
    region: str | None = None
