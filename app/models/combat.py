"""Pydantic models for the combat API."""

from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class StartEncounterRequest(BaseModel):
    session_id: int
    campaign_id: int
    character_id: int
    enemy_npc_ids: list[int] = Field(..., min_length=1)


class CombatActionRequest(BaseModel):
    character_id: int
    client_id: str | None = None
    action_type: str = "attack"   # attack | attack_nonlethal | attack_dual | use_item | power | dodge | dash | disengage | hide | help
    target_id: str | None = None  # "npc_5" or "player_1"
    weapon_dice: str | None = None
    # action_type "use_item" only (PHASES.md Phase 40, e.g. a Scroll of
    # Remove Curse): which owned item to use against target_id.
    item_id: int | None = None
    # action_type "power": which suit ability to use (app/world/powers.py); target_id picks the enemy for an
    # attack or stun.
    power_id: str | None = None


class CombatantOut(BaseModel):
    combatant_id: str
    combatant_type: str
    db_id: int
    name: str
    hp: int
    max_hp: int
    temp_hp: int
    ac: int
    initiative: int
    conditions: list[str]
    is_alive: bool
    is_conscious: bool
    cr: str


class EncounterOut(BaseModel):
    encounter_id: int
    session_id: int
    campaign_id: int
    round_number: int
    current_turn: str | None
    current_turn_name: str | None
    is_active: bool
    is_over: bool
    initiative_order: list[str]
    combatants: list[dict[str, Any]]
