"""Pydantic models for Arch -- the PIN-gated LLM tool-calling console that
edits a campaign's LIVE database on request (never the campaign.yaml
template). See app/api/arch.py for the propose/apply endpoints these
models belong to, and the plan this feature was built from for the full
design rationale.
"""

from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class ArchProposeRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    # The requesting player's OWN character -- supplied by the frontend
    # from its own logged-in state, never guessed by the LLM, so "me"/
    # "my character" resolves deterministically. Other party members are
    # still addressable by name.
    character_id: int
    # Re-sent (never cached server-side) on every propose/apply call --
    # see app/api/arch.py's PIN check.
    pin: str
    # Sent back with the player's answer when the first reply asked to look something up (lookup_query below).
    lookup_query: str | None = Field(default=None, max_length=200)
    lookup_allowed: bool = False


class ArchAction(BaseModel):
    action_id: str
    tool: str
    # What the LLM said it was targeting, e.g. {"name": "the goblin merchant"}
    # -- None for a create action, which has no pre-existing target.
    target_ref: dict[str, Any] | None = None
    # The id resolve_entity_ref() resolved target_ref to, if any. For
    # locations this is the string location_id; for every other entity
    # type it's the integer row id. None if unresolved (see `warnings`).
    resolved_id: int | str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    # Plain-language preview line shown in the confirmation card.
    summary: str = ""
    # Non-fatal issues surfaced in the preview instead of guessed past --
    # e.g. an ambiguous or missing name match. A non-empty warnings list
    # does not by itself block apply (some actions, like create, have none
    # to resolve at all); actions that genuinely cannot be applied fail at
    # apply-time with a real error, not silently here.
    warnings: list[str] = Field(default_factory=list)


class ArchProposeResponse(BaseModel):
    reply: str
    actions: list[ArchAction] = Field(default_factory=list)
    truncated: bool = False
    # Set instead of an answer when Arch wants to look this up: the client asks the player, then sends the request again.
    lookup_query: str | None = None


class ArchApplyRequest(BaseModel):
    # The exact action list the player was shown and confirmed --
    # re-validated fresh against current DB state at apply time, never
    # trusted as-is (see app/api/arch.py's apply()).
    actions: list[ArchAction]
    pin: str
    # Who actually clicked Confirm -- attributed in the persistent
    # arch_log (app/db/repositories/arch_log.py), not used for any
    # authorization decision (the PIN alone gates that).
    character_id: int


class ArchActionResult(BaseModel):
    action_id: str
    tool: str
    success: bool
    error: str | None = None
    entity: dict[str, Any] | None = None


class ArchApplyResponse(BaseModel):
    results: list[ArchActionResult]


class ArchLogEntry(BaseModel):
    """One row of the persistent arch_log table -- a real, durable record
    of an action Arch actually applied (success or failure), separate
    from the ephemeral in-browser chat transcript. Deliberately specific
    about the exact call made (tool/args/target), not just a paraphrase,
    per the user's own requirement."""
    id: int
    character_name: str | None = None
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    target: str | None = None
    summary: str
    success: bool
    error: str | None = None
    entity: dict[str, Any] | None = None
    created_at: str
