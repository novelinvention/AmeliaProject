"""Arch -- a PIN-gated LLM tool-calling console for editing the LIVE
campaign database on request (never the campaign.yaml template). The
narrator LLM elsewhere in this app has zero write access to game state;
Arch is a deliberate, opt-in exception to that, so every safety measure
here exists on purpose:

  - Every action -- create, edit, delete, no exceptions -- is PROPOSED
    (this file's propose()) and only ever applied (apply()) after the
    player explicitly confirms the exact action list they were shown.
  - Both endpoints re-verify a PIN (config.yaml's campaigns_pin) inline,
    server-side, independent of whatever the frontend already checked.
    There is no PIN-management tool anywhere in this file, on purpose --
    the PIN is a static server config value, only ever hand-edited.
  - apply() never trusts the client-echoed action list as-is: every
    target is re-resolved fresh against current DB state, every field is
    re-whitelisted, and every safety guard below is re-run against
    right-now state, not whatever propose() saw a moment earlier.
  - Mutations go through the exact same repository classes the app's
    ordinary CRUD endpoints (World Editor, /api/npcs, /api/items,
    /api/quests) already use -- this file is a second ENTRY POINT into
    that mutation code, never a second, parallel implementation of it.

See the Arch feature plan (written this session) for the full design
rationale behind every decision below.
"""

from __future__ import annotations

import difflib
import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.config import get_config
from app.db.database import get_db
from app.db.repositories.arch_log import ArchLogRepository
from app.db.repositories.campaign import SessionRepository
from app.db.repositories.character import (
    CharacterRepository, ItemRepository, NPCRepository, QuestRepository,
)
from app.db.repositories.combat import CombatRepository
from app.db.repositories.world import LocationRepository, WorldStateRepository
from app.world.campaign_rules import add_campaign_rule, get_campaign_rules, remove_campaign_rule
from app.llm.json_extract import extract_json
from app.llm.prompt_loader import load_prompt
from app.models.arch import (
    ArchAction, ArchActionResult, ArchApplyRequest, ArchApplyResponse,
    ArchLogEntry, ArchProposeRequest, ArchProposeResponse,
)
from app.models.character import (
    ItemCreate, ItemUpdate, NPCCreate, NPCUpdate, QuestCreate, QuestUpdate,
)
from app.models.world import LocationCreate, LocationUpdate

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/campaigns", tags=["arch"])

MAX_ACTIONS = 8

TOOLS = frozenset((
    "create_npc", "update_npc", "delete_npc",
    "create_item", "update_item", "delete_item",
    "create_location", "update_location", "delete_location",
    "create_quest", "update_quest", "delete_quest",
    "update_player_stats", "toggle_god_mode",
    "set_campaign_rule", "remove_campaign_rule",
    "bulk_update_npcs", "bulk_update_locations", "bulk_update_items",
    # The narrator's own game actions (app/world/game_actions.py), one argument string each, e.g.
    # move_npc {text: "Hunter Beck -> The Bridge"}. create_npc / create_item above are Arch's own fuller versions.
    "move_npc", "npc_follows", "npc_stays", "give_item", "take_item", "npc_attitude", "reveal_clue",
    "start_combat", "kill_npc", "move_item", "alter_npc",
))
GAME_ACTION_TOOLS = frozenset((
    "move_npc", "npc_follows", "npc_stays", "give_item", "take_item", "npc_attitude", "reveal_clue",
    "start_combat", "kill_npc", "move_item", "alter_npc",
))

# A 15th, META tool: never a real mutation, never reaches _apply_one, and
# deliberately NOT a member of TOOLS -- it's handled entirely inside
# propose() (see _pop_web_search_query), one level before raw actions
# get filtered down to the real 14. Lets the model look something up
# when a request names a specific real person/place/thing it doesn't
# recognize, capped at exactly one search per propose() call.
WEB_SEARCH_TOOL = "web_search"

# Per-tool field allow-lists -- anything the LLM's args carry outside
# these is stripped before ever reaching a real Pydantic model. This is
# what keeps Arch scoped to "in-game architect" edits: NPCUpdate/NPCCreate in
# particular carry story-mode-only bookkeeping (present_from_chapter,
# present_from_order, location_by_chapter, travels_with_player,
# is_protagonist_alias) that a live LLM must never touch.
NPC_CREATE_FIELDS = {
    "name", "race", "npc_class", "faction", "alignment", "personality",
    "goals", "secrets", "history", "hp", "max_hp", "armor_class",
    "str_score", "dex_score", "con_score", "int_score", "wis_score",
    "cha_score", "challenge_rating", "location", "currency",
}
NPC_UPDATE_FIELDS = NPC_CREATE_FIELDS | {"is_alive"}

ITEM_CREATE_FIELDS = {
    "name", "description", "item_type", "properties", "weight", "value_cp",
    "quantity", "is_magical", "attunement_required",
}
ITEM_UPDATE_FIELDS = {
    "name", "description", "item_type", "properties", "weight", "value_cp",
    "quantity", "is_magical", "attunement_required",
}

LOCATION_CREATE_FIELDS = {
    "location_id", "name", "description", "location_type", "connections", "region",
}
LOCATION_UPDATE_FIELDS = {
    "name", "description", "location_type", "connections", "region", "state",
}

QUEST_CREATE_FIELDS = {"name", "description", "stages", "rewards"}
QUEST_UPDATE_FIELDS = QUEST_CREATE_FIELDS | {"status", "discovered", "current_stage"}

PLAYER_STAT_FIELDS = {
    "str_score", "dex_score", "con_score", "int_score", "wis_score", "cha_score",
    "hp", "max_hp",
}

# Bulk tools (bulk_update_npcs/locations/items) reuse the exact single-
# entity whitelists above, minus two fields that are actively dangerous
# applied identically to every row rather than just unused:
#   - "name": setting every NPC/item's name to the same string is never
#     a legitimate "reshape everything" request -- it's a mis-generalized
#     single-entity edit, and destructive (no way to recover each row's
#     real name from the UI afterward).
#   - "connections" (locations only): applying the same connections dict
#     to every location would flatten the entire map's topology in one
#     action.
# Bulk tools are UPDATE-only -- there is no bulk delete, deliberately,
# for the same reason there's no delete_campaign or PIN-change tool: a
# single confirm click removing every NPC or every room is exactly the
# blast radius Arch's "confirm everything" design exists to prevent.
BULK_NPC_FIELDS = NPC_UPDATE_FIELDS - {"name"}
BULK_LOCATION_FIELDS = LOCATION_UPDATE_FIELDS - {"name", "connections"}
BULK_ITEM_FIELDS = ITEM_UPDATE_FIELDS - {"name"}

# How many rows one bulk action will touch. Not about safety the way
# MAX_ACTIONS is (a bulk action is still just ONE thing to review and
# confirm) -- purely a sane ceiling on how much one apply() call does,
# surfaced honestly (never silently) when a campaign has more entities
# than this. See _build_proposed_action's bulk branches for the propose-
# time warning and _apply_one's for the apply-time "of_total"/"capped"
# report.
MAX_BULK_ENTITIES = 200

# Deterministic, no-LLM fallback: if the model's first pass comes back
# with zero actions, this catches the case where a suitable tool DID
# exist but a small model (gemma4:e2b -- documented elsewhere as less
# reliable than the remote import-only model) just didn't recognize the
# request as matching it. Plain substring keyword matching against the
# player's raw message, never asked of the model itself -- the retry
# prompt (prompts/arch_propose.txt's `retry` section) then gives the
# model a much narrower "does one of these fit?" decision instead of
# recalling all 14 tools from a long prompt.
TOOL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "create_npc": ("add npc", "new npc", "add a character", "add someone", "create npc"),
    "update_npc": (
        "personality", "friendlier", "nicer", "meaner", "rename", "npc's mood",
        "npc's attitude", "change the npc", "npc's stats",
    ),
    "delete_npc": ("remove npc", "kill npc", "delete npc", "get rid of the npc"),
    "create_item": ("give me", "add item", "new weapon", "new item", "create item"),
    "update_item": ("change item", "modify item", "upgrade item", "edit item"),
    "delete_item": ("remove item", "take away", "delete item"),
    "create_location": ("add room", "new room", "add location", "create room", "hidden room"),
    "update_location": ("change room", "modify location", "rename room", "edit room"),
    "delete_location": ("remove room", "delete room", "remove location"),
    "create_quest": ("add quest", "new quest", "create quest"),
    "update_quest": ("change quest", "modify quest", "quest stage", "edit quest"),
    "delete_quest": ("remove quest", "cancel quest", "delete quest"),
    "update_player_stats": (
        "strength", "dexterity", "constitution", "intelligence", "wisdom", "charisma",
        "hit points", "ability score", "my stats", "boost my", "level up my",
    ),
    "toggle_god_mode": (
        "invulnerable", "invincible", "god mode", "unkillable", "can't die", "immortal",
    ),
    "set_campaign_rule": (
        "every npc", "all npcs", "always", "from now on", "forever", "any npc who",
        "whenever", "anytime", "ensure that",
    ),
    "remove_campaign_rule": (
        "remove the rule", "stop doing that", "cancel the rule", "undo the rule",
        "no longer", "stop that rule",
    ),
    "bulk_update_npcs": (
        "every npc", "all npcs", "all the npcs", "reshape", "everyone in the campaign",
    ),
    "bulk_update_locations": (
        "every location", "all locations", "all rooms", "everywhere", "the whole map",
    ),
    "bulk_update_items": ("every item", "all items", "all the items"),
    "move_npc": ("send ", "move npc", "move him", "move her", "go to the"),
    "npc_follows": ("follow me", "come with me", "make him follow", "make her follow"),
    "npc_stays": ("stay here", "stay behind", "stop following"),
    "give_item": ("hand me", "give me the", "gives me"),
    "take_item": ("takes my", "take my", "hand over"),
    "npc_attitude": ("likes me", "hates me", "trusts me", "angry at me", "attitude"),
    "reveal_clue": ("reveal", "clue", "i learn"),
    "start_combat": ("attack me", "start a fight", "start combat", "fight me"),
    "kill_npc": ("kill ", "murder", "make him dead", "strike dead"),
    "move_item": ("move the", "put the", "relocate the"),
    "alter_npc": ("remember", "forget", "memory", "memories", "backstory", "history of", "voice of", "secret"),
}


def _suggest_tools(message: str) -> list[str]:
    """Cheap substring match, no LLM. Returns tool names in TOOLS'
    declared order (stable, not relevance-ranked) whose keyword list
    matches something in the player's raw message."""
    lowered = message.lower()
    return [
        tool for tool in TOOLS
        if any(kw in lowered for kw in TOOL_KEYWORDS.get(tool, ()))
    ]


def _tool_hint_line(tool: str) -> str:
    """One-line reminder of a tool's shape, for the retry prompt's
    candidate list -- short on purpose, the full schema is already in
    the first-pass prompt the model just saw and didn't use."""
    hints = {
        "create_npc": "create_npc {name, ...} -- add a new NPC",
        "update_npc": "update_npc {target, personality?, hp?, ...} -- change an existing NPC",
        "delete_npc": "delete_npc {target} -- remove an NPC",
        "create_item": "create_item {name, owner_type?, owner?, ...} -- add a new item",
        "update_item": "update_item {target, ...} -- change an existing item",
        "delete_item": "delete_item {target} -- remove an item",
        "create_location": "create_location {name, ...} -- add a new room",
        "update_location": "update_location {target, ...} -- change an existing room",
        "delete_location": "delete_location {target} -- remove a room",
        "create_quest": "create_quest {name, ...} -- add a new quest",
        "update_quest": "update_quest {target, ...} -- change an existing quest",
        "delete_quest": "delete_quest {target} -- remove a quest",
        "update_player_stats": "update_player_stats {str_score?, hp?, ...} -- change your own ability scores/HP",
        "toggle_god_mode": "toggle_god_mode {enabled} -- make a character invulnerable or not",
        "set_campaign_rule": "set_campaign_rule {rule} -- a standing rule that applies from now on, every turn",
        "remove_campaign_rule": "remove_campaign_rule {target} -- stop enforcing an active standing rule",
        "bulk_update_npcs": "bulk_update_npcs {args} -- apply the same change to EVERY NPC in the campaign",
        "bulk_update_locations": "bulk_update_locations {args} -- apply the same change to EVERY location",
        "bulk_update_items": "bulk_update_items {args} -- apply the same change to EVERY item",
        "move_npc": "move_npc {text: 'NAME -> PLACE'} -- send an NPC to another place",
        "npc_follows": "npc_follows {text: 'NAME'} -- an NPC travels with the player",
        "npc_stays": "npc_stays {text: 'NAME'} -- an NPC stops travelling with the player",
        "give_item": "give_item {text: 'NAME -> ITEM'} -- an NPC hands the player an item they carry",
        "take_item": "take_item {text: 'NAME <- ITEM'} -- the player hands an NPC an item they carry",
        "npc_attitude": "npc_attitude {text: 'NAME = warmer|colder|hostile'} -- change how an NPC feels about the player",
        "reveal_clue": "reveal_clue {text: 'one sentence'} -- the player learns a fact",
        "start_combat": "start_combat {text: 'NAME'} -- offer a fight with an NPC",
        "kill_npc": "kill_npc {text: 'NAME'} -- an NPC dies immediately",
        "move_item": "move_item {text: 'ITEM -> PLACE'} -- move any item to a room, the player or an NPC",
        "alter_npc": "alter_npc {text: 'NAME | FIELD | VALUE'} -- change any NPC attribute, memories included",
    }
    return hints.get(tool, tool)


def _verify_pin(pin: str) -> None:
    if pin != get_config().campaigns_pin:
        raise HTTPException(status_code=403, detail="Incorrect PIN.")


def _whitelist(args: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {k: v for k, v in args.items() if k in allowed and v is not None}


# ---------------------------------------------------------------------------
# Live snapshot + name resolution
# ---------------------------------------------------------------------------

async def _snapshot(db, campaign_id: int) -> dict[str, Any]:
    """One read of every entity type Arch can target, reused both to build
    the LLM's prompt context and as the candidate pool for name
    resolution -- always fetched fresh (propose AND apply each call this
    themselves), never cached, so apply() never resolves against a
    possibly-stale propose-time view."""
    npcs = await NPCRepository(db).list_for_campaign(campaign_id)
    locations = await LocationRepository(db).list_for_campaign(campaign_id)
    quests = await QuestRepository(db).list_for_campaign(campaign_id, discovered_only=False)
    characters = await CharacterRepository(db).list_for_campaign(campaign_id)
    items = await ItemRepository(db).list_for_campaign(campaign_id)
    campaign_rules = await get_campaign_rules(db, campaign_id)
    return {
        "npcs": npcs, "locations": locations, "quests": quests,
        "characters": characters, "items": items, "campaign_rules": campaign_rules,
    }


def _resolve_ref(
    ref: Any, candidates: list[tuple[Any, str]]
) -> tuple[Any | None, list[str]]:
    """candidates: [(id, name), ...] for one entity type in this campaign.
    Explicit id match first; then case-insensitive exact name; then a
    substring match ONLY if it yields exactly one candidate; then a
    fuzzy pass as a last resort. Zero or multiple candidates at any
    stage falls through to the next, ending in an unresolved warning --
    never guessed among several plausible targets."""
    if ref is None or ref == "":
        return None, ["No target given."]
    for cid, _name in candidates:
        if cid == ref:
            return cid, []
    if not isinstance(ref, str):
        return None, [f"No entity with id {ref!r} found."]
    ref_lower = ref.strip().lower()
    exact = [cid for cid, name in candidates if name.lower() == ref_lower]
    if len(exact) == 1:
        return exact[0], []
    if len(exact) > 1:
        return None, [f"Multiple entities named '{ref}' -- be more specific."]
    substr = [(cid, name) for cid, name in candidates if ref_lower in name.lower()]
    if len(substr) == 1:
        return substr[0][0], []
    if len(substr) > 1:
        options = ", ".join(n for _, n in substr[:5])
        return None, [f"'{ref}' matches more than one thing ({options}) -- be more specific."]
    names = [name for _, name in candidates]
    close = difflib.get_close_matches(ref, names, n=3, cutoff=0.6)
    if len(close) == 1:
        cid = next(cid for cid, name in candidates if name == close[0])
        return cid, [f"Assuming you meant '{close[0]}'."]
    if close:
        return None, [f"No entity named '{ref}' found -- did you mean: {', '.join(close)}?"]
    return None, [f"No entity named '{ref}' found."]


def _npc_candidates(npcs) -> list[tuple[int, str]]:
    return [(n.id, n.name) for n in npcs]


def _location_candidates(locations) -> list[tuple[str, str]]:
    return [(loc["location_id"], loc["name"]) for loc in locations]


def _quest_candidates(quests) -> list[tuple[int, str]]:
    return [(q.id, q.name) for q in quests]


def _character_candidates(characters) -> list[tuple[int, str]]:
    return [(c.id, c.name) for c in characters]


def _item_candidates(items) -> list[tuple[int, str]]:
    return [(i.id, i.name) for i in items]


def _campaign_rule_candidates(rules: list[str]) -> list[tuple[str, str]]:
    """Rules are free text, not id'd rows -- the rule string itself
    stands in as both id and name so remove_campaign_rule can reuse
    _resolve_ref unmodified, same as every other entity type."""
    return [(r, r) for r in rules]


async def _get_starting_location(db, campaign_id: int) -> str | None:
    """Mirrors CharacterRepository.create's own starting-location
    fallback chain exactly, so delete_location's guard protects whatever
    location a brand-new character would actually land on."""
    starting = await WorldStateRepository(db).get(campaign_id, "starting_location")
    if starting:
        return starting
    async with db.execute(
        "SELECT location_id FROM locations WHERE campaign_id = ? ORDER BY id LIMIT 1",
        (campaign_id,),
    ) as cur:
        row = await cur.fetchone()
    return row["location_id"] if row else None


async def _npc_in_active_combat(db, campaign_id: int, npc_id: int) -> bool:
    """Mirrors app/api/world.py's exact move-lockout guard shape."""
    active_session = await SessionRepository(db).get_active(campaign_id)
    if not active_session:
        return False
    encounter = await CombatRepository(db).get_active(active_session.id)
    if not encounter:
        return False
    return any(
        c.combatant_type == "npc" and c.db_id == npc_id for c in encounter.combatants
    )


async def _character_in_active_combat(db, campaign_id: int, character_id: int) -> bool:
    active_session = await SessionRepository(db).get_active(campaign_id)
    if not active_session:
        return False
    encounter = await CombatRepository(db).get_active(active_session.id)
    if not encounter:
        return False
    return any(
        c.combatant_type == "player" and c.db_id == character_id
        for c in encounter.combatants
    )


# ---------------------------------------------------------------------------
# Propose: natural language -> validated (but not-yet-applied) actions
# ---------------------------------------------------------------------------

def _snapshot_text(snap: dict[str, Any], requesting_character_id: int) -> dict[str, str]:
    locations = ", ".join(f"{loc['location_id']} ({loc['name']})" for loc in snap["locations"]) or "(none)"
    npcs = ", ".join(
        f"{n.name} @ {n.location or '(nowhere)'}{'' if n.is_alive else ' [dead]'}"
        for n in snap["npcs"]
    ) or "(none)"
    quests = ", ".join(f"{q.name} [{q.status}]" for q in snap["quests"]) or "(none)"
    party = ", ".join(c.name for c in snap["characters"]) or "(none)"
    campaign_rules = ", ".join(f'"{r}"' for r in snap.get("campaign_rules") or []) or "(none)"
    requesting = next(
        (c.name for c in snap["characters"] if c.id == requesting_character_id),
        "the requesting player",
    )
    return {
        "locations_snapshot": locations,
        "npcs_snapshot": npcs,
        "quests_snapshot": quests,
        "party_snapshot": party,
        "campaign_rules_snapshot": campaign_rules,
        "requesting_character_name": requesting,
    }


def _build_proposed_action(
    raw: dict[str, Any], snap: dict[str, Any], requesting_character_id: int,
) -> ArchAction | None:
    """One item of the LLM's own `actions` list -> a validated ArchAction,
    or None if this single entry is too malformed to use at all (missing
    tool name, wrong shape) -- callers drop a None rather than let one bad
    entry discard the whole batch."""
    if not isinstance(raw, dict):
        return None
    tool = raw.get("tool")
    if tool not in TOOLS:
        return None
    args = raw.get("args") or {}
    if not isinstance(args, dict):
        args = {}
    target_ref = raw.get("target")
    action_id = str(uuid.uuid4())
    warnings: list[str] = []
    resolved_id: Any = None
    bulk_count: int | None = None  # set only by the three bulk_update_* branches, for _summarize

    if tool in ("update_npc", "delete_npc"):
        resolved_id, warnings = _resolve_ref(target_ref, _npc_candidates(snap["npcs"]))
        fields = _whitelist(args, NPC_UPDATE_FIELDS if tool == "update_npc" else set())
    elif tool == "create_npc":
        fields = _whitelist(args, NPC_CREATE_FIELDS)
        if "location" in fields:
            loc_id, loc_warn = _resolve_ref(fields["location"], _location_candidates(snap["locations"]))
            if loc_id is not None:
                fields["location"] = loc_id
            else:
                warnings.extend(loc_warn)
    elif tool in ("update_item", "delete_item"):
        resolved_id, warnings = _resolve_ref(target_ref, _item_candidates(snap["items"]))
        fields = _whitelist(args, ITEM_UPDATE_FIELDS if tool == "update_item" else set())
    elif tool == "create_item":
        fields = _whitelist(args, ITEM_CREATE_FIELDS)
        owner_type = args.get("owner_type", "none")
        owner_name = args.get("owner")
        fields["owner_type"] = owner_type if owner_type in ("none", "location", "npc", "player") else "none"
        if owner_name and fields["owner_type"] == "npc":
            oid, w = _resolve_ref(owner_name, _npc_candidates(snap["npcs"]))
            fields["_owner_ref"] = owner_name
            warnings.extend(w)
        elif owner_name and fields["owner_type"] == "player":
            oid, w = _resolve_ref(owner_name, _character_candidates(snap["characters"]))
            fields["_owner_ref"] = owner_name
            warnings.extend(w)
        elif owner_name and fields["owner_type"] == "location":
            oid, w = _resolve_ref(owner_name, _location_candidates(snap["locations"]))
            fields["_owner_ref"] = owner_name
            warnings.extend(w)
    elif tool in ("update_location", "delete_location"):
        resolved_id, warnings = _resolve_ref(target_ref, _location_candidates(snap["locations"]))
        fields = _whitelist(args, LOCATION_UPDATE_FIELDS if tool == "update_location" else set())
        if "connections" in fields and isinstance(fields["connections"], dict):
            resolved_conns = {}
            for direction, dest in fields["connections"].items():
                dest_id, dest_warn = _resolve_ref(dest, _location_candidates(snap["locations"]))
                if dest_id is not None:
                    resolved_conns[direction] = dest_id
                else:
                    warnings.extend(dest_warn)
            fields["connections"] = resolved_conns
    elif tool == "create_location":
        fields = _whitelist(args, LOCATION_CREATE_FIELDS)
        if "location_id" not in fields:
            fields["location_id"] = _slugify(str(fields.get("name", "")))
        if "connections" in fields and isinstance(fields["connections"], dict):
            resolved_conns = {}
            for direction, dest in fields["connections"].items():
                dest_id, dest_warn = _resolve_ref(dest, _location_candidates(snap["locations"]))
                if dest_id is not None:
                    resolved_conns[direction] = dest_id
                else:
                    warnings.extend(dest_warn)
            fields["connections"] = resolved_conns
    elif tool in ("update_quest", "delete_quest"):
        resolved_id, warnings = _resolve_ref(target_ref, _quest_candidates(snap["quests"]))
        fields = _whitelist(args, QUEST_UPDATE_FIELDS if tool == "update_quest" else set())
    elif tool == "create_quest":
        fields = _whitelist(args, QUEST_CREATE_FIELDS)
        giver_name = args.get("giver")
        if giver_name:
            gid, w = _resolve_ref(giver_name, _npc_candidates(snap["npcs"]))
            if gid is not None:
                fields["giver_npc_id"] = gid
            else:
                warnings.extend(w)
    elif tool in ("update_player_stats", "toggle_god_mode"):
        target = target_ref or args.get("target")
        if not target:
            resolved_id = requesting_character_id
        else:
            resolved_id, warnings = _resolve_ref(target, _character_candidates(snap["characters"]))
        if tool == "update_player_stats":
            fields = _whitelist(args, PLAYER_STAT_FIELDS)
        else:
            fields = {"enabled": bool(args.get("enabled", True))}
    elif tool in GAME_ACTION_TOOLS:
        text = str(args.get("text") or args.get("args") or target_ref or "").strip()
        fields = {"text": text}
        if not text:
            warnings.append("No details given for this action.")
    elif tool == "set_campaign_rule":
        rule = str(args.get("rule") or target_ref or "").strip()
        fields = {"rule": rule}
        if rule and any(rule.lower() == r.lower() for r in snap.get("campaign_rules") or []):
            warnings.append("This rule is already active.")
    elif tool == "remove_campaign_rule":
        resolved_id, warnings = _resolve_ref(
            target_ref, _campaign_rule_candidates(snap.get("campaign_rules") or [])
        )
        fields = {}
    elif tool in ("bulk_update_npcs", "bulk_update_locations", "bulk_update_items"):
        allowed, entities = {
            "bulk_update_npcs": (BULK_NPC_FIELDS, snap["npcs"]),
            "bulk_update_locations": (BULK_LOCATION_FIELDS, snap["locations"]),
            "bulk_update_items": (BULK_ITEM_FIELDS, snap["items"]),
        }[tool]
        fields = _whitelist(args, allowed)
        bulk_count = len(entities)
        if not fields:
            warnings.append("No valid fields given to change.")
        if bulk_count > MAX_BULK_ENTITIES:
            warnings.append(
                f"This touches only the first {MAX_BULK_ENTITIES} of {bulk_count} -- "
                "the rest are untouched (ask again to cover them)."
            )
    else:
        return None

    summary = _summarize(tool, target_ref, fields, bulk_count)
    return ArchAction(
        action_id=action_id, tool=tool, target_ref={"name": target_ref} if target_ref else None,
        resolved_id=resolved_id, args=fields, summary=summary, warnings=warnings,
    )


def _slugify(name: str) -> str:
    import re
    slug = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    return slug or "location"


def _summarize(
    tool: str, target_ref: Any, fields: dict[str, Any], bulk_count: int | None = None,
) -> str:
    # Rule/bulk tools first -- none of their names fit the generic
    # create_X/update_X/delete_X shape the rest of this function parses,
    # so left to fall through they'd all read as a nonsensical or
    # misleading "Update ..." fallback (set_campaign_rule and
    # remove_campaign_rule would look identical; a bulk tool's scale
    # would be invisible before the player confirms it).
    if tool in GAME_ACTION_TOOLS:
        return f"{tool.replace('_', ' ').capitalize()}: {fields.get('text', '')}"
    if tool == "set_campaign_rule":
        return f"Add standing campaign rule: \"{fields.get('rule', '')}\""
    if tool == "remove_campaign_rule":
        return f"Remove standing campaign rule: \"{target_ref}\""
    if tool in ("bulk_update_npcs", "bulk_update_locations", "bulk_update_items"):
        entity_word = {
            "bulk_update_npcs": "NPCs", "bulk_update_locations": "locations",
            "bulk_update_items": "items",
        }[tool]
        changes = ", ".join(f"{k}={v}" for k, v in fields.items()) or "(no changes)"
        scope = (
            f"the first {MAX_BULK_ENTITIES} of {bulk_count}"
            if bulk_count is not None and bulk_count > MAX_BULK_ENTITIES
            else f"ALL {bulk_count if bulk_count is not None else '?'}"
        )
        return f"⚠ BULK: set {changes} on {scope} {entity_word} in this campaign"

    verb, entity = tool.split("_", 1)
    if verb == "create":
        return f"Create {entity.replace('_', ' ')}: {fields.get('name', '(unnamed)')}"
    if verb == "delete":
        return f"Delete {entity.replace('_', ' ')}: {target_ref}"
    if tool == "toggle_god_mode":
        return f"{'Enable' if fields.get('enabled') else 'Disable'} god mode for {target_ref or 'you'}"
    if tool == "update_player_stats":
        changes = ", ".join(f"{k}={v}" for k, v in fields.items())
        return f"Update stats for {target_ref or 'you'}: {changes or '(no changes)'}"
    changes = ", ".join(f"{k}={v}" for k, v in fields.items())
    return f"Update {entity.replace('_', ' ')} '{target_ref}': {changes or '(no changes)'}"


def _extract_reply_and_raw_actions(raw: str, label: str) -> tuple[str, list[Any]]:
    """Shared JSON-extraction step for every pass (first, keyword-retry,
    search-followup all return JSON in the identical shape) -- returns
    (reply, raw actions list), BEFORE those raw dicts are resolved/
    whitelisted into real ArchActions (see _build_actions_from_raw)."""
    parsed = extract_json(raw, fallback={}, label=label)
    if not isinstance(parsed, dict):
        parsed = {}
    reply = str(parsed.get("reply") or "Arch didn't understand that -- try rephrasing.")
    raw_actions = parsed.get("actions")
    if not isinstance(raw_actions, list):
        raw_actions = []
    return reply, raw_actions


def _pop_web_search_query(raw_actions: list[Any]) -> str | None:
    """If the model proposed the web_search meta-tool anywhere in this
    pass, return its query -- checked BEFORE the raw actions are
    filtered down to the real 14 mutation tools, since web_search is
    never one of those and would otherwise just be silently dropped as
    unrecognized."""
    for entry in raw_actions:
        if not isinstance(entry, dict) or entry.get("tool") != WEB_SEARCH_TOOL:
            continue
        args = entry.get("args") or {}
        query = (args.get("query") if isinstance(args, dict) else None) or entry.get("query") or entry.get("target")
        if query:
            return str(query).strip()
    return None


def _build_actions_from_raw(
    raw_actions: list[Any], snap: dict[str, Any], requesting_character_id: int,
) -> tuple[list[ArchAction], bool]:
    truncated = len(raw_actions) > MAX_ACTIONS
    raw_actions = raw_actions[:MAX_ACTIONS]
    actions: list[ArchAction] = []
    for raw_action in raw_actions:
        try:
            built = _build_proposed_action(raw_action, snap, requesting_character_id)
        except Exception:
            logger.warning("Arch propose: dropping one malformed action", exc_info=True)
            built = None
        if built is not None:
            actions.append(built)
    return actions, truncated


@router.post("/{campaign_id}/arch/propose", response_model=ArchProposeResponse)
async def propose(campaign_id: int, body: ArchProposeRequest, request: Request):
    _verify_pin(body.pin)

    async with get_db() as db:
        char = await CharacterRepository(db).get(body.character_id)
        if not char or char.campaign_id != campaign_id:
            raise HTTPException(status_code=404, detail="Character not found in this campaign")
        snap = await _snapshot(db, campaign_id)
        async with db.execute(
            "SELECT name FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()
    campaign_name = row["name"] if row else "this campaign"

    prompt = load_prompt("arch_propose.txt").format(
        campaign_name=campaign_name, message=body.message,
        **_snapshot_text(snap, body.character_id),
    )

    llm = request.app.state.llm
    searched = False  # capped at exactly one web search per request, no matter which pass asks

    async def _search_followup(query: str) -> tuple[str, list[Any]]:
        nonlocal searched
        searched = True
        from app.llm.web_search import format_for_prompt, instant_answer
        if lookups and body.lookup_allowed:     # the only path that sends anything: switched on, and a yes to this query
            found = format_for_prompt(query, await instant_answer(query))
        else:
            found = "Nothing: no web search was allowed."
        followup_prompt = load_prompt("arch_propose.txt", section="web_search_followup").format(
            message=body.message, search_results=found,
        )
        followup_raw = await llm.chat([{"role": "user", "content": followup_prompt}], temperature=0.0)
        return _extract_reply_and_raw_actions(followup_raw, "arch_propose_search_followup")

    from app.world import web_search_gate
    lookups = web_search_gate.enabled()
    if lookups and body.lookup_query:       # the player has answered the question asked about this request
        reply, raw_actions = await _search_followup(body.lookup_query)
    else:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0)
        reply, raw_actions = _extract_reply_and_raw_actions(raw, "arch_propose")
        query = _pop_web_search_query(raw_actions)
        if query and lookups:
            return ArchProposeResponse(reply="", lookup_query=query[:200])
        if query:       # switched off: have it answer without one, rather than say it is searching
            reply, raw_actions = await _search_followup(query)

    actions, truncated = _build_actions_from_raw(raw_actions, snap, body.character_id)

    # Nothing to do yet, and no search already spent on this request --
    # before taking that at face value, check deterministically (no LLM)
    # whether the player's own wording matches a tool by keyword anyway.
    # A small model missing an obvious match is a real, observed failure
    # mode; a short, narrowed second attempt (see the `retry` prompt
    # section) gives it a much easier "does one of these fit?" decision
    # than recalling all 14 tools unaided.
    if not actions and not searched:
        candidates = _suggest_tools(body.message)
        if candidates:
            candidate_lines = "\n".join(f"- {_tool_hint_line(t)}" for t in candidates)
            retry_prompt = load_prompt("arch_propose.txt", section="retry").format(
                message=body.message, candidates=candidate_lines,
            )
            retry_raw = await llm.chat([{"role": "user", "content": retry_prompt}], temperature=0.0)
            reply, raw_actions = _extract_reply_and_raw_actions(retry_raw, "arch_propose_retry")

            query = _pop_web_search_query(raw_actions)
            if query and lookups:
                return ArchProposeResponse(reply="", lookup_query=query[:200])
            if query:
                reply, raw_actions = await _search_followup(query)

            # Use whatever this pass produced even when it ALSO found
            # nothing -- a more-specific "no, none of those fit either"
            # (informed by the candidates or the search) beats the
            # generic first-pass "I'm not sure."
            actions, truncated = _build_actions_from_raw(raw_actions, snap, body.character_id)

    return ArchProposeResponse(reply=reply, actions=actions, truncated=truncated)


# ---------------------------------------------------------------------------
# Apply: re-validate fresh, then actually mutate the database
# ---------------------------------------------------------------------------

async def _apply_one(db, campaign_id: int, action: ArchAction, character_id: int | None = None) -> ArchActionResult:
    tool = action.tool
    if tool not in TOOLS:
        return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                 error="Unknown tool.")

    if tool in GAME_ACTION_TOOLS:
        from app.world.game_actions import apply_game_actions
        text = str((action.args or {}).get("text") or "").strip()
        character = await CharacterRepository(db).get(character_id) if character_id else None
        if not text or character is None:
            return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                     error="Needs details and the requesting character.")
        async with db.execute("SELECT id FROM sessions WHERE campaign_id = ? ORDER BY id DESC LIMIT 1",
                              (campaign_id,)) as cur:
            row = await cur.fetchone()
        if not row:
            return ArchActionResult(action_id=action.action_id, tool=tool, success=False, error="No session yet.")
        res = await apply_game_actions(campaign_id, character, row["id"], [(tool, text)], [], db=db, anywhere=True)
        ok = bool(res["done"])
        return ArchActionResult(action_id=action.action_id, tool=tool, success=ok,
                                 error=None if ok else ("; ".join(res["ignored"]) or "Nothing changed."),
                                 entity={"done": res["done"]} if ok else None)

    snap = await _snapshot(db, campaign_id)
    target_name = (action.target_ref or {}).get("name") if action.target_ref else None

    try:
        if tool == "create_npc":
            fields = _whitelist(action.args, NPC_CREATE_FIELDS)
            npc = await NPCRepository(db).create(NPCCreate(campaign_id=campaign_id, **fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": npc.id, "name": npc.name})

        if tool in ("update_npc", "delete_npc"):
            npc_id, warn = _resolve_ref(target_name, _npc_candidates(snap["npcs"]))
            if npc_id is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Target not found.")
            if action.resolved_id is not None and action.resolved_id != npc_id:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Target changed since you confirmed this -- re-run /arch.")
            fields = _whitelist(action.args, NPC_UPDATE_FIELDS)
            if tool == "delete_npc" or fields.get("is_alive") is False or fields.get("hp", 1) <= 0:
                if await _npc_in_active_combat(db, campaign_id, npc_id):
                    return ArchActionResult(
                        action_id=action.action_id, tool=tool, success=False,
                        error="This NPC is in active combat -- Arch can't touch them until it resolves.",
                    )
            if tool == "delete_npc":
                await NPCRepository(db).delete(npc_id)
                return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                         entity={"id": npc_id})
            updated = await NPCRepository(db).update(npc_id, NPCUpdate(**fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": npc_id, "name": updated.name if updated else None})

        if tool == "create_item":
            fields = _whitelist(action.args, ITEM_CREATE_FIELDS)
            owner_type = action.args.get("owner_type", "none")
            owner_ref = action.args.get("_owner_ref") or action.args.get("owner")
            owner_id = None
            if owner_type == "npc" and owner_ref:
                owner_id, warn = _resolve_ref(owner_ref, _npc_candidates(snap["npcs"]))
                if owner_id is None:
                    return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                             error="; ".join(warn))
            elif owner_type == "player" and owner_ref:
                owner_id, warn = _resolve_ref(owner_ref, _character_candidates(snap["characters"]))
                if owner_id is None:
                    return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                             error="; ".join(warn))
            elif owner_type == "location" and owner_ref:
                loc_id, warn = _resolve_ref(owner_ref, _location_candidates(snap["locations"]))
                if loc_id is None:
                    return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                             error="; ".join(warn))
                owner_id = await ItemRepository(db).resolve_location_row_id(campaign_id, loc_id)
            else:
                owner_type = "none"
            item = await ItemRepository(db).create(ItemCreate(
                campaign_id=campaign_id, owner_type=owner_type, owner_id=owner_id, **fields,
            ))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": item.id, "name": item.name})

        if tool in ("update_item", "delete_item"):
            item_id, warn = _resolve_ref(target_name, _item_candidates(snap["items"]))
            if item_id is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Target not found.")
            if action.resolved_id is not None and action.resolved_id != item_id:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Target changed since you confirmed this -- re-run /arch.")
            if tool == "delete_item":
                await ItemRepository(db).delete(item_id)
                return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                         entity={"id": item_id})
            fields = _whitelist(action.args, ITEM_UPDATE_FIELDS)
            updated = await ItemRepository(db).update(item_id, ItemUpdate(**fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": item_id, "name": updated.name if updated else None})

        if tool == "create_location":
            fields = _whitelist(action.args, LOCATION_CREATE_FIELDS)
            if "location_id" not in fields:
                fields["location_id"] = _slugify(str(fields.get("name", "")))
            loc = await LocationRepository(db).create(LocationCreate(campaign_id=campaign_id, **fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"location_id": loc["location_id"], "name": loc["name"]})

        if tool in ("update_location", "delete_location"):
            loc_id, warn = _resolve_ref(target_name, _location_candidates(snap["locations"]))
            if loc_id is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Target not found.")
            if action.resolved_id is not None and action.resolved_id != loc_id:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Target changed since you confirmed this -- re-run /arch.")
            if tool == "delete_location":
                starting = await _get_starting_location(db, campaign_id)
                if loc_id == starting:
                    return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                             error="Can't delete the campaign's starting location.")
                occupants = await CharacterRepository(db).list_at_location(campaign_id, loc_id)
                if occupants:
                    return ArchActionResult(
                        action_id=action.action_id, tool=tool, success=False,
                        error=f"{occupants[0].name} is standing there -- move them first.",
                    )
                npcs_here = await NPCRepository(db).list_at_location(campaign_id, loc_id)
                if npcs_here:
                    return ArchActionResult(
                        action_id=action.action_id, tool=tool, success=False,
                        error=f"{npcs_here[0].name} is still there -- move or remove them first.",
                    )
                await LocationRepository(db).delete(campaign_id, loc_id)
                return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                         entity={"location_id": loc_id})
            fields = _whitelist(action.args, LOCATION_UPDATE_FIELDS)
            updated = await LocationRepository(db).update(campaign_id, loc_id, LocationUpdate(**fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"location_id": loc_id, "name": updated["name"] if updated else None})

        if tool == "create_quest":
            fields = _whitelist(action.args, QUEST_CREATE_FIELDS)
            quest = await QuestRepository(db).create(QuestCreate(campaign_id=campaign_id, **fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": quest.id, "name": quest.name})

        if tool in ("update_quest", "delete_quest"):
            quest_id, warn = _resolve_ref(target_name, _quest_candidates(snap["quests"]))
            if quest_id is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Target not found.")
            if action.resolved_id is not None and action.resolved_id != quest_id:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Target changed since you confirmed this -- re-run /arch.")
            if tool == "delete_quest":
                await QuestRepository(db).delete(quest_id)
                return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                         entity={"id": quest_id})
            fields = _whitelist(action.args, QUEST_UPDATE_FIELDS)
            updated = await QuestRepository(db).update(quest_id, QuestUpdate(**fields))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": quest_id, "name": updated.name if updated else None})

        if tool in ("update_player_stats", "toggle_god_mode"):
            target = target_name or action.resolved_id
            if target is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="No character to target.")
            char_id, warn = _resolve_ref(target, _character_candidates(snap["characters"]))
            if char_id is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Character not found.")
            if await _character_in_active_combat(db, campaign_id, char_id):
                return ArchActionResult(
                    action_id=action.action_id, tool=tool, success=False,
                    error="This character is in active combat -- Arch can't touch them until it resolves.",
                )
            if tool == "toggle_god_mode":
                enabled = bool(action.args.get("enabled", True))
                repo = CharacterRepository(db)
                if enabled:
                    await repo.add_active_effect(char_id, {"name": "God Mode", "invulnerable": True})
                else:
                    await repo.remove_active_effect_by_name(char_id, "God Mode")
                return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                         entity={"id": char_id, "god_mode": enabled})
            fields = _whitelist(action.args, PLAYER_STAT_FIELDS)
            char = await CharacterRepository(db).get(char_id)
            if not char:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Character not found.")
            new_max_hp = fields.get("max_hp", char.max_hp)
            if "max_hp" in fields:
                fields["max_hp"] = max(1, int(fields["max_hp"]))
                new_max_hp = fields["max_hp"]
            if "hp" in fields:
                fields["hp"] = max(0, min(int(fields["hp"]), new_max_hp))
            for score_field in PLAYER_STAT_FIELDS - {"hp", "max_hp"}:
                if score_field in fields:
                    fields[score_field] = max(1, min(int(fields[score_field]), 30))
            await CharacterRepository(db).update_stats(char_id, **fields)
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"id": char_id})

        if tool == "set_campaign_rule":
            rule = str(action.args.get("rule") or "").strip()
            if not rule:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="No rule text given.")
            try:
                rules = await add_campaign_rule(db, campaign_id, rule)
            except ValueError as exc:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error=str(exc))
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"rules": rules})

        if tool == "remove_campaign_rule":
            rule_text, warn = _resolve_ref(
                target_name, _campaign_rule_candidates(snap.get("campaign_rules") or [])
            )
            if rule_text is None:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="; ".join(warn) or "Rule not found.")
            if action.resolved_id is not None and action.resolved_id != rule_text:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="Target changed since you confirmed this -- re-run /arch.")
            await remove_campaign_rule(db, campaign_id, rule_text)
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True,
                                     entity={"rules": await get_campaign_rules(db, campaign_id)})

        if tool in ("bulk_update_npcs", "bulk_update_locations", "bulk_update_items"):
            allowed, entities, repo, model = {
                "bulk_update_npcs": (BULK_NPC_FIELDS, snap["npcs"], NPCRepository(db), NPCUpdate),
                "bulk_update_locations": (
                    BULK_LOCATION_FIELDS, snap["locations"], LocationRepository(db), LocationUpdate,
                ),
                "bulk_update_items": (BULK_ITEM_FIELDS, snap["items"], ItemRepository(db), ItemUpdate),
            }[tool]
            fields = _whitelist(action.args, allowed)
            if not fields:
                return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                         error="No valid fields to update.")
            total = len(entities)
            capped = total > MAX_BULK_ENTITIES
            lethal = fields.get("is_alive") is False or fields.get("hp", 1) <= 0
            updated = skipped_combat = failed = 0
            for entity in entities[:MAX_BULK_ENTITIES]:
                if tool == "bulk_update_npcs" and lethal and await _npc_in_active_combat(db, campaign_id, entity.id):
                    skipped_combat += 1
                    continue
                try:
                    if tool == "bulk_update_locations":
                        await repo.update(campaign_id, entity["location_id"], model(**fields))
                    else:
                        await repo.update(entity.id, model(**fields))
                    updated += 1
                except Exception:
                    logger.warning("%s: row failed", tool, exc_info=True)
                    failed += 1
            return ArchActionResult(action_id=action.action_id, tool=tool, success=True, entity={
                "updated": updated, "skipped_combat": skipped_combat, "failed": failed,
                "of_total": total, "capped": capped,
            })

        return ArchActionResult(action_id=action.action_id, tool=tool, success=False,
                                 error="Unhandled tool.")
    except Exception as exc:
        logger.warning("Arch apply failed for action %s (%s)", action.action_id, tool, exc_info=True)
        return ArchActionResult(action_id=action.action_id, tool=tool, success=False, error=str(exc))


@router.post("/{campaign_id}/arch/apply", response_model=ArchApplyResponse)
async def apply(campaign_id: int, body: ArchApplyRequest, request: Request):
    _verify_pin(body.pin)

    actions = body.actions[:MAX_ACTIONS]
    results: list[ArchActionResult] = []
    async with get_db() as db:
        log_repo = ArchLogRepository(db)
        for action in actions:
            result = await _apply_one(db, campaign_id, action, body.character_id)
            results.append(result)
            # Logged here, not inside _apply_one -- every action gets a
            # row, success or failure alike. A failed action is exactly
            # as much "what Arch did" as a successful one, and is the
            # actual explanation for a confusing "it said it did it but
            # didn't" report (see GET .../arch/log below).
            await log_repo.log(campaign_id, body.character_id, action, result)

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus and any(r.success for r in results):
        await event_bus.publish(campaign_id, {
            "type": "arch_applied",
            "actions": [r.model_dump() for r in results],
        })

    return ArchApplyResponse(results=results)


@router.get("/{campaign_id}/arch/log", response_model=list[ArchLogEntry])
async def get_arch_log(campaign_id: int, limit: int = 50):
    """Persistent record of Arch actions actually applied -- separate
    from the ephemeral in-browser chat transcript, which is lost when
    the Arch modal closes or the page reloads. Reading history is not
    itself a mutation, so this is the one Arch endpoint that doesn't
    require the PIN."""
    async with get_db() as db:
        return await ArchLogRepository(db).list_for_campaign(campaign_id, limit)
