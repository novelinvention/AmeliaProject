"""YAML campaign template loader.

Reads a campaign YAML file and creates all entities in the database:
campaigns, locations, NPCs, quests, and world lore memories.
"""

from __future__ import annotations
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from app.db.database import get_db
from app.models.campaign import Campaign
from app.core.rules import parse_currency
from app.core.text import coerce_personality, coerce_str_list

logger = logging.getLogger(__name__)

# load_campaign_from_yaml's "reuse an existing campaign for this template, or
# create one" check is a SELECT (by name, then filter for settings.template_name
# in Python) followed by an INSERT -- classic check-then-act. Two overlapping
# calls for the same template (a double-submitted "Load Template" click, or a
# request retried while a slow first one is still in flight) can both run the
# SELECT before either commits the INSERT, so both see "no existing campaign
# yet" and both create one. Confirmed live: five duplicate, never-played
# campaigns for the same template appeared within a nine-second window.
# template_name can't get a real SQL UNIQUE constraint (it lives inside the
# settings JSON blob, not its own column), so this locks the whole
# check-then-act sequence per template_name instead -- sufficient because this
# app runs as a single asyncio event loop (one uvicorn worker), not multiple
# OS processes.
_template_load_locks: dict[str, asyncio.Lock] = {}


def _template_load_lock(template_name: str) -> asyncio.Lock:
    lock = _template_load_locks.get(template_name)
    if lock is None:
        lock = asyncio.Lock()
        _template_load_locks[template_name] = lock
    return lock


# ---------------------------------------------------------------------------
# Template discovery
# ---------------------------------------------------------------------------

def list_templates(campaigns_path: str = "campaigns") -> list[dict[str, str]]:
    """Return metadata for every campaign template found in campaigns_path."""
    root = Path(campaigns_path)
    templates: list[dict[str, str]] = []
    if not root.exists():
        return templates
    for yaml_file in sorted(root.rglob("campaign.yaml")):
        try:
            data = _load_yaml(yaml_file)
            templates.append({
                "template_name": yaml_file.parent.name,
                "name": data.get("name", yaml_file.parent.name),
                "description": data.get("description", ""),
                "setting": data.get("setting", "Forgotten Realms"),
                "tone": data.get("tone", "serious"),
                "yaml_path": str(yaml_file),
                "trading_post": data.get("trading_post") is not False,   # the picker greys its checkbox without one
            })
        except Exception as exc:
            logger.warning("Could not read template %s: %s", yaml_file, exc)
    return templates


def get_template_path(template_name: str, campaigns_path: str = "campaigns") -> Path | None:
    """Resolve a template name to its YAML path."""
    root = Path(campaigns_path)
    candidate = root / template_name / "campaign.yaml"
    if candidate.exists():
        return candidate
    # Also accept a direct path
    direct = Path(template_name)
    if direct.exists():
        return direct
    return None


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

async def find_existing_campaign_for_template(yaml_path: str | Path) -> Campaign | None:
    """Look up the campaign row load_campaign_from_yaml would reuse for this
    template, without loading/mutating anything -- lets a caller (the
    load-template endpoint) ask "would this silently resume something?"
    before committing to reuse-vs-fresh, instead of finding out after the
    fact. Mirrors the exact (name, template_name) match load_campaign_from_yaml
    itself uses below."""
    data = _load_yaml(Path(yaml_path))
    name = data.get("name", "Unnamed Campaign").strip()
    template_name = Path(yaml_path).parent.name
    async with get_db() as db:
        async with db.execute(
            "SELECT id, settings FROM campaigns WHERE name = ?", (name,)
        ) as cur:
            candidates = await cur.fetchall()
        for row in candidates:
            try:
                row_settings = json.loads(row["settings"] or "{}")
            except json.JSONDecodeError:
                row_settings = {}
            if row_settings.get("template_name") == template_name:
                async with db.execute(
                    "SELECT * FROM campaigns WHERE id = ?", (row["id"],)
                ) as cur2:
                    campaign_row = await cur2.fetchone()
                return Campaign(
                    id=campaign_row["id"],
                    name=campaign_row["name"],
                    description=campaign_row["description"],
                    setting=campaign_row["setting"],
                    tone=campaign_row["tone"],
                    is_active=bool(campaign_row["is_active"]),
                    created_at=campaign_row["created_at"],
                )
    return None


# ---------------------------------------------------------------------------
# Vehicle scene elimination -- "walk out, get in the car, arrive at the
# warehouse" collapsed into a single direct connection, so the player
# never has to explicitly pass through a scene that's pure travel time.
# ---------------------------------------------------------------------------

def _neighbors_of(loc_id: str, locations: list[dict[str, Any]]) -> set[str]:
    """Every location id connected to loc_id, in EITHER direction --
    loc_id's own outgoing connections, plus any other location whose own
    connections point at loc_id. Checking both directions (rather than
    trusting loc_id's own connections dict alone) is what lets a
    not-quite-reciprocal map still get an accurate neighbor count instead
    of silently under-counting a real junction as a clean pass-through."""
    by_id = {loc.get("id"): loc for loc in locations if loc.get("id")}
    neighbors: set[str] = set((by_id.get(loc_id) or {}).get("connections", {}).values())
    for other in locations:
        other_id = other.get("id")
        if other_id and other_id != loc_id and loc_id in (other.get("connections") or {}).values():
            neighbors.add(other_id)
    neighbors.discard(loc_id)
    return neighbors


def _location_content_summary(loc_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """What's actually authored at this location -- the "is it safe to
    silently delete this" check, shared by both vehicle-scene collapse
    (_vehicle_location_content_summary below) and sparse-location pruning
    (_plan_sparse_location_prune). Referenced by a quest stage's own
    advance_when, or being a chapter's declared starting location, counts
    as content too: losing either isn't just "this room had a monster in
    it," it can make a quest stage or chapter transition permanently
    unsatisfiable. A notable quote or lootable inventory anchored here
    counts too -- a room can matter for its dialogue or loot alone, with
    no NPC left standing in it and no encounter of its own."""
    loc = next((l for l in data.get("locations", []) if l.get("id") == loc_id), {})
    npc_count = sum(1 for npc in data.get("npcs", []) if npc.get("location") == loc_id)
    encounter_count = len(loc.get("encounters") or [])
    has_secrets_or_features = bool(loc.get("features")) or bool(loc.get("secrets"))
    has_inventory = bool(loc.get("inventory"))
    quote_count = sum(
        1 for q in data.get("quotes", []) or []
        if isinstance(q, dict) and q.get("location") == loc_id
    )
    referenced_by_quest = False
    for quest in data.get("quests", []):
        for stage in quest.get("stages", []) if isinstance(quest.get("stages"), list) else []:
            if not isinstance(stage, dict):
                continue
            advance_when = stage.get("advance_when") or {}
            if advance_when.get("location") == loc_id:
                referenced_by_quest = True
    is_chapter_start = loc_id in (data.get("chapter_starting_locations") or {}).values()
    return {
        "npc_count": npc_count,
        "encounter_count": encounter_count,
        "has_secrets_or_features": has_secrets_or_features,
        "has_inventory": has_inventory,
        "quote_count": quote_count,
        "referenced_by_quest": referenced_by_quest,
        "is_chapter_start": is_chapter_start,
        "has_content": bool(
            npc_count or encounter_count or has_secrets_or_features
            or has_inventory or quote_count or referenced_by_quest or is_chapter_start
        ),
    }


def _vehicle_location_content_summary(loc_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """Thin alias kept for the vehicle-scene collapse call site (and its
    tests) -- see _location_content_summary, the shared implementation
    also used by sparse-location pruning below."""
    return _location_content_summary(loc_id, data)


async def _plan_vehicle_collapse(data: dict[str, Any]) -> dict[str, Any]:
    """Classify + categorize, mutating nothing -- shared by
    analyze_vehicle_scenes (a read-only preview for the player to review)
    and _collapse_vehicle_scenes (which actually applies it). Returns
    {"auto_collapse": [...], "needs_decision": [...], "skipped": [...]},
    each entry a dict with at least "id"/"name"; auto_collapse/
    needs_decision entries also carry "side_a"/"side_b" (the two
    locations to bridge together) and needs_decision entries carry the
    content summary too. "skipped" entries carry a "reason" (junction or
    starting_location) -- these are never eligible for collapse
    regardless of content, so there's nothing to decide about them."""
    from app.agents.vehicle_scene_classifier import classify_vehicle_locations

    locations = data.get("locations") or []
    starting_location = data.get("starting_location")
    vehicle_ids = await classify_vehicle_locations(locations)

    plan: dict[str, list[dict[str, Any]]] = {
        "auto_collapse": [], "needs_decision": [], "skipped": [],
    }
    for loc_id in sorted(vehicle_ids):
        loc = next((l for l in locations if l.get("id") == loc_id), None)
        if not loc:
            continue
        name = loc.get("name", loc_id)

        if loc_id == starting_location:
            plan["skipped"].append({"id": loc_id, "name": name, "reason": "starting_location"})
            continue

        neighbors = _neighbors_of(loc_id, locations)
        if len(neighbors) != 2:
            plan["skipped"].append({"id": loc_id, "name": name, "reason": "junction"})
            continue
        side_a, side_b = sorted(neighbors)  # deterministic order for callers/tests

        summary = _vehicle_location_content_summary(loc_id, data)
        entry = {"id": loc_id, "name": name, "side_a": side_a, "side_b": side_b}
        if summary["has_content"]:
            plan["needs_decision"].append({**entry, **summary})
        else:
            plan["auto_collapse"].append(entry)

    return plan


async def analyze_vehicle_scenes(yaml_path: str | Path) -> dict[str, Any]:
    """Read-only preview of what "eliminate vehicle scenes" would do to
    this template, without touching the DB -- app/api/campaigns.py's
    analyze-vehicles endpoint uses this so the player can review any
    vehicle location that has real content and choose per-location
    whether to keep it or remove it outright, rather than a load silently
    deciding for them."""
    data = _load_yaml(Path(yaml_path))
    return await _plan_vehicle_collapse(data)


def _resolve_final_neighbor(
    removed_id: str, came_from_id: str,
    remove_ids: set[str], neighbor_pairs: dict[str, tuple[str, str]],
) -> str | None:
    """Starting at `removed_id`, having arrived from `came_from_id`, walk
    AWAY from where we came from -- continuing through any OTHER removed
    location in the same batch -- until reaching a location that's
    actually still in the map. Needed because a run of two or more
    adjacent vehicle locations (e.g. an airplane cabin -> interior ->
    aisle, all three classified as vehicle scenes and removed together)
    can't be bridged pairwise: redirecting each removed location to its
    own immediate pre-removal neighbor leaves survivors pointing at each
    other's now-deleted INTERMEDIATE neighbor instead of the true
    surviving endpoint on the far side of the whole chain. Returns None
    on a malformed/cyclic chain (should not happen in practice, given
    _neighbors_of already required exactly two neighbors per removed
    location) -- the caller must treat that as "don't touch this
    connection" rather than write a broken id into it.
    """
    current, prev = removed_id, came_from_id
    visited: set[str] = set()
    while current in remove_ids:
        if current in visited:
            return None
        visited.add(current)
        pair = neighbor_pairs.get(current)
        if not pair:
            return None
        n1, n2 = pair
        nxt = n2 if n1 == prev else n1
        prev, current = current, nxt
    return current


def _removed_chain_names(
    removed_id: str, came_from_id: str,
    remove_ids: set[str], neighbor_pairs: dict[str, tuple[str, str]],
    entry_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    """Same walk _resolve_final_neighbor performs, but collects the display
    name of every removed location passed through along the way instead of
    just the final surviving endpoint. Used to build a short transit note
    for the connection that replaces the whole chain -- see
    _build_transit_note. Returns [] on the same malformed/cyclic case
    _resolve_final_neighbor treats as "don't touch this connection"."""
    current, prev = removed_id, came_from_id
    visited: set[str] = set()
    names: list[str] = []
    while current in remove_ids:
        if current in visited:
            return []
        visited.add(current)
        names.append(entry_by_id.get(current, {}).get("name", current))
        pair = neighbor_pairs.get(current)
        if not pair:
            return []
        n1, n2 = pair
        nxt = n2 if n1 == prev else n1
        prev, current = current, nxt
    return names


def _build_transit_note(chain_names: list[str]) -> str:
    """A short, deterministic (no LLM) line for the location panel to show
    the moment a player uses a connection that used to be a chain of one or
    more real locations -- eliminated vehicle scenes or pruned sparse rooms
    -- so the collapse stays honest about ground actually covered instead
    of silently teleporting the player with nothing marking that real
    (sometimes substantial) travel happened."""
    if len(chain_names) == 1:
        joined = chain_names[0]
    elif len(chain_names) == 2:
        joined = f"{chain_names[0]} and {chain_names[1]}"
    else:
        joined = ", ".join(chain_names[:-1]) + f", and {chain_names[-1]}"
    return f"Time passes as you make your way through {joined} -- nothing else of note happens along the way."


def _collapse_locations(data: dict[str, Any], to_remove: list[dict[str, Any]]) -> None:
    """Shared graph-surgery core for both vehicle-scene collapse and
    sparse-location pruning. Mutates `data` in place: removes every
    location in `to_remove` (each entry needs "id"/"name"/"side_a"/
    "side_b"), bridging the two REAL locations on either side directly
    together -- resolved through any run of adjacent removed locations in
    the same batch, not just the immediate pre-removal neighbor (see
    _resolve_final_neighbor) -- deletes each removed location's NPCs, and
    redirects any quest stage or notable quote anchored there onto the
    destination side instead (dropping any encounter requirement on a
    redirected quest stage, since the encounter it pointed at no longer
    exists). Also records a `transit_notes: {dest_id: note}` entry on each
    surviving location whose connection got bridged through the removed
    chain (see _build_transit_note) -- app/world/world_engine.py's
    move_character surfaces the note for the specific destination actually
    used, so eliminating/pruning locations doesn't leave real travel
    completely unacknowledged. No-op if `to_remove` is empty."""
    remove_ids = {entry["id"] for entry in to_remove}
    if not remove_ids:
        return

    neighbor_pairs = {entry["id"]: (entry["side_a"], entry["side_b"]) for entry in to_remove}
    entry_by_id = {entry["id"]: entry for entry in to_remove}
    locations = data.get("locations") or []
    for loc in locations:
        loc_id = loc.get("id")
        if loc_id in remove_ids:
            continue  # about to be deleted outright; its own connections don't matter
        connections = loc.get("connections") or {}
        for direction, target in list(connections.items()):
            if target in remove_ids:
                resolved = _resolve_final_neighbor(target, loc_id, remove_ids, neighbor_pairs)
                if resolved is not None:
                    connections[direction] = resolved
                    chain_names = _removed_chain_names(
                        target, loc_id, remove_ids, neighbor_pairs, entry_by_id
                    )
                    if chain_names:
                        loc.setdefault("transit_notes", {})[resolved] = (
                            _build_transit_note(chain_names)
                        )

    data["locations"] = [l for l in locations if l.get("id") not in remove_ids]
    data["npcs"] = [n for n in data.get("npcs", []) if n.get("location") not in remove_ids]

    for quest in data.get("quests", []):
        for stage in quest.get("stages", []) if isinstance(quest.get("stages"), list) else []:
            if not isinstance(stage, dict):
                continue
            advance_when = stage.get("advance_when") or {}
            target_loc = advance_when.get("location")
            if target_loc in remove_ids:
                bridge = next(e for e in to_remove if e["id"] == target_loc)
                # Resolve to the "destination" (side_b) direction, through
                # any chain, same as the connection-bridging above -- a
                # bare side_b lookup would write a removed id straight
                # into the trigger for a multi-location chain.
                resolved = _resolve_final_neighbor(
                    target_loc, bridge["side_a"], remove_ids, neighbor_pairs,
                )
                if resolved is not None:
                    advance_when["location"] = resolved
                    advance_when.pop("encounter", None)

    for quote in data.get("quotes", []) or []:
        if not isinstance(quote, dict):
            continue
        target_loc = quote.get("location")
        if target_loc in remove_ids:
            bridge = next(e for e in to_remove if e["id"] == target_loc)
            resolved = _resolve_final_neighbor(target_loc, bridge["side_a"], remove_ids, neighbor_pairs)
            if resolved is not None:
                quote["location"] = resolved


async def _collapse_vehicle_scenes(
    data: dict[str, Any], decisions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Mutates `data` in place: removes each vehicle location that's safe
    to collapse (auto_collapse, or needs_decision with decisions[id] ==
    "remove") via _collapse_locations.

    A needs_decision location missing from `decisions` (or decisions=None
    entirely) defaults to "keep" -- never destroys content the caller
    hasn't explicitly agreed to lose. Returns the same shape
    _plan_vehicle_collapse does, plus a "kept" list for anything left in
    place by an explicit or defaulted "keep".
    """
    decisions = decisions or {}
    plan = await _plan_vehicle_collapse(data)

    to_remove: list[dict[str, Any]] = list(plan["auto_collapse"])
    plan["kept"] = []
    for entry in plan["needs_decision"]:
        if decisions.get(entry["id"]) == "remove":
            to_remove.append(entry)
        else:
            plan["kept"].append(entry)

    _collapse_locations(data, to_remove)
    return plan


# ---------------------------------------------------------------------------
# Sparse-location pruning -- "walk through, nothing happens, keep walking"
# rooms (no NPC, no encounter, no searchable secrets/features/inventory, no
# notable quote, no quest reference, not a chapter start) collapsed the same
# way a vehicle scene is: bridging the two real locations on either side
# directly together. Fully deterministic, unlike vehicle-scene detection --
# "has interaction content" is a fact about the authored data, not a
# judgment call about what a name means, so no LLM classification step is
# needed here at all.
# ---------------------------------------------------------------------------

async def _plan_sparse_location_prune(data: dict[str, Any]) -> dict[str, Any]:
    """Classify + categorize every location in `data`, mutating nothing --
    shared by analyze_sparse_locations (a read-only preview) and
    _prune_sparse_locations (which actually applies it). Returns
    {"auto_collapse": [...], "skipped": [...]}, each entry a dict with at
    least "id"/"name"; auto_collapse entries also carry "side_a"/"side_b"
    (the two locations to bridge together) and the content summary.
    "skipped" entries carry a "reason" (starting_location, junction, or
    dead_end) -- a location with any real content isn't a candidate at
    all (it's simply not "sparse"), so unlike vehicle-scene collapse
    there is no needs_decision bucket: every candidate here has, by
    definition, nothing to lose."""
    locations = data.get("locations") or []
    starting_location = data.get("starting_location")

    plan: dict[str, list[dict[str, Any]]] = {"auto_collapse": [], "skipped": []}
    for loc in locations:
        loc_id = loc.get("id")
        if not loc_id:
            continue
        name = loc.get("name", loc_id)
        summary = _location_content_summary(loc_id, data)
        if summary["has_content"]:
            continue  # has real value -- not a pruning candidate at all

        if loc_id == starting_location:
            plan["skipped"].append({"id": loc_id, "name": name, "reason": "starting_location"})
            continue

        neighbors = _neighbors_of(loc_id, locations)
        if len(neighbors) != 2:
            # A dead end would just vanish (leaving a connection pointing
            # nowhere) and a junction has 3+ branches meeting there --
            # both left for the player to review manually rather than
            # guessing at a rewire, same conservative stance as vehicle-
            # scene collapse's own skip rules.
            reason = "junction" if len(neighbors) > 2 else "dead_end"
            plan["skipped"].append({"id": loc_id, "name": name, "reason": reason})
            continue
        side_a, side_b = sorted(neighbors)
        plan["auto_collapse"].append({"id": loc_id, "name": name, "side_a": side_a, "side_b": side_b, **summary})

    return plan


async def analyze_sparse_locations(yaml_path: str | Path) -> dict[str, Any]:
    """Read-only preview of what "prune sparse locations" would do to this
    template, without touching the DB or the template file on disk --
    app/api/campaigns.py's analyze-sparse-locations endpoint uses this so
    the player can see exactly what would be trimmed before loading."""
    data = _load_yaml(Path(yaml_path))
    return await _plan_sparse_location_prune(data)


async def _prune_sparse_locations(data: dict[str, Any]) -> dict[str, Any]:
    """Mutates `data` in place: removes every location _plan_sparse_location_prune
    judged safe to auto-collapse, via the same _collapse_locations core
    vehicle-scene collapse uses. Returns the plan (auto_collapse/skipped)."""
    plan = await _plan_sparse_location_prune(data)
    _collapse_locations(data, plan["auto_collapse"])
    return plan


async def load_campaign_from_yaml(
    yaml_path: str | Path,
    overwrite_name: str | None = None,
    input_language: str = "en",
    output_language: str = "en",
    debug_translation: bool = False,
    force_new: bool = False,
    narrator_check_ins: bool = False,
    add_trading_post: bool = False,
    eliminate_vehicle_scenes: bool = False,
    vehicle_decisions: dict[str, str] | None = None,
    prune_sparse_locations: bool = False,
    improvisation: bool = True,
    improvisation_level: int | None = None,
) -> Campaign:
    """Load a campaign YAML file into the database and return the Campaign object.

    input_language/output_language/debug_translation are a per-INSTANCE
    creation-time choice by whoever is starting this campaign (see
    app/api/campaigns.py's load_template), not part of the template's own
    YAML content -- unlike everything else in campaign_settings below,
    they never come from `data`. Written once into settings.language and
    never updated afterward; see app/world/language_settings.py for the
    read side and the immutability rationale.

    force_new=True skips the (name, template_name) reuse lookup below and
    always inserts a fresh campaign row, even if one already exists for
    this template -- for when the caller has already confirmed with the
    player that they want a brand-new playthrough rather than resuming
    the in-progress one (see find_existing_campaign_for_template).

    add_trading_post defaults to False here (unlike the real player-facing
    template-load endpoint, app/api/campaigns.py's load_template, which
    always passes True) so every other caller of this function -- almost
    entirely the test suite, which calls it directly and asserts exact
    location/NPC counts and specific starting_location values -- keeps
    getting a campaign with exactly what its own YAML defines, not a
    universal trading post it never asked about. See
    _inject_trading_post's own docstring.

    eliminate_vehicle_scenes (with vehicle_decisions) collapses "walk out,
    get in the car, arrive at the warehouse" into a single direct
    connection -- see _collapse_vehicle_scenes for exactly what counts as
    safe to collapse automatically vs. requires an explicit "remove"
    decision, and app/api/campaigns.py's analyze-vehicles endpoint for how
    the player reviews those before this runs.

    prune_sparse_locations collapses every "walk through, nothing
    happens" location the same way -- no NPC, no encounter, no
    secrets/features/inventory, no notable quote, no quest reference, not
    a chapter start -- fully deterministic (see _plan_sparse_location_prune),
    so unlike vehicle scenes there's no per-location decision to make: a
    location either has real content (kept, always) or it doesn't (auto-
    collapsed). Runs after vehicle-scene collapse, on whatever the map
    looks like at that point, so a location that only became a clean
    pass-through once its vehicle-scene neighbor was removed is still
    caught. Mutates the in-memory `data` dict only, before anything is
    written to the DB -- the template's own campaign.yaml on disk is
    never touched."""
    data = _load_yaml(Path(yaml_path))
    if eliminate_vehicle_scenes:
        await _collapse_vehicle_scenes(data, vehicle_decisions)
    if prune_sparse_locations:
        await _prune_sparse_locations(data)

    name           = overwrite_name or data.get("name", "Unnamed Campaign")
    description    = data.get("description", "")
    setting        = data.get("setting", "Forgotten Realms")
    tone           = data.get("tone", "serious")
    schema_version = int(data.get("schema_version", 1))
    # Story-mode-only (PHASES.md Phase 12.2/12.4): the story's detected
    # protagonist, if the importer found one clear central character.
    # Empty for module-mode campaigns and ensemble/multi-POV stories.
    protagonist_name = (data.get("protagonist_name") or "").strip()
    # Optional list of item dicts (same shape as a location's `inventory:`
    # entries) granted only to whoever ends up playing as the protagonist
    # (PHASES.md Phase 30) -- e.g. signature gear a book/show portrays them
    # as already owning, which a fresh level-1 "new arrival" character has
    # no business starting with.
    protagonist_starting_equipment = data.get("protagonist_starting_equipment") or []
    # Optional {str_score, dex_score, con_score, int_score, wis_score,
    # cha_score} suggestion (tools/import_adventure.py's
    # generate_protagonist_attributes) reflecting how competent/experienced
    # the source material depicts the protagonist -- surfaced the same way
    # as suggested_level (GET /{campaign_id}/protagonist-suggestion) for
    # the character-creation form to pre-fill instead of the standard array.
    protagonist_suggested_attributes = data.get("protagonist_suggested_attributes") or {}
    # Story-mode-only list of {archetype, name, description} dicts
    # (tools/import_adventure.py's generate_story_character_classes) --
    # book-specific display names for this genre's mechanical class
    # archetypes, layered on top of app/core/genre_catalog.py's generic
    # per-genre names. Surfaced by GET /{campaign_id}/character-options
    # (app/api/campaigns.py) for the character-creation form; `archetype`
    # is still what character_class mechanics (is_caster, HIT_DICE) key
    # off, never the display `name` here.
    character_classes = data.get("character_classes") or []
    # Optional: which of the classes above the protagonist is (an archetype or its display name). The character-creation
    # form and "Play as <protagonist>" start on it; the player can still pick another.
    protagonist_class = str(data.get("protagonist_class") or "").strip()

    # Optional explicit loot/flavor genre ("fantasy" | "sci-fi" | "horror"
    # | "modern"). The schema field has always existed
    # (app/models/campaign.py) but the loader never read it -- genre was
    # only ever guessed by app/agents/genre_classifier.py at load time and
    # cached in settings. A hand-authored campaign (or an importer that
    # already knows) can now state it directly; _resolve_campaign_genre
    # picks it up from the pre-seeded settings key and skips the LLM call,
    # so the genre no longer depends on a flaky local classification. An
    # unrecognised value is ignored and the classifier runs as before.
    from app.agents.genre_classifier import VALID_GENRES as _VALID_GENRES
    explicit_genre = str(data.get("genre") or "").strip().lower()
    if explicit_genre and explicit_genre not in _VALID_GENRES:
        explicit_genre = ""

    # Template folder identity (e.g. "example_campaign"). Different template
    # folders can share the same `name:` field in their YAML (as
    # example_campaign and example_campaign both do) — dedup on name alone would
    # silently reuse one template's campaign row, and its leftover location
    # mutations, for a completely different template. Matching on
    # (name, template_name) keeps repeat loads of the SAME template
    # continuous while keeping different templates isolated.
    template_name = Path(yaml_path).parent.name

    lock = _template_load_lock(template_name)
    await lock.acquire()
    try:
        async with get_db() as db:
            # Reuse an existing campaign only if it was loaded from this same
            # template folder before (tracked in settings.template_name) --
            # unless the caller has already confirmed with the player that they
            # want a brand-new playthrough (see find_existing_campaign_for_template).
            campaign_id = None
            if not force_new:
                async with db.execute(
                    "SELECT id, settings FROM campaigns WHERE name = ?", (name.strip(),)
                ) as cur:
                    candidates = await cur.fetchall()

                for row in candidates:
                    try:
                        row_settings = json.loads(row["settings"] or "{}")
                    except json.JSONDecodeError:
                        row_settings = {}
                    if row_settings.get("template_name") == template_name:
                        campaign_id = row["id"]
                        break

            if campaign_id:
                logger.info("Reusing existing campaign '%s' (id=%d, template=%s)",
                            name, campaign_id, template_name)
                if explicit_genre:      # the yaml is the authority: a saved game follows a genre corrected there
                    await db.execute("UPDATE campaigns SET settings = json_set(COALESCE(settings, '{}'), '$.genre', ?) "
                                     "WHERE id = ?", (explicit_genre, campaign_id))
                    await db.commit()
            else:
                campaign_settings = {"schema_version": schema_version, "template_name": template_name}
                if explicit_genre:
                    campaign_settings["genre"] = explicit_genre
                if protagonist_name:
                    campaign_settings["protagonist_name"] = protagonist_name
                if protagonist_starting_equipment:
                    campaign_settings["protagonist_starting_equipment"] = protagonist_starting_equipment
                if protagonist_suggested_attributes:
                    campaign_settings["protagonist_suggested_attributes"] = protagonist_suggested_attributes
                if character_classes:
                    campaign_settings["character_classes"] = character_classes
                if protagonist_class:
                    campaign_settings["protagonist_class"] = protagonist_class
                if data.get("protagonist_fallback_gear") is False:
                    campaign_settings["protagonist_fallback_gear"] = False
                # Story-mode-only (see app/world/chapters.py): ordered chapter
                # titles, reading order. Presence/description gating below only
                # does anything for a campaign that sets this -- absent (the
                # default for every existing template/campaign), chapter
                # gating is a complete no-op everywhere it's checked.
                chapters = data.get("chapters") or []
                if chapters:
                    campaign_settings["chapters"] = chapters
                # Voice-only speakers (a radio caller, a ship's computer): they speak in the narration but are no NPC.
                _voices = normalize_voices(data.get("voices"))
                if _voices:
                    campaign_settings["voices"] = _voices
                # {chapter_title: location_id} -- the earliest-chain-position
                # location tagged with each chapter, derived at import time by
                # tools/import_adventure.py's scaffold_story_progression. Lets
                # a chapter transition relocate the character to that
                # chapter's own opening scene (app/world/story_progress.py's
                # advance_story) instead of just unlocking the next area --
                # a book's chapter break is often a scene jump, not the next
                # stop down the corridor. Absent for any chapter with no
                # tagged location, and for every campaign before this existed.
                chapter_starts = data.get("chapter_starting_locations") or {}
                if chapter_starts:
                    campaign_settings["chapter_starting_locations"] = chapter_starts
                if data.get("chapter_respawn_locations"):
                    campaign_settings["chapter_respawn_locations"] = data["chapter_respawn_locations"]
                # {chapter_title: "what happened since the last chapter"} --
                # hand-authored, grounded in the source (never invented: a
                # jump-cut the book itself doesn't bridge -- e.g. a
                # different POV chapter the player-character wasn't part
                # of -- gets a note about the STRUCTURAL fact only, not
                # fabricated plot). Shown in the chapter-transition modal
                # alongside "You find yourself at X" so a scene jump reads
                # as a jump, not a non-sequitur. Absent chapters fall back
                # to a deterministic generic line (app/world/chapters.py's
                # chapter_transition_note) -- never LLM-generated at
                # runtime, for the same invention-risk reason as everything
                # else authored here.
                # Top-level `glossary:` -- [{terms: [...], means: "..."}] kid-friendly meanings of story words (titles,
                # kinds of gods, why birds talk ...). The narrator hands the matching ones to a player who asks about
                # them (app/agents/player_support.py's glossary_notes), instead of guessing.
                # Top-level `open_chapter_exits: true` -- rooms of chapters already reached stay walkable in both directions
                # (a book whose journey simply walks on from one chapter into the next). Later chapters stay locked.
                if data.get("open_chapter_exits"):
                    campaign_settings["open_chapter_exits"] = True
                # Top-level `remote_callers:` -- people who are only ever a voice or a face on a screen (app/core/stage_checks.py).
                if data.get("remote_callers"):
                    campaign_settings["remote_callers"] = list(data["remote_callers"])
                glossary = data.get("glossary") or []
                if glossary:
                    campaign_settings["glossary"] = glossary
                # Top-level `powers:` -- the character's suit of abilities, its resources, its life support and the
                # hidden Attunement gauge that unlocks it (app/world/powers.py, POWERS_SYSTEM_PLAN.md).
                powers_block = data.get("powers") or {}
                if isinstance(powers_block, dict) and powers_block:
                    campaign_settings["powers"] = powers_block
                chapter_transitions = data.get("chapter_transitions") or {}
                if chapter_transitions:
                    campaign_settings["chapter_transitions"] = chapter_transitions
                # Top-level `bestiary:` -- campaign-specific creature stat
                # blocks (a converted old-edition monster, a unique boss)
                # that OVERLAY data/bestiary.yaml for this campaign only, so
                # a distributed campaign.yaml carries everything its
                # encounters need. Same shape as a data/bestiary.yaml entry.
                # See app/world/bestiary.py's merge_extra_bestiary /
                # app/db/repositories/campaign.py's get_campaign_bestiary.
                campaign_bestiary = data.get("bestiary") or {}
                if campaign_bestiary:
                    campaign_settings["bestiary"] = campaign_bestiary
                # Story-mode-only front matter (see story_chunk_extract.txt's
                # BOOK_INFO block) -- real-world book title/author/foreword for
                # the player-facing title/info page, never game content. Both
                # optional; absent for every campaign before this existed and
                # any import that didn't find a foreword (most books don't have
                # one at all).
                author = (data.get("author") or "").strip()
                foreword = (data.get("foreword") or "").strip()
                if author:
                    campaign_settings["author"] = author
                if foreword:
                    campaign_settings["foreword"] = foreword
                # See app/world/language_settings.py -- only written when the
                # creator actually chose something other than the all-English
                # default, matching every other optional key in this block.
                # get_campaign_language() already defaults identically when
                # this key is absent, so a plain English campaign's settings
                # blob stays exactly as lean as it was before this existed.
                if narrator_check_ins:
                    campaign_settings["narrator"] = {"check_ins": True}      # see app/world/narrator_settings.py
                if input_language != "en" or output_language != "en" or debug_translation:
                    campaign_settings["language"] = {
                        "input": input_language,
                        "output": output_language,
                        "debug_translation": debug_translation,
                    }
                # Marks this campaign as eligible for the universal trading
                # post (_inject_trading_post), written only here at genuine
                # first creation -- never retroactively for a campaign that
                # already existed when this feature shipped, so an old
                # campaign's restart doesn't suddenly grow a new starting
                # area. Gated on the caller opting in (add_trading_post) --
                # see this function's own docstring for why the default is
                # False here even though the real player-facing entry point
                # always passes True.
                # Top-level `trading_post: false` -- this story opens in its own first scene, with no shop
                # area before it (and so no shop as a wake-up place after a defeat).
                if add_trading_post and data.get("trading_post") is not False:
                    campaign_settings["has_trading_post"] = True
                # the improvisation slider (app/world/improvisation.py): a stop 0-4, or the older on/off
                if improvisation_level is not None:
                    from app.world.improvisation import clamp_level
                    campaign_settings["improvisation_level"] = clamp_level(improvisation_level)
                    if clamp_level(improvisation_level) == 0:
                        campaign_settings["improvisation"] = False
                elif not improvisation:
                    campaign_settings["improvisation"] = False      # see app/world/improvisation.py
                async with db.execute(
                    """INSERT INTO campaigns (name, description, setting, tone, is_active, settings)
                       VALUES (?, ?, ?, ?, 0, ?)""",
                    (name.strip(), description.strip(), setting, tone,
                     json.dumps(campaign_settings)),
                ) as cur:
                    campaign_id = cur.lastrowid
                await db.commit()

            await _populate_campaign_content(db, campaign_id, data)

            # Return fully loaded campaign
            async with db.execute(
                "SELECT * FROM campaigns WHERE id = ?", (campaign_id,)
            ) as cur:
                row = await cur.fetchone()
    finally:
        lock.release()

    logger.info("Loaded campaign '%s' (id=%d) from %s", name, campaign_id, yaml_path)
    return Campaign(
        id=campaign_id,
        name=row["name"],
        description=row["description"],
        setting=row["setting"],
        tone=row["tone"],
        is_active=bool(row["is_active"]),
        created_at=row["created_at"],
    )


async def _resolve_campaign_genre(db, campaign_id: int, data: dict[str, Any]) -> str:
    """Return this campaign's loot genre ("fantasy"/"sci-fi"/"horror"),
    classifying it once via app/agents/genre_classifier.py and caching the
    result in campaigns.settings so a restart_campaign reuses the same
    answer instead of re-asking the LLM every time -- matching
    generate_campaign_loot's own "seeded on campaign_id, reproducible"
    guarantee: the loot layout shouldn't depend on a fresh classification
    landing on a different genre between an initial load and a restart.
    """
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    settings = json.loads(row["settings"] or "{}") if row else {}

    cached = settings.get("genre")
    if cached:
        return cached

    from app.agents.genre_classifier import classify_campaign_genre
    genre = await classify_campaign_genre(data)

    settings["genre"] = genre
    await db.execute(
        "UPDATE campaigns SET settings = ? WHERE id = ?",
        (json.dumps(settings), campaign_id),
    )
    await db.commit()
    return genre


async def _populate_campaign_content(db, campaign_id: int, data: dict[str, Any]) -> None:
    """Insert everything a YAML template defines (locations, NPCs, quests,
    world lore, reactions, timeline, game clock) under an existing campaign
    row. Shared by the initial import and by restart_campaign, which
    re-runs this against a wiped campaign to reset it back to this same
    starting state."""
    # Genre drives both procedural loot stocking below and the trading
    # post's shop stock (_inject_trading_post) -- resolved once here
    # regardless of auto_loot, since the trading post is a structural
    # feature independent of whether this template wants scattered loot.
    # Cheap to call unconditionally: _resolve_campaign_genre caches its
    # result in campaign settings after the first real classification.
    genre = await _resolve_campaign_genre(db, campaign_id, data)

    # Procedural loot stocking: scatter coins/gems/gear/magic items across
    # locations (visible and hidden-behind-a-search-check, rarer items
    # harder to find) the first time a campaign is created from this
    # template. Seeded on campaign_id so restart_campaign -- which wipes
    # and re-runs this same function -- reproduces the identical layout
    # rather than rerolling it. `auto_loot: false` in the YAML opts a
    # hand-curated template out entirely.
    if data.get("auto_loot", True) is not False:
        from app.core.loot import generate_campaign_loot
        generate_campaign_loot(
            data.get("locations", []), data.get("npcs", []), seed=campaign_id, genre=genre
        )

    # Locations
    _campaign_bestiary = data.get("bestiary") or {}
    for loc in data.get("locations", []):
        if data.get("refusals"):      # campaign-wide ones apply in every room
            loc = {**loc, "refusals": [*(loc.get("refusals") or []), *data["refusals"]]}
        await _insert_location(db, campaign_id, loc, _campaign_bestiary)

    # Store starting_location in world_state so character creation can use it
    starting_loc = data.get("starting_location") or (
        data["locations"][0]["id"] if data.get("locations") else None
    )
    if starting_loc:
        await db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, 'starting_location', ?)
               ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
            (campaign_id, starting_loc),
        )

    # NPCs
    # A `fate: deceased` NPC (story-mode-only, see story_chunk_extract.txt)
    # is only meant to start alive if their death is an `npc_participant`
    # encounter somewhere -- i.e. one the *player* can actually fight out
    # and change the result of. Any other `fate: deceased` NPC (a death by
    # narrative causation with no encounter behind it at all, e.g. Ulorric
    # Magnuszewski dying off-screen "the same night" -- PHASES.md Phase 60)
    # has no in-game mechanism to ever un-happen, so it stays a fact about
    # this campaign's state from the start, same as before Phase 62 added
    # the `fate` field at all.
    fightable_death_npcs = {
        enc["npc_participant"]
        for loc in data.get("locations", [])
        for enc in loc.get("encounters", [])
        if enc.get("npc_participant")
    }
    for npc in data.get("npcs", []):
        await _insert_npc(db, campaign_id, npc, fightable_death_npcs)

    # Apply any chapter-0 location_by_chapter placements right now.
    # sync_npc_locations_for_chapter normally only runs when the chapter
    # high-water mark ADVANCES -- but a campaign starts already in its
    # first chapter, which never counts as an advance, so an NPC whose
    # location_by_chapter puts them somewhere specific for that opening
    # chapter (e.g. a modern-thriller campaign's Hayes/Dana in the Madrid briefing
    # room) would otherwise sit at their base `location` until chapter 2,
    # stranding any turn-1 quest stage that needs to talk to them.
    _chapters = data.get("chapters") or []
    if _chapters:
        from app.world.chapters import sync_npc_locations_for_chapter
        await sync_npc_locations_for_chapter(db, campaign_id, _chapters, 0)

    # Universal starting-area shop -- only for campaigns created after this
    # feature shipped (has_trading_post, set once at genuine first-creation
    # time by load_campaign_from_yaml, never retroactively). Runs on every
    # _populate_campaign_content call for such a campaign, including a
    # later restart_campaign, which wipes and re-runs this whole function --
    # the deterministic seed inside _inject_trading_post reproduces the
    # identical trading post rather than rerolling it, same guarantee
    # generate_campaign_loot already gives the rest of the campaign's loot.
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        campaign_row_for_shop = await cur.fetchone()
    if campaign_row_for_shop and json.loads(campaign_row_for_shop["settings"] or "{}").get("has_trading_post"):
        await _inject_trading_post(db, campaign_id, genre, starting_loc)

    # Quests
    for quest in data.get("quests", []):
        await _insert_quest(db, campaign_id, quest)

    # World lore → memories
    for lore in data.get("world_lore", []):
        await _insert_lore(db, campaign_id, lore)

    # Reactions (schema v2) → world_state
    reactions = data.get("reactions", [])
    if reactions:
        await db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, 'reactions', ?)
               ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
            (campaign_id, json.dumps(_normalize_reactions(reactions))),
        )

    # Wandering encounters (app/world/wandering.py) → world_state. Stored as
    # one authored-definitions blob exactly like `reactions` above; live
    # positions are kept separately under the "wanderers" key so a campaign
    # restart resets where each roamer is standing without touching what the
    # module actually defined. Only entries naming a real territory are kept
    # -- a roamer with no `roams` list can never move or be met, and silently
    # carrying it would make an augaromong mistake look like an engine bug.
    wandering = [
        w for w in (data.get("wandering_encounters") or [])
        if isinstance(w, dict) and w.get("id") and (w.get("roams") or [])
    ]
    if wandering:
        await db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, 'wandering_encounters', ?)
               ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
            (campaign_id, json.dumps(wandering)),
        )

    # Flags the player can earn, which conditional timeline events test (app/world/conditions.py)
    if isinstance(data.get("story_flags"), dict):
        flags = {k: v for k, v in data["story_flags"].items()
                 if isinstance(v, dict) and v.get("about") and v.get("means")}
        await db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, 'story_flags', ?)
               ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
            (campaign_id, json.dumps(flags)),
        )

    # Timeline (schema v2) → world_state; clock starts at day 1, 08:00
    timeline = data.get("timeline", [])
    if timeline:
        await db.execute(
            """INSERT INTO world_state (campaign_id, key, value)
               VALUES (?, 'timeline', ?)
               ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
            (campaign_id, json.dumps(_normalize_timeline(timeline))),
        )
    await db.execute(
        """INSERT INTO world_state (campaign_id, key, value)
           VALUES (?, 'game_clock', ?)
           ON CONFLICT(campaign_id, key) DO NOTHING""",
        (campaign_id, json.dumps({"day": 1, "minute": 480})),
    )

    await db.commit()


#: Namespaced (leading underscore) so it can never collide with an
#: authored template's own location_id slugs.
_TRADING_POST_LOCATION_ID = "_trading_post"

#: Per-genre location/shopkeeper flavor for the universal trading post
#: (app/core/loot.py's LOOT_TEMPLATES_BY_GENRE already varies the STOCK by
#: genre -- this varies the surrounding scene text and shopkeeper identity
#: to match, so a modern-day campaign doesn't get a fantasy trader hawking
#: swords from a "dusty crossroads"). Keyed by the same genre strings
#: app/agents/genre_classifier.py's VALID_GENRES produces. "fantasy"
#: reproduces this feature's original text/name exactly, so no existing
#: campaign's trading post changes. `shopkeeper_class` is deliberately NOT
#: varied here -- "Merchant" reads fine regardless of genre, unlike the
#: scene/name, which read as an obvious mismatch if left fantasy-flavored.
_TRADING_POST_FLAVOR: dict[str, dict[str, str]] = {
    "fantasy": {
        "location_name": "The Trading Post",
        "scene": (
            "A dusty crossroads trading post, the first stop for travelers "
            "passing through."
        ),
        "sign_intro": (
            "A large weathered sign stands at the center of the square. "
            "Painted across the top in bold letters:"
        ),
        "closing": (
            "Stalls of goods line the square, tended by a lone trader who "
            "buys and sells to anyone with coin. A well-worn path leads "
            "onward from here."
        ),
        "shopkeeper_name": "Yennik the Trader",
        "shopkeeper_history": "A well-traveled trader who sets up shop wherever the roads cross. He has seen every kind of customer there is.",
    },
    "historical": {
        "location_name": "The Chandlery",
        "scene": (
            "A low-beamed chandler's shop that smells of tar, rope and candle wax, the first stop for anyone "
            "setting out."
        ),
        "sign_intro": "A painted board hangs over the counter, lettered by hand:",
        "closing": (
            "Coils of line, casks and plain working gear crowd the floor, tended by a shopkeeper who sells to "
            "anyone with honest coin. The door leads on from here."
        ),
        "shopkeeper_name": "Martha the Chandler",
        "shopkeeper_history": "She has fitted out sailors, soldiers and travellers for twenty years, and gives no credit.",
    },
    "childrens": {
        "location_name": "The Corner Shop",
        "scene": "A bright little shop with a bell over the door, the first stop before any adventure.",
        "sign_intro": "A card in the window says, in big careful letters:",
        "closing": (
            "Jars, baskets and useful odds and ends fill the shelves, looked after by a kindly shopkeeper. "
            "The door leads on from here."
        ),
        "shopkeeper_name": "Mrs. Bramble",
        "shopkeeper_history": "She runs the corner shop, knows everybody, and always has just the thing.",
    },
    "sci-fi": {
        "location_name": "The Salvage Dock",
        "scene": (
            "A cramped salvage dock wedged between docking clamps, the "
            "first stop for anyone new to the station."
        ),
        "sign_intro": (
            "A flickering data-plaque is bolted beside the airlock, its "
            "scrolling text reading:"
        ),
        "closing": (
            "Crates of salvaged gear are stacked along the walls, minded "
            "by a broker who trades in anything that still works. A "
            "service corridor leads onward from here."
        ),
        "shopkeeper_name": "Vex the Broker",
        "shopkeeper_history": "A station-hopping broker who sets up shop wherever the traffic is heaviest. He trades with anyone who has the coin.",
    },
    "horror": {
        "location_name": "The Pawnshop",
        "scene": (
            "A cramped, dust-caked pawnshop that's outlasted everything "
            "around it, the first stop for anyone still willing to come "
            "this way."
        ),
        "sign_intro": (
            "A yellowed index card is taped inside the window, "
            "hand-lettered:"
        ),
        "closing": (
            "Shelves of secondhand and scavenged goods crowd the aisles, "
            "watched over by a proprietor who doesn't ask questions. A "
            "door at the back leads onward from here."
        ),
        "shopkeeper_name": "Mercer the Scavenger",
        "shopkeeper_history": "He has kept this shop running long after most people stopped believing it would.",
    },
    "modern": {
        "location_name": "The Back Alley",
        "scene": (
            "A narrow, unlit alley behind the block, the kind of place "
            "people only find when they already know to look for it."
        ),
        "sign_intro": (
            "A folded flyer is tucked behind a loose brick, hand-written "
            "in block letters:"
        ),
        "closing": (
            "Crates and duffel bags are stacked against the brick, minded "
            "by a dealer who moves gear for anyone with cash and no "
            "questions. A gap in the fence leads back out onto the street "
            "from here."
        ),
        "shopkeeper_name": "Ray the Fence",
        "shopkeeper_history": "He deals in things most people pretend don't exist, out of an alley most people pretend isn't there.",
    },
}


async def _inject_trading_post(
    db, campaign_id: int, genre: str, original_starting_location: str | None,
) -> None:
    """Insert a universal starting-area shop into a freshly-created
    campaign -- gives every new character a way to gear up, not just a
    story-mode protagonist (who's the only one who gets curated starting
    equipment, via protagonist_starting_equipment in app/api/characters.py).
    Called by _populate_campaign_content only when campaign settings carry
    has_trading_post (set once at genuine first-creation time by
    load_campaign_from_yaml -- see that function's own comment).

    Reuses the exact insertion helpers every other piece of campaign
    content goes through (_insert_location, _insert_npc, and their own
    inventory materialization) rather than writing new INSERT statements,
    so it gets the same dedup-on-repeat-call safety those already have.

    No-ops if there's no location to connect to at all (a template with
    zero locations has nothing for a "staging area" to stage in front of).
    """
    if not original_starting_location:
        return

    flavor = _TRADING_POST_FLAVOR.get(genre, _TRADING_POST_FLAVOR["fantasy"])

    # ---- The sign/note: reuses the exact fields GET /book-info already
    # surfaces to players (app/api/campaigns.py) -- already-vetted,
    # already-shown content, not newly generated text. How it's physically
    # framed (a weathered sign, a data-plaque, a taped index card, a
    # folded flyer) varies by genre via flavor["sign_intro"].
    async with db.execute(
        "SELECT name, description, settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        campaign_row = await cur.fetchone()
    title = campaign_row["name"] if campaign_row else "this world"
    campaign_settings = json.loads(campaign_row["settings"] or "{}") if campaign_row else {}
    author = (campaign_settings.get("author") or "").strip()
    synopsis = (campaign_settings.get("foreword") or "").strip()
    if not synopsis and campaign_row:
        synopsis = (campaign_row["description"] or "").strip()

    # Curly quotes for this wrapper, not straight ones -- title/synopsis are
    # free-authored text (a campaign's own description often has its own
    # scare-quoted word, e.g. a modern-thriller campaign's "a "simple" snatch"), and
    # wrapping that in a SECOND pair of straight quotes reads as the outer
    # quote closing right after the first inner word, with everything past
    # it looking unquoted -- confirmed real, reported as "the misplaced
    # quote." Curly quotes keep the wrapper visually distinct from
    # whatever quote style the authored text itself happens to use.
    sign = f'{flavor["sign_intro"]} “{title}”'
    sign += f", by {author}." if author else "."
    if synopsis:
        sign += f' Underneath, in smaller script: “{synopsis}”'

    description = f'{flavor["scene"]} {sign} {flavor["closing"]}'

    # ---- Location (neutral ground -- see _insert_location's no_combat)
    #
    # arrival/look prose is deliberately given the SAME text as
    # `description`, not left unset -- confirmed real, live: a book-
    # imported location always has this pair pre-written (tools/
    # import_adventure.py's generate_location_prose), but this location
    # is code-generated and had neither, so a "look around" here had
    # nothing authored to draw from and forced the live narrator to
    # freely improvise instead. That improvisation hallucinated a
    # possessed item the player didn't actually have, which the
    # narrator's own hallucination guard correctly caught and replaced
    # with a generic, unhelpful fallback line -- a real content gap this
    # closes at the source rather than a narration bug to patch downstream.
    loc = {
        "id": _TRADING_POST_LOCATION_ID,
        "name": flavor["location_name"],
        "description": description,
        "type": "room",
        "connections": {"onward": original_starting_location},
        "no_combat": True,
        "prose": {"arrival": description, "look": description},
    }
    await _insert_location(db, campaign_id, loc)

    async with db.execute(
        "SELECT id FROM locations WHERE campaign_id = ? AND location_id = ?",
        (campaign_id, _TRADING_POST_LOCATION_ID),
    ) as cur:
        trading_post_row = await cur.fetchone()
    if not trading_post_row:
        return  # Dedup hit or otherwise not actually there -- nothing more is safe to do.

    # ---- Two-way link back from the original starting location
    async with db.execute(
        "SELECT id, connections FROM locations WHERE campaign_id = ? AND location_id = ?",
        (campaign_id, original_starting_location),
    ) as cur:
        origin_row = await cur.fetchone()
    if origin_row:
        origin_connections = json.loads(origin_row["connections"] or "{}")
        if "trading post" not in origin_connections:
            origin_connections["trading post"] = _TRADING_POST_LOCATION_ID
            await db.execute(
                "UPDATE locations SET connections = ? WHERE id = ?",
                (json.dumps(origin_connections), origin_row["id"]),
            )

    # ---- Redirect starting_location to the trading post (same upsert the
    # plain write above already uses -- safe to call again).
    await db.execute(
        """INSERT INTO world_state (campaign_id, key, value)
           VALUES (?, 'starting_location', ?)
           ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value""",
        (campaign_id, _TRADING_POST_LOCATION_ID),
    )

    # ---- Shopkeeper NPC + stock, genre-appropriate (app/core/loot.py)
    from app.core.loot import sample_trading_post_stock
    for_sale, free_items = sample_trading_post_stock(genre, campaign_id)

    npc = {
        "name": flavor["shopkeeper_name"],
        "location": _TRADING_POST_LOCATION_ID,
        "race": "Human",
        "npc_class": "Merchant",
        "hp": 12,
        "max_hp": 12,
        "armor_class": 10,
        "challenge_rating": "0",
        "history": flavor["shopkeeper_history"],
        "inventory": for_sale,
    }
    await _insert_npc(db, campaign_id, npc)
    # Companions start where the player starts: a suit's AI or a dog does not wait in the next room.
    await db.execute("UPDATE npcs SET location = ? WHERE campaign_id = ? AND travels_with_player = 1",
                     (_TRADING_POST_LOCATION_ID, campaign_id))

    if free_items:
        await _insert_location_inventory(
            db, campaign_id, trading_post_row["id"], {"inventory": free_items},
        )


#: campaign.yaml-derived settings a restart re-reads (everything else in settings is identity and stays).
_RESTART_REFRESHED_SETTINGS = ("voices", "chapters", "chapter_starting_locations", "chapter_respawn_locations",
                               "chapter_transitions", "glossary", "character_classes",
                               "powers", "open_chapter_exits")


async def restart_campaign(campaign_id: int, campaigns_path: str = "campaigns") -> Campaign:
    """Reset a campaign back to the state it was in immediately after its
    YAML template was first imported.

    Wipes generated world/story content (NPCs, locations, quests, world
    lore/state, sessions, events, encounter/knowledge history) and
    re-populates it fresh from the original template file. Player
    characters are NOT deleted — recreating a character is tedious, and
    "restart" is understood here as replaying the same character through
    the story again, not losing them. Each character is instead reset to
    full HP, no conditions, alive, unclaimed, and moved back to the
    campaign's starting location.

    Only works for campaigns that were loaded from a YAML template
    (settings.template_name is set); raises ValueError otherwise, or if
    that template file can no longer be found on disk.
    """
    async with get_db() as db:
        async with db.execute(
            "SELECT * FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            raise ValueError(f"Campaign {campaign_id} not found")

        settings = json.loads(row["settings"] or "{}")
        template_name = settings.get("template_name")
        if not template_name:
            raise ValueError(
                "This campaign wasn't loaded from a YAML template, so it "
                "can't be automatically restarted."
            )

        yaml_path = get_template_path(template_name, campaigns_path)
        if not yaml_path:
            raise ValueError(
                f"Original template '{template_name}' could not be found on disk"
            )

        data = _load_yaml(yaml_path)

        # Wipe generated content. Two ordering constraints here, both because
        # foreign_keys=ON and the referencing column has no ON DELETE
        # CASCADE: `quests` before `npcs` (quests.giver_npc_id references
        # npcs(id)), and `memories` before `sessions` (memories.session_id
        # references sessions(id)). The second one wasn't caught by this
        # function's original scratch-DB test -- that test used a freshly
        # imported campaign with no gameplay yet, and imported world-lore
        # memories are always inserted with session_id=NULL (see
        # _insert_lore), so nothing exercised this path until a real,
        # played campaign -- whose memory_agent-recorded memories do carry
        # a real session_id -- was actually restarted live.
        for table in (
            "quests", "npc_encounters", "npc_knowledge", "npcs",
            "session_summaries", "combat_encounters", "events", "memories",
            "sessions", "locations", "world_state",
        ):
            await db.execute(f"DELETE FROM {table} WHERE campaign_id = ?", (campaign_id,))
        # Items on the ground or carried by NPCs reset with the world;
        # items already in a player's inventory stay with them.
        await db.execute(
            "DELETE FROM items WHERE campaign_id = ? AND owner_type IN ('npc', 'location')",
            (campaign_id,),
        )
        # Refresh the campaign-bestiary overlay from the (possibly edited)
        # template -- settings are otherwise only written at first import,
        # but a restart is exactly when someone expects campaign.yaml edits
        # to take. Other data-derived settings keys (chapters, genre, ...)
        # are deliberately create-only; the bestiary is content, not
        # identity, so it's safe to re-derive here.
        _cb = data.get("bestiary") or {}
        _changed = settings.get("bestiary") != _cb
        if _cb:
            settings["bestiary"] = _cb
        else:
            settings.pop("bestiary", None)
        # Same for the story content a campaign.yaml edit can change: the
        # chapter list, each chapter's opening room, its transition notes
        # and the glossary. Left stale, a restart teleported players to rooms
        # the edited file no longer has and showed notes for removed chapters.
        for _key in _RESTART_REFRESHED_SETTINGS:
            _val = data.get(_key) or ({} if _key in ("chapter_starting_locations", "chapter_transitions") else [])
            if settings.get(_key) != (_val or None):
                _changed = True
            if _val:
                settings[_key] = _val
            else:
                settings.pop(_key, None)
        if _changed:
            await db.execute(
                "UPDATE campaigns SET settings = ? WHERE id = ?",
                (json.dumps(settings), campaign_id),
            )
        await db.commit()

        await _populate_campaign_content(db, campaign_id, data)

        # Re-absorb any protagonist stand-in NPC a player already embodies
        # (PHASES.md Phase 12.4). _populate_campaign_content just re-inserted
        # every NPC fresh from the template, including the protagonist's own
        # placeholder row, with no memory of a player having already taken
        # that identity via NPCRepository.absorb_into_character at character
        # creation. Player characters are preserved across restart (see
        # above, and they keep protagonist_source_name), but the NPC side of
        # that link isn't -- left alone, a restarted campaign would show a
        # player's own character duplicated as a separate, un-played NPC.
        # Confirmed real: Rolf (an example novel) coexisting with an NPC
        # also named "Rolf" after a mid-game restart.
        #
        # Also sweeps every freshly-reinserted is_protagonist_alias NPC
        # (e.g. "Valish Outsider" before Alden's identity is revealed) --
        # this restart path used to only match the exact protagonist_
        # source_name, missing the pre-reveal alias entirely. Confirmed
        # real via a live restart: the alias NPC reappeared standing in
        # the same room as the player's own character right after a
        # restart, the exact bug app/api/characters.py's absorb_npc_into_
        # character was already fixed to prevent for the ordinary
        # (non-restart) absorption path -- this is the second, separate
        # code path that fix never reached.
        from app.db.repositories.character import NPCRepository

        npc_repo = NPCRepository(db)
        async with db.execute(
            "SELECT DISTINCT protagonist_source_name FROM player_characters "
            "WHERE campaign_id = ? AND protagonist_source_name IS NOT NULL",
            (campaign_id,),
        ) as cur:
            protagonist_names = [r[0] for r in await cur.fetchall()]
        for name in protagonist_names:
            async with db.execute(
                "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                (campaign_id, name),
            ) as cur:
                npc_row = await cur.fetchone()
            if npc_row:
                await npc_repo.absorb_into_character(npc_row[0])
        if protagonist_names:
            for alias in await npc_repo.list_protagonist_aliases(campaign_id):
                await npc_repo.absorb_into_character(alias.id)

        # Read back world_state.starting_location -- already correctly
        # (re)written moments ago by the _populate_campaign_content call
        # above -- rather than independently recomputing it from the raw
        # YAML. For a campaign with no trading post these are identical
        # (that write's own fallback is the same expression used here
        # before this fix), but a campaign WITH one needs this to route
        # a restarted character back through the trading post rather than
        # straight to the original starting location, bypassing it.
        async with db.execute(
            "SELECT value FROM world_state WHERE campaign_id = ? AND key = 'starting_location'",
            (campaign_id,),
        ) as cur:
            ws_row = await cur.fetchone()
        starting_loc = ws_row["value"] if ws_row else (
            data.get("starting_location") or (
                data["locations"][0]["id"] if data.get("locations") else "Starting Area"
            )
        )
        await db.execute(
            """UPDATE player_characters
               SET hp = max_hp,
                   temp_hp = 0,
                   death_saves = '{"successes":0,"failures":0}',
                   conditions = '[]',
                   current_location = ?,
                   claimed_by = NULL,
                   claimed_at = NULL
               WHERE campaign_id = ?""",
            (starting_loc, campaign_id),
        )
        await db.commit()

        async with db.execute(
            "SELECT * FROM campaigns WHERE id = ?", (campaign_id,)
        ) as cur:
            row = await cur.fetchone()

    logger.info("Restarted campaign '%s' (id=%d) from template %s",
                row["name"], campaign_id, template_name)
    return Campaign(
        id=campaign_id,
        name=row["name"],
        description=row["description"],
        setting=row["setting"],
        tone=row["tone"],
        is_active=bool(row["is_active"]),
        created_at=row["created_at"],
    )


# ---------------------------------------------------------------------------
# Entity helpers
# ---------------------------------------------------------------------------

async def _insert_location(
    db, campaign_id: int, loc: dict[str, Any],
    campaign_bestiary: dict[str, Any] | None = None,
) -> None:
    connections = loc.get("connections", {})

    # Schema v2 extensions live in the location's state JSON column.
    # encounters: [{trigger, creatures:[{ref,count,name}], behavior, once}]
    # features:   [{id, kind: trap|hazard|lock|secret, name, detect_dc, dc,
    #               ability, damage, effect, trigger}]
    # dm_notes:   DM-only text, never shown to players directly
    # chapter:    story-mode-only (see app/world/chapters.py) -- must match
    #             an entry in the campaign's `chapters:` list. Reaching this
    #             location for the first time advances the campaign's
    #             story-progress marker to (at least) this chapter.
    state: dict[str, Any] = {}
    if loc.get("encounters"):
        state["encounters"] = _normalize_encounters(loc["encounters"], campaign_bestiary)
    if loc.get("features"):
        state["features"] = loc["features"]
    if loc.get("dm_notes"):
        state["dm_notes"] = str(loc["dm_notes"]).strip()
    # A short, kid-friendly "what you could try here" the narrator may give a stuck player and the Hint button
    # shows (unlike dm_notes, which is secret). Authored on puzzle spots.
    if loc.get("nudge"):
        state["nudge"] = str(loc["nudge"]).strip()
    # Printed once, word for word, the moment the player walks in (a radio call, a sign, a sound): arrival is otherwise silent.
    if loc.get("on_arrival"):
        state["on_arrival"] = str(loc["on_arrival"]).strip()
    # What a Scan Sweep (any `reveal` power) finds in this room, given to the narrator as the result to report.
    if loc.get("scan_result"):
        state["scan_result"] = str(loc["scan_result"]).strip()
    if loc.get("refusals"):
        state["refusals"] = list(loc["refusals"])
    if loc.get("hint_more"):
        # shown from the player's 3rd Hint at the same objective: the plain answer, for when the gentler nudge didn't land
        state["hint_more"] = str(loc["hint_more"]).strip()
    if loc.get("chapter"):
        state["chapter"] = str(loc["chapter"]).strip()
    # Finer-grained sibling to `chapter`, keyed to the global quest-beat
    # `order` value instead (see app/world/chapters.py's
    # location_beat_gate_passes) -- masks this location's own
    # description/dm_notes/prose with a generic stub until the story
    # reaches roughly this point. None means "no restriction," same as
    # every location before this field existed.
    if loc.get("present_from_order") is not None:
        state["present_from_order"] = int(loc["present_from_order"])
    # Pre-written narration generated once at import time (see
    # tools/import_adventure.py's generate_location_prose) so the common
    # turns -- arriving, looking, listening, a search that finds nothing --
    # can be served from authored text instead of regenerated on every
    # visit. Measured motivation: a 166-character authored description was
    # being expanded into ~1500 characters of largely paraphrastic prose
    # on every single turn, at ~37s a turn.
    if loc.get("prose"):
        state["prose"] = _normalize_prose(loc["prose"])
    # Neutral ground -- CombatManager.start refuses to begin a fight while
    # the acting character is standing here (see _inject_trading_post,
    # the one place this is set today; nothing stops a hand-authored
    # campaign from using it too, e.g. a temple/embassy where a story
    # wants combat to be genuinely impossible, not just discouraged).
    if loc.get("no_combat"):
        state["no_combat"] = True
    # A physical obstacle guarding the way IN to this location -- a
    # portcullis, a barred gate, a stuck stone door. The move endpoint
    # refuses to cross it until the party forces it (a Strength check;
    # nat 20 always opens it), magicks it, or unlocks it with the right
    # item. See app/world/barrier.py. `name` is required; the rest is
    # optional (dc defaults to 22, ability to STR).
    if isinstance(loc.get("entry_barrier"), dict) and loc["entry_barrier"].get("name"):
        state["entry_barrier"] = loc["entry_barrier"]
    # {dest_location_id: note} -- written by _collapse_locations when
    # "eliminate vehicle scenes" or "prune sparse locations" bridged this
    # location's connection through one or more removed locations. Read by
    # WorldEngine.move_character to surface a short, deterministic
    # transition line for that specific destination.
    if loc.get("transit_notes"):
        state["transit_notes"] = loc["transit_notes"]

    async with db.execute(
        """INSERT OR IGNORE INTO locations
           (campaign_id, location_id, name, description, location_type, connections, state)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            campaign_id,
            loc["id"],
            loc.get("name", loc["id"]),
            loc.get("description", "").strip(),
            loc.get("type", "room"),
            json.dumps(connections),
            json.dumps(state),
        ),
    ) as cur:
        inserted = cur.rowcount == 1
        location_row_id = cur.lastrowid if inserted else None

    # Only materialize inventory on a genuinely fresh insert -- a repeat
    # load_campaign_from_yaml call over an already-existing campaign hits
    # the UNIQUE(campaign_id, location_id) constraint and is ignored here
    # (inserted=False), and must NOT re-insert loot on top of what's
    # already there. restart_campaign wipes locations/items first, so
    # every location is freshly inserted on restart and correctly
    # repopulates from scratch, same as NPCs below.
    if inserted and loc.get("inventory"):
        await _insert_location_inventory(db, campaign_id, location_row_id, loc)


async def _insert_location_inventory(
    db, campaign_id: int, location_row_id: int, loc: dict[str, Any]
) -> None:
    """Structured, ownable `items` rows for a location's `inventory:` YAML
    list -- ordinary, always-visible loot lying here from the start (a
    chest, a shelf of potions), the same clickable ground-item list any
    other loot appears in. Distinct from a `kind: "secret"` `features`
    entry (hidden, only revealed by a search action -- see
    app/world/search.py) and from the free-text `items:` some campaigns
    use for quest-reward prose (untouched here, same distinction
    `_insert_npc_inventory` already draws for NPCs)."""
    for item in loc.get("inventory", []) or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        await db.execute(
            """INSERT INTO items
               (campaign_id, name, description, item_type, properties,
                weight, value_cp, owner_type, owner_id, quantity,
                is_magical, attunement_required)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                campaign_id,
                item["name"],
                item.get("description", ""),
                item.get("item_type", "misc"),
                json.dumps(item.get("properties", {})),
                float(item.get("weight", 0.0)),
                int(item.get("value_cp", 0)),
                "location",
                location_row_id,
                int(item.get("quantity", 1)),
                int(bool(item.get("is_magical", False))),
                int(bool(item.get("attunement_required", False))),
            ),
        )


#: The prose slots a location may carry. Anything else in a `prose:` block is
#: dropped rather than stored, so a typo'd or hallucinated key can't quietly
#: become dead weight that never gets served. `ambient` is the one list-valued
#: slot (several interchangeable variants, picked round-robin for variety on
#: repeat turns); every other slot is a single string.
PROSE_SLOTS = ("arrival", "return", "look", "listen", "examine",
               "search_success", "search_empty")
PROSE_LIST_SLOTS = ("ambient",)


def _normalize_prose(prose: Any) -> dict[str, Any]:
    """Keep only recognised prose slots, as clean strings.

    Deliberately strict: an unrecognised key is discarded rather than
    stored. The play-time selector only ever asks for known slots, so an
    unknown one would be invisible dead weight in every future load of
    this campaign -- and silently-carried junk is exactly how the
    npc_participant and chapters bugs stayed hidden.
    """
    if not isinstance(prose, dict):
        return {}
    out: dict[str, Any] = {}
    for slot in PROSE_SLOTS:
        value = prose.get(slot)
        if isinstance(value, str) and value.strip():
            out[slot] = value.strip()
    for slot in PROSE_LIST_SLOTS:
        value = prose.get(slot)
        if isinstance(value, list):
            cleaned = [str(v).strip() for v in value if isinstance(v, str) and str(v).strip()]
            if cleaned:
                out[slot] = cleaned
    return out


#: Dialogue slots an NPC may carry. `topics` is a dict of topic-key ->
#: line; every other slot is a single string. Same strictness as
#: _normalize_prose: an unrecognised key is dropped, never stored.
DIALOGUE_SLOTS = ("greeting", "farewell", "busy", "unknown_topic")


def _normalize_dialogue(dialogue: Any) -> dict[str, Any]:
    """Keep only recognised dialogue slots, as clean strings.

    `unknown_topic` is what an NPC says when asked about something they
    have no authored line for -- it is what makes reuse safe to offer at
    all, since without it every off-script question would have to
    regenerate anyway.
    """
    if not isinstance(dialogue, dict):
        return {}
    out: dict[str, Any] = {}
    for slot in DIALOGUE_SLOTS:
        value = dialogue.get(slot)
        if isinstance(value, str) and value.strip():
            out[slot] = value.strip()
    topics = dialogue.get("topics")
    if isinstance(topics, dict):
        cleaned = {
            str(k).strip().lower(): str(v).strip()
            for k, v in topics.items()
            if str(k).strip() and isinstance(v, str) and v.strip()
        }
        if cleaned:
            out["topics"] = cleaned
    return out


def _normalize_encounters(
    encounters: list, campaign_bestiary: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Validate encounter blocks; resolve creature refs against the bestiary.

    `campaign_bestiary` is this campaign's own top-level `bestiary:` block --
    a ref that matches a campaign entry is NOT flagged "not found"."""
    from app.world.bestiary import get_monster, resolve_creature_name

    cb = campaign_bestiary or {}
    normalized = []
    for i, enc in enumerate(encounters):
        if not isinstance(enc, dict):
            continue
        creatures = []
        for spec in enc.get("creatures", []):
            if not isinstance(spec, dict):
                continue
            ref = str(spec.get("ref", "")).strip()
            if ref and not get_monster(ref, cb):
                resolved = resolve_creature_name(ref, cb)
                if resolved:
                    logger.info("Encounter creature %r resolved to bestiary ref %r", ref, resolved)
                    spec = {**spec, "name": spec.get("name") or ref.replace("_", " "), "ref": resolved}
                else:
                    logger.warning("Encounter creature %r not found in bestiary — kept as-is", ref)
            creatures.append(spec)
        entry = {
            "id":       enc.get("id", f"encounter_{i + 1}"),
            "trigger":  enc.get("trigger", "on_enter"),
            "creatures": creatures,
            "behavior": enc.get("behavior", ""),
            "once":     bool(enc.get("once", True)),
            "consumed": False,
        }
        # NOTE: this dict is rebuilt from a fixed key set, not copied
        # wholesale from `enc` -- any new per-encounter field (like
        # npc_participant below) has to be added here explicitly or it's
        # silently dropped on every campaign load/restart, not just at
        # import time. npc_participant was missing here entirely until
        # found live: an authored death-scene encounter (`npc_participant:
        # "Simon"`, no bestiary creatures) logged
        # "no resolvable creatures (... npc_participant=None)" and could
        # never fire, in every campaign that used it, on every load.
        if enc.get("npc_participant"):
            entry["npc_participant"] = enc["npc_participant"]
        # The story beat this fight belongs to; it does not start before then (WorldEngine.process_location_entry).
        if isinstance(enc.get("from_order"), int):
            entry["from_order"] = enc["from_order"]
        # 2026-08-14: same recurring bug, third occurrence -- alt_approach
        # (the Encounter Branches enrichment pass's non-combat resolution
        # data: skill/ability/dc/success/failure) was ALSO silently dropped
        # here, confirmed live: a diplomacy encounter with fully-populated
        # alt_approach in campaign.yaml loaded into the DB with none of it,
        # so app/agents/narrator.py's _encounter_pending_payload() (which
        # reads the runtime encounter dict, not campaign.yaml) could never
        # offer the "Attempt Diplomacy" option no matter how correct the
        # import-time data was. outcomes/canon_note carried along too --
        # same enrichment pass, same risk, no reason to wait for a fourth
        # occurrence of this exact bug class for those.
        if enc.get("alt_approach"):
            entry["alt_approach"] = enc["alt_approach"]
        if enc.get("weakened_by"):
            entry["weakened_by"] = enc["weakened_by"]    # {npc, hp_pct, attack_penalty}: a helper standing here weakens the foes
        if enc.get("outcomes"):
            entry["outcomes"] = enc["outcomes"]
        if enc.get("canon_note"):
            entry["canon_note"] = enc["canon_note"]
        if enc.get("foes_survive"):
            entry["foes_survive"] = True    # the beaten foe cannot die here: no body is left
        # Same recurring bug, occurrences #4/#5: `situation` (present-tense,
        # player-safe scene framing -- already generated by the import
        # pipeline and sitting unused in campaign.yaml for dozens of
        # encounters) and `book_excerpt` (a verbatim book quote + citation,
        # grounded via page_lookup at extraction time) were both silently
        # dropped here too until now.
        if enc.get("situation"):
            entry["situation"] = enc["situation"]
        if enc.get("book_excerpt"):
            be = enc["book_excerpt"]
            if isinstance(be, dict) and be.get("text") and be.get("citation"):
                entry["book_excerpt"] = {"text": str(be["text"]), "citation": str(be["citation"])}
        normalized.append(entry)
    return normalized


def normalize_voices(raw) -> list[dict[str, Any]]:
    """`voices:` in campaign.yaml -> [{name, gender, tone, effect, about}]. A voice-only speaker has a name, may say whether
    it is a man or a woman and how it sounds (gruff / bright / calm), and `effect: radio` (the default) plays its lines
    tinny and staticky; `effect: none` plays them clean."""
    out: list[dict[str, Any]] = []
    for v in raw or []:
        if isinstance(v, str):
            v = {"name": v}
        if not isinstance(v, dict) or not str(v.get("name") or "").strip():
            continue
        out.append({
            "name": str(v["name"]).strip(),
            "gender": str(v.get("gender") or "").strip().lower(),
            "tone": str(v.get("tone") or "").strip().lower(),
            "effect": str(v.get("effect") or "radio").strip().lower(),
            "about": str(v.get("about") or "").strip(),
        })
    return out


def _normalize_reactions(reactions: list) -> list[dict[str, Any]]:
    """Validate reaction entries; add runtime bookkeeping fields."""
    normalized = []
    for i, r in enumerate(reactions):
        if not isinstance(r, dict) or not r.get("when") or not r.get("then"):
            continue
        then = [a for a in r["then"] if isinstance(a, dict) and a.get("type")]
        if not then:
            continue
        entry = {
            "id":    r.get("id", f"reaction_{i + 1}"),
            "when":  str(r["when"]).strip().lower(),
            "then":  then,
            "once":  bool(r.get("once", True)),
            "fired": False,
        }
        topic = r.get("topic")
        topic = [topic] if isinstance(topic, str) else topic
        topic = [str(t).strip().lower() for t in (topic or []) if str(t).strip()]
        if topic:
            entry["topic"] = topic
        normalized.append(entry)
    return normalized


def _normalize_timeline(timeline: list) -> list[dict[str, Any]]:
    """Validate timeline entries; add runtime bookkeeping fields."""
    normalized = []
    for i, ev in enumerate(timeline):
        if not isinstance(ev, dict) or not ev.get("effect"):
            continue
        entry: dict[str, Any] = {
            "id":     ev.get("id", f"event_{i + 1}"),
            "effect": str(ev["effect"]).strip(),
        }
        if ev.get("trigger_day") is not None:
            entry["trigger_day"] = int(ev["trigger_day"])
            entry["fired"] = False
        elif ev.get("every_days"):
            entry["every_days"] = int(ev["every_days"])
            entry["last_fired_day"] = 0
        else:
            continue  # must have one of the two triggers
        for key in ("requires", "if_prevented", "ends_quest", "happens_with_chapter"):   # app/world/conditions.py
            if ev.get(key):
                entry[key] = ev[key]
        normalized.append(entry)
    return normalized


async def _insert_npc_inventory(db, campaign_id: int, npc_id: int, npc: dict[str, Any]) -> None:
    """Structured, ownable `items` rows for an NPC's `inventory:` YAML list --
    distinct from the free-text `items:` some campaigns use for quest-reward
    prose, which is not touched here."""
    for item in npc.get("inventory", []) or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        await db.execute(
            """INSERT INTO items
               (campaign_id, name, description, item_type, properties,
                weight, value_cp, owner_type, owner_id, quantity,
                is_magical, attunement_required)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                campaign_id,
                item["name"],
                item.get("description", ""),
                item.get("item_type", "misc"),
                json.dumps(item.get("properties", {})),
                float(item.get("weight", 0.0)),
                int(item.get("value_cp", 0)),
                "npc",
                npc_id,
                int(item.get("quantity", 1)),
                int(bool(item.get("is_magical", False))),
                int(bool(item.get("attunement_required", False))),
            ),
        )


async def _insert_npc(
    db, campaign_id: int, npc: dict[str, Any], fightable_death_npcs: set[str] = frozenset()
) -> None:
    # The adventure importer (tools/import_adventure.py) emits these three
    # fields as flowing prose strings, not the structured dict/list shape
    # the NPC model requires -- coerce either shape so imported NPCs don't
    # 500 the moment anything reads them back (list_for_campaign, combat,
    # narrator NPC context all go through the same Pydantic validation).
    personality = coerce_personality(npc.get("personality", {}))
    goals       = coerce_str_list(npc.get("goals", []))
    secrets     = coerce_str_list(npc.get("secrets", []))

    # Find starting location if specified
    location = npc.get("location", "")
    currency = parse_currency(npc.get("currency"))

    name = npc.get("name", "Unknown")
    hp = npc.get("hp", 10)
    # An NPC imported with 0 (or negative) hp is stated to be already dead on
    # arrival -- there's no valid case for a living NPC with no hit points.
    # Confirmed live: Ivanlen Ulilen and Halumir Elarmon are both written up in this
    # campaign's own YAML as already-deceased (hp: 0, role text says
    # "deceased"), but nothing ever translated that into is_alive, so both
    # showed up alive and present in the "who's here" panel. is_alive has no
    # column default other than the schema's DEFAULT 1, and this is the only
    # place that ever sets it at import time.
    # `fate` (story-mode-only, see story_chunk_extract.txt) records how
    # this character's arc ends in the *source book* -- whether that's
    # still true of THIS campaign's live state at creation time depends on
    # whether the game itself gives the player a chance to change it.
    # A `fate: deceased` NPC who also has a real `npc_participant`
    # encounter (Pip, Simon in an example novel) must start alive: that
    # encounter is the player's live, fightable chance to decide the
    # actual outcome, so marking them dead before the player ever reaches
    # that scene was a real bug (they showed up dead from the moment the
    # campaign was created). But a `fate: deceased` NPC with no encounter
    # behind their death at all (a narrative-causation death like Ulorric
    # Magnuszewski dying off-screen "the same night" -- PHASES.md Phase
    # 60/62) has no in-game mechanism to ever change that outcome, so it's
    # simply this campaign's starting state, same as an NPC stated to
    # already be dead on arrival via hp<=0 (this campaign's own Ivanlen
    # Ulilen/Halumir Elarmon).
    is_alive = 0 if hp <= 0 or (npc.get("fate") == "deceased" and name not in fightable_death_npcs) else 1
    # Story-mode-only (tools/import_adventure.py's story_chunk_extract
    # prompt QUOTE block) -- each is already a {location, text, citation}
    # dict from the importer's own YAML, no coercion needed like the prose
    # fields above.
    notable_quotes = npc.get("notable_quotes", []) or []
    # Facts about how this NPC relates to OTHER named NPCs in the cast --
    # see app.models.character.NPCRelationship for why this is distinct
    # from `relationships` (party disposition) and notable_quotes (a
    # verbatim line, not a fact). Already {npc, description, source} dicts
    # from the campaign's own YAML (hand-authored, Claude-authored, or
    # tools/import_adventure.py --research-relationships), no coercion
    # needed. Empty for every campaign that doesn't set it.
    known_relationships = npc.get("known_relationships", []) or []
    # GM-only background (see app.models.character.NPCCreate.dm_notes for
    # the real gap this closes -- an authored `dm_notes:` on an NPC used
    # to be silently dropped here, never even reaching the database).
    npc_dm_notes = str(npc.get("dm_notes") or "").strip()
    # How this NPC talks (the importer's Cast Guide, or hand-authored) --
    # see `tools/cast_guide.py`. '' for every campaign that doesn't set it.
    npc_voice = str(npc.get("voice") or "").strip()
    # Pre-written conversation lines (Phase 65), generated once at import
    # time -- see tools/import_adventure.py's generate_npc_dialogue.
    dialogue = _normalize_dialogue(npc.get("dialogue"))
    # Story-mode-only (see app/world/chapters.py) -- must match an entry in
    # the campaign's `chapters:` list to have any effect; None/absent means
    # "present from the start", same as every NPC before this field
    # existed.
    present_from_chapter = (str(npc["present_from_chapter"]).strip()
                             if npc.get("present_from_chapter") else None)
    # Finer-grained sibling to present_from_chapter, keyed to the global
    # quest-beat `order` value instead of a chapter title (see
    # app/world/chapters.py's npc_beat_gate_passes) -- numeric already, no
    # .strip() needed. None means "no restriction," same as every NPC
    # before this field existed.
    present_from_order = npc.get("present_from_order")
    # Story-mode-only (tools/import_adventure.py's consolidate_protagonist_
    # aliases) -- True only for the protagonist's own pre-reveal alias
    # record, so app/api/characters.py's absorb_npc_into_character can
    # sweep it up alongside the real protagonist NPC. False/absent for
    # every ordinary NPC, same as every NPC before this field existed.
    is_protagonist_alias = 1 if npc.get("is_protagonist_alias") else 0
    # A story companion who stays physically with the protagonist as the
    # story moves (app/world/world_engine.py's relocate_traveling_npcs),
    # rather than being pinned to wherever they were first introduced --
    # not something any current import pass sets automatically, only a
    # hand-authored (or Claude-authored, see .claude/skills/claude-import)
    # campaign.yaml today. False/absent for every ordinary NPC.
    travels_with_player = 1 if npc.get("travels_with_player") else 0
    # Story-mode only: {chapter_title: location_id}, built by
    # tools/import_adventure.py's _merge_extracts for an NPC who's
    # genuinely in a different physical place each chapter per the source
    # text. Synced forward into `location` as the campaign's chapter
    # advances -- see app/world/chapters.py's sync_npc_locations_for_chapter.
    location_by_chapter = npc.get("location_by_chapter") or {}
    # Story-mode only: every room the source gives this NPC a scene in
    # (tools/import_adventure.py's _merge_extracts). `location` is the
    # spawn point; app/world/world_engine.py's place_scene_npcs_for_location
    # pulls the NPC to whichever of these the player enters. Always ensure
    # the spawn location leads the list so a single-scene NPC is still
    # correct if only scene_locations is consulted.
    # Not for one with a chapter timeline: the spawn room would drag them back there after the story moved them on.
    spawn = [] if location_by_chapter else [location]
    scene_locations = [
        lid for lid in dict.fromkeys([*spawn, *(npc.get("scene_locations") or [])]) if lid
    ]
    # Optional richer combat block for a boss NPC (see NPCCreate.combat_profile
    # / app/combat/encounter.py's Combatant.from_npc). Hand-/Claude-authored or
    # produced by tools/import_adventure.py --inline-bestiary; empty for a
    # plainly-imported NPC.
    combat_profile = npc.get("combat_profile") or {}
    # Module-mode progressive name disclosure (see app/world/npc_identity.py):
    # a short third-person descriptor shown until the party learns the name.
    appearance = str(npc.get("appearance") or "").strip()
    known_from_start = 1 if npc.get("known_from_start") else 0
    async with db.execute(
        """INSERT OR IGNORE INTO npcs
           (campaign_id, name, appearance, known_from_start,
            race, npc_class, faction, alignment,
            personality, goals, secrets, history, dm_notes, voice,
            hp, max_hp, armor_class, challenge_rating, location, currency,
            is_alive, notable_quotes, known_relationships, dialogue, present_from_chapter,
            present_from_order, is_protagonist_alias, travels_with_player,
            location_by_chapter, scene_locations, combat_profile)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            campaign_id,
            name,
            appearance,
            known_from_start,
            npc.get("race", "Human"),
            npc.get("npc_class", ""),
            npc.get("faction", ""),
            npc.get("alignment", "True Neutral"),
            json.dumps(personality),
            json.dumps(goals),
            json.dumps(secrets),
            str(npc.get("history") or "").strip(),
            npc_dm_notes,
            npc_voice,
            hp,
            npc.get("max_hp", hp),
            npc.get("armor_class", 10),
            str(npc.get("challenge_rating", "0")),
            location,
            json.dumps(currency),
            is_alive,
            json.dumps(notable_quotes),
            json.dumps(known_relationships),
            json.dumps(dialogue),
            present_from_chapter,
            present_from_order,
            is_protagonist_alias,
            travels_with_player,
            json.dumps(location_by_chapter),
            json.dumps(scene_locations),
            json.dumps(combat_profile),
        ),
    ) as cur:
        npc_id = cur.lastrowid
        inserted = cur.rowcount == 1

    if not inserted:
        # Already exists (relies on the idx_npcs_campaign_name unique index)
        # -- reuse that row's id rather than re-inserting a duplicate, same
        # dedup-by-reuse pattern already used for the campaign row itself.
        async with db.execute(
            "SELECT id FROM npcs WHERE campaign_id = ? AND name = ?",
            (campaign_id, name),
        ) as cur2:
            row = await cur2.fetchone()
        if row:
            npc_id = row["id"]

    # Only materialize starting inventory on a genuinely fresh insert -- a
    # repeat load_campaign_from_yaml call over an already-existing campaign
    # hits idx_npcs_campaign_name and is ignored above (inserted=False), and
    # must NOT re-insert this NPC's starting items on top of what's already
    # there. Same guard locations already have (see _insert_location_inventory's
    # call site); NPCs never had it because `INSERT OR IGNORE` silently
    # tracks inserted via rowcount only when this fix added the check for it.
    if inserted and npc.get("inventory"):
        await _insert_npc_inventory(db, campaign_id, npc_id, npc)


async def _insert_quest(db, campaign_id: int, quest: dict[str, Any]) -> None:
    raw_stages = quest.get("stages", [])
    stages = [
        {
            "description": s.get("description", str(s)) if isinstance(s, dict) else str(s),
            "completed": s.get("completed", False) if isinstance(s, dict) else False,
            "dm_notes": s.get("dm_notes", "") if isinstance(s, dict) else "",
            # Deterministic completion trigger -- see app/world/story_progress.py.
            # Dropped silently before this existed, which is why no quest stage
            # ever advanced during play.
            "advance_when": (
                s.get("advance_when") or {} if isinstance(s, dict) else {}
            ),
            # Global story order -- see app/world/story_progress.py. Kept as
            # None rather than 0 when absent, so "unordered" stays
            # distinguishable from "first".
            "order": (s.get("order") if isinstance(s, dict) else None),
            # Chapter this beat belongs to; completing it advances the
            # campaign's chapter marker.
            "chapter": (s.get("chapter", "") if isinstance(s, dict) else ""),
            # The book's own lines for the exchange that completes this stage (see QuestStage.book_dialogue).
            "book_dialogue": (str(s.get("book_dialogue") or "").strip() if isinstance(s, dict) else ""),
            # Who walks out once this stage is done (see QuestStage.departs).
            "departs": (s.get("departs") or [] if isinstance(s, dict) else []),
            # Narrated once this stage is done (see QuestStage.then_tell).
            "move_to": (str(s.get("move_to") or "").strip() if isinstance(s, dict) else ""),
            "then_tell": (str(s.get("then_tell") or "").strip() if isinstance(s, dict) else ""),
            # How to stage the scene (see QuestStage.staging).
            "staging": (str(s.get("staging") or "").strip() if isinstance(s, dict) else ""),
        }
        for s in raw_stages
    ]
    rewards = quest.get("rewards", {})

    # discovered defaults to True so campaigns authored before this field
    # existed keep showing all their quests immediately (unchanged behaviour).
    # Set `discovered: false` on a quest to hide it from the Quests panel
    # until a `reveal_quest` reaction (see app/world/reactions.py) fires.
    discovered = bool(quest.get("discovered", True))

    await db.execute(
        """INSERT OR IGNORE INTO quests
           (campaign_id, name, description, stages, rewards, discovered)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            campaign_id,
            quest.get("name", "Unnamed Quest"),
            quest.get("description", "").strip(),
            json.dumps(stages),
            json.dumps(rewards),
            int(discovered),
        ),
    )


async def _insert_lore(db, campaign_id: int, lore: dict[str, Any]) -> None:
    key     = lore.get("key", "lore")
    content = lore.get("value", "").strip()
    vector_id = f"c{campaign_id}_lore_{key}"
    # discovered defaults to True (PHASES.md Phase 13.2) so campaigns
    # authored before this field existed, or that never set it, keep
    # showing all their lore immediately (unchanged behaviour) -- same
    # precedent as quests.discovered in _insert_quest below. Set
    # `discovered: false` on a lore entry to hide it from retrieve_lore
    # until a `reveal_lore` reaction (see app/world/reactions.py) fires.
    discovered = bool(lore.get("discovered", True))
    await db.execute(
        """INSERT OR IGNORE INTO memories
           (campaign_id, memory_type, content, importance, vector_id, discovered)
           VALUES (?, 'lore', ?, 8, ?, ?)""",
        (campaign_id, content, vector_id, int(discovered)),
    )


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
