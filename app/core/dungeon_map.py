"""Optional per-location procedural map generation via dungeongen (PyPI,
MIT-licensed, found by reviewing the RealmScape project on this drive) --
paper-module project Phase 4 (see UNRESOLVED_ITEMS.md).

dungeongen needs Python 3.10-3.12 (its skia-python dependency reliably
lags behind new CPython wheel releases) -- confirmed real: DND_LLM's own
venv is 3.13.2. Resolved by running dungeongen as a SEPARATE local
process under its own dedicated venv (dungeongen_venv/ at the repo root,
Python 3.11.8 -- 3.12's registered install pointed at an unavailable
drive, 3.11 was the next real option), talking to its own already-built
Flask server (`dungeongen_venv/Scripts/python.exe -m
dungeongen.webview.app`, default port 5050) over plain HTTP. No shared
venv, no subprocess plumbing, no version coupling -- confirmed live: a
real POST to /generate returns a working layout (4 rooms/4 passages/2
doors for a small crypt, seed 42) with both a basic layout SVG and a
high-quality Skia-rendered one, no errors.

Deliberately scoped to individual dungeon-shaped LOCATIONS, not a
whole-story world map: dungeongen is procedural and has no idea what a
book's actual geography is. A location only gets a generated map if its
own extracted `type` maps to an archetype that's honestly analogous to a
generated dungeon layout -- open/social location types (settlement,
wilderness, inn) are deliberately excluded, not force-fit into an
ill-suited procedural floor plan.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

# Only location types that are honestly analogous to a room-and-passage
# floor plan get a generated map -- "settlement" (many buildings, not one
# enclosed space), "wilderness" (open terrain), and "inn" (a social hub,
# not something a GM needs a tactical map for) are deliberately excluded
# rather than mapped to a loosely-fitting archetype. See
# RULESET_CONVERSION.md-adjacent reasoning in UNRESOLVED_ITEMS.md's
# Phase 4 entry for why this stays conservative.
_ARCHETYPE_BY_LOCATION_TYPE: dict[str, str] = {
    "dungeon": "classic",    # branching paths, dead-ends -- the generic default
    "building": "temple",    # grand central room + wings, fits a structured interior
    "outpost": "fortress",   # defensive layers, chokepoints
    "ship": "warren",        # dense maze of small interconnected chambers
}

_SIZE_THRESHOLDS = [
    (6, "tiny"), (10, "small"), (16, "medium"), (24, "large"),
]


def archetype_for_location(location: dict[str, Any]) -> str | None:
    """The dungeongen archetype for this location's own extracted `type`,
    or None if this location's type isn't a good fit for a generated
    floor plan at all -- callers must treat None as "skip this location,"
    never fall back to a default archetype for an excluded type.
    """
    return _ARCHETYPE_BY_LOCATION_TYPE.get(location.get("type", ""))


def _room_count_for_location(location: dict[str, Any]) -> tuple[int, str]:
    """Room count driven by how much distinct, already-extracted content
    this location actually has -- specifically its own `features` list
    (traps/hazards/secrets/locks, each with a real name) -- rather than
    trying to parse a room count out of free-text dm_notes, which has no
    reliable structure to count against. Returns (room_count, size_name)
    for dungeongen's own size-bucket API.
    """
    feature_count = len(location.get("features") or [])
    room_count = max(4, feature_count + 3)  # +3: entry, at least one plain room, one exit
    for ceiling, size_name in _SIZE_THRESHOLDS:
        if room_count <= ceiling:
            return room_count, size_name
    return room_count, "xlarge"


def build_room_legend(location: dict[str, Any], room_count: int) -> list[str]:
    """Room 1 is always the location's own entry; remaining numbered rooms
    are labeled with this location's own features (each already has a
    real name, e.g. "The Lever Rock") where there are enough of them,
    falling back to a generic label for any room beyond that -- this
    module never invents new named content, only labels dungeongen's
    generic numbering with what was already extracted.
    """
    name = location.get("name", "Unnamed Location")
    legend = [f"1. {name} (Entrance)"]
    features = location.get("features") or []
    for i in range(2, room_count + 1):
        feat_idx = i - 2
        if feat_idx < len(features):
            legend.append(f"{i}. {features[feat_idx].get('name', 'Unnamed Feature')}")
        else:
            legend.append(f"{i}. (unmarked chamber -- GM's discretion)")
    return legend


def generate_location_map(
    location: dict[str, Any], server_url: str = "http://localhost:5050", timeout: float = 30.0,
) -> dict[str, Any] | None:
    """Generate a floor plan for `location` via a running dungeongen
    webview server. Returns None (never raises) if the location's type
    isn't map-worthy, or the server is unreachable/errors -- map
    generation is explicitly optional and best-effort; its absence must
    never break the rest of the document.

    Returns {"svg": str, "room_count": int, "legend": list[str],
    "archetype": str} on success.
    """
    archetype = archetype_for_location(location)
    if archetype is None:
        return None

    room_count, size = _room_count_for_location(location)
    payload = json.dumps({
        "archetype": archetype,
        "size": size,
        "show_numbers": True,
        "show_labels": False,
    }).encode()

    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError):
        return None

    svg = data.get("render_svg") or data.get("svg")
    if not svg:
        return None
    actual_room_count = data.get("room_count", room_count)

    return {
        "svg": svg,
        "room_count": actual_room_count,
        "legend": build_room_legend(location, actual_room_count),
        "archetype": archetype,
    }
