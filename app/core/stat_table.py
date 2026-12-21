"""Render a list of creature/NPC stats as a compact markdown table, in
whichever edition's own conventions the target ruleset uses.

Part of the paper-module project's Phase 1 (see UNRESOLVED_ITEMS.md) --
"compact stat tables" was explicit in the ask: a table row per creature
(name/AC/HP/attack/damage/notes), not a full prose stat block. Column
SHAPE differs by edition (descending AC + THAC0 for 1e/2e vs. ascending AC
+ attack bonus for 3.5e/5e) because that's the actual mechanical difference
between them (see RULESET_CONVERSION.md) -- this is presentation logic
built on top of app.core.ruleset_conversion's numeric conversion, not a
second copy of it.
"""

from __future__ import annotations

from typing import Any

from app.core.ruleset_conversion import Ruleset, convert, format_cr

# Column headers per edition family -- matches RULESET_CONVERSION.md's
# "why this isn't just relabeling" table: what a creature's row needs to
# show is genuinely different per edition, not just differently-named.
_COLUMNS: dict[str, list[str]] = {
    "1e2e": ["Name", "AC", "THAC0", "HP", "Notes"],
    # "Atk Mod", not "Attack" -- this tool has no BAB/iterative-attack model
    # (RULESET_CONVERSION.md's 3.5e reverse conversion only derives the
    # underlying ability modifier, not a full BAB-inclusive attack bonus),
    # so labeling it "Attack" would overclaim precision this tool doesn't
    # actually have.
    "3.5e": ["Name", "AC", "Atk Mod", "HP", "Notes"],
    "5e":   ["Name", "AC", "HP", "Attack", "Save DC", "CR", "Notes"],
}

_FAMILY_FOR_RULESET: dict[Ruleset, str] = {
    "1e": "1e2e", "2e": "1e2e",
    "3.5e": "3.5e",
    "5e": "5e", "5e2024": "5e",
}


def _row_for_creature(creature: dict[str, Any], target: Ruleset) -> list[str]:
    """One table row, converting `creature`'s stats into `target`'s terms
    via app.core.ruleset_conversion. `creature` is expected 5e-shaped on
    input (this codebase's own NPCs/monsters always are, per
    app/models/character.py) -- convert() from "5e" is always a safe
    starting point even when the target IS 5e, since that path is a
    validated pass-through, not a special case needing its own branch.
    """
    name = creature.get("name", "Unnamed")
    notes = creature.get("notes", "")
    source_stats = {
        "ac": creature.get("ac", creature.get("armor_class", 10)),
        "attack_bonus": creature.get("attack_bonus", 2),
        "save_dc": creature.get("save_dc", 10),
        "hp": creature.get("hp"),
        "cr": creature.get("cr"),
    }
    result = convert(source_stats, "5e", target)
    family = _FAMILY_FOR_RULESET[target]

    if family == "1e2e":
        return [name, str(result["ac_descending"]), str(result["thac0"]),
                str(result.get("hp") or "?"), notes]
    if family == "3.5e":
        mod = result["ability_modifier_estimate"]
        return [name, str(result["ac"]), f"{'+' if mod >= 0 else ''}{mod}",
                str(result.get("hp") or "?"), notes]
    # 5e / 5e2024
    cr_display = format_cr(result["cr"]) if result.get("cr") is not None else "?"
    return [
        name, str(result["ac"]), str(result.get("hp") or "?"),
        f"+{result['attack_bonus']}", str(result["save_dc"]), cr_display, notes,
    ]


def render_stat_table(creatures: list[dict[str, Any]], target: Ruleset) -> str:
    """Render `creatures` (5e-shaped input dicts -- see _row_for_creature)
    as a single markdown table in `target`'s own column conventions.
    Empty input renders no table at all, not an empty header -- a location
    with no encounters shouldn't print a stats section with nothing in it.
    """
    if not creatures:
        return ""
    family = _FAMILY_FOR_RULESET[target]
    headers = _COLUMNS[family]
    rows = [_row_for_creature(c, target) for c in creatures]

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
