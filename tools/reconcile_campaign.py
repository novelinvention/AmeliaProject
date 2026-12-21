"""
reconcile_campaign.py — Merge a reference campaign YAML into a target campaign YAML.

For each element (locations, npcs, world_lore, quests) in the reference:
  - If missing from target → add it.
  - If present in both → keep whichever has the richer description/content.
  - Top-level fields (name, description, setting, tone, starting_location) are promoted
    from reference if the target value is blank/generic.

Usage:
  python tools/reconcile_campaign.py <target> <reference> [--dry-run] [--output PATH]

Examples:
  # Update example_campaign in-place using example_campaign as the gold standard:
  python tools/reconcile_campaign.py campaigns/example_campaign campaigns/example_campaign

  # Preview changes without writing:
  python tools/reconcile_campaign.py campaigns/example_campaign campaigns/example_campaign --dry-run

  # Write merged result to a new path:
  python tools/reconcile_campaign.py campaigns/example_campaign campaigns/example_campaign --output campaigns/example_campaign
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: Path) -> dict:
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML is required: pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _save(data: dict, path: Path) -> None:
    import yaml

    path.mkdir(parents=True, exist_ok=True)
    out = path / "campaign.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.dump(
            data,
            f,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
            width=100,
        )
    print(f"  Wrote → {out}")


def _richness(text: str | None) -> int:
    """Return a quality score: length of non-whitespace content."""
    return len((text or "").strip())


def _richer(a: str | None, b: str | None) -> str:
    """Return whichever string is more informative."""
    return a if _richness(a) >= _richness(b) else b


# ---------------------------------------------------------------------------
# Per-section reconciliation
# ---------------------------------------------------------------------------

def _reconcile_locations(target_locs: list, ref_locs: list) -> tuple[list, list, list]:
    """
    Merge reference locations into target.
    Returns (merged_list, added_ids, updated_ids).
    """
    by_id: dict[str, dict] = {loc["id"]: copy.deepcopy(loc) for loc in target_locs}
    added:   list[str] = []
    updated: list[str] = []

    for ref_loc in ref_locs:
        lid = ref_loc.get("id", "")
        if not lid:
            continue

        if lid not in by_id:
            by_id[lid] = copy.deepcopy(ref_loc)
            added.append(lid)
        else:
            existing = by_id[lid]
            changed = False

            # Promote richer description
            better_desc = _richer(ref_loc.get("description", ""), existing.get("description", ""))
            if better_desc != existing.get("description", ""):
                existing["description"] = better_desc
                changed = True

            # Promote richer name
            better_name = _richer(ref_loc.get("name", ""), existing.get("name", ""))
            if better_name != existing.get("name", ""):
                existing["name"] = better_name
                changed = True

            # Promote type if target has generic/missing
            if not existing.get("type") or existing.get("type") == "dungeon":
                if ref_loc.get("type") and ref_loc["type"] != existing.get("type"):
                    existing["type"] = ref_loc["type"]
                    changed = True

            # Union connections
            merged_conns = {**ref_loc.get("connections", {}), **existing.get("connections", {})}
            if merged_conns != existing.get("connections", {}):
                existing["connections"] = merged_conns
                changed = True

            if changed:
                updated.append(lid)

    # Preserve target ordering first, then append new ones from reference
    target_ids_ordered = [loc["id"] for loc in target_locs]
    ref_ids_ordered    = [loc["id"] for loc in ref_locs]

    # Build ordered result: existing target order, then new additions in ref order
    seen = set()
    result = []
    for lid in target_ids_ordered + ref_ids_ordered:
        if lid in by_id and lid not in seen:
            result.append(by_id[lid])
            seen.add(lid)

    return result, added, updated


def _reconcile_npcs(target_npcs: list, ref_npcs: list) -> tuple[list, list, list]:
    """
    Merge reference NPCs into target, keyed by name (case-insensitive).
    """
    by_name: dict[str, dict] = {
        npc["name"].strip().lower(): copy.deepcopy(npc)
        for npc in target_npcs if npc.get("name")
    }
    added:   list[str] = []
    updated: list[str] = []

    for ref_npc in ref_npcs:
        key = (ref_npc.get("name") or "").strip().lower()
        if not key:
            continue

        if key not in by_name:
            by_name[key] = copy.deepcopy(ref_npc)
            added.append(ref_npc.get("name", key))
        else:
            existing = by_name[key]
            changed  = False
            for field in ("personality", "goals", "secrets", "race", "role"):
                better = _richer(ref_npc.get(field, ""), existing.get(field, ""))
                if better != existing.get(field, ""):
                    existing[field] = better
                    changed = True
            # Prefer non-zero stats from either
            for stat_field in ("hp", "armor_class"):
                ref_v = ref_npc.get(stat_field, 0) or 0
                tgt_v = existing.get(stat_field, 0) or 0
                if ref_v and not tgt_v:
                    existing[stat_field] = ref_v
                    changed = True
            if not existing.get("location") and ref_npc.get("location"):
                existing["location"] = ref_npc["location"]
                changed = True
            if not existing.get("challenge_rating") and ref_npc.get("challenge_rating"):
                existing["challenge_rating"] = ref_npc["challenge_rating"]
                changed = True
            if changed:
                updated.append(ref_npc.get("name", key))

    # Remove clearly bogus entries (0 hp AND cr 0 AND role includes "victim"/"None")
    def _is_bogus(npc: dict) -> bool:
        bogus_roles = {"", "n/a", "none"}
        name_l = (npc.get("name") or "").lower()
        role_l = (npc.get("role")  or "").lower()
        return role_l in bogus_roles and npc.get("hp", 0) == 0 and npc.get("challenge_rating") in ("0", 0, "")

    # Preserve ordering: existing names first, then new from ref
    existing_names = [n["name"].strip().lower() for n in target_npcs if n.get("name")]
    ref_names      = [(n.get("name") or "").strip().lower() for n in ref_npcs if n.get("name")]
    seen: set[str] = set()
    result = []
    for name_key in existing_names + ref_names:
        if name_key in by_name and name_key not in seen:
            npc = by_name[name_key]
            if not _is_bogus(npc):
                result.append(npc)
            seen.add(name_key)

    return result, added, updated


def _reconcile_lore(target_lore: list, ref_lore: list) -> tuple[list, list, list]:
    """
    Merge reference world_lore into target, keyed by 'key'.
    """
    by_key: dict[str, dict] = {
        e["key"]: copy.deepcopy(e)
        for e in target_lore if e.get("key")
    }
    added:   list[str] = []
    updated: list[str] = []

    for ref_entry in ref_lore:
        key = ref_entry.get("key", "")
        if not key:
            continue
        if key not in by_key:
            by_key[key] = copy.deepcopy(ref_entry)
            added.append(key)
        else:
            better_val = _richer(ref_entry.get("value", ""), by_key[key].get("value", ""))
            if better_val != by_key[key].get("value", ""):
                by_key[key]["value"] = better_val
                updated.append(key)

    target_keys = [e["key"] for e in target_lore if e.get("key")]
    ref_keys    = [e["key"] for e in ref_lore if e.get("key")]
    seen: set[str] = set()
    result = []
    for k in target_keys + ref_keys:
        if k in by_key and k not in seen:
            result.append(by_key[k])
            seen.add(k)

    return result, added, updated


def _reconcile_quests(target_quests: list, ref_quests: list) -> tuple[list, list, list]:
    """
    Merge reference quests into target, keyed by name.
    Removes dummy quests (empty name / "None Found").
    """
    _DUMMY = {"", "none found", "n/a", "none"}

    def _key(q: dict) -> str:
        return (q.get("name") or "").strip().lower()

    by_name: dict[str, dict] = {}
    for q in target_quests:
        k = _key(q)
        if k and k not in _DUMMY:
            by_name[k] = copy.deepcopy(q)

    added:   list[str] = []
    updated: list[str] = []

    for ref_q in ref_quests:
        k = _key(ref_q)
        if not k or k in _DUMMY:
            continue
        if k not in by_name:
            by_name[k] = copy.deepcopy(ref_q)
            added.append(ref_q.get("name", k))
        else:
            existing = by_name[k]
            changed = False
            better_desc = _richer(ref_q.get("description", ""), existing.get("description", ""))
            if better_desc != existing.get("description", ""):
                existing["description"] = better_desc
                changed = True
            if len(ref_q.get("stages", [])) > len(existing.get("stages", [])):
                existing["stages"] = copy.deepcopy(ref_q["stages"])
                changed = True
            # Merge rewards: keep higher gp/xp, union items
            ref_r = ref_q.get("rewards", {})
            tgt_r = existing.setdefault("rewards", {})
            if ref_r.get("gp", 0) > tgt_r.get("gp", 0):
                tgt_r["gp"] = ref_r["gp"]
                changed = True
            if ref_r.get("xp", 0) > tgt_r.get("xp", 0):
                tgt_r["xp"] = ref_r["xp"]
                changed = True
            ref_items = set(ref_r.get("items", []))
            tgt_items = set(tgt_r.get("items", []))
            merged_items = sorted(ref_items | tgt_items)
            if merged_items != sorted(tgt_items):
                tgt_r["items"] = merged_items
                changed = True
            if changed:
                updated.append(ref_q.get("name", k))

    target_keys = [_key(q) for q in target_quests if _key(q) and _key(q) not in _DUMMY]
    ref_keys    = [_key(q) for q in ref_quests if _key(q) and _key(q) not in _DUMMY]
    seen: set[str] = set()
    result = []
    for k in target_keys + ref_keys:
        if k in by_name and k not in seen:
            result.append(by_name[k])
            seen.add(k)

    return result, added, updated


def _reconcile_top_level(target: dict, reference: dict) -> list[str]:
    """
    Promote top-level string fields from reference if target value is blank or generic.
    Returns list of field names changed.
    """
    _GENERIC = {"generic fantasy", "serious", "", "adventure"}
    changed = []

    for field in ("description", "setting", "tone"):
        t_val = (target.get(field) or "").strip()
        r_val = (reference.get(field) or "").strip()
        if r_val and (not t_val or t_val.lower() in _GENERIC):
            target[field] = r_val
            changed.append(field)

    # starting_location: prefer reference if target location doesn't exist as an id
    loc_ids = {loc["id"] for loc in target.get("locations", [])}
    if target.get("starting_location") not in loc_ids and reference.get("starting_location"):
        target["starting_location"] = reference["starting_location"]
        changed.append("starting_location")

    return changed


# ---------------------------------------------------------------------------
# Main reconciler
# ---------------------------------------------------------------------------

def reconcile(target: dict, reference: dict) -> tuple[dict, dict]:
    """
    Return (merged_campaign, report_dict).
    target and reference are both parsed campaign dicts.
    target is mutated in-place and also returned.
    """
    report: dict = {}

    # Top-level scalar fields
    tl_changed = _reconcile_top_level(target, reference)
    if tl_changed:
        report["top_level_promoted"] = tl_changed

    # Locations
    merged_locs, loc_added, loc_updated = _reconcile_locations(
        target.get("locations", []),
        reference.get("locations", []),
    )
    target["locations"] = merged_locs
    report["locations"] = {"added": loc_added, "updated": loc_updated}

    # NPCs
    merged_npcs, npc_added, npc_updated = _reconcile_npcs(
        target.get("npcs", []),
        reference.get("npcs", []),
    )
    target["npcs"] = merged_npcs
    report["npcs"] = {"added": npc_added, "updated": npc_updated}

    # World lore
    merged_lore, lore_added, lore_updated = _reconcile_lore(
        target.get("world_lore", []),
        reference.get("world_lore", []),
    )
    target["world_lore"] = merged_lore
    report["world_lore"] = {"added": lore_added, "updated": lore_updated}

    # Quests
    merged_quests, quest_added, quest_updated = _reconcile_quests(
        target.get("quests", []),
        reference.get("quests", []),
    )
    target["quests"] = merged_quests
    report["quests"] = {"added": quest_added, "updated": quest_updated}

    return target, report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="reconcile_campaign",
        description="Merge a reference campaign YAML into a target campaign YAML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("target",    help="Campaign directory to update (contains campaign.yaml)")
    parser.add_argument("reference", help="Gold-standard campaign directory to merge from")
    parser.add_argument("--output", "-o", default=None,
                        help="Write merged result here instead of updating target in-place")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print changes without writing anything")
    args = parser.parse_args()

    target_dir = Path(args.target)
    ref_dir    = Path(args.reference)
    out_dir    = Path(args.output) if args.output else target_dir

    target_yaml = target_dir / "campaign.yaml"
    ref_yaml    = ref_dir    / "campaign.yaml"

    for p in (target_yaml, ref_yaml):
        if not p.exists():
            sys.exit(f"Not found: {p}")

    print(f"  Target    : {target_yaml}")
    print(f"  Reference : {ref_yaml}")
    print()

    target_data    = _load(target_yaml)
    reference_data = _load(ref_yaml)

    merged, report = reconcile(target_data, reference_data)

    # ── Print report ─────────────────────────────────────────────────────
    def _section(title: str, added: list, updated: list) -> None:
        if not added and not updated:
            print(f"  {title}: no changes")
            return
        print(f"  {title}:")
        for x in added:
            print(f"    + {x}  (added from reference)")
        for x in updated:
            print(f"    ~ {x}  (description/content upgraded)")

    if report.get("top_level_promoted"):
        print(f"  Top-level fields promoted: {', '.join(report['top_level_promoted'])}")

    _section("Locations",  report["locations"]["added"],  report["locations"]["updated"])
    _section("NPCs",       report["npcs"]["added"],       report["npcs"]["updated"])
    _section("World lore", report["world_lore"]["added"], report["world_lore"]["updated"])
    _section("Quests",     report["quests"]["added"],     report["quests"]["updated"])

    print()
    print(f"  Result summary:")
    print(f"    {len(merged['locations'])} locations")
    print(f"    {len(merged['npcs'])} NPCs")
    print(f"    {len(merged['world_lore'])} world_lore entries")
    print(f"    {len(merged['quests'])} quests")
    print()

    if args.dry_run:
        print("  [dry-run] No files written.")
        return

    _save(merged, out_dir)


if __name__ == "__main__":
    main()
