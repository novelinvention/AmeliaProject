#!/usr/bin/env python3
"""Copy authored location prose AND NPC dialogue from campaign.yaml
templates into already-loaded live campaigns, without restarting them.

WHY NOT JUST RESTART
--------------------
restart_campaign() re-runs the whole loader and would pick the prose up
for free -- but it also wipes the session's event history and resets
world state, which costs a player their actual progress. The same
tradeoff came up when four encounters were found to be missing their
npc_participant field: patching the affected `locations.state` rows in
place is surgical, reversible, and leaves everything else untouched.

Both prose and dialogue are purely additive presentation data -- no
mechanics, no state, no IDs -- so writing them into an in-flight campaign
is safe in a way most schema changes would not be.

Dialogue is matched by NPC NAME rather than by id, because live NPC ids are
assigned at load time and have no stable relationship to the template.

Usage:
    python tools/apply_prose_to_live.py                # all matching campaigns
    python tools/apply_prose_to_live.py --dry-run
    python tools/apply_prose_to_live.py --campaign-id 1000015
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dnd.db"
CAMPAIGNS_DIR = ROOT / "campaigns"

sys.path.insert(0, str(ROOT))
# Reuse the loader's own dialogue normaliser rather than restating its rules
# here. Prose duplicates its slot lists below only because those are two short
# tuples; dialogue cleaning has real logic (topic lowercasing, empty-field
# dropping) and a second copy would drift.
from app.campaign_loader.loader import _normalize_dialogue  # noqa: E402

#: Must match app/campaign_loader/loader.py's PROSE_SLOTS / PROSE_LIST_SLOTS.
PROSE_STRING_SLOTS = ("arrival", "return", "look", "listen", "examine",
                      "search_success", "search_empty")
PROSE_LIST_SLOTS = ("ambient",)


def clean_prose(prose) -> dict:
    """Same filtering the loader applies, so a live patch and a fresh load
    produce byte-identical state rather than subtly different ones."""
    if not isinstance(prose, dict):
        return {}
    out: dict = {}
    for slot in PROSE_STRING_SLOTS:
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


def template_prose_by_location(template_dir: Path) -> dict[str, dict]:
    yaml_path = template_dir / "campaign.yaml"
    if not yaml_path.exists():
        return {}
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    out = {}
    for loc in data.get("locations", []):
        prose = clean_prose(loc.get("prose"))
        if prose and loc.get("id"):
            out[loc["id"]] = prose
    return out


def template_dialogue_by_npc(template_dir: Path) -> dict[str, dict]:
    """Authored dialogue per NPC name, cleaned exactly as the loader does."""
    yaml_path = template_dir / "campaign.yaml"
    if not yaml_path.exists():
        return {}
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    out = {}
    for npc in data.get("npcs", []):
        cleaned = _normalize_dialogue(npc.get("dialogue"))
        if cleaned and npc.get("name"):
            out[npc["name"]] = cleaned
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would change without writing anything.")
    parser.add_argument("--campaign-id", type=int, default=None,
                        help="Patch only this campaign id (default: every match).")
    args = parser.parse_args()

    if not DB_PATH.exists():
        sys.exit(f"No database at {DB_PATH}")

    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    cur = db.cursor()

    campaigns = list(cur.execute("SELECT id, name FROM campaigns ORDER BY id"))
    if args.campaign_id:
        campaigns = [c for c in campaigns if c["id"] == args.campaign_id]
    if not campaigns:
        sys.exit("No matching campaigns")

    # Live campaigns don't record which template they came from, so match on
    # location-id overlap instead: the template whose location ids best cover
    # this campaign's own is the one it was loaded from.
    templates = {}
    dialogues = {}
    for d in sorted(CAMPAIGNS_DIR.iterdir()):
        if d.is_dir():
            prose = template_prose_by_location(d)
            if prose:
                templates[d.name] = prose
            dlg = template_dialogue_by_npc(d)
            if dlg:
                dialogues[d.name] = dlg

    if not templates and not dialogues:
        sys.exit("No templates have prose or dialogue yet -- run a backfill first.")

    grand_total = 0
    for camp in campaigns:
        rows = list(cur.execute(
            "SELECT id, location_id, state FROM locations WHERE campaign_id = ?",
            (camp["id"],),
        ))
        if not rows:
            continue
        live_ids = {r["location_id"] for r in rows}

        best_name, best_prose, best_overlap = None, {}, 0
        for name, prose in templates.items():
            overlap = len(live_ids & set(prose.keys()))
            if overlap > best_overlap:
                best_name, best_prose, best_overlap = name, prose, overlap
        if not best_overlap:
            continue

        patched = skipped = 0
        for row in rows:
            prose = best_prose.get(row["location_id"])
            if not prose:
                continue
            try:
                state = json.loads(row["state"] or "{}")
            except (TypeError, ValueError):
                state = {}
            if state.get("prose") == prose:
                skipped += 1
                continue
            state["prose"] = prose
            if not args.dry_run:
                cur.execute("UPDATE locations SET state = ? WHERE id = ?",
                            (json.dumps(state), row["id"]))
            patched += 1

        # --- NPC dialogue, matched by name -----------------------------
        dlg_patched = dlg_skipped = 0
        for npc_name, dialogue in (dialogues.get(best_name) or {}).items():
            npc_rows = list(cur.execute(
                "SELECT id, dialogue FROM npcs WHERE campaign_id = ? AND name = ?",
                (camp["id"], npc_name),
            ))
            for npc_row in npc_rows:
                try:
                    live = json.loads(npc_row["dialogue"] or "{}")
                except (TypeError, ValueError):
                    live = {}
                if live == dialogue:
                    dlg_skipped += 1
                    continue
                if not args.dry_run:
                    cur.execute("UPDATE npcs SET dialogue = ? WHERE id = ?",
                                (json.dumps(dialogue), npc_row["id"]))
                dlg_patched += 1

        verb = "would patch" if args.dry_run else "patched"
        print(f"  campaign {camp['id']:<8} {camp['name'][:30]:32s} "
              f"<- {best_name:26s} {verb} {patched:3d} loc / {dlg_patched:3d} npc, "
              f"unchanged {skipped:3d}/{dlg_skipped:3d}")
        grand_total += patched + dlg_patched

    if args.dry_run:
        db.close()
        print(f"\nDRY RUN -- {grand_total} row(s) would be updated. Nothing written.")
        return

    db.commit()
    db.close()
    print(f"\nDone. {grand_total} row(s) updated in place; no campaign was restarted.")


if __name__ == "__main__":
    main()
