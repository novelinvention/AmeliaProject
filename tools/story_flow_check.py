#!/usr/bin/env python3
"""Can a player get through this campaign? Walks the story under the engine's
own rules (app/campaign_loader/story_flow.py) and reports the first place it
stops, plus anything suspicious. No model, no server.

  python tools/story_flow_check.py campaigns/<name>/campaign.yaml [--trace]
  python tools/story_flow_check.py --all            # every campaigns/*/campaign.yaml

Exit status 1 if any campaign has a show-stopper.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from app.campaign_loader import story_flow, story_repair  # noqa: E402


def run(path: Path, trace: bool, repair: bool = False, write: bool = False) -> bool:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if repair:
        log = story_repair.repair(doc)
        for m in log:
            print(f"    repaired: {m}")
        if log and write:
            path.with_suffix(".yaml.bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"    wrote {path} (backup: {path.name}.bak)")
    r = story_flow.analyze(doc)
    w = r["walkthrough"]
    ok = not r["errors"]
    print(f"{'OK   ' if ok else 'BLOCK'} {path.parent.name}: {w['completed']}/{w['beats']} beats walkable, "
          f"{len(r['errors'])} show-stopper(s), {len(r['warnings'])} warning(s)")
    for e in r["errors"]:
        print(f"    SHOW-STOPPER: {e}")
    for m in r["warnings"]:
        print(f"    warning: {m}")
    if trace:
        for t in w.get("trace", []):
            print(f"      {t}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaign", nargs="?", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--trace", action="store_true", help="print every beat the walkthrough completed")
    ap.add_argument("--repair", action="store_true", help="apply the safe automatic fixes and re-check (dry run unless --write)")
    ap.add_argument("--write", action="store_true", help="with --repair: save the repaired campaign.yaml (keeps a .bak)")
    a = ap.parse_args()
    paths = sorted((REPO / "campaigns").glob("*/campaign.yaml")) if a.all else [a.campaign]
    if not paths or paths == [None]:
        ap.error("give a campaign.yaml or --all")
    results = [run(p, a.trace, a.repair, a.write) for p in paths]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
