#!/usr/bin/env python3
"""Run the Campaign Doctor unattended on a campaign that is already imported.

    python tools/auto_doctor.py campaigns/<name> [--dry-run]

Checks the campaign, lets the import model fix what it finds, keeps only the
changes that help, and repeats. See app/api/auto_doctor.py for the rules. The
file as it was is kept as campaign.yaml.pre_doctor.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import auto_doctor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", type=Path, help="campaign folder or its campaign.yaml")
    ap.add_argument("--model", default="", help="model to use (default: config.yaml import_model)")
    ap.add_argument("--ollama-url", default="", help="model server (default: config.yaml import_base_url)")
    ap.add_argument("--rounds", type=int, default=auto_doctor.MAX_ROUNDS, help="most batches to try")
    ap.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    args = ap.parse_args()

    path = args.campaign / "campaign.yaml" if args.campaign.is_dir() else args.campaign
    if not path.is_file():
        print(f"No campaign file at {path}", file=sys.stderr)
        return 2
    report = auto_doctor.run_sync(path, model=args.model, base_url=args.ollama_url,
                                  max_rounds=args.rounds, dry_run=args.dry_run)
    print(f"\nFindings: {report['before']} -> {report['after']} "
          f"({len(report['applied'])} change(s), {report['rounds']} round(s), {report['status']})"
          + (" -- dry run, nothing written" if args.dry_run else ""))
    for finding in report["remaining"]:
        print(f"  - {finding}")
    return 0 if report["status"] == "clean" else 1


if __name__ == "__main__":
    raise SystemExit(main())
