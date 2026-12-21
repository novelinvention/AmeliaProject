#!/usr/bin/env python3
"""Seed a late-stage-enrichment checkpoint for CAMPAIGN_DIR directly from
its already-written campaign.yaml, marking every stage EXCEPT the ones
named with --rerun-stage as already done.

Why this exists: tools/import_adventure.py's --from-extracts resume
(run_late_stage_enrichment) only skips a stage if a checkpoint on disk
already says it's done. A run that finished with a bad/empty result for
one stage but genuinely completed the others (e.g. classify_discovery's
fail-open handling let a whole import "succeed" with zero quest/lore
gates after its retries were exhausted -- see the commit that added this
script for the concrete case) has no such checkpoint, since the code that
writes one didn't exist yet when that run happened. This backfills one
from the finished campaign.yaml, which already carries every stage's real
output baked in -- so a resume can skip straight to just the stage(s) that
need redoing instead of paying for the whole multi-hour pipeline again.

Usage:
    python tools/seed_checkpoint_from_campaign.py campaigns/total_power \
        --rerun-stage discovery_gating
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_adventure  # noqa: E402

ALL_STAGES = (
    "location_prose",
    "location_secrets_traps",
    "encounter_branches",
    "story_hook",
    "discovery_gating",
    "delayed_arrivals",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign_dir", type=Path, help="e.g. campaigns/total_power")
    parser.add_argument(
        "--rerun-stage", action="append", dest="rerun_stages", required=True,
        choices=ALL_STAGES,
        help="Stage to leave OUT of the checkpoint so a resume redoes it. Repeatable.",
    )
    args = parser.parse_args()

    campaign_yaml = args.campaign_dir / "campaign.yaml"
    extracts_dir = args.campaign_dir / "_extracts"
    if not campaign_yaml.exists():
        print(f"ERROR: {campaign_yaml} not found -- nothing to seed from.")
        sys.exit(1)

    import yaml
    with open(campaign_yaml, encoding="utf-8") as f:
        campaign = yaml.safe_load(f)

    stages_done = sorted(set(ALL_STAGES) - set(args.rerun_stages))
    campaign[import_adventure._CHECKPOINT_STAGE_KEY] = stages_done
    import_adventure.save_checkpoint(campaign, extracts_dir)

    checkpoint_path = extracts_dir / import_adventure._CHECKPOINT_FILENAME
    print(f"Seeded checkpoint at {checkpoint_path}")
    print(f"Stages marked done: {', '.join(stages_done)}")
    print(f"Will be rerun: {', '.join(sorted(args.rerun_stages))}")


if __name__ == "__main__":
    main()
