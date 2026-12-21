#!/usr/bin/env python3
"""Build an original campaign from your own idea (CAMPAIGN_BUILDER_PLAN.md).

The story workshop drafts, takes your changes, asks questions and, when you approve, saves
campaigns/<name>/_build/brief.yaml. --build then turns that into a playable first act.

    python tools/build_campaign.py                      # type your idea
    python tools/build_campaign.py --idea "a heist in a drowned city"
    python tools/build_campaign.py --outline story.txt
    python tools/build_campaign.py --resume --name drowned_city
    python tools/build_campaign.py --build --name drowned_city
    python tools/build_campaign.py --build --name drowned_city --from-stage plot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent))

from campaign_builder import cli  # noqa: E402
from campaign_builder.llm import make_llm  # noqa: E402


def build(folder: Path, args: argparse.Namespace) -> int:
    import yaml

    from campaign_builder.build import Builder, BuildError
    from campaign_builder.enrich import make_enrich

    bestiary = yaml.safe_load((TOOLS.parent / "data" / "bestiary.yaml").read_text(encoding="utf-8"))
    try:
        builder = Builder(make_llm(args.model, args.ollama_url), folder, bestiary)
        if args.from_stage:
            builder.forget(args.from_stage)
        target = builder.run(None if args.no_enrich else make_enrich(args.model, args.ollama_url))
    except KeyboardInterrupt:
        print("\nStopped. Finished stages are saved; run the same command to continue.")
        return 1
    except RuntimeError as exc:          # BuildError, or the model could not be reached
        print(f"\n{exc}")
        return 2
    print(f"\nBuilt {target}. Load it from Campaigns in the game.")
    return 0


def main() -> int:
    import import_adventure as ia

    url, model = ia.read_app_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--idea", help="starting idea")
    source.add_argument("--outline", type=Path, help="text file with your outline or story")
    p.add_argument("--name", default="", help="campaign folder name (default: from the title)")
    p.add_argument("--resume", action="store_true", help="continue the draft in campaigns/<name>")
    p.add_argument("--build", action="store_true", help="build the approved story in campaigns/<name>")
    p.add_argument("--from-stage", choices=("antagonist", "cast", "places", "plot", "scenes"),
                   help="with --build: redo this stage and the ones after it")
    p.add_argument("--no-enrich", action="store_true", help="with --build: skip location prose and story hook")
    p.add_argument("--model", default=model, help=f"default: {model}")
    p.add_argument("--ollama-url", default=url, help=f"default: {url}")
    args = p.parse_args()

    root = TOOLS.parent / "campaigns"
    if args.name and Path(args.name).name != args.name:
        p.error("--name is a folder name, not a path")
    if args.build and (not args.name or args.resume or args.idea or args.outline):
        p.error("--build needs --name and nothing else to start from")
    if args.from_stage and not args.build:
        p.error("--from-stage goes with --build")
    if args.build:
        return build(root / args.name, args)
    if args.resume and not args.name:
        p.error("--resume needs --name")
    if args.name and not args.resume and (root / args.name).exists():
        p.error(f"campaigns/{args.name} already exists; use --resume or another name")
    text = args.idea or ""
    if args.outline:
        text = args.outline.read_text(encoding="utf-8").strip()

    session = cli.Session(make_llm(args.model, args.ollama_url), root, args.name)
    try:
        return 0 if session.run(text, args.resume) else 1
    except (cli.Quit, KeyboardInterrupt):
        if session.name and session.versions:
            print(f"\nDraft saved. Continue with: python tools/build_campaign.py --resume --name {session.name}")
        return 1
    except RuntimeError as exc:
        print(f"\n{exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
