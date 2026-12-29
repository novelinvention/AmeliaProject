"""Finish an imported campaign in one command: check it, draw its pictures and give it music.

    python tools/finish_campaign.py my_campaign               # checks, pictures, music
    python tools/finish_campaign.py my_campaign --no-art      # leave a step out (also --no-music)
    python tools/finish_campaign.py my_campaign --turbo       # faster, rougher pictures (smaller graphics cards)

Safe to run again: pictures already drawn are kept, and an existing music choice is not replaced.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_art import venv_python  # noqa: E402


def art_python() -> Path | None:
    """The environment with the picture libraries: AMELIA_ART_PYTHON if set, else ./venv-art."""
    path = Path(os.environ.get("AMELIA_ART_PYTHON") or venv_python())
    return path if path.exists() else None


def steps(folder: Path, *, art: bool, music: bool, turbo: bool) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """(what to run, what is left out and why)."""
    yml = folder / "campaign.yaml"
    campaign = yaml.safe_load(yml.read_text("utf-8")) or {}
    py, tools = sys.executable, ROOT / "tools"
    run = [("Check names and links", [py, str(tools / "import_adventure.py"), "--check-campaign", str(folder)])]
    skipped = []
    if (folder / "_claude_import" / "fulltext.txt").exists():
        run.append(("Check against the book", [py, str(tools / "claude_import_checks.py"), str(folder)]))
    run.append(("Check the story can be finished", [py, str(tools / "story_flow_check.py"), str(yml)]))
    if art:
        drawer = art_python()
        if drawer:
            cmd = [str(drawer), str(tools / "scene_art.py"), str(yml), "--model", "turbo" if turbo else "sdxl"]
            if not (folder / "art" / "cover.png").exists():
                cmd.append("--cover")
            run.append(("Draw the pictures", cmd))
        else:
            skipped.append("Pictures: run `python tools/setup_art.py` once, then run this again.")
    if music:
        if campaign.get("music"):
            skipped.append("Music: this campaign already has music, which was kept.")
        else:
            run.append(("Choose and download music", [py, str(tools / "music_fetch.py"), str(yml)]))
    return run, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", help="folder name under campaigns/, or a path to the folder")
    ap.add_argument("--no-art", action="store_true")
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument("--turbo", action="store_true")
    args = ap.parse_args()
    folder = Path(args.campaign)
    if not (folder / "campaign.yaml").exists():
        folder = ROOT / "campaigns" / args.campaign
    if not (folder / "campaign.yaml").exists():
        print(f"No campaign.yaml for {args.campaign!r}. Import the book first.")
        return 1
    run, skipped = steps(folder.resolve(), art=not args.no_art, music=not args.no_music, turbo=args.turbo)
    results = []
    for title, cmd in run:
        print(f"\n=== {title} ===", flush=True)
        results.append((title, subprocess.run(cmd, cwd=ROOT).returncode == 0))
    print("\n=== Summary ===")
    for title, ok in results:
        print(f"  {'OK             ' if ok else 'NEEDS ATTENTION'}  {title}")
    for note in skipped:
        print(f"  SKIPPED          {note}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
