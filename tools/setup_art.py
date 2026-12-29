"""One-time setup for picture generation: makes ./venv-art and installs what tools/scene_art.py needs.

    python tools/setup_art.py              # Linux or Windows with an NVIDIA graphics card
    python tools/setup_art.py --dry-run    # only show what would be run

Needs about 7 GB of disk for the libraries now, and about 7 GB more for the image models the first time pictures
are drawn. Tested on a 16 GB card.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / "venv-art"
TORCH = ["torch==2.14.1", "torchvision==0.29.1"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"


def venv_python(venv: Path = VENV) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def commands() -> list[list[str]]:
    py = str(venv_python())
    cmds = [] if venv_python().exists() else [[sys.executable, "-m", "venv", str(VENV)]]
    return cmds + [
        [py, "-m", "pip", "install", "--upgrade", "pip"],
        [py, "-m", "pip", "install", *TORCH, "--index-url", TORCH_INDEX],
        [py, "-m", "pip", "install", "-r", str(ROOT / "tools" / "requirements-art.txt")],
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        print("Python 3.11, 3.12 or 3.13 is needed.")
        return 1
    if not shutil.which("nvidia-smi"):
        print("No NVIDIA graphics card was found (nvidia-smi is missing). Pictures need one. "
              "You can still import and play without pictures.")
        if not args.dry_run:
            return 1
    for cmd in commands():
        print("> " + " ".join(cmd))
        if not args.dry_run and subprocess.run(cmd).returncode:
            print("That step failed. Check your internet connection and run this again.")
            return 1
    if not args.dry_run:
        check = [str(venv_python()), "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"]
        if subprocess.run(check).returncode:
            print("Installed, but the graphics card is not usable yet. Update the NVIDIA driver and try again.")
            return 1
        print("Picture generation is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
