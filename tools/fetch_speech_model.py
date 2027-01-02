#!/usr/bin/env python3
"""Download the speech-to-text model (faster-whisper) once, into data/stt/<name>.

    python3 tools/fetch_speech_model.py            # "base": about 150 MB, many languages
    python3 tools/fetch_speech_model.py small      # about 490 MB, hears better, slower
    (then set `stt.model` in config.yaml to the same name)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str]) -> int:
    name = argv[0] if argv else "base"
    if name.startswith("-"):
        print(__doc__)
        return 0
    try:
        from faster_whisper import download_model
    except ImportError:
        print("faster-whisper is not installed; speech to text stays off.")
        return 1
    target = ROOT / "data" / "stt" / name
    if (target / "model.bin").is_file():
        print(f"Speech model already present: {target}")
        return 0
    try:
        download_model(name, output_dir=str(target))
    except Exception as e:  # no internet, bad name: the game runs without it
        print(f"The speech model did not download: {e}")
        return 1
    print(f"Speech model saved to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
