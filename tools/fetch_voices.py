"""Download the "Read to me" narration voices (Piper, from rhasspy/piper-voices on Hugging Face) into data/tts/piper.

    python tools/fetch_voices.py            # the standard set (about 650 MB, once)
    python tools/fetch_voices.py --small    # three voices only (about 190 MB)

Safe to run again: files that are already there are skipped. The game plays fine without voices (no spoken narration).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
SMALL = ["en_GB-alan-medium", "en_GB-alba-medium", "en_GB-northern_english_male-medium"]
STANDARD = SMALL + ["en_GB-cori-medium", "en_GB-jenny_dioco-medium",
                    "en_US-amy-medium", "en_US-lessac-medium", "en_US-ryan-medium", "en_US-joe-medium", "en_US-kristin-medium"]
DEST = Path(__file__).resolve().parent.parent / "data" / "tts" / "piper"


def fetch(key: str) -> bool:
    lang = key.split("-")[0]
    family = lang.split("_")[0]
    name, quality = key.split("-")[1], key.split("-")[2]
    ok = True
    for ext in ("onnx", "onnx.json"):
        target = DEST / f"{key}.{ext}"
        if target.exists() and target.stat().st_size > 0:
            print(f"have {target.name}")
            continue
        url = f"{BASE}/{family}/{lang}/{name}/{quality}/{key}.{ext}"
        try:
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
            print(f"ok   {target.name}")
        except Exception as exc:  # network trouble: report and carry on
            ok = False
            print(f"FAIL {target.name}: {exc}")
    return ok


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    keys = SMALL if "--small" in sys.argv else STANDARD
    failed = [k for k in keys if not fetch(k)]
    if failed:
        print("Some voices did not download:", ", ".join(failed), "- run this again later; the game works without them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
