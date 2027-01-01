"""Download the read-aloud voices for other languages. A language shows up on the campaign screen once it has one.

    python tools/fetch_language_voices.py es fr     # Spanish and French
    python tools/fetch_language_voices.py all       # every language (about 1.5 GB)

Run it with the game's own Python (venv). Safe to run again: files already there are skipped. See docs/LANGUAGES.md.
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.core.tts_piper import (_BANK_NARRATOR_VOICES, _FAMILY_NEEDS, _RETIRED_VOICE_FILES, _VOICES,  # noqa: E402
                                _lang_family)

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve"
# Voices retrained upstream into a form this game cannot speak are fetched as they were before. The Chinese voice of
# 2026-12-28 needs the much larger g2pW add-on; this revision is the one before it.
PINNED = {"zh_CN-huayan-medium": "6992629d6fdfcf57cbf19cae34e747a532a390f6"}
DEST = ROOT / "data" / "tts" / "piper"
LANGUAGES = {"es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
             "ja": "Japanese", "zh": "Chinese", "ko": "Korean", "ru": "Russian"}
NEEDS_VERSION = {"unicode_rbnf": "unicode_rbnf==2.4.0", "pyopenjtalk": "pyopenjtalk-plus==0.4.1.post11"}


def voices_for(code: str) -> list[str]:
    """The voice files for one language, taken from the engine's own table so the two cannot disagree."""
    stems = [v.split("#")[0] for v in [*_VOICES, *_BANK_NARRATOR_VOICES]]
    return list(dict.fromkeys(s for s in stems if _lang_family(s) == code and s not in _RETIRED_VOICE_FILES))


def fetch(key: str) -> bool:
    lang, name, quality = key.split("-")
    for ext in ("onnx", "onnx.json"):
        target = DEST / f"{key}.{ext}"
        if target.exists() and target.stat().st_size > 0:
            print(f"have {target.name}")
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            urllib.request.urlretrieve(f"{BASE}/{PINNED.get(key, 'main')}/{lang.split('_')[0]}/{lang}/{name}/{quality}/{key}.{ext}", tmp)
            tmp.replace(target)
            print(f"ok   {target.name}")
        except Exception as exc:  # network trouble: report and carry on
            tmp.unlink(missing_ok=True)
            print(f"FAIL {target.name}: {exc}")
            return False
    return True


def main(args: list[str]) -> int:
    codes = list(LANGUAGES) if args == ["all"] else args
    if not codes or any(c not in LANGUAGES for c in codes):
        print(__doc__)
        print("Languages:", ", ".join(f"{c} ({n})" for c, n in LANGUAGES.items()))
        return 2
    DEST.mkdir(parents=True, exist_ok=True)
    failed = [k for c in codes for k in voices_for(c) if not fetch(k)]
    for c in codes:
        needs = _FAMILY_NEEDS.get(c)
        if needs and subprocess.run([sys.executable, "-m", "pip", "install", NEEDS_VERSION[needs]]).returncode:
            failed.append(needs)
    if failed:
        print("Did not install:", ", ".join(failed), "- run the same command again.")
        return 1
    print("Done. Open the campaign screen again: " + ", ".join(LANGUAGES[c] for c in codes) + " can now be chosen.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
