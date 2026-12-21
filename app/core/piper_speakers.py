"""Per-speaker gender for Piper multi-speaker voice banks.

VCTK (109 speakers), LibriTTS-R (904), ARCTIC, L2-ARCTIC, ARU and SEMAINE
each ship as one model file with no gender labels. The NPC voice caster
needs gender to keep a female character from ever drawing a male voice, so
we synthesise one short clip per speaker and classify by fundamental
frequency -- male voices cluster around 90-140 Hz, female around 170-230,
with a wide gap between. Verified against VCTK's published speaker table.

The result is cached next to the voice files as `_speaker_genders.json`
(keyed by bank id). Built once in the warm-up thread -- a couple of
minutes for LibriTTS's ~900 speakers -- then just loaded.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_NAME = "_speaker_genders.json"
_F0_SPLIT_HZ = 155.0
# Short on purpose -- ~1s of voiced speech is plenty for a stable median F0,
# and this runs once per speaker across ~1,000 of them.
_PHRASE = "The road runs on beneath a grey and heavy sky."


def _median_f0(sig, sr: int) -> float:
    """Median fundamental frequency over the voiced frames of `sig`
    (int16 mono). 0.0 if nothing voiced was found."""
    import numpy as np

    x = np.asarray(sig, dtype=np.float32)
    peak = float(np.abs(x).max() or 1.0)
    x = x / peak
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 320.0), int(sr / 70.0)
    vals: list[float] = []
    for i in range(0, max(0, len(x) - frame), hop):
        f = x[i:i + frame]
        if float(np.sqrt((f * f).mean())) < 0.04:      # silence
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[frame - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        if len(seg) == 0:
            continue
        k = lo + int(np.argmax(seg))
        if ac[k] / ac[0] < 0.3:                         # unvoiced frame
            continue
        vals.append(sr / k)
    if not vals:
        return 0.0
    return float(np.median(vals))


def probe_bank_genders(voice) -> dict[str, str]:
    """{speaker-name -> 'male'|'female'} for one loaded multi-speaker
    PiperVoice. An unclassifiable speaker defaults to 'male' (the larger
    half of every bank, and the safer miss for a narrator-ish line)."""
    from piper.config import SynthesisConfig
    import numpy as np

    sr = int(voice.config.sample_rate)
    smap = dict(getattr(voice.config, "speaker_id_map", {}) or {})
    out: dict[str, str] = {}
    for name, sid in smap.items():
        try:
            chunks = list(voice.synthesize(
                _PHRASE, SynthesisConfig(speaker_id=int(sid))))
            audio = (np.concatenate([c.audio_int16_array for c in chunks])
                     if chunks else np.zeros(0, dtype=np.int16))
            f0 = _median_f0(audio, sr)
            out[str(name)] = "female" if f0 >= _F0_SPLIT_HZ else "male"
        except Exception as exc:  # pragma: no cover - one bad speaker
            logger.debug("gender probe failed for speaker %s: %s", name, exc)
            out[str(name)] = "male"
    return out


def load_cache(voices_dir) -> dict[str, dict[str, str]]:
    p = Path(voices_dir) / CACHE_NAME
    try:
        return json.loads(p.read_text()) if p.is_file() else {}
    except Exception:  # pragma: no cover
        return {}


def save_cache(voices_dir, data: dict) -> None:
    try:
        (Path(voices_dir) / CACHE_NAME).write_text(
            json.dumps(data, sort_keys=True))
    except Exception as exc:  # pragma: no cover
        logger.warning("could not write %s: %s", CACHE_NAME, exc)
