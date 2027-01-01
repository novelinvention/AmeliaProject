"""Piper text-to-speech backend -- an alternative to the Kokoro engine in
app/core/tts.py, selected with `tts.engine: piper` in config.yaml.

Why it exists: Kokoro's ONNX model runs an LSTM through cuDNN, and cuDNN 9
(what every current onnxruntime-gpu is built against) dropped NVIDIA Pascal
support -- so on a Pascal box Kokoro is stuck on CPU at ~1.5x realtime.
Piper is built for fast CPU realtime (~12x on a modern Xeon here), so
narration synthesis stops being something the player waits on.

This class is self-contained and mirrors TTSEngine's public surface
exactly (`available`, `status`, `list_voices`, `valid_voice`, `warm`,
`synthesize`, `synthesize_narration`, `.cfg`). main.py picks between the
two from `cfg.tts.engine`; neither backend imports or touches the other,
so reverting is: set `engine: kokoro`, restart.

Voice files (`<id>.onnx` + `<id>.onnx.json`) live under `tts.piper_voices_dir`
(default data/tts/piper/) and are fetched with:
    python -m piper.download_voices <id> --download-dir data/tts/piper
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json as _json
import logging
from collections import OrderedDict
import threading
import time
from pathlib import Path

from app.core.tts import (  # shared helpers
    apply_pronunciations, PRONUNCIATION_VERSION, pron_cache_key, clean_for_speech, displayable, load_tts_prefs, split_pause_fragments, _PAUSE_GAP_MS,
)

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 22050  # most bundled medium/high voices; NOT all -- see _resample_int16


def _resample_int16(audio, src_sr: int, dst_sr: int):
    """Linear-interpolation resample of int16 mono audio to `dst_sr`. Not
    every Piper voice this project bundles is natively _SAMPLE_RATE
    (confirmed: fr_FR-tom-medium is 44100 Hz; de_DE-kerstin-low and
    it_IT-riccardo-x_low are 16000 Hz) -- called from _synth_raw right
    after synthesis so every voice's output lands on one common rate
    before the pause-silence and multi-voice concatenation math (both
    keyed to _SAMPLE_RATE) ever sees it. No anti-aliasing filter, but the
    non-_SAMPLE_RATE voices here are already the lowest quality tier
    Piper offers, so the extra softening isn't perceptible against their
    own quality ceiling."""
    import numpy as np
    if src_sr == dst_sr or audio.size == 0:
        return audio
    n_dst = max(0, int(round(audio.shape[0] * dst_sr / src_sr)))
    if n_dst == 0:
        return np.zeros(0, dtype=np.int16)
    x_src = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
    x_dst = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    resampled = np.interp(x_dst, x_src, audio.astype(np.float32))
    return np.clip(resampled, -32768, 32767).astype(np.int16)


# ---- named single-speaker voices ---------------------------------------
# These are what the UI voice picker offers (the narrator voice). `tone`
# feeds the same coarse bucket VoiceCast uses for Kokoro (gruff / bright /
# regal / "" = neutral). An entry whose .onnx is missing is silently
# dropped. Fetch with tools/fetch_piper_voices.sh.
_VOICES: dict[str, dict] = {
    # English (UK)
    "en_GB-alan-medium": {"label": "Alan (UK)", "language": "English (UK)",
                          "gender": "male", "tone": "", "recommended": True},
    "en_GB-northern_english_male-medium": {
        "label": "Northern English Male (UK)", "language": "English (UK)",
        "gender": "male", "tone": "gruff", "recommended": False},
    "en_GB-alba-medium": {"label": "Alba (UK, Scottish)", "language": "English (UK)",
                          "gender": "female", "tone": "", "recommended": True},
    "en_GB-cori-medium": {"label": "Cori (UK)", "language": "English (UK)",
                          "gender": "female", "tone": "", "recommended": False},
    "en_GB-jenny_dioco-medium": {"label": "Jenny (UK)", "language": "English (UK)",
                                 "gender": "female", "tone": "", "recommended": False},
    # English (US)
    "en_US-lessac-medium": {"label": "Lessac (US)", "language": "English (US)",
                            "gender": "male", "tone": "", "recommended": False},
    "en_US-ryan-medium": {"label": "Ryan (US)", "language": "English (US)",
                          "gender": "male", "tone": "bright", "recommended": False},
    "en_US-ryan-high": {"label": "Ryan HQ (US)", "language": "English (US)",
                        "gender": "male", "tone": "bright", "recommended": False},
    "en_US-hfc_male-medium": {"label": "HFC Male (US)", "language": "English (US)",
                              "gender": "male", "tone": "", "recommended": False},
    "en_US-joe-medium": {"label": "Joe (US)", "language": "English (US)",
                         "gender": "male", "tone": "", "recommended": False},
    "en_US-john-medium": {"label": "John (US)", "language": "English (US)",
                          "gender": "male", "tone": "", "recommended": False},
    "en_US-norman-medium": {"label": "Norman (US)", "language": "English (US)",
                            "gender": "male", "tone": "gruff", "recommended": False},
    "en_US-bryce-medium": {"label": "Bryce (US)", "language": "English (US)",
                           "gender": "male", "tone": "", "recommended": False},
    "en_US-mike-medium": {"label": "Mike (US)", "language": "English (US)",
                          "gender": "male", "tone": "", "recommended": False},
    "en_US-kusal-medium": {"label": "Kusal (US)", "language": "English (US)",
                           "gender": "male", "tone": "", "recommended": False},
    "en_US-sam-medium": {"label": "Sam (US)", "language": "English (US)",
                         "gender": "male", "tone": "", "recommended": False},
    "en_US-reza_jorarlis-medium": {"label": "Reza (US)", "language": "English (US)",
                                  "gender": "male", "tone": "", "recommended": False},
    "en_US-hfc_female-medium": {"label": "HFC Female (US)", "language": "English (US)",
                                "gender": "female", "tone": "", "recommended": True},
    "en_US-amy-medium": {"label": "Amy (US)", "language": "English (US)",
                         "gender": "female", "tone": "", "recommended": False},
    "en_US-kristin-medium": {"label": "Kristin (US)", "language": "English (US)",
                             "gender": "female", "tone": "", "recommended": False},
    "en_US-ljspeech-medium": {"label": "LJSpeech (US)", "language": "English (US)",
                              "gender": "female", "tone": "", "recommended": False},

    # Non-English -- several per language the "Narrator responds in"
    # campaign-creation dropdown offers (templates/index.html / app/world/
    # language_settings.py), so a translated campaign's narration can
    # actually be spoken in that language instead of read aloud in an
    # English voice. Fetch with tools/fetch_piper_voices.sh.
    #
    # Confirmed real, live: a male/female PAIR per language is not enough
    # -- once the narrator claims one, exactly ONE voice is left for the
    # entire rest of the cast, so every NPC (any name, any gender) in a
    # Spanish campaign came out in that same single remaining voice, with
    # identical color-coding to match (both keyed off voice id, see
    # static/js/app.js's _voiceColor). Several languages now carry 3-5
    # voices so NPC casting actually has somewhere to go.
    #
    # Gender is NOT assumed from the voice's name -- several of these
    # measure the opposite of what the name suggests (ru_RU-dmitri reads
    # female; es_MX-ald and es_MX-claude both read female too) -- every
    # entry below was pitch-probed against its own real synthesized audio
    # (same method as app/core/piper_speakers.py's bank-speaker probe: median
    # F0 over voiced frames, female >= 155Hz) before being trusted.
    "es_ES-davefx-medium": {"label": "Davefx (ES)", "language": "Spanish",
                            "gender": "male", "tone": "", "recommended": True},
    "es_ES-carlfm-x_low": {"label": "Carlfm (ES)", "language": "Spanish",
                           "gender": "male", "tone": "", "recommended": False},
    "es_ES-carlfm-medium": {"label": "Carlfm (ES)", "language": "Spanish",
                            "gender": "male", "tone": "", "recommended": False},
    "es_AR-daniela-high": {"label": "Daniela (AR)", "language": "Spanish",
                           "gender": "female", "tone": "", "recommended": False},
    "es_MX-ald-medium": {"label": "Ald (MX)", "language": "Spanish",
                         "gender": "female", "tone": "", "recommended": False},
    "es_MX-claude-high": {"label": "Claude (MX)", "language": "Spanish",
                          "gender": "female", "tone": "", "recommended": False},
    "fr_FR-siwis-medium": {"label": "Siwis (FR)", "language": "French",
                           "gender": "female", "tone": "", "recommended": True},
    "fr_FR-tom-medium": {"label": "Tom (FR)", "language": "French",
                         "gender": "male", "tone": "", "recommended": False},
    "fr_FR-gilles-low": {"label": "Gilles (FR)", "language": "French",
                         "gender": "male", "tone": "", "recommended": False},
    "fr_FR-gilles-medium": {"label": "Gilles (FR)", "language": "French",
                            "gender": "male", "tone": "", "recommended": False},
    # fr_FR-mls_1840-low was tried and dropped: reproducibly synthesizes
    # some short phrases at 5x+ their expected duration (e.g. "Bonjour,
    # bienvenue." -> 10+ seconds) -- a real instability in this specific
    # anonymous-speaker upstream voice, not a bug in this project's code.
    "de_DE-thorsten-medium": {"label": "Thorsten (DE)", "language": "German",
                              "gender": "male", "tone": "", "recommended": True},
    "de_DE-kerstin-low": {"label": "Kerstin (DE)", "language": "German",
                          "gender": "female", "tone": "", "recommended": False},
    "de_DE-karlsson-low": {"label": "Karlsson (DE)", "language": "German",
                           "gender": "male", "tone": "", "recommended": False},
    "de_DE-ramona-low": {"label": "Ramona (DE)", "language": "German",
                         "gender": "female", "tone": "", "recommended": False},
    "it_IT-paola-medium": {"label": "Paola (IT)", "language": "Italian",
                           "gender": "female", "tone": "", "recommended": True},
    # riccardo is the only Italian male voice upstream at all, at the
    # lowest quality tier -- not a downgrade from some medium option.
    "it_IT-riccardo-x_low": {"label": "Riccardo (IT)", "language": "Italian",
                             "gender": "male", "tone": "", "recommended": False},
    "it_IT-serena-medium": {"label": "Serena (IT)", "language": "Italian",
                            "gender": "female", "tone": "", "recommended": False},
    # No Portuguese female single-speaker voice exists upstream at all --
    # every named voice here is male.
    "pt_BR-faber-medium": {"label": "Faber (BR)", "language": "Portuguese",
                           "gender": "male", "tone": "", "recommended": True},
    "pt_BR-cadu-medium": {"label": "Cadu (BR)", "language": "Portuguese",
                          "gender": "male", "tone": "", "recommended": False},
    "pt_BR-jeff-medium": {"label": "Jeff (BR)", "language": "Portuguese",
                          "gender": "male", "tone": "", "recommended": False},
    # Only one usable zh_CN voice: the others (chaowen, xiao_ya) need the
    # piper-tts[zh] extra (g2pW + transformers -- a heavy, torch-scale
    # dependency for 2 more voices), which this project deliberately
    # doesn't pull in. Confirmed by hand: huayan pitch-probes female; the
    # other two fail to synthesize at all without that extra.
    "zh_CN-huayan-medium": {"label": "Huayan (CN)", "language": "Mandarin",
                            "gender": "female", "tone": "", "recommended": True},
    # KSS ("Korean Single Speaker Speech") is a well-documented female corpus
    # -- the only Korean voice upstream at all, full stop. A Korean
    # campaign's NPCs fall back to the English pool (see PiperTTSEngine.
    # _pick_voice) once the narrator claims this one -- there's nothing
    # else in this language to give them.
    "ko_KR-kss-medium": {"label": "KSS (KR)", "language": "Korean",
                         "gender": "female", "tone": "", "recommended": True},
    "ru_RU-irina-medium": {"label": "Irina (RU)", "language": "Russian",
                           "gender": "female", "tone": "", "recommended": True},
    "ru_RU-denis-medium": {"label": "Denis (RU)", "language": "Russian",
                           "gender": "male", "tone": "", "recommended": False},
    # Measures female by pitch despite the name -- see this dict's own
    # header comment.
    "ru_RU-dmitri-medium": {"label": "Dmitri (RU)", "language": "Russian",
                            "gender": "female", "tone": "", "recommended": False},
    "ru_RU-ruslan-medium": {"label": "Ruslan (RU)", "language": "Russian",
                            "gender": "male", "tone": "", "recommended": False},
}

# ---- narrator-eligible voices living inside a multi-speaker bank file ---
# Japanese has exactly one usable upstream voice at all
# (ja_JA-hi_fi_captain-medium), and it ships as a 2-speaker file rather than
# two separate single-speaker ones -- its own speaker map is literally
# {"female": 0, "male": 1}. Everything that resolves a bank/speaker id
# (_bank_and_speaker, _voice_file, _voice_exists, _gender_of, _load_voice,
# _synth_raw) already works on a "<bank>#<speaker>" id with no changes; the
# only gap is that _known_ids() (the UI picker / narrator pool) only ever
# looked at _VOICES. This table plugs that one gap -- gender is deliberately
# left for _gender_of's existing pitch-probe to fill in, same as any other
# bank speaker, rather than hardcoded here.
_BANK_NARRATOR_VOICES: dict[str, dict] = {
    "ja_JP-hi_fi_captain-medium#female": {
        "label": "Hi-Fi Captain (JA, Female)", "language": "Japanese", "recommended": True},
    "ja_JP-hi_fi_captain-medium#male": {
        "label": "Hi-Fi Captain (JA, Male)", "language": "Japanese", "recommended": False},
    "ja_JA-hi_fi_captain-medium#female": {
        "label": "Hi-Fi Captain (JA, Female)", "language": "Japanese", "recommended": True},
    "ja_JA-hi_fi_captain-medium#male": {
        "label": "Hi-Fi Captain (JA, Male)", "language": "Japanese", "recommended": False},
}

# ---- multi-speaker banks -------------------------------------------------
# One .onnx file, many voices selected by speaker id. Per-speaker gender is
# probed once by pitch and cached (app/core/piper_speakers.py). A cast
# voice id from a bank looks like  "en_GB-vctk-medium#p225". NPC casting
# only, NOT in the UI picker/narrator pool -- EXCEPT ja_JA-hi_fi_captain,
# whose 2 speakers are also whitelisted as narrator choices via
# _BANK_NARRATOR_VOICES above (see that table's comment for why).
_MULTI_BANKS: dict[str, dict] = {
    "en_GB-vctk-medium":       {"language": "English (UK)"},   # 109 speakers
    "en_US-libritts_r-medium": {"language": "English (US)"},   # 904
    "en_US-arctic-medium":     {"language": "English (US)"},   # 18
    "en_US-l2arctic-medium":   {"language": "English"},        # 24
    "en_GB-aru-medium":        {"language": "English (UK)"},   # 12
    "en_GB-semaine-medium":    {"language": "English (UK)"},   # 4
    "ja_JA-hi_fi_captain-medium": {"language": "Japanese"},    # 2 (female/male)
    "ja_JP-hi_fi_captain-medium": {"language": "Japanese"},    # 2 (female/male)
}
_BANK_SEP = "#"

#: Kokoro's default_voice id ("bm_lewis") is meaningless here; fall back to this.
_FALLBACK_DEFAULT = "en_GB-alan-medium"


def _bank_and_speaker(vid: str) -> tuple[str, str | None]:
    """('en_GB-vctk-medium#p225') -> ('en_GB-vctk-medium', 'p225');
    a plain single-speaker id -> (id, None)."""
    if _BANK_SEP in vid:
        stem, spk = vid.split(_BANK_SEP, 1)
        return stem, spk
    return vid, None


def _lang_family(vid: str) -> str:
    """Two-letter Piper language-family code for any voice id, plain or
    bank-qualified: 'es_ES-davefx-medium' -> 'es',
    'ja_JA-hi_fi_captain-medium#female' -> 'ja'. Keeps NPC casting (see
    PiperTTSEngine._pick_voice) and the frontend's campaign-language
    default-voice pick inside the SAME language as the narrator -- with
    English and non-English voices now sharing one pool, nothing else
    stops a German narrator from handing an English-sounding voice to an
    NPC (or vice versa)."""
    stem, _ = _bank_and_speaker(vid)
    return stem.split("-", 1)[0].split("_", 1)[0].lower()


def _voice_meta(vid: str, gender: str | None = None) -> dict:
    v = _VOICES.get(vid) or _BANK_NARRATOR_VOICES.get(vid, {})
    return {
        "id": vid,
        "label": v.get("label", vid),
        "language": v.get("language", "Other"),
        "lang_code": _lang_family(vid),
        "gender": gender or v.get("gender", "other"),
        "recommended": bool(v.get("recommended")),
    }


#: Extra library a language family's voices need before they can speak (piper-tts alone covers the rest).
_FAMILY_NEEDS = {"zh": "unicode_rbnf", "ja": "pyopenjtalk"}

#: Voice files no longer published upstream under these names (checked 2026-12-31). Copies already on disk still play;
#: the downloaders fetch their replacements, listed above.
_RETIRED_VOICE_FILES = {"es_ES-carlfm-x_low", "fr_FR-gilles-low", "ja_JA-hi_fi_captain-medium"}


class PiperTTSEngine:
    """Lazy, thread-safe. One PiperVoice per voice id, loaded on first use,
    plus the same on-disk WAV cache the Kokoro engine uses (distinct key
    prefix so switching engines never serves a stale clip)."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.cache_dir = Path(cfg.cache_dir)
        self.voices_dir = Path(getattr(cfg, "piper_voices_dir", "data/tts/piper"))
        self._voices: dict[str, object] = {}
        self._load_lock = threading.Lock()
        self._load_error: str | None = None
        self._inflight: dict[str, asyncio.Future] = {}
        #: campaign_id -> {speaker-name-lower -> voice id}. Keeps a character
        #: sounding the same across every turn and session -- persisted to
        #: disk (see _load_persisted_cast/_save_persisted_cast) because
        #: `_cast_ids()`'s pool grows for the first couple of minutes after
        #: every process start as the multi-speaker banks' background
        #: gender-probe finishes each one (see _cast_ids, _start_gender_probe).
        #: Without persistence, the SAME (campaign, speaker) key's hash-based
        #: pick lands on a different candidate whenever the pool size at
        #: pick time differs from a prior run -- confirmed real: a character
        #: cast in the first two minutes after a restart (a small pool of
        #: just the named voices) can come back a different voice than the
        #: session before, once the full ~1,000-voice multi-speaker pool has
        #: warmed up. Mirrors app/core/voice_cast.VoiceCast's per-process
        #: persistence, extended here to survive a restart too.
        self._cast_cache: dict[int, dict[str, str]] = {}
        #: campaign_id -> set of voice ids already given to some speaker in
        #: this campaign, so two DIFFERENT characters cast in two SEPARATE
        #: narration calls don't collide onto the same voice (the `used`
        #: parameter _pick_voice also takes is only this one call's segments
        #: -- this set is the campaign-wide backstop, loaded/saved with
        #: _cast_cache above).
        self._cast_used: dict[int, set[str]] = {}
        #: campaign_ids already hydrated from the on-disk cast-cache file
        #: this process -- avoids re-reading the file on every pick.
        self._cast_loaded: set[int] = set()
        #: serializes the check-then-compute-then-write below (_pick_voice)
        #: across concurrent narration calls -- see that method's own comment.
        self._cast_pick_lock = threading.Lock()
        #: bank id -> {speaker-name -> "male"|"female"}, from pitch probing
        #: (app/core/piper_speakers.py), and bank id -> {name -> speaker_id}
        #: from the model json. Both filled lazily / at warm.
        self._gender_maps: dict[str, dict[str, str]] = {}
        self._speaker_ids: dict[str, dict[str, int]] = {}
        self._gender_probe_lock = threading.Lock()
        self._gender_probe_started = False
        #: (voice id, speed, spoken text) -> int16 audio. A line that was rendered while the narration was still being
        #: written (warm_draft) is served from here when the finished text is rendered. LRU, ~100 KB per entry.
        self._raw_cache: "OrderedDict[tuple, object]" = OrderedDict()
        self._raw_lock = threading.Lock()
        #: one render at a time: the phonemizer (espeak) is not safe to call from several threads at once.
        self._synth_lock = threading.Lock()

        self._import_ok = False
        if cfg.enabled:
            try:
                import piper  # noqa: F401
                import soundfile  # noqa: F401
                self._import_ok = True
            except Exception as exc:  # pragma: no cover - env dependent
                self._load_error = f"piper-tts / soundfile not installed: {exc}"
                logger.warning("Piper TTS disabled -- %s", self._load_error)

    # ---- availability ----------------------------------------------------

    def _voice_file(self, vid: str) -> Path:
        stem, _ = _bank_and_speaker(vid)
        return self.voices_dir / f"{stem}.onnx"

    def _known_ids(self) -> list[str]:
        """The named single-speaker voices whose files are present, plus any
        narrator-eligible bank speaker (_BANK_NARRATOR_VOICES) whose bank
        file and speaker actually exist. This is the UI picker's list and
        the narrator-voice pool -- deliberately NOT the big multi-speaker
        cast (see `_cast_ids`)."""
        ids = [v for v in _VOICES if self._installed(v)]
        ids += [v for v in _BANK_NARRATOR_VOICES if self._installed(v) and self._voice_exists(v)]
        return ids

    def _installed(self, vid: str) -> bool:
        """Can this voice speak: its model and settings files are both there and not empty, and so is any extra
        library its language needs. The campaign screen offers a language only when one of its voices passes."""
        model = self._voice_file(vid)
        needs = _FAMILY_NEEDS.get(_lang_family(vid))
        if needs and importlib.util.find_spec(needs) is None:
            return False
        return all(f.is_file() and f.stat().st_size > 0 for f in (model, Path(f"{model}.json")))

    def _present_banks(self) -> list[str]:
        return [b for b in _MULTI_BANKS if (self.voices_dir / f"{b}.onnx").is_file()]

    def _speaker_map(self, bank: str) -> dict[str, int]:
        """{speaker-name -> speaker_id} for a bank, read once from its json."""
        m = self._speaker_ids.get(bank)
        if m is not None:
            return m
        try:
            j = _json.loads((self.voices_dir / f"{bank}.onnx.json").read_text())
            m = {str(k): int(v) for k, v in (j.get("speaker_id_map") or {}).items()}
        except Exception:  # pragma: no cover
            m = {}
        self._speaker_ids[bank] = m
        return m

    def _cast_ids(self) -> list[str]:
        """Every voice the NPC caster may draw on right now: the named
        single-speaker voices plus one id per speaker in each multi-speaker
        bank whose gender map is READY (probed, or loaded from cache).
        Banks still being probed are simply not offered yet."""
        ids = self._known_ids()
        for bank in self._present_banks():
            if self._gender_maps.get(bank):
                ids.extend(f"{bank}{_BANK_SEP}{n}" for n in self._speaker_map(bank))
        return ids

    def _start_gender_probe(self) -> None:
        """Kick off the (slow, one-time) bank gender probe in the
        background if it hasn't run. Non-blocking; `_cast_ids` picks up
        each bank as it finishes."""
        if self._gender_probe_started or not self._present_banks():
            return
        self._gender_probe_started = True
        threading.Thread(target=self._ensure_gender_maps, name="piper-gender-probe",
                         daemon=True).start()

    def _gender_of(self, vid: str) -> str:
        bank, spk = _bank_and_speaker(vid)
        if spk is None:
            return _VOICES.get(vid, {}).get("gender", "other")
        return self._gender_maps.get(bank, {}).get(spk, "male")

    def _tone_of(self, vid: str) -> str:
        bank, spk = _bank_and_speaker(vid)
        return _VOICES.get(vid, {}).get("tone", "") if spk is None else ""

    def _voice_exists(self, vid: str) -> bool:
        bank, spk = _bank_and_speaker(vid)
        if not self._voice_file(vid).is_file():
            return False
        return spk is None or spk in self._speaker_map(bank)

    @property
    def files_present(self) -> bool:
        return bool(self._known_ids())

    @property
    def available(self) -> bool:
        return bool(self.cfg.enabled and self._import_ok and self.files_present
                    and self._load_error is None)

    def _default_voice(self) -> str:
        ids = self._known_ids()
        # the player's persisted choice wins, then config.yaml, then Alan
        for want in (load_tts_prefs().get("voice"), self.cfg.default_voice):
            if want in ids:
                return want
        return _FALLBACK_DEFAULT if _FALLBACK_DEFAULT in ids else (ids[0] if ids else _FALLBACK_DEFAULT)

    def status(self) -> dict:
        cast = 0
        try:
            cast = len(self._known_ids()) + sum(
                len(self._speaker_map(b)) for b in self._present_banks())
        except Exception:  # pragma: no cover
            pass
        return {
            "enabled": bool(self.cfg.enabled),
            "available": self.available,
            "engine": "piper",
            "default_voice": self._default_voice(),
            "default_speed": float(load_tts_prefs().get("speed", 1.0) or 1.0),
            "autoread_default": bool(getattr(self.cfg, "autoread_default", True)),
            "sample_text": self.cfg.sample_text,
            "voice_count": len(self._known_ids()),      # named voices in the UI
            "cast_voice_count": cast,                   # incl. multi-speaker banks
            "error": self._load_error if not self.available else None,
        }

    # ---- model loading -------------------------------------------------

    def _load_voice(self, vid: str):
        """Load (and cache) the PiperVoice for `vid`. Multi-speaker bank
        ids share one loaded model -- keyed on the file stem, not the id."""
        stem, _ = _bank_and_speaker(vid)
        v = self._voices.get(stem)
        if v is not None:
            return v
        with self._load_lock:
            v = self._voices.get(stem)
            if v is not None:
                return v
            if not self._import_ok:
                raise RuntimeError(self._load_error or "piper-tts not installed")
            f = self.voices_dir / f"{stem}.onnx"
            if not f.is_file():
                raise RuntimeError(f"Piper voice file not found: {f}")
            from piper import PiperVoice
            t = time.time()
            use_cuda = bool(getattr(self.cfg, "piper_use_cuda", False))
            try:
                voice = PiperVoice.load(str(f), use_cuda=use_cuda)
            except Exception as exc:
                if use_cuda:
                    logger.warning("Piper CUDA load failed for %s (%s) -- CPU", stem, exc)
                    voice = PiperVoice.load(str(f), use_cuda=False)
                else:
                    raise
            try:
                sr = int(voice.config.sample_rate)
                if sr != _SAMPLE_RATE:
                    logger.info("Piper voice %s is %d Hz (native); "
                                "_synth_raw resamples it to %d Hz", stem, sr, _SAMPLE_RATE)
            except Exception:
                pass
            logger.info("Piper voice loaded: %s (%.1fs)", stem, time.time() - t)
            self._voices[stem] = voice
            return voice

    def _ensure_gender_maps(self, banks: list[str] | None = None) -> None:
        """Fill `self._gender_maps` for the given banks (default: all
        present), from the on-disk cache, probing by pitch any bank the
        cache doesn't cover yet and writing it back."""
        from app.core import piper_speakers as ps
        banks = banks if banks is not None else self._present_banks()
        cache = ps.load_cache(self.voices_dir)
        dirty = False
        for bank in banks:
            if bank in self._gender_maps:
                continue
            if bank in cache and cache[bank]:
                self._gender_maps[bank] = cache[bank]
                continue
            with self._gender_probe_lock:
                if bank in self._gender_maps:
                    continue
                try:
                    t = time.time()
                    gm = ps.probe_bank_genders(self._load_voice(bank))
                    self._gender_maps[bank] = gm
                    cache[bank] = gm
                    dirty = True
                    logger.info("Piper: probed %d speaker genders for %s (%.0fs)",
                                len(gm), bank, time.time() - t)
                except Exception as exc:  # pragma: no cover
                    logger.warning("gender probe failed for %s: %s", bank, exc)
                    self._gender_maps[bank] = {}
        if dirty:
            ps.save_cache(self.voices_dir, cache)

    def warm(self) -> None:
        """Preload the voice files at startup in a worker thread, and build
        the per-speaker gender cache for the multi-speaker banks -- a
        one-time pitch probe (~1s per 10 speakers), cached to disk, so the
        first restart after downloading LibriTTS pays a couple of minutes
        and every one after is instant."""
        ids = self._known_ids()
        if not ids:
            return
        try:
            self._load_voice(self._default_voice())
        except Exception as exc:  # pragma: no cover
            self._load_error = str(exc)
            logger.warning("Piper warm-load failed: %s", exc)
            return
        # The multi-speaker banks ARE the NPC cast -- preload those. The
        # named single-speaker voices are mostly just UI picker options and
        # load on first use (only one is the narrator per session).
        for bank in self._present_banks():
            try:
                self._load_voice(bank)
            except Exception as exc:  # pragma: no cover
                logger.debug("Piper bank %s failed to preload: %s", bank, exc)
        self._gender_probe_started = True
        try:
            self._ensure_gender_maps()
        except Exception as exc:  # pragma: no cover
            logger.warning("Piper speaker-gender warm failed: %s", exc)

    # ---- voices ------------------------------------------------------

    def list_voices(self) -> list[dict]:
        """The named single-speaker voices, for the UI narrator picker.
        Recommended first, then by gender, then label. The ~1,000
        multi-speaker bank voices are NPC-casting only and never listed,
        except the 2 whitelisted ja_JA-hi_fi_captain speakers -- gender for
        those comes from the same pitch-probe every other bank speaker
        uses (self._gender_of), not a hardcoded guess."""
        metas = [_voice_meta(v, gender=self._gender_of(v)) for v in self._known_ids()]
        metas.sort(key=lambda m: (not m["recommended"], m["gender"], m["label"]))
        return metas

    def valid_voice(self, voice: str | None) -> str:
        want = voice or self.cfg.default_voice
        return want if want in self._known_ids() else self._default_voice()

    # ---- helpers ---------------------------------------------------

    def _lead_ms(self) -> int:
        return max(0, int(getattr(self.cfg, "lead_silence_ms", 1000)))

    def _tail_ms(self) -> int:
        return max(0, int(getattr(self.cfg, "tail_silence_ms", 150)))

    def _prune_cache(self) -> None:
        try:
            files = sorted(self.cache_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            cap = self.cfg.cache_max_mb * 1024 * 1024
            while total > cap and len(files) > 1:
                victim = files.pop(0)
                total -= victim.stat().st_size
                victim.unlink(missing_ok=True)
                victim.with_suffix(".segments.json").unlink(missing_ok=True)
        except Exception:  # pragma: no cover
            logger.debug("Piper cache prune failed", exc_info=True)

    def _synth_raw_cached(self, text: str, vid: str, speed: float):
        """_synth_raw, remembering the audio for a while (see _raw_cache) and never rendering two at once."""
        key = (vid, round(float(speed), 3), text)
        with self._raw_lock:
            hit = self._raw_cache.get(key)
            if hit is not None:
                self._raw_cache.move_to_end(key)
                return hit
        with self._synth_lock:
            with self._raw_lock:
                hit = self._raw_cache.get(key)
            if hit is not None:
                return hit
            audio = self._synth_raw(text, vid, speed)
        with self._raw_lock:
            self._raw_cache[key] = audio
            while len(self._raw_cache) > 256:
                self._raw_cache.popitem(last=False)
        return audio

    def _synth_raw(self, text: str, vid: str, speed: float):
        """Return an int16 mono numpy array at _SAMPLE_RATE for one voice.
        Splits on clean_for_speech's PAUSE_MARK (originally a "--"/":" in the
        authored text) and stitches an explicit silence at each split --
        Piper's own comma prosody there was confirmed too faint/inconsistent
        to read as a real pause on its own.

        Not every bundled voice is actually 22050 Hz despite the module
        comment's assumption (confirmed real: fr_FR-tom-medium is 44100 Hz,
        de_DE-kerstin-low and it_IT-riccardo-x_low are 16000 Hz) -- a
        mismatch here would silently play that voice back at the wrong
        speed/pitch, and corrupt the pause-silence and multi-voice
        concatenation math, which is all keyed to _SAMPLE_RATE. Resampled
        to _SAMPLE_RATE right after synthesis so every caller downstream of
        this method can keep assuming one common rate."""
        import numpy as np
        from piper.config import SynthesisConfig
        bank, spk = _bank_and_speaker(vid)
        voice = self._load_voice(vid)
        native_sr = int(voice.config.sample_rate)
        sid = self._speaker_map(bank).get(spk) if spk is not None else None
        syn = SynthesisConfig(
            speaker_id=sid,
            length_scale=(1.0 / max(0.25, speed)) if abs(speed - 1.0) > 1e-3 else None,
        )
        fragments = split_pause_fragments(text) or [text]
        pieces = []
        for i, frag in enumerate(fragments):
            chunks = list(voice.synthesize(apply_pronunciations(frag, "piper"), syn))
            if chunks:
                audio = np.concatenate([c.audio_int16_array for c in chunks])
                if native_sr != _SAMPLE_RATE:
                    audio = _resample_int16(audio, native_sr, _SAMPLE_RATE)
                pieces.append(audio)
            if i < len(fragments) - 1:
                pieces.append(np.zeros(int(_SAMPLE_RATE * _PAUSE_GAP_MS / 1000), dtype=np.int16))
        if not pieces:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(pieces)

    # ---- single-voice ---------------------------------------------

    def _cache_path(self, text: str, voice: str, speed: float,
                    lead_ms: int, tail_ms: int) -> Path:
        key = hashlib.sha1(
            f"piper{PRONUNCIATION_VERSION}{pron_cache_key()}\0{voice}\0{speed:.2f}\0{lead_ms}/{tail_ms}\0{text}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.wav"

    def _synthesize_sync(self, text: str, voice: str, speed: float,
                         lead_ms: int, tail_ms: int) -> bytes:
        import numpy as np
        import soundfile as sf
        cache = self._cache_path(text, voice, speed, lead_ms, tail_ms)
        if cache.is_file():
            cache.touch()
            return cache.read_bytes()

        body = self._synth_raw(text, voice, speed)
        lead = np.zeros(int(_SAMPLE_RATE * max(0, lead_ms) / 1000), dtype=np.int16)
        tail = np.zeros(int(_SAMPLE_RATE * max(0, tail_ms) / 1000), dtype=np.int16)
        samples = np.concatenate([lead, body, tail])

        buf = io.BytesIO()
        sf.write(buf, samples, _SAMPLE_RATE, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(data)
            self._prune_cache()
        except Exception:  # pragma: no cover
            logger.debug("Piper cache write failed", exc_info=True)
        return data

    async def synthesize(self, text: str, voice: str | None = None,
                         speed: float | None = None,
                         lead_ms: int | None = None,
                         tail_ms: int | None = None) -> bytes:
        if not self.available:
            raise RuntimeError(self._load_error or "TTS is not available")
        clean = clean_for_speech(text, self.cfg.max_chars)
        if not clean:
            raise ValueError("nothing to speak")
        v = self.valid_voice(voice)
        s = min(2.0, max(0.5, float(speed if speed is not None else 1.0)))
        lead = self._lead_ms() if lead_ms is None else max(0, min(2000, int(lead_ms)))
        tail = self._tail_ms() if tail_ms is None else max(0, min(2000, int(tail_ms)))

        cache_key = str(self._cache_path(clean, v, s, lead, tail))
        existing = self._inflight.get(cache_key)
        if existing is not None:
            return await asyncio.shield(existing)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._inflight[cache_key] = fut
        try:
            data = await asyncio.to_thread(self._synthesize_sync, clean, v, s, lead, tail)
            if not fut.done():
                fut.set_result(data)
            return data
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc if isinstance(exc, Exception)
                                  else RuntimeError("synthesis cancelled"))
            raise
        finally:
            self._inflight.pop(cache_key, None)

    # ---- multi-voice narration ----------------------------------

    def _cast_cache_path(self) -> Path:
        return self.cache_dir / "cast_voices.json"

    def _load_persisted_cast(self, campaign_id: int) -> None:
        """Hydrate `self._cast_cache[campaign_id]`/`self._cast_used[campaign_id]`
        from disk, once per process. Without this, `_cast_cache` starts
        empty on every restart and every speaker gets re-picked against
        whatever multi-speaker-bank pool size happens to be ready at that
        moment (see the comment on `self._cast_cache` in __init__) -- a
        different voice than last session, for the exact same character."""
        if campaign_id in self._cast_loaded:
            return
        self._cast_loaded.add(campaign_id)
        try:
            data = _json.loads(self._cast_cache_path().read_text())
        except Exception:
            data = {}
        entry = data.get(str(campaign_id)) or {}
        cache = self._cast_cache.setdefault(campaign_id, {})
        for k, v in (entry.get("voices") or {}).items():
            cache.setdefault(k, v)
        used = self._cast_used.setdefault(campaign_id, set())
        used.update(entry.get("used") or [])

    def _save_persisted_cast(self, campaign_id: int) -> None:
        path = self._cast_cache_path()
        try:
            try:
                data = _json.loads(path.read_text())
            except Exception:
                data = {}
            data[str(campaign_id)] = {
                "voices": self._cast_cache.get(campaign_id, {}),
                "used": sorted(self._cast_used.get(campaign_id, set())),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_json.dumps(data))
        except Exception:  # pragma: no cover
            logger.warning("could not persist Piper cast-voice cache", exc_info=True)

    def _peek_voice(self, campaign_id: int, speaker: str) -> str | None:
        """The voice already assigned to `speaker`, or None if they
        haven't been cast yet -- read-only, never picks or caches a new
        one. Lets a narration MENTION of a character (not just their own
        line) be colored the same as their voice, without inventing a
        cast decision purely from a passing mention."""
        campaign_id = int(campaign_id or 0)
        self._load_persisted_cast(campaign_id)
        key = " ".join((speaker or "").strip().lower().split())
        vid = self._cast_cache.get(campaign_id, {}).get(key)
        return vid if vid and self._voice_exists(vid) else None

    def _pick_voice(self, campaign_id: int, speaker: str, narrator_voice: str,
                    npc: dict | None, used: set[str], pronoun: str | None = None) -> str:
        """Deterministic distinct voice for a speaker: gender-matched, tone-
        leaning, not the narrator's, avoiding reuse where possible, and
        stable for a given (campaign, speaker) across turns AND restarts.

        `used` is this one narration call's own already-picked voices (so
        two fragments of the SAME turn never double up); campaign-wide
        reuse-avoidance across separate turns/sessions is tracked
        separately in `self._cast_used` (persisted alongside the cache)."""
        from app.core.voice_cast import guess_gender, guess_tone
        campaign_id = int(campaign_id or 0)
        key = " ".join((speaker or "").strip().lower().split())
        self._load_persisted_cast(campaign_id)
        cache = self._cast_cache.setdefault(campaign_id, {})
        said = guess_gender(npc)
        nlang = _lang_family(narrator_voice)
        foreign = nlang != "en" and (narrator_voice in _VOICES or narrator_voice in _BANK_NARRATOR_VOICES)

        def remembered() -> str | None:
            # A saved voice of the wrong sex (picked before the profile could be read right) is not kept.
            voice = cache.get(key)
            if not voice or not self._voice_exists(voice):
                return None
            if foreign and _lang_family(voice) != nlang:
                return None             # a saved voice that cannot read this language
            bank, spk = _bank_and_speaker(voice)
            if spk is not None and spk not in self._gender_maps.get(bank, {}):
                return voice            # bank not probed yet: _gender_of would only be guessing "male"
            has = self._gender_of(voice)
            return voice if said == "unknown" or has not in ("male", "female") or has == said else None

        if remembered():
            return cache[key]
        # A cache miss falls through to a full recompute-and-write below,
        # which must be serialized: two concurrent narration calls that both
        # mention this speaker (the eager pre-warm for one turn racing a
        # client's own fetch of a DIFFERENT turn, or two party members'
        # actions overlapping) can both observe the miss before either
        # writes. `_cast_ids()`'s pool grows as background gender-probing
        # finishes each bank, so the two racers can legitimately compute
        # DIFFERENT picks -- and without a lock, whichever call's segment
        # already finished synthesizing under the first pick is stuck next
        # to a later segment (in that SAME call, sharing this cache) that
        # reads a second writer's overwrite. Confirmed live: Ruth Okafor's
        # own two dialogue fragments inside one narration turn came back in
        # two different voices this way.
        with self._cast_pick_lock:
            self._load_persisted_cast(campaign_id)
            if remembered():
                return cache[key]
            self._start_gender_probe()   # non-blocking; banks join the pool as ready
            all_ids = [v for v in self._cast_ids() if v != narrator_voice]
            if not all_ids:
                return narrator_voice
            # Keep an NPC's voice in the SAME language as the narrator --
            # with non-English voices now sharing one pool with English,
            # nothing else stops a German narrator from handing a Spanish-
            # or English-sounding voice to an NPC. A non-English language with no
            # other voice shares the narrator's: an English voice cannot read it
            # (Chinese comes out as "Chinese letter" over and over).
            ids = [v for v in all_ids if _lang_family(v) == nlang]
            if not ids:
                if foreign:
                    return narrator_voice
                ids = all_ids
            gender = guess_gender(npc, pronoun=pronoun)
            gendered = [v for v in ids if self._gender_of(v) == gender] or ids
            tone = guess_tone(npc) or ""
            toned = [v for v in gendered if self._tone_of(v) == tone and tone]
            campaign_used = self._cast_used.setdefault(campaign_id, set())
            avoid = used | campaign_used
            h = int(hashlib.sha1(f"{campaign_id}|{key}".encode()).hexdigest(), 16)
            chosen = None
            for tier in ([sorted(toned)] if toned else []) + [sorted(gendered), sorted(ids)]:
                for i in range(len(tier)):
                    cand = tier[(h + i) % len(tier)]
                    if cand not in avoid:
                        chosen = cand
                        break
                if chosen:
                    break
            if chosen is None:
                chosen = sorted(gendered)[h % len(gendered)]
            cache[key] = chosen
            campaign_used.add(chosen)
            self._save_persisted_cast(campaign_id)
            return chosen

    def _narration_cached(self, cache: Path):
        seg = cache.with_suffix(".segments.json")
        if cache.is_file() and seg.is_file():
            try:
                cache.touch()
                parsed = _json.loads(seg.read_text())
                # Old cache files are a bare `meta` array (no name_spans
                # yet) -- read those back with name_spans=[] rather than
                # treating them as a miss and re-synthesizing.
                if isinstance(parsed, list):
                    return cache.read_bytes(), parsed, []
                return cache.read_bytes(), parsed["segments"], parsed.get("name_spans", [])
            except Exception:  # pragma: no cover
                return None
        return None

    def _cache_path_narration(self, text: str, narrator_voice: str, speed: float,
                              lead_ms: int, tail_ms: int, campaign_id: int) -> Path:
        key = hashlib.sha1(
            f"piper-cast4{PRONUNCIATION_VERSION}{pron_cache_key()}\0{campaign_id}\0{narrator_voice}\0{speed:.2f}\0"
            f"{lead_ms}/{tail_ms}\0{text}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.wav"

    def _synthesize_narration_sync(self, text: str, narrator_voice: str, speed: float,
                                   lead_ms: int, tail_ms: int, npcs: list[dict],
                                   campaign_id: int,
                                   forced: dict[str, str] | None = None, warm_only: bool = False):
        """Render a narration. With `warm_only` it only renders each line into the segment cache (nothing is
        written, logged or returned) so the real render of the finished text finds them ready."""
        import numpy as np
        import soundfile as sf
        from app.core.dialogue_split import split_dialogue, find_narration_name_mentions, _norm_name
        from app.core.voice_cast import guess_gender, is_beast

        cache = self._cache_path_narration(text, narrator_voice, speed, lead_ms, tail_ms, campaign_id)
        if not warm_only:
            hit = self._narration_cached(cache)
            if hit is not None:
                return hit
        seg_cache = cache.with_suffix(".segments.json")

        npc_by_name = {_norm_name(n.get("name", "")): n for n in npcs if n.get("name")}
        # The player's own character (story mode) is in the cast only so her lines get a voice: she is never a
        # candidate for a name tag or a pronoun, so the roster the splitter searches leaves her out.
        protagonist = next((n.get("name") for n in npcs if n.get("is_protagonist") and n.get("name")), None)
        roster = [n for n in npcs if not n.get("is_protagonist")]
        names = [n.get("name", "") for n in roster if n.get("name")]
        genders = {n["name"]: guess_gender(n) for n in roster if n.get("name")}
        # Resolve a quote tagged with an NPC's appearance ("the old
        # tinker said") to their real name so it still gets that voice
        # while the party has not learned the name.
        _present = [n.get("name") for n in roster
                    if n.get("present", True) and n.get("name")]
        try:
            from app.world.npc_identity import appearance_alias_map
            _aliases = appearance_alias_map(roster, _present)
        except Exception:
            _aliases = {}
        segs = split_dialogue(text, names, genders, forced=forced,
                              npc_aliases=_aliases, present=_present, protagonist=protagonist)

        pieces: list = []
        meta: list[dict] = []
        log_segs: list[dict] = []
        used: set[str] = set()
        cur = 0
        GAP_MS = 110
        for i, seg in enumerate(segs):
            voice = narrator_voice
            if seg.role == "speaker" and seg.speaker:
                try:
                    voice = self._pick_voice(
                        campaign_id, seg.speaker, narrator_voice,
                        npc_by_name.get(_norm_name(seg.speaker)), used,
                        pronoun=getattr(seg, "pronoun", None),
                    )
                    used.add(voice)
                except Exception:  # pragma: no cover
                    voice = narrator_voice
            spoken = seg.text.strip()
            if not spoken:
                continue
            samples = self._synth_raw_cached(spoken, voice, speed)
            effect = (npc_by_name.get(_norm_name(seg.speaker or "")) or {}).get("effect") if seg.role == "speaker" else None
            if effect == "radio":
                from app.core.radio_effect import radio_voice
                samples = radio_voice(samples, _SAMPLE_RATE)
            elif effect == "growl" or (seg.role == "speaker" and not effect and is_beast(seg.speaker or "")):
                from app.core.growl_effect import growl
                samples = growl(spoken, _SAMPLE_RATE, samples.dtype)
            spoken_for_log = displayable(spoken)
            start_ms = round(cur / _SAMPLE_RATE * 1000) + lead_ms
            pieces.append(samples)
            cur += len(samples)
            end_ms = round(cur / _SAMPLE_RATE * 1000) + lead_ms
            meta.append({
                "char_start": seg.start, "char_end": seg.end,
                "start_ms": start_ms, "end_ms": end_ms,
                "voice": voice, "role": seg.role, "speaker": seg.speaker or None,
            })
            # Kept separate from `meta` (the client-facing payload) so the
            # audit log can carry the actual spoken text and attribution
            # reasoning without growing the API response every client gets.
            log_segs.append({
                "role": seg.role, "speaker": seg.speaker,
                "pronoun": getattr(seg, "pronoun", None),
                "voice": voice, "text": spoken_for_log,
            })
            if i < len(segs) - 1:
                gap = np.zeros(int(_SAMPLE_RATE * GAP_MS / 1000), dtype=np.int16)
                pieces.append(gap)
                cur += gap.size

        if warm_only:
            return None
        try:
            from app.core.voice_decision_log import log_voice_decision
            log_voice_decision(campaign_id=campaign_id, engine="piper",
                               narrator_voice=narrator_voice, segments=log_segs)
        except Exception:  # pragma: no cover
            logger.debug("voice-decision log failed", exc_info=True)

        if not pieces:
            raise ValueError("nothing to speak")
        head = np.zeros(int(_SAMPLE_RATE * max(0, lead_ms) / 1000), dtype=np.int16)
        tailpad = np.zeros(int(_SAMPLE_RATE * max(0, tail_ms) / 1000), dtype=np.int16)
        samples = np.concatenate([head, *pieces, tailpad])

        buf = io.BytesIO()
        sf.write(buf, samples, _SAMPLE_RATE, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        # A read-only pass, AFTER every speaking NPC this turn has a voice:
        # color their NAME wherever narration mentions them too, not just
        # where they speak. Never picks a voice on its own -- a mention of
        # someone who hasn't spoken yet (this turn or any earlier one)
        # just stays uncolored.
        try:
            name_spans = find_narration_name_mentions(
                segs, names, _aliases, lambda n: self._peek_voice(campaign_id, n))
        except Exception:  # pragma: no cover
            name_spans = []
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(data)
            seg_cache.write_text(_json.dumps({"segments": meta, "name_spans": name_spans}))
            self._prune_cache()
        except Exception:  # pragma: no cover
            logger.debug("Piper narration cache write failed", exc_info=True)
        return data, meta, name_spans

    async def warm_draft(self, text: str, *, narrator_voice: str | None = None, speed: float | None = None,
                         npcs: list[dict] | None = None, campaign_id: int = 0) -> None:
        """Render the finished paragraphs of a narration that is still being written, so that when it is complete
        only its last paragraph is left to render. Best effort: the finished text can differ a little (checks that
        rewrite it), and then those lines are simply rendered again. Never raises."""
        try:
            if not self.available:
                return
            clean = clean_for_speech(text, self.cfg.max_chars)
            cut = clean.rfind("\n\n")
            if cut < 40:
                return                                  # no finished paragraph yet
            nv = self.valid_voice(narrator_voice)
            s = min(2.0, max(0.5, float(speed if speed is not None else 1.0)))
            from app.core.forced_speaker_memory import recall
            cid = int(campaign_id or 0)
            await asyncio.to_thread(
                self._synthesize_narration_sync, clean[:cut], nv, s, 0, 0, list(npcs or []), cid,
                recall(cid), True)
        except Exception:
            logger.debug("narration draft warm-up failed", exc_info=True)

    async def preload_voices(self, campaign_id: int, npcs: list[dict] | None,
                             narrator_voice: str | None = None) -> None:
        """Load the narrator's and the cast's voice models into memory now (each is ~0.5 s the first time), so that
        the turn's first line does not wait for them. Best effort; never raises."""
        try:
            if not self.available:
                return
            vids = [self.valid_voice(narrator_voice)]
            for n in npcs or []:
                name = (n or {}).get("name")
                v = self._peek_voice(campaign_id, name) if name else None
                if v:
                    vids.append(v)

            def _load_all():
                for vid in dict.fromkeys(vids):
                    try:
                        self._load_voice(vid)
                    except Exception:
                        logger.debug("voice preload failed for %s", vid, exc_info=True)
            await asyncio.to_thread(_load_all)
        except Exception:
            logger.debug("voice preload failed", exc_info=True)

    async def synthesize_narration(
        self, text: str, *, narrator_voice: str | None = None,
        speed: float | None = None, lead_ms: int | None = None,
        tail_ms: int | None = None, npcs: list[dict] | None = None,
        campaign_id: int = 0, llm=None, llm_model: str | None = None,
        forced: dict[str, str] | None = None,
    ) -> tuple[bytes, list[dict], list[dict]]:
        if not self.available:
            raise RuntimeError(self._load_error or "TTS is not available")
        clean = clean_for_speech(text, self.cfg.max_chars)
        if not clean:
            raise ValueError("nothing to speak")
        nv = self.valid_voice(narrator_voice)
        s = min(2.0, max(0.5, float(speed if speed is not None else 1.0)))
        lead = self._lead_ms() if lead_ms is None else max(0, min(2000, int(lead_ms)))
        tail = self._tail_ms() if tail_ms is None else max(0, min(2000, int(tail_ms)))
        cid = int(campaign_id or 0)

        cache_path = self._cache_path_narration(clean, nv, s, lead, tail, cid)
        cache_key = str(cache_path)
        existing = self._inflight.get(cache_key)
        if existing is not None:
            return await asyncio.shield(existing)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._inflight[cache_key] = fut
        try:
            # An externally-supplied `forced` map (app/agents/narrator.py's
            # own inline ⟦NAME⟧ speaker markers -- config
            # narration.enable_speaker_markers) is authoritative and
            # costs nothing extra to use: it already comes from the SAME
            # generation call that wrote this text, not a second re-
            # reading of it. Only fall back to the separate (slow) LLM
            # attribution call when nothing was supplied.
            resolved_forced: dict[str, str] = dict(forced or {})
            from app.core.forced_speaker_memory import recall, remember
            remember(cid, forced)
            if (not resolved_forced and llm is not None
                    and getattr(self.cfg, "llm_speaker_attribution", False)
                    and self._narration_cached(cache_path) is None):
                from app.core.speaker_llm import llm_attribute_speakers
                names = [n.get("name", "") for n in (npcs or []) if n.get("name")]
                resolved_forced = await llm_attribute_speakers(llm, clean, names, model=llm_model)
            result = await asyncio.to_thread(
                self._synthesize_narration_sync, clean, nv, s, lead, tail,
                list(npcs or []), cid, {**recall(cid), **resolved_forced},
            )
            if not fut.done():
                fut.set_result(result)
            return result
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc if isinstance(exc, Exception)
                                  else RuntimeError("synthesis cancelled"))
            raise
        finally:
            self._inflight.pop(cache_key, None)
