"""Optional local text-to-speech for narration ("Read to me").

Engine: Kokoro-82M via kokoro-onnx (Apache-2.0 / model weights Apache-2.0).
Runs on CPU through onnxruntime (already a dependency via chromadb), ~0.5x
realtime warm on this box's 8 cores -- it never touches the GPUs, which stay
free for the narration model. Phonemisation is espeak-ng, pulled in by
espeakng-loader (bundled lib) + phonemizer, both installed with kokoro-onnx.

Model files are NOT in the repo (~340MB). Fetch once:
    mkdir -p data/tts/models && cd data/tts/models
    curl -fLO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
    curl -fLO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

Everything here fails open: if the package or the model files are missing,
`TTSEngine.available` is False, the API returns 503, and the UI hides the
feature -- narration itself is completely unaffected.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import io
import json
import logging
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# The player's chosen narrator voice + speed, persisted server-side so it
# survives a new browser, a cleared cache, and an engine switch -- "the
# default for the game" (config.yaml's `default_voice` is the fallback when
# this file is absent or names a voice the current engine doesn't have).
# Written by POST /api/tts/prefs, gitignored.
_PREFS_PATH = Path("data/tts_prefs.json")


def load_tts_prefs() -> dict:
    try:
        d = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:  # pragma: no cover - absent / unreadable
        return {}


def save_tts_prefs(*, voice: str | None = None, speed: float | None = None) -> dict:
    p = load_tts_prefs()
    if voice:
        p["voice"] = str(voice)
    if speed is not None:
        try:
            p["speed"] = round(min(2.0, max(0.5, float(speed))), 2)
        except (TypeError, ValueError):
            pass
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _PREFS_PATH.write_text(json.dumps(p), encoding="utf-8")
    except Exception as exc:  # pragma: no cover
        logger.warning("could not save tts prefs: %s", exc)
    return p

# phonemizer-fork logs a WARNING ("words count mismatch on N% of the lines")
# on almost every call -- cosmetic (espeak vs. token alignment) and would
# otherwise flood the app log on every line of narration spoken. A filter
# (not just setLevel) because phonemizer re-raises its own logger level to
# WARNING when a backend is constructed, after any setLevel we do here.
class _DropPhonemizerNoise(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "words count mismatch" not in record.getMessage()


logging.getLogger("phonemizer").addFilter(_DropPhonemizerNoise())

# Kokoro voice ids are "<lang><gender>_<name>". First letter -> language,
# second -> gender. This maps each to a display label, the espeak language
# code kokoro.create() wants, and a "recommended" flag for the few voices
# Kokoro's own model card grades highest. English voices are surfaced first
# because that is what every campaign shipped so far narrates in.
_LANG_BY_PREFIX = {
    "a": ("English (US)", "en-us"),
    "b": ("English (UK)", "en-gb"),
    "e": ("Spanish", "es"),
    "f": ("French", "fr-fr"),
    "h": ("Hindi", "hi"),
    "i": ("Italian", "it"),
    "j": ("Japanese", "ja"),
    "p": ("Portuguese (BR)", "pt-br"),
    "z": ("Mandarin", "cmn"),
}
_LANG_ORDER = ["a", "b", "e", "f", "i", "p", "h", "j", "z"]

# Curated display names + the handful the Kokoro model card scores highest.
_VOICE_LABELS = {
    "af_heart": "Heart", "af_bella": "Bella", "af_nicole": "Nicole",
    "af_aoede": "Aoede", "af_kore": "Kore", "af_sarah": "Sarah",
    "af_nova": "Nova", "af_sky": "Sky", "af_alloy": "Alloy",
    "af_jessica": "Jessica", "af_river": "River",
    "am_michael": "Michael", "am_fenrir": "Fenrir", "am_puck": "Puck",
    "am_echo": "Echo", "am_eric": "Eric", "am_liam": "Liam",
    "am_onyx": "Onyx", "am_santa": "Santa", "am_adam": "Adam",
    "bf_emma": "Emma", "bf_isabella": "Isabella", "bf_alice": "Alice",
    "bf_lily": "Lily",
    "bm_george": "George", "bm_fable": "Fable", "bm_lewis": "Lewis",
    "bm_daniel": "Daniel",
}
_RECOMMENDED = {"af_heart", "af_bella", "am_michael", "am_fenrir", "bm_george", "bf_emma"}


def _voice_meta(vid: str) -> dict:
    prefix, gender = vid[0], vid[1]
    lang_label, lang_code = _LANG_BY_PREFIX.get(prefix, ("Other", "en-us"))
    name = _VOICE_LABELS.get(vid) or vid.split("_", 1)[-1].replace("-", " ").title()
    return {
        "id": vid,
        "label": name,
        "language": lang_label,
        "lang_code": lang_code,
        "gender": {"f": "female", "m": "male"}.get(gender, "other"),
        "recommended": vid in _RECOMMENDED,
    }


# Markdown emphasis / horizontal-rule / box-drawing characters (incl. the
# U+2500-257F range used around internal prompt blocks) -- meaningless aloud.
_RULE_CHARS = r"\s>*_#=~\-—•─-╿"
_RULE_EDGE = re.compile(rf"^[{_RULE_CHARS}]+|[{_RULE_CHARS}]+$")
_BLOCK_HEADERS = {"GAME STATE", "LOCATION MECHANICS", "ACTIVE QUESTS"}

# Authored prose in this project's campaigns uses " -- " as a plain-ASCII
# em dash (never a real "—"), and both engines read either literally --
# Piper as a pause-free "dash dash" mumble, Kokoro's espeak-ng backend
# inconsistently. Same for ":" (never meant as a literal "colon" out loud),
# guarded off digit-digit so a time like "3:00" isn't mangled into "3,00".
# A comma alone isn't enough -- confirmed live, a comma's pause is too
# faint/inconsistent across Piper voices to read as a real beat. PAUSE_MARK
# is a synthesis-only cue (never shown to the player, never logged) that
# splits the raw text into pieces (see split_pause_fragments); the two
# engines' own raw-synthesis functions add an actual short silence between
# pieces, the same technique already used between multi-voice segments.
PAUSE_MARK = "\x1e"
_PAUSE_GAP_MS = 220  # explicit silence stitched at each PAUSE_MARK split
_DASH_PAUSE = re.compile(r"\s*(?:--|—)\s*")
_COLON_PAUSE = re.compile(r"(?<!\d):(?!\d)\s*")


def clean_for_speech(text: str, max_chars: int) -> str:
    """Drop rule/marker lines and internal prompt-block headers a narration
    guard may have missed, trim markdown/box punctuation off the ends of real
    lines, collapse whitespace, and cap the length on a word break.

    A blank line (or a dropped rule/header line) between two kept lines is
    preserved as its own paragraph-break marker rather than silently
    vanishing -- app/core/dialogue_split.py's speaker-attribution
    heuristics (_trailing_sentence_subject's own paragraph-break guard,
    and _adjacent_speaker's same-utterance check) tell "a reaction to
    what was just said" apart from "an unrelated new beat" by whether
    there's a blank line between them, and split_dialogue only ever sees
    this function's OUTPUT in production. Collapsing every blank line
    to a single "\\n" (indistinguishable from a same-paragraph line
    break) made that distinction invisible downstream -- confirmed real,
    live: a tag introducing one character's own upcoming line, on the
    far side of a genuine paragraph break, was read as a trailing
    attribution for a completely different character's just-finished
    line, because nothing preserved the gap between them."""
    kept: list[str] = []
    for line in (text or "").splitlines():
        stripped = _RULE_EDGE.sub("", line).strip()
        if not stripped or stripped.upper() in _BLOCK_HEADERS:
            if kept and kept[-1] != "":
                kept.append("")  # one collapsed paragraph-break marker
            continue
        kept.append(stripped)
    while kept and kept[0] == "":
        kept.pop(0)
    while kept and kept[-1] == "":
        kept.pop()
    # Rebuild as paragraphs (lines within one paragraph joined by a single
    # "\n") separated by "\n\n" at each blank-marker slot.
    parts, buf = [], []
    for k in kept:
        if k == "":
            parts.append("\n".join(buf))
            buf = []
        else:
            buf.append(k)
    parts.append("\n".join(buf))
    out = re.sub(r"[ \t]{2,}", " ", "\n\n".join(p for p in parts if p)).strip()
    out = _DASH_PAUSE.sub(f", {PAUSE_MARK}", out)
    out = _COLON_PAUSE.sub(f", {PAUSE_MARK}", out)
    out = re.sub(rf",\s*{PAUSE_MARK}(?:\s*,\s*{PAUSE_MARK})+", f", {PAUSE_MARK}", out)  # a dash/colon right next to another
    out = re.sub(rf"^,?\s*{PAUSE_MARK}\s*|,?\s*{PAUSE_MARK}\s*$", "", out).strip()  # a dash/colon at either end -- nothing to pause between
    if len(out) > max_chars:
        cut = out.rfind(" ", 0, max_chars)
        out = out[: cut if cut > 0 else max_chars].rstrip() + "…"
    return out


def displayable(text: str) -> str:
    """`clean_for_speech`'s output, with PAUSE_MARK swapped for an ordinary
    space so it's safe to show a player -- PAUSE_MARK is documented as
    "never shown to the player" (see its own comment above) but the
    X-Tts-Clean-Text header (app/api/tts.py) hands the client this exact
    cleaned text for its paced reveal, and that raw control character
    rendered as a visible block/tofu glyph in the narration. Swapping for
    a space rather than deleting it keeps every character offset
    identical, so X-Tts-Segments' char_start/char_end -- computed against
    clean_for_speech's own output -- still line up exactly."""
    return text.replace(PAUSE_MARK, " ")


def split_pause_fragments(text: str) -> list[str]:
    """Split clean_for_speech's output on PAUSE_MARK into the pieces a raw
    synth function should call its engine on separately, stitching an
    explicit short silence between them. A plain sentence with no dash/colon
    in it still returns as a single one-item list -- this only changes
    anything for text that actually had one."""
    return [p.strip() for p in text.split(PAUSE_MARK) if p.strip()]


# ── Pronunciation lexicon ────────────────────────────────────────────
# Words the engines mispronounce. Applied only to the text handed to the
# synthesizer (never the displayed text or speaker attribution). Piper takes
# espeak's inline phoneme syntax "[[ipa]]"; Kokoro gets a respelling. Bump
# PRONUNCIATION_VERSION when editing so cached audio is regenerated (also after a speaker-attribution change in
# dialogue_split.py: it keys the multi-voice clips too).
PRONUNCIATION_VERSION = 8
# The engine keeps NO words of its own: each campaign brings its lexicon (campaign.yaml `pronunciations:`, see
# app/world/campaign_pronunciations.py). The API layer sets it for the duration of a synthesis call with
# use_pronunciations(); the synthesis threads inherit it (asyncio.to_thread copies the context).
_PRONUNCIATIONS: list = []
_CAMPAIGN_PRON: contextvars.ContextVar = contextvars.ContextVar("campaign_pronunciations", default=())


@contextlib.contextmanager
def use_pronunciations(entries):
    token = _CAMPAIGN_PRON.set(tuple(entries or ()))
    try:
        yield
    finally:
        _CAMPAIGN_PRON.reset(token)


def pron_cache_key() -> str:
    """Part of every audio cache key: a different lexicon makes different audio."""
    entries = _CAMPAIGN_PRON.get()
    if not entries:
        return ""
    return hashlib.sha1("|".join(f"{e[0].pattern}={e[1]}={e[2]}" for e in entries).encode()).hexdigest()[:10]


def apply_pronunciations(text: str, engine: str = "piper") -> str:
    """`text` with lexicon words swapped for what `engine` ("piper" | "kokoro") says correctly."""
    for entry in list(_PRONUNCIATIONS) + list(_CAMPAIGN_PRON.get()):
        pat, ipa, respell = entry[:3]
        plural = entry[3] if len(entry) > 3 else "z"
        if engine == "piper" and ipa:
            text = pat.sub(lambda m: f"[[{ipa}{plural if m.group(2) else ''}]]", text)
        else:
            text = pat.sub(lambda m: f"{respell}{'s' if m.group(2) else ''}", text)
    return text


class TTSEngine:
    """Lazy-loaded, thread-safe wrapper around a single Kokoro model instance
    plus an on-disk WAV cache keyed by (voice, speed, text)."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.model_path = Path(cfg.model_path)
        self.voices_path = Path(cfg.voices_path)
        self.cache_dir = Path(cfg.cache_dir)
        self._kokoro = None
        self._load_lock = threading.Lock()
        self._load_error: str | None = None
        self._voice_ids: list[str] = []
        # Coalesce concurrent identical requests -- the server's eager
        # pre-warm at "narration_full" and the client's POST for the same
        # whole-turn text land within a few hundred ms of each other;
        # without this they synthesise the same clip twice.
        self._inflight: dict[str, asyncio.Future] = {}

        self._cast = None  # lazily-built VoiceCast (see synthesize_narration)

        self._import_ok = False
        if cfg.enabled:
            try:
                import kokoro_onnx  # noqa: F401
                import soundfile  # noqa: F401
                self._import_ok = True
            except Exception as exc:  # pragma: no cover - env dependent
                self._load_error = f"kokoro-onnx / soundfile not installed: {exc}"
                logger.warning("TTS disabled -- %s", self._load_error)

    # ---- availability ---------------------------------------------------

    @property
    def files_present(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    @property
    def available(self) -> bool:
        return bool(self.cfg.enabled and self._import_ok and self.files_present
                    and self._load_error is None)

    def status(self) -> dict:
        prefs = load_tts_prefs()
        return {
            "enabled": bool(self.cfg.enabled),
            "available": self.available,
            "engine": "kokoro",
            "default_voice": self.valid_voice(prefs.get("voice")),
            "default_speed": float(prefs.get("speed", 1.0) or 1.0),
            "autoread_default": bool(getattr(self.cfg, "autoread_default", True)),
            "sample_text": self.cfg.sample_text,
            "error": self._load_error if not self.available else None,
        }

    # ---- model loading ------------------------------------------------------

    def _ensure_loaded(self):
        if self._kokoro is not None:
            return self._kokoro
        with self._load_lock:
            if self._kokoro is not None:
                return self._kokoro
            if not (self._import_ok and self.files_present):
                raise RuntimeError(self._load_error or "TTS model files not found "
                                   f"({self.model_path}, {self.voices_path})")
            from kokoro_onnx import Kokoro
            t = time.time()
            k = Kokoro(str(self.model_path), str(self.voices_path))
            try:
                self._voice_ids = sorted(k.get_voices())
            except Exception:
                self._voice_ids = sorted(_VOICE_LABELS)
            logger.info("Kokoro TTS loaded (%d voices, %.1fs)", len(self._voice_ids), time.time() - t)
            self._kokoro = k
            return k

    def warm(self) -> None:
        """Best-effort synchronous preload -- call from a worker thread at
        startup so the first player click doesn't pay the ~1s load."""
        try:
            self._ensure_loaded()
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("TTS warm-load failed: %s", exc)

    # ---- voices -----------------------------------------------------------

    def list_voices(self) -> list[dict]:
        ids = self._voice_ids
        if not ids:
            try:
                self._ensure_loaded()
                ids = self._voice_ids
            except Exception:
                ids = sorted(_VOICE_LABELS)
        metas = [_voice_meta(v) for v in ids]
        metas.sort(key=lambda m: (
            _LANG_ORDER.index(m["id"][0]) if m["id"][0] in _LANG_ORDER else 99,
            m["gender"] != "male",
            not m["recommended"],
            m["label"],
        ))
        return metas

    def valid_voice(self, voice: str | None) -> str:
        want = voice or self.cfg.default_voice
        ids = self._voice_ids or list(_VOICE_LABELS)
        return want if want in ids else self.cfg.default_voice

    # ---- synthesis ------------------------------------------------------

    def _cache_path(self, text: str, voice: str, speed: float,
                    lead_ms: int, tail_ms: int) -> Path:
        key = hashlib.sha1(
            f"kokoro{PRONUNCIATION_VERSION}{pron_cache_key()}\0{voice}\0{speed:.2f}\0{lead_ms}/{tail_ms}\0{text}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.wav"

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
        except Exception:  # pragma: no cover - best effort
            logger.debug("TTS cache prune failed", exc_info=True)

    def _synthesize_sync(self, text: str, voice: str, speed: float,
                         lead_ms: int, tail_ms: int) -> bytes:
        import soundfile as sf
        cache = self._cache_path(text, voice, speed, lead_ms, tail_ms)
        if cache.is_file():
            cache.touch()
            return cache.read_bytes()

        k = self._ensure_loaded()
        meta = _voice_meta(voice)
        import numpy as np
        fragments = split_pause_fragments(text) or [text]
        pieces = []
        sr = 24000
        for i, frag in enumerate(fragments):
            samples, sr = k.create(apply_pronunciations(frag, "kokoro"), voice=voice, speed=speed, lang=meta["lang_code"])
            pieces.append(samples)
            if i < len(fragments) - 1:
                pieces.append(np.zeros(int(sr * _PAUSE_GAP_MS / 1000), dtype=samples.dtype))
        samples = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]

        # Kokoro (with its default trim) starts almost on the first phoneme,
        # so the browser's audio-element start-up latency swallows the first
        # word -- reported as "the speech cuts off the first half second".
        # A fixed pad of digital silence at the head absorbs that latency;
        # a shorter tail keeps playback from ending abruptly. Mid-stream
        # sentence fragments pass a small lead so successive clips run on
        # without an audible gap.
        lead = np.zeros(int(sr * max(0, lead_ms) / 1000), dtype=samples.dtype)
        tail = np.zeros(int(sr * max(0, tail_ms) / 1000), dtype=samples.dtype)
        samples = np.concatenate([lead, samples, tail]) if (lead.size or tail.size) else samples

        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        data = buf.getvalue()

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(data)
            self._prune_cache()
        except Exception:  # pragma: no cover
            logger.debug("TTS cache write failed", exc_info=True)
        return data

    # ---- multi-voice narration ---------------------------------------------

    def _voice_cast(self):
        if self._cast is None:
            from app.core.voice_cast import VoiceCast
            self._cast = VoiceCast(lambda: self._voice_ids or sorted(_VOICE_LABELS))
        return self._cast

    def _cache_path_narration(self, text: str, narrator_voice: str, speed: float,
                              lead_ms: int, tail_ms: int, campaign_id: int) -> Path:
        key = hashlib.sha1(
            f"kokoro-cast4{PRONUNCIATION_VERSION}{pron_cache_key()}\0{campaign_id}\0{narrator_voice}\0{speed:.2f}\0"
            f"{lead_ms}/{tail_ms}\0{text}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.wav"

    def _narration_cached(self, cache: Path):
        seg_cache = cache.with_suffix(".segments.json")
        if cache.is_file() and seg_cache.is_file():
            try:
                import json as _json
                cache.touch()
                parsed = _json.loads(seg_cache.read_text())
                # Old cache files are a bare `meta` array (no name_spans
                # yet) -- read those back with name_spans=[] rather than
                # treating them as a miss and re-synthesizing.
                if isinstance(parsed, list):
                    return cache.read_bytes(), parsed, []
                return cache.read_bytes(), parsed["segments"], parsed.get("name_spans", [])
            except Exception:  # pragma: no cover - corrupt sidecar
                return None
        return None

    def _synthesize_narration_sync(self, text: str, narrator_voice: str, speed: float,
                                   lead_ms: int, tail_ms: int, npcs: list[dict],
                                   campaign_id: int,
                                   forced: dict[str, str] | None = None) -> tuple[bytes, list[dict], list[dict]]:
        import numpy as np
        import soundfile as sf
        from app.core.dialogue_split import split_dialogue, find_narration_name_mentions, _norm_name
        from app.core.voice_cast import guess_gender, is_beast

        cache = self._cache_path_narration(text, narrator_voice, speed, lead_ms, tail_ms, campaign_id)
        hit = self._narration_cached(cache)
        if hit is not None:
            return hit
        seg_cache = cache.with_suffix(".segments.json")

        k = self._ensure_loaded()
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
        sr = 24000
        cur = 0  # running sample count (excludes the head lead pad, added last)
        GAP_MS = 110
        for i, seg in enumerate(segs):
            voice = narrator_voice
            if seg.role == "speaker" and seg.speaker:
                try:
                    voice = self._voice_cast().pick(
                        campaign_id, seg.speaker, narrator_voice,
                        npc_by_name.get(_norm_name(seg.speaker)),
                        pronoun=getattr(seg, "pronoun", None),
                    )
                except Exception:  # pragma: no cover - never fail the whole read
                    voice = narrator_voice
            spoken = seg.text.strip()
            if not spoken:
                continue
            frags = split_pause_fragments(spoken) or [spoken]
            samples_list = []
            for fi, frag in enumerate(frags):
                fs, sr = k.create(apply_pronunciations(frag, "kokoro"), voice=voice, speed=speed,
                                  lang=_voice_meta(voice)["lang_code"])
                samples_list.append(fs)
                if fi < len(frags) - 1:
                    samples_list.append(np.zeros(int(sr * _PAUSE_GAP_MS / 1000), dtype=fs.dtype))
            samples = np.concatenate(samples_list) if len(samples_list) > 1 else samples_list[0]
            effect = (npc_by_name.get(_norm_name(seg.speaker or "")) or {}).get("effect") if seg.role == "speaker" else None
            if effect == "radio":
                from app.core.radio_effect import radio_voice
                samples = radio_voice(samples, sr)
            elif effect == "growl" or (seg.role == "speaker" and not effect and is_beast(seg.speaker or "")):
                from app.core.growl_effect import growl
                samples = growl(spoken, sr, samples.dtype)
            start_ms = round((cur) / sr * 1000) + lead_ms
            pieces.append(samples)
            cur += len(samples)
            end_ms = round(cur / sr * 1000) + lead_ms
            meta.append({
                "char_start": seg.start, "char_end": seg.end,
                "start_ms": start_ms, "end_ms": end_ms,
                "voice": voice, "role": seg.role,
            })
            # Kept separate from `meta` (the client-facing payload) so the
            # audit log can carry the actual spoken text and attribution
            # reasoning without growing the API response every client gets.
            log_segs.append({
                "role": seg.role, "speaker": seg.speaker,
                "pronoun": getattr(seg, "pronoun", None),
                "voice": voice, "text": displayable(spoken),
            })
            if i < len(segs) - 1:
                gap = np.zeros(int(sr * GAP_MS / 1000), dtype=samples.dtype)
                pieces.append(gap)
                cur += gap.size

        if not pieces:
            raise ValueError("nothing to speak")

        try:
            from app.core.voice_decision_log import log_voice_decision
            log_voice_decision(campaign_id=campaign_id, engine="kokoro",
                               narrator_voice=narrator_voice, segments=log_segs)
        except Exception:  # pragma: no cover
            logger.debug("voice-decision log failed", exc_info=True)

        dtype = pieces[0].dtype
        head = np.zeros(int(sr * max(0, lead_ms) / 1000), dtype=dtype)
        tailpad = np.zeros(int(sr * max(0, tail_ms) / 1000), dtype=dtype)
        samples = np.concatenate([head, *pieces, tailpad])

        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        # A read-only pass, AFTER every speaking NPC this turn has a voice:
        # color their NAME wherever narration mentions them too, not just
        # where they speak. Never picks a voice on its own -- a mention of
        # someone who hasn't spoken yet (this turn or any earlier one)
        # just stays uncolored.
        try:
            name_spans = find_narration_name_mentions(
                segs, names, _aliases, lambda n: self._voice_cast().peek(campaign_id, n))
        except Exception:  # pragma: no cover
            name_spans = []
        try:
            import json as _json
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(data)
            seg_cache.write_text(_json.dumps({"segments": meta, "name_spans": name_spans}))
            self._prune_cache()
        except Exception:  # pragma: no cover
            logger.debug("TTS narration cache write failed", exc_info=True)
        return data, meta, name_spans

    async def synthesize_narration(
        self, text: str, *, narrator_voice: str | None = None,
        speed: float | None = None, lead_ms: int | None = None,
        tail_ms: int | None = None, npcs: list[dict] | None = None,
        campaign_id: int = 0, llm=None, llm_model: str | None = None,
        forced: dict[str, str] | None = None,
    ) -> tuple[bytes, list[dict], list[dict]]:
        """Speak a whole narration turn, switching to a character's own
        voice for each attributed quoted line. Returns (wav_bytes,
        segment_timings) -- see dialogue_split / voice_cast. Falls through
        to a single narrator voice when there is no attributable dialogue.
        """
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
            # narration.enable_speaker_markers) is authoritative and costs
            # nothing extra to use: it already comes from the SAME
            # generation call that wrote this text, not a second
            # re-reading of it. Only fall back to the separate (slow) LLM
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
                fut.set_exception(exc if isinstance(exc, Exception) else RuntimeError("synthesis cancelled"))
            raise
        finally:
            self._inflight.pop(cache_key, None)
