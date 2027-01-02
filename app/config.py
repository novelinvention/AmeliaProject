"""Application configuration loaded from config.yaml."""

from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import yaml


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "gemma4:e2b"
    embed_model: str = "nomic-embed-text"
    timeout: int = 180
    temperature: float = 0.0   # 2026-12-20: was 0.8 (config.yaml had 0.5); see PHASES.md
    #: Optional override for the model's hidden reasoning. None (default) sends
    #: nothing, so the model behaves as it always did. Measured 2026-10-04: the
    #: narrator took 73s per reply with default settings vs 24s with false.
    think: bool | None = None
    # Context window, passed explicitly on every call. Left unset, Ollama
    # auto-sizes up to roughly 8k and then SILENTLY falls back to its 4096
    # default, truncating the front of the prompt -- which is exactly where
    # the system prompt and GAME STATE block live. Measured on this machine:
    # a ~7.8k-token prompt was processed whole (prompt_eval=5646), while an
    # ~11.7k one came back as prompt_eval=4098 with the opening content
    # simply gone, and the model confidently invented an answer rather than
    # reporting anything missing. A real steady-state narration prompt is
    # ~6.2k tokens, i.e. inside that cliff's blast radius with little margin,
    # so this is pinned rather than left to Ollama's discretion.
    num_ctx: int = 8192
    #: Extra Ollama sampling options sent on every call, e.g. {seed: 7, top_p: 0.9, top_k: 40, repeat_penalty: 1.1,
    #: repeat_last_n: 256, min_p: 0.05}. Empty (default) sends none, so the model behaves as it always did.
    #: tools/narrator_consistency.py measures which values make the narrator steadier before you set any here.
    sampling: dict = field(default_factory=dict)
    #: Also write every narrator call's FULL messages (system prompt, history, game state) and options to
    #: logs/llm_full.jsonl, so a real turn can be replayed exactly. Large; off by default.
    log_full_prompts: bool = False
    #: Temperature for each stop of the per-game improvisation slider (app/world/improvisation.py): 0 Match the book,
    #: 1 Faithful, 2 Balanced, 3 Free, 4 Wild. Turns that play authored text always use 0.0, whatever the slider says.
    improvisation_temperatures: list = field(default_factory=lambda: [0.0, 0.05, 0.15, 0.3, 0.5])


@dataclass
class TTSConfig:
    """Optional local text-to-speech for narration ("Read to me").
    See app/core/tts.py -- fails open if disabled or the model files are
    absent, so leaving this on with no model downloaded costs nothing."""
    enabled: bool = True
    #: "kokoro" (default, app/core/tts.py) or "piper" (app/core/tts_piper.py).
    #: Switching is a one-line change here + a restart; each backend is a
    #: self-contained class and neither touches the other.
    engine: str = "kokoro"
    model_path: str = "data/tts/models/kokoro-v1.0.onnx"
    voices_path: str = "data/tts/models/voices-v1.0.bin"
    #: engine: piper only -- directory holding <voice>.onnx / <voice>.onnx.json
    piper_voices_dir: str = "data/tts/piper"
    #: engine: piper only -- run synthesis on CUDA. Needs onnxruntime-gpu and
    #: a GPU cuDNN 9 supports (Turing/sm_75 and newer; NOT Pascal). Harmless
    #: to leave on where unavailable -- PiperVoice falls back to CPU.
    piper_use_cuda: bool = False
    default_voice: str = "bm_lewis"
    sample_text: str = (
        "The tavern door creaks open on rusted hinges, and every eye in the "
        "room turns toward you."
    )
    cache_dir: str = "data/tts/cache"
    cache_max_mb: int = 500
    max_chars: int = 4000
    # Digital-silence padding added to each clip. The lead pad absorbs the
    # browser audio-element start-up latency that otherwise eats the first
    # word ("speech cuts off the first half second"); the tail avoids an
    # abrupt ending. Milliseconds.
    lead_silence_ms: int = 1000
    tail_silence_ms: int = 150
    # Pre-synthesise each finished narration turn in the background so the
    # player's "Read to me" click is instant. Off falls back to synth-on-click.
    eager: bool = True
    # Ask the narration model who speaks each quoted line before synthesis,
    # for more accurate multi-voice attribution. OFF by default: on the
    # hardware-floor model this round-trip adds ~15-20s to every uncached
    # narration, dwarfing the synth itself. The prose heuristic
    # (app/core/dialogue_split.py) handles named-speaker dialogue without it.
    # Turn on only with a fast attribution model.
    llm_speaker_attribution: bool = False
    # Whether auto-read ("narrate every turn") starts ON for a browser that
    # has never set the toggle itself. A stored per-browser choice wins.
    autoread_default: bool = True


@dataclass
class STTConfig:
    """Speech to text for the action line (app/core/stt.py). CPU only; off by itself when the model is absent."""
    enabled: bool = True
    model: str = "base"
    models_dir: str = "data/stt"
    threads: int = 4


@dataclass
class Config:
    app_name: str = "Amelia Project"
    host: str = "127.0.0.1"
    port: int = 8000
    #: Also serve https here when the game is open to the network (app/core/tls.py). 0 turns it off.
    https_port: int = 8443
    debug: bool = False
    database_path: str = "data/dnd.db"
    campaigns_path: str = "campaigns"
    max_context_events: int = 15
    #: Semantic-memory embeddings: "builtin" (in-process CPU model kept in the app folder,
    #: downloaded if missing; no Ollama/llama.cpp needed) or "ollama" (ollama.embed_model).
    embed_provider: str = "builtin"
    embed_dir: str = "data/embedder/nomic-embed-text-v1.5"
    embed_download: bool = True
    embed_threads: int = 0
    summary_interval: int = 10
    #: Ask GitHub on page load whether a newer version is published (app/core/update_check.py).
    check_for_updates: bool = True
    #: How many people may play at once on the network (app/world/party.py caps it at 6).
    max_players: int = 4
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    # Post-generation safety nets built specifically around qwen2.5:7b's
    # observed unreliability (repeating itself verbatim, narrating a
    # location the character isn't in). A stronger model may not need
    # either -- toggle off in config.yaml rather than removing the code.
    enable_repeat_guard: bool = True
    enable_drift_guard: bool = True
    enable_dice_guard: bool = True
    # PHASES.md Phase 42: catches the model inventing an entire fake
    # encounter (with fabricated stats) even when the real encounter data
    # for this turn says something different, or nothing at all.
    enable_encounter_guard: bool = True
    # PHASES.md Phase 57: catches the combat-turn narrator (a separate
    # path from the guards above, which only cover ordinary narration)
    # stating a bare damage/HP number in prose despite its own system
    # prompt forbidding it, or narrating a defeat/respawn that didn't
    # actually happen this turn.
    enable_combat_narration_guard: bool = True
    # PHASES.md Phase 59: catches raw internal prompt content (GAME
    # STATE/LOCATION MECHANICS/ACTIVE QUESTS blocks, or their "═══ ... ═══"
    # section markers) leaking verbatim into player-facing narration.
    enable_prompt_leak_guard: bool = True
    # Catches narration stating a wrong headcount for a group of present
    # NPCs sharing a common name prefix (e.g. "Guard 1"/"Guard 2"/"Guard
    # Treska" all sharing "Guard") -- confirmed real: narration said "the
    # two Guards" while three were actually present and correctly listed
    # in the who's-here panel.
    enable_npc_count_guard: bool = True
    # Catches a turn that clearly addressed a present NPC (speech, or
    # naming them) getting narrated as pure scenery, with no quoted
    # dialogue from anyone at all -- the addressed NPC never actually
    # answers. User-directed 2026-09-20. Regenerates once, in-fiction
    # ("they weren't listening -- you ask again, more sternly"), rather
    # than the deterministic-replacement pattern every other guard here
    # uses, since there's no safe fixed text that answers an arbitrary
    # player question.
    enable_no_reply_guard: bool = True
    # Asks the narrator model to tag its OWN quotes inline, in the SAME
    # generation call, immediately before the opening quote mark
    # ("⟦Dana Reyes⟧\"We have chatter,\"..." -- see
    # prompts/narrator_system.txt and app/core/dialogue_split.py's
    # extract_speaker_markers). A zero-extra-round-trip alternative to
    # tts.llm_speaker_attribution's separate call (measured ~15-20s on
    # this hardware; this costs the same as plain narration, since it's
    # not a second call at all) -- strictly additive: a marker that's
    # missing or unresolvable just leaves that quote to the existing
    # prose heuristics, exactly as today. Forces buffering (see
    # guards_active) so a raw, not-yet-stripped marker can never reach a
    # live-streaming player.
    enable_speaker_markers: bool = False
    # The narrator writes a labelled script ("> narration" / "Name: words") and the engine writes the prose and knows who
    # speaks every line (app/core/script_format.py). On by default; set false to go back to free prose with quotes.
    script_format: bool = True
    # Turns that are only talk get a short character prompt instead of the full narrator prompt
    # (app/core/conversation_turn.py). Preferred in a blind comparison (tools/conversation_compare.py); false turns it off.
    conversation_turn: bool = True
    # Prompt decomposition, Step 4: after the player has already been shown a
    # location, send its description as background with an "answer only the
    # action" instruction instead of re-issuing the full scene-setting block.
    # Unlike the flags above this is NOT a post-generation guard -- it changes
    # what the model is asked for in the first place, which is why it's worth
    # being able to A/B: measured over deterministic 28-turn replays
    # (tools/replay_harness.py --compare), off = 53.6% of turns tripping a
    # guard, on = 35.7% / 28.6% across two runs, with repetition the dominant
    # failure in every run. Turn off to reproduce the pre-split behaviour.
    enable_scene_split: bool = True
    #: Who the game is written for. "young" (default): school-aged children -- short sentences, plain
    #: words, gentle danger. Anything else leaves the narrator's style unconstrained (e.g. "adult").
    audience: str = "young"
    #: When the player's words hint at confusion or frustration, ask the narrator to look back at its last
    #: reply and help (app/agents/player_support.py).
    enable_player_support: bool = True
    enable_prose_slot_filter: bool = True
    # Wandering/roaming encounters (app/world/wandering.py): creatures that
    # move between locations on their own and start a fight when they walk
    # into the party. A no-op for any campaign that defines no
    # `wandering_encounters:`, which is every campaign authored before this
    # existed -- so leaving it on costs nothing there.
    enable_wandering_encounters: bool = True
    # Serve authored per-location narration (tools/import_adventure.py's
    # --backfill-prose) instead of regenerating equivalent prose every visit.
    # The model is shown the authored text and decides REUSE vs NEW, and every
    # NEW decision is logged with its stated reason to logs/prose_decisions.jsonl
    # so the judgement can be reviewed in bulk (app/agents/prose_decision.py's
    # summarize_log). A no-op for any campaign with no authored prose.
    enable_prewritten_prose: bool = True
    #: Chat messages kept per (session, character) -- 2 per exchange. History
    #: is wiped on every location change (clear_history_for_character), so
    #: this only binds during sustained play in ONE scene, which is exactly
    #: where repetition and prose reuse matter. At the old default of 12 it
    #: contributed ~1650 tokens there. Configurable so it can be A/B'd
    #: against tools/replay_harness.py rather than guessed at.
    max_history_messages: int = 6
    # Gates the campaign picker (switch/create/restart/delete a campaign --
    # an action that changes the shared world for every connected player,
    # not just whoever clicks it). Set in config.yaml, not exposed by any
    # API response -- only compared against server-side.
    campaigns_pin: str = "0000"


@lru_cache(maxsize=1)
def get_config() -> Config:
    config_path = Path("config.yaml")
    if not config_path.exists():
        return Config()

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    app_raw = raw.get("app", {})
    db_raw = raw.get("database", {})
    ollama_raw = raw.get("ollama", {})
    memory_raw = raw.get("memory", {})

    ollama = OllamaConfig(
        base_url=ollama_raw.get("base_url", "http://localhost:11434"),
        model=ollama_raw.get("model", "gemma4:e2b"),
        embed_model=ollama_raw.get("embed_model", "nomic-embed-text"),
        timeout=ollama_raw.get("timeout", 180),
        temperature=ollama_raw.get("temperature", 0.0),
        think=ollama_raw.get("think"),
        num_ctx=ollama_raw.get("num_ctx", 8192),
        sampling=dict(ollama_raw.get("sampling") or {}),
        log_full_prompts=bool(ollama_raw.get("log_full_prompts", False)),
        improvisation_temperatures=[float(t) for t in (ollama_raw.get("improvisation_temperatures") or [0.0, 0.05, 0.15, 0.3, 0.5])][:5],
    )

    narration_raw = raw.get("narration", {})

    tts_raw = raw.get("tts", {})
    tts_defaults = TTSConfig()
    tts = TTSConfig(
        enabled=tts_raw.get("enabled", tts_defaults.enabled),
        engine=tts_raw.get("engine", tts_defaults.engine),
        model_path=tts_raw.get("model_path", tts_defaults.model_path),
        voices_path=tts_raw.get("voices_path", tts_defaults.voices_path),
        piper_voices_dir=tts_raw.get("piper_voices_dir", tts_defaults.piper_voices_dir),
        piper_use_cuda=bool(tts_raw.get("piper_use_cuda", tts_defaults.piper_use_cuda)),
        default_voice=tts_raw.get("default_voice", tts_defaults.default_voice),
        sample_text=tts_raw.get("sample_text", tts_defaults.sample_text),
        cache_dir=tts_raw.get("cache_dir", tts_defaults.cache_dir),
        cache_max_mb=int(tts_raw.get("cache_max_mb", tts_defaults.cache_max_mb)),
        max_chars=int(tts_raw.get("max_chars", tts_defaults.max_chars)),
        lead_silence_ms=int(tts_raw.get("lead_silence_ms", tts_defaults.lead_silence_ms)),
        tail_silence_ms=int(tts_raw.get("tail_silence_ms", tts_defaults.tail_silence_ms)),
        eager=tts_raw.get("eager", tts_defaults.eager),
        llm_speaker_attribution=bool(tts_raw.get(
            "llm_speaker_attribution", tts_defaults.llm_speaker_attribution)),
        autoread_default=bool(tts_raw.get("autoread_default", tts_defaults.autoread_default)),
    )

    stt_raw = raw.get("stt", {}) or {}
    stt = STTConfig(
        enabled=bool(stt_raw.get("enabled", True)),
        model=str(stt_raw.get("model", "base")),
        models_dir=str(stt_raw.get("models_dir", "data/stt")),
        threads=int(stt_raw.get("threads", 4)),
    )

    return Config(
        app_name=app_raw.get("name", "Amelia Project"),
        host=app_raw.get("host", "127.0.0.1"),
        check_for_updates=bool(app_raw.get("check_for_updates", True)),
        port=app_raw.get("port", 8000),
        https_port=int(app_raw.get("https_port", 8443) or 0),
        max_players=int(app_raw.get("max_players", 4)),
        debug=app_raw.get("debug", False),
        database_path=db_raw.get("path", "data/dnd.db"),
        campaigns_path=raw.get("campaigns_path", "campaigns"),
        max_context_events=memory_raw.get("max_context_events", 15),
        embed_provider=str(memory_raw.get("embed_provider", "builtin")).lower(),
        embed_dir=memory_raw.get("embed_dir", "data/embedder/nomic-embed-text-v1.5"),
        embed_download=bool(memory_raw.get("embed_download", True)),
        embed_threads=int(memory_raw.get("embed_threads", 0)),
        summary_interval=memory_raw.get("summary_interval", 10),
        ollama=ollama,
        tts=tts,
        stt=stt,
        enable_repeat_guard=narration_raw.get("enable_repeat_guard", True),
        enable_drift_guard=narration_raw.get("enable_drift_guard", True),
        enable_dice_guard=narration_raw.get("enable_dice_guard", True),
        enable_encounter_guard=narration_raw.get("enable_encounter_guard", True),
        enable_combat_narration_guard=narration_raw.get("enable_combat_narration_guard", True),
        enable_prompt_leak_guard=narration_raw.get("enable_prompt_leak_guard", True),
        enable_npc_count_guard=narration_raw.get("enable_npc_count_guard", True),
        enable_no_reply_guard=narration_raw.get("enable_no_reply_guard", True),
        enable_speaker_markers=bool(narration_raw.get("enable_speaker_markers", False)),
        script_format=bool(narration_raw.get("script_format", True)),
        conversation_turn=bool(narration_raw.get("conversation_turn", True)),
        enable_scene_split=narration_raw.get("enable_scene_split", True),
        audience=str(narration_raw.get("audience", "young")),
        enable_player_support=bool(narration_raw.get("enable_player_support", True)),
        enable_prose_slot_filter=narration_raw.get("enable_prose_slot_filter", True),
        enable_wandering_encounters=narration_raw.get("enable_wandering_encounters", True),
        enable_prewritten_prose=narration_raw.get("enable_prewritten_prose", True),
        max_history_messages=int(narration_raw.get("max_history_messages", 6)),
        campaigns_pin=str(raw.get("campaigns_pin", "0000")),
    )
