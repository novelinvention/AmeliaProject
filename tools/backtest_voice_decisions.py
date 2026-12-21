#!/usr/bin/env python3
"""Replay real, already-generated narration through the CURRENT speaker
attribution + voice-pick pipeline (dialogue_split.py, tts_piper.py's
_pick_voice) and log every decision -- without calling the LLM again and
without synthesizing actual audio, so a full pass over a play session's
transcript takes seconds, not the original hours.

Source text comes from logs/llm_transcript.jsonl (every "stream_chat"
narration response the model has ever produced this install). This is a
regression backstop: run it after any change to dialogue_split.py or a
voice caster, and diff app/core/voice_decision_log.summarize_log()'s
`unstable_speakers` (and a manual read of logs/voice_decisions.jsonl)
against a prior run to see what changed.

Usage:
    python tools/backtest_voice_decisions.py [--campaign-id ID] [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TRANSCRIPT_PATH = Path("logs/llm_transcript.jsonl")


def _load_narration_texts(limit: int | None, protagonist_marker: str | None) -> list[str]:
    """`protagonist_marker` (e.g. "Character : Sam Reed") restricts to
    turns from ONE campaign -- logs/llm_transcript.jsonl accumulates every
    campaign ever played on this install, and the whole point of this
    backtest is checking attribution against a roster that actually
    matches the text, not scoring misses against characters who were
    never in this campaign at all."""
    texts: list[str] = []
    seen: set[str] = set()
    if not TRANSCRIPT_PATH.exists():
        return texts
    for line in TRANSCRIPT_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("kind") != "stream_chat":
            continue
        if protagonist_marker and protagonist_marker not in (entry.get("question") or ""):
            continue
        resp = (entry.get("response") or "").strip()
        # Only turns with actual quoted dialogue are worth attributing --
        # everything else is narration-only and trivially one segment.
        if '"' not in resp and "“" not in resp:
            continue
        if resp in seen:  # a retried/duplicate generation -- skip, not new signal
            continue
        seen.add(resp)
        texts.append(resp)
        if limit and len(texts) >= limit:
            break
    return texts


async def _default_campaign_id() -> int:
    from app.db.database import get_db
    async with get_db() as db:
        cur = await db.execute("SELECT id FROM campaigns ORDER BY id LIMIT 1")
        row = await cur.fetchone()
        return int(row[0]) if row else 0


async def _protagonist_marker(campaign_id: int) -> str | None:
    from app.db.database import get_db
    async with get_db() as db:
        cur = await db.execute(
            "SELECT name FROM player_characters WHERE campaign_id=?", (campaign_id,))
        rows = await cur.fetchall()
    if not rows:
        return None
    # Any one protagonist's name pins the transcript scan to this campaign
    # (see GAME STATE's "Character : <name>" line in narrator.py's prompt).
    return f"Character : {rows[0][0]}"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-id", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from app.config import get_config
    from app.core.tts_piper import PiperTTSEngine
    from app.core.dialogue_split import split_dialogue, _norm_name
    from app.core.voice_cast import guess_gender
    from app.core.voice_decision_log import log_voice_decision
    from app.api.tts import _cast_npcs

    campaign_id = args.campaign_id or await _default_campaign_id()
    if not campaign_id:
        print("No campaign found in the database.")
        return

    cfg = get_config()
    eng = PiperTTSEngine(cfg.tts)
    if not eng.available:
        print(f"Piper engine not available: {eng._load_error}")
        return
    narrator_voice = eng._default_voice()

    cast = await _cast_npcs(campaign_id, None)  # no location filter -- whole roster
    npc_by_name = {_norm_name(n.get("name", "")): n for n in cast if n.get("name")}
    protagonist = next((n["name"] for n in cast if n.get("is_protagonist")), None)
    npcs = [n for n in cast if not n.get("is_protagonist")]   # the player's character is voiced, never name-matched
    names = [n.get("name", "") for n in npcs if n.get("name")]
    genders = {n["name"]: guess_gender(n) for n in npcs if n.get("name")}
    try:
        from app.world.npc_identity import appearance_alias_map
        aliases = appearance_alias_map(npcs, names)
    except Exception:
        aliases = {}

    marker = await _protagonist_marker(campaign_id)
    texts = _load_narration_texts(args.limit, marker)
    print(f"Backtesting {len(texts)} narration turns against campaign {campaign_id} "
          f"({len(names)} NPCs in roster, transcript filter: {marker!r})...")

    turns_with_speaker = 0
    for text in texts:
        segs = split_dialogue(text, names, genders, npc_aliases=aliases, present=names, protagonist=protagonist)
        used: set[str] = set()
        log_segs = []
        any_speaker = False
        for seg in segs:
            voice = narrator_voice
            if seg.role == "speaker" and seg.speaker:
                any_speaker = True
                try:
                    voice = eng._pick_voice(
                        campaign_id, seg.speaker, narrator_voice,
                        npc_by_name.get(_norm_name(seg.speaker)), used,
                        pronoun=getattr(seg, "pronoun", None),
                    )
                    used.add(voice)
                except Exception as exc:
                    print(f"  pick_voice error for {seg.speaker!r}: {exc}")
            spoken = seg.text.strip()
            if not spoken:
                continue
            log_segs.append({
                "role": seg.role, "speaker": seg.speaker,
                "pronoun": getattr(seg, "pronoun", None),
                "voice": voice, "text": spoken,
            })
        if any_speaker:
            turns_with_speaker += 1
        log_voice_decision(campaign_id=campaign_id, engine="piper-backtest",
                           narrator_voice=narrator_voice, segments=log_segs)

    print(f"Done. {turns_with_speaker}/{len(texts)} turns had at least one attributed line.")
    print("Logged to logs/voice_decisions.jsonl (engine=\"piper-backtest\").")


if __name__ == "__main__":
    asyncio.run(main())
