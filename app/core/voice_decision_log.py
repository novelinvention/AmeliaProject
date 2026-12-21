"""Audit log for the multi-voice narration pipeline (dialogue_split.py's
speaker attribution + voice_cast.py / tts_piper.py's voice pick), on the
same model as app/agents/prose_decision.py's reuse/regenerate log.

WHY
---
A wrong voice on a line is easy to notice by ear but hard to catch by
reading code -- the failure mode lives in how a piece of PROSE gets
segmented and attributed, which only a human (or a model) reading real
narration against real output can judge. Recording every decision with the
actual text spoken by each voice, not just IDs, makes that judgement
possible after the fact and in bulk, instead of only in the moment a
player happens to notice something sounds off.

Never raises: an audit log that broke narration would be worse than one
with a gap in it.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DECISION_LOG_PATH = Path("logs/voice_decisions.jsonl")


def log_voice_decision(
    *,
    campaign_id: int,
    engine: str,
    narrator_voice: str,
    segments: list[dict[str, Any]],
    path: Path | None = None,
) -> None:
    """Append one narration call's full segment breakdown.

    `segments` entries carry role, speaker, pronoun, the voice id chosen,
    and the actual text spoken -- everything needed to judge the decision
    later without re-fetching the original narration.
    """
    target = path or DECISION_LOG_PATH
    speaker_segs = [s for s in segments if s.get("role") == "speaker"]
    entry = {
        "ts": time.time(),
        "campaign_id": campaign_id,
        "engine": engine,
        "narrator_voice": narrator_voice,
        "segment_count": len(segments),
        "speaker_count": len(speaker_segs),
        "segments": segments,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("Could not write voice-decision log entry", exc_info=True)


def summarize_log(path: Path | None = None, limit: int | None = None) -> dict[str, Any]:
    """Aggregate the audit log for a quick pass before reading full
    entries: how often each character actually spoke, and every case
    where the SAME (campaign, speaker) resolved to more than one voice
    id across entries -- the exact shape of the concurrency bug this log
    was built to catch, and the first thing worth checking after any
    change to dialogue_split.py or the voice casters."""
    target = path or DECISION_LOG_PATH
    if not target.exists():
        return {"total": 0, "turns_with_dialogue": 0, "speaker_lines": 0,
                 "voice_by_speaker": {}, "unstable_speakers": []}

    import collections

    total = 0
    turns_with_dialogue = 0
    speaker_lines = 0
    # (campaign_id, speaker) -> {voice_id: count}
    voice_by_speaker: dict[tuple[int, str], collections.Counter] = collections.defaultdict(collections.Counter)
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        total += 1
        cid = entry.get("campaign_id", 0)
        segs = entry.get("segments") or []
        if any(s.get("role") == "speaker" for s in segs):
            turns_with_dialogue += 1
        for s in segs:
            if s.get("role") != "speaker" or not s.get("speaker"):
                continue
            speaker_lines += 1
            voice_by_speaker[(cid, s["speaker"])][s.get("voice", "")] += 1

    unstable = [
        {"campaign_id": cid, "speaker": spk, "voices": dict(counts)}
        for (cid, spk), counts in voice_by_speaker.items()
        if len(counts) > 1
    ]
    return {
        "total": total,
        "turns_with_dialogue": turns_with_dialogue,
        "speaker_lines": speaker_lines,
        "distinct_speakers": len(voice_by_speaker),
        "unstable_speakers": unstable[: (limit or 50)],
    }
