"""Durable per-turn record of real play, for building regression scenarios.

Why this exists: the game database holds only the most recently loaded
campaign, so a real play session (2026-10-03, an example book) was lost
when the next campaign loaded and had to be rebuilt from the LLM transcript.
This appends one JSON line per player turn to
``logs/sessions/<campaign-slug>/<YYYY-MM-DD>.jsonl`` -- the player's exact
words, the narration they were shown, where they were, and what the
objective said -- so every live bug can become a replayable scenario
(tools/replay_real_session.py).

Fail-open by design: recording must never break a turn.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path("logs") / "sessions"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "unknown").lower()).strip("_") or "unknown"


def record_turn(
    campaign_name: str,
    *,
    session_id: int,
    character_name: str,
    location_id: str,
    action: str,
    narration: str,
    objective: str = "",
    base_dir: Path | None = None,
) -> Path | None:
    """Append one turn. Returns the file written, or None on any failure."""
    try:
        folder = (base_dir or SESSIONS_DIR) / _slug(campaign_name)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y-%m-%d}.jsonl"
        row = {
            "ts": time.time(),
            "campaign": campaign_name,
            "session_id": session_id,
            "character": character_name,
            "location_id": location_id,
            "action": action,
            "narration": narration,
            "objective": objective,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path
    except Exception as exc:  # pragma: no cover - fail open
        logger.debug("session record failed: %s", exc)
        return None


def load_turns(path: Path) -> list[dict]:
    """Read a session file back, skipping any damaged line."""
    out: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out
