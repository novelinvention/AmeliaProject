"""Where the time goes in one turn: a one-line-per-turn timing log.

Writes logs/turn_timing.jsonl so a slow turn can be explained with numbers
instead of guesses. One JSON object per turn:

  {"turn": "a1b2c3d4", "session": 7, "total_s": 41.2,
   "marks": {"first_text_s": 33.9, "narration_full_s": 34.0, "done_s": 41.2},
   "phases": {"rules_check_s": 0.0, "memory_s": 0.4},
   "llm_calls": [{"kind": "stream_chat", "label": "narration", "start_s": 1.1,
                  "ttft_s": 2.3, "dur_s": 31.8}, ...]}

and, once the voice clip for that turn has been made, a second line with the same
"turn" id: {"turn": "a1b2c3d4", "event": "tts_prewarm", "seconds": 9.6, "chars": 1040}.
{"event": "tts_speak", ...} lines record the browser's own request for audio.

Pure observation: nothing here changes behaviour, and any failure is swallowed.
"""
from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

_PATH = Path("logs/turn_timing.jsonl")
_current: contextvars.ContextVar["TurnTimer | None"] = contextvars.ContextVar("turn_timer", default=None)


def _write(entry: dict) -> None:
    try:
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        logger.debug("turn timing write failed", exc_info=True)


class TurnTimer:
    def __init__(self, session_id: int | None = None) -> None:
        self.turn = uuid.uuid4().hex[:8]
        self.session_id = session_id
        self.t0 = time.monotonic()
        self.marks: dict[str, float] = {}
        self.phases: dict[str, float] = {}
        self.calls: list[dict] = []
        self._finished = False

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def mark(self, name: str) -> None:
        """First time only: seconds since the turn began."""
        self.marks.setdefault(name + "_s", round(self.elapsed(), 2))

    def add_phase(self, name: str, seconds: float) -> None:
        self.phases[name + "_s"] = round(self.phases.get(name + "_s", 0.0) + seconds, 2)

    def add_call(self, kind: str, label: str, dur_s: float, ttft_s: float | None = None) -> None:
        call = {"kind": kind, "label": label[:48], "start_s": round(max(0.0, self.elapsed() - dur_s), 2),
                "dur_s": round(dur_s, 2)}
        if ttft_s is not None:
            call["ttft_s"] = round(ttft_s, 2)
        self.calls.append(call)

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        total = round(self.elapsed(), 2)
        _write({"turn": self.turn, "session": self.session_id, "ts": round(time.time(), 1), "total_s": total,
                "marks": self.marks, "phases": self.phases, "llm_calls": self.calls})
        slow = max(self.calls, key=lambda c: c["dur_s"], default=None)
        logger.info("Turn %s took %.1fs%s", self.turn, total,
                    f" (slowest model call: {slow['label']} {slow['dur_s']}s)" if slow else "")

    def note(self, event: str, **fields) -> None:
        """A later event for this turn (e.g. the voice clip finishing)."""
        _write({"turn": self.turn, "event": event, **fields})


def start(session_id: int | None = None) -> TurnTimer:
    t = TurnTimer(session_id)
    _current.set(t)
    return t


def current() -> "TurnTimer | None":
    return _current.get()


@contextmanager
def phase(name: str):
    """Time a block against the current turn (a no-op when no turn is being timed)."""
    t = _current.get()
    t0 = time.monotonic()
    try:
        yield
    finally:
        if t is not None:
            try:
                t.add_phase(name, time.monotonic() - t0)
            except Exception:
                pass


def record_call(kind: str, label: str, dur_s: float, ttft_s: float | None = None) -> None:
    t = _current.get()
    if t is not None:
        try:
            t.add_call(kind, label, dur_s, ttft_s)
        except Exception:
            pass


def note_standalone(event: str, **fields) -> None:
    _write({"event": event, "ts": round(time.time(), 1), **fields})
