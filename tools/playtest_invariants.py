"""Per-turn invariant checks for playtests -- no LLM, no network.

Each check is a bug class found in REAL play (an example book,
2026-10-03) that the older heuristics in tools/playtest.py's Auditor never
looked for. Pure functions over what the player was shown, so the same
checks run live (tools/playtest.py), over a recorded real session
(tools/replay_real_session.py) and in unit tests.

Feed ``TurnInvariants.check`` one ``Turn`` at a time, in order. It keeps the
little state it needs (recent speech, objective age, location history).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HAZARD_WORDS = (
    "fire", "flame", "flames", "smoke", "blaze", "flood", "flooding",
    "gunfire", "explosion", "avalanche", "quake",
)

#: Instruction text that should never reach a player.
LEAK_PATTERNS = (
    r"copy the location value",
    r"character-for-character",
    r"\[LOCATION:",
    r"═══",
    r"GAME STATE",
    r"WHO IS PHYSICALLY HERE",
    r"private confirmation",
    r"(?m)^\s*Time\s*:\s*Day\s+\d+",
    r"(?m)^\s*Carrying\s*:\s",
    r"(?m)^\s*(?:DECISION|REASON|PROSE)\s*:",      # the prose-reuse protocol
    r"\[\s*[A-Z]{3}\b[^\]\n]{0,40}?\bChecks?\b",      # [CHA (Persuasion) Check: ...]
    r"\[\s*(?:GO\s*(?:->|=>|:)|TAKE\b|HINT\b|CONTINUE\b|DICE\s+RESULTS?)",
)


_FEEDBACK_FILE = __import__("pathlib").Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "user_feedback.jsonl"


def load_user_feedback() -> list[dict]:
    """Things the developer reported from real play (tests/fixtures/user_feedback.jsonl).
    Each has a `quote` phrase; seeing it again is a recurrence of a reported problem."""
    out = []
    try:
        for line in _FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(__import__("json").loads(line))
    except Exception:
        pass
    return out


#: Architectural features a narrator likes to invent ("voices in the hall").
STRUCTURE_NOUNS = ("hall", "hallway", "corridor", "passage", "passageway", "chamber", "courtyard", "cellar",
                   "attic", "balcony", "tower", "stairwell", "staircase", "gallery", "atrium", "foyer", "vestibule")


def invented_structures(narration: str, place_text: str) -> list[str]:
    """Structure nouns the narration places the scene in ("in the hall", "down the
    corridor") that the location's own text never mentions. Quoted speech is ignored
    (people legitimately talk about other places)."""
    prose = re.sub(r"[\"\u201c][^\"\u201d]*[\"\u201d]", " ", narration or "")
    have = set(re.findall(r"[a-z]+", (place_text or "").lower()))
    found = []
    for noun in STRUCTURE_NOUNS:
        if noun in have or noun + "s" in have:
            continue
        if re.search(rf"\b(?:in|down|along|from|through|into|across|within|inside)\s+(?:the|a|an|this|that)\s+(?:\w+\s+)?{noun}\b",
                     prose, re.IGNORECASE):
            found.append(noun)
    return found


def reading_grade(text: str) -> float:
    """Flesch-Mararlis grade level of the prose (quoted speech included). ~5-6 suits a 10-11 year old."""
    words = re.findall(r"[A-Za-z']+", text or "")
    sents = [x for x in re.split(r"[.!?]+(?:\s|$)", text or "") if x.strip()]
    if len(words) < 25 or not sents:
        return 0.0
    def syl(w: str) -> int:
        w = w.lower().strip("'")
        n = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
            n -= 1
        return max(1, n)
    syllables = sum(syl(w) for w in words)
    return 0.39 * len(words) / len(sents) + 11.8 * syllables / len(words) - 15.59


def longest_sentence(text: str) -> int:
    return max((len(re.findall(r"[A-Za-z']+", x)) for x in re.split(r"[.!?]+(?:\s|$)", text or "")), default=0)


@dataclass
class Turn:
    n: int
    action: str
    narration: str
    location_id: str = ""
    location_name: str = ""
    location_description: str = ""
    objective: str = ""
    seconds: float = 0.0
    state_sig: str = ""          # anything that should change when play progresses
    place_text: str = ""         # everything the location itself says (name, description, authored prose, exits)
    present_names: tuple = ()    # NPCs in the scene: with these, the dialog checks (who speaks each line) run too
    player_names: tuple = ()


@dataclass
class Finding:
    turn: int
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"turn {self.turn}: {self.kind}: {self.detail}"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (text or "").lower()).strip()


def quoted_speech(text: str) -> list[str]:
    """Spoken lines: text in straight or curly double quotes, 3+ words."""
    out = []
    for m in re.finditer(r"[\"“]([^\"”]{8,})[\"”]", text or ""):
        line = _norm(m.group(1))
        if len(line.split()) >= 3:
            out.append(line)
    return out


_CONDITIONAL = re.compile(r"\b(?:may|might|could|can|would|will|if|when|whenever|someday|possible|possibly|perhaps|have|had|has|was|were|been|torn|burned|burnt|scorched|ruined|aftermath|after)\b", re.I)


def hazards_in(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return {w for w in HAZARD_WORDS if w in words}


def ongoing_hazards_in(description: str) -> set[str]:
    """Hazard words in sentences that describe something happening now ("a wall of fire … MAY meet you" does not count)."""
    return set().union(*[hazards_in(x) for x in re.split(r"(?<=[.!?])\s+", description or "") if not _CONDITIONAL.search(x)]) \
        if description else set()


@dataclass
class TurnInvariants:
    #: A spoken line repeated this many times within ``loop_window`` turns.
    loop_repeats: int = 3
    loop_window: int = 8
    #: Objective text unchanged this many turns, after the player has moved.
    stuck_turns: int = 10
    #: Nothing in ``state_sig`` changed for this many turns.
    no_progress_turns: int = 8
    #: A location hazard missing from this many consecutive turns there.
    hazard_gap: int = 2
    #: Reading level for a school-aged audience: narration at or above this grade for this many turns running.
    max_grade: float = 10.0
    grade_turns: int = 3
    slow_seconds: float = 45.0
    #: Off for a campaign whose audience is not children (e.g. example_campaign is made for the book's author).
    check_reading: bool = True

    _speech: list[list[str]] = field(default_factory=list)
    _obj: str = ""
    _obj_turns: int = 0
    _obj_moved: bool = False
    _loc_hist: list[str] = field(default_factory=list)
    _names_hist: list[str] = field(default_factory=list)
    _last_sig: str | None = None
    _sig_turns: int = 0
    _hazard_miss: int = 0
    _hard_streak: int = 0
    _flagged: set = field(default_factory=set)

    def _once(self, key: tuple) -> bool:
        if key in self._flagged:
            return False
        self._flagged.add(key)
        return True

    def check(self, t: Turn) -> list[Finding]:
        out: list[Finding] = []
        add = lambda kind, detail: out.append(Finding(t.n, kind, detail))
        narr = t.narration or ""

        # -- who speaks each line (tools/dialog_checks.py; only the problems the game's own text handling can cause) ------
        if t.present_names and narr:
            try:
                from dialog_checks import check_dialog
                for df in check_dialog(t.action, narr, list(t.present_names), list(t.player_names)):
                    if df.severity == "text":
                        add("dialog-" + df.kind, f"{df.detail}: {df.snippet[:100]}")
            except Exception:                                      # a checker fault must never stop a playtest
                pass

        # -- leaked instructions -------------------------------------------------
        for pat in LEAK_PATTERNS:
            if re.search(pat, narr, re.IGNORECASE):
                add("instruction-leak", f"player-facing text contains {pat!r}")
                break

        # -- something the developer already reported from real play, seen again ------------
        # The "(Your objective: ...)" reminder is campaign-authored text about somewhere else, not the scene.
        scene_only = re.sub(r"\(Your objective:[^)]*\)", "", narr)
        scene_only = re.sub(r"\[SYSTEM NOTICE:[^\]]*\]", "", scene_only)      # the engine's "story moves forward" notice
        low = _norm(scene_only)
        for fb in load_user_feedback():
            q = _norm(fb.get("quote", ""))
            if q and q in low:
                # An "invented structure" report is only a recurrence where the place really lacks it.
                if fb.get("kind") == "invented-structure" and t.place_text:
                    nouns = [n for n in STRUCTURE_NOUNS if n in q.split()]
                    have = set(re.findall(r"[a-z]+", t.place_text.lower()))
                    if nouns and all(n in have for n in nouns):
                        continue
                add("user-reported-recurrence", f"seen again: {fb.get('quote')!r} ({fb.get('note', '')[:110]})")

        # -- an invented hall / corridor / courtyard -------------------------------------------
        if t.place_text and not narr.lstrip().startswith("You are at "):
            bad = invented_structures(scene_only, t.place_text)
            if bad:
                add("invented-structure", f"narration puts the scene in a {', '.join(bad)} that {t.location_name or 'this place'} never mentions")

        # -- reply opens by echoing the player's own words ------------------------
        a, first = _norm(t.action), _norm(narr.split("\n", 1)[0])
        if len(a.split()) >= 2 and first and (first == a or first.startswith(a)):
            add("echoed-player-text", f"narration opens with the player's own line: {t.action[:60]!r}")

        # -- an NPC repeating the same spoken line -----------------------------------
        lines = quoted_speech(narr)
        self._speech.append(lines)
        window = self._speech[-self.loop_window:]
        for line in set(lines):
            seen = sum(1 for turn_lines in window if line in turn_lines)
            if seen >= self.loop_repeats and self._once(("loop", line)):
                add("npc-line-loop",
                    f"same spoken line {seen}x in the last {len(window)} turns: {line[:70]!r}")

        # -- a location hazard that stops being mentioned -----------------------------
        # The injected "_trading_post" start location carries the campaign
        # blurb ("the Sun Stones keep burning"), which is not a hazard.
        hazards = ongoing_hazards_in(t.location_description) if not t.location_id.startswith("_") else set()
        if hazards and t.location_id:
            if hazards & hazards_in(narr):
                self._hazard_miss = 0
            else:
                self._hazard_miss += 1
                if self._hazard_miss >= self.hazard_gap and self._once(("hazard", t.location_id, t.n // 5)):
                    add("hazard-dropped",
                        f"{t.location_name or t.location_id} is described with {sorted(hazards)} "
                        f"but {self._hazard_miss} turns in a row never mention it")
        else:
            self._hazard_miss = 0

        # -- the previous place's name leaking into this one ------------------------------
        moved = bool(self._loc_hist) and t.location_id != self._loc_hist[-1]
        # The deterministic arrival text ("You are at X." + authored prose) is
        # written by the campaign author and may name neighbouring places.
        if moved and self._names_hist and not narr.lstrip().startswith("You are at "):
            prev = set(re.findall(r"[a-záéíóúñ]{5,}", self._names_hist[-1].lower()))
            here = set(re.findall(r"[a-záéíóúñ]{5,}", (t.location_name or "").lower()))
            # A word the current place's own description uses is not a leak
            # (the street outside a "Burning Panadería" is full of burning).
            here |= set(re.findall(r"[a-záéíóúñ]{5,}", (t.location_description or "").lower()))
            for w in sorted(prev - here - {"rivermouth", "street"}):
                if re.search(rf"\b(?:the|this|small|little)\s+{re.escape(w)}\b", narr.lower()) \
                        and self._once(("bleed", t.n, w)):
                    add("location-bleed",
                        f"just left {self._names_hist[-1]!r} but narration says '... {w}' "
                        f"while at {t.location_name!r}")
        self._loc_hist.append(t.location_id)
        self._names_hist.append(t.location_name)

        # -- objective that never moves ------------------------------------------------
        if t.objective != self._obj:
            self._obj, self._obj_turns, self._obj_moved = t.objective, 0, False
        else:
            self._obj_turns += 1
            if moved:
                self._obj_moved = True
            if self._obj and self._obj_moved and self._obj_turns >= self.stuck_turns \
                    and self._once(("stuck", self._obj)):
                add("objective-stuck",
                    f"objective unchanged for {self._obj_turns} turns, including a location change: "
                    f"{self._obj[:80]!r}")

        # -- nothing changes at all (the "ughhh" dead end) ------------------------------------
        if t.state_sig == self._last_sig:
            self._sig_turns += 1
            if self._sig_turns >= self.no_progress_turns and self._once(("noprog", t.n // 10)):
                add("no-progress",
                    f"no location/objective/inventory/HP change for {self._sig_turns} turns")
        else:
            self._last_sig, self._sig_turns = t.state_sig, 0

        # -- too hard to read for the audience (school-aged children) ------------------------
        if self.check_reading and narr and not narr.lstrip().startswith(("[SYSTEM NOTICE", "Next:")):
            grade, longest = reading_grade(narr), longest_sentence(narr)
            if grade >= self.max_grade or longest >= 45:
                self._hard_streak += 1
            else:
                self._hard_streak = 0
            if self._hard_streak >= self.grade_turns and self._once(("grade", t.n // 20)):
                add("too-hard-to-read", f"reading level ~grade {grade:.0f} (longest sentence {longest} words) for "
                                        f"{self._hard_streak} turns running; the audience is school-aged children")
        # -- slow turn ---------------------------------------------------------------------------
        if t.seconds > self.slow_seconds:
            add("slow-turn", f"{t.seconds:.0f}s")
        return out
