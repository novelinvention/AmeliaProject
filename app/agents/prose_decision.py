"""Reuse-or-regenerate decision for pre-written location prose, plus the
audit log that makes that decision reviewable.

WHY
---
Campaign locations carry authored prose generated once at import time
(tools/import_adventure.py's generate_location_prose). On most turns the
right answer is simply to serve it: measured on a real 90-turn playtest,
a 166-character authored description was being expanded into ~1500
characters of largely paraphrastic narration on every visit, at ~37s per
turn, and 50% of turns were pure movement that needed no new prose at
all.

Rather than routing actions to prose slots with a keyword table -- which
is brittle, and which the model is simply better at than a regex -- the
model is shown the pre-written text and asked to decide: does this
already answer what the player did? It replies with a decision, a
reason, and (only when regenerating) new prose.

THE REASON FIELD IS LOAD-BEARING, NOT DECORATION
------------------------------------------------
Two independent purposes:

1. Auditability. Every NEW decision is written to
   logs/prose_decisions.jsonl with the reason and the generated text, so
   the judgement can be reviewed in bulk afterwards and the prompt tuned
   if the model is regenerating when it didn't need to.
2. Compliance. Measured directly against gemma4:e2b at a realistic
   ~1500-token prompt: asked to reply with a bare `USE_PREWRITTEN`
   token, it ignored the instruction and generated 272 tokens of prose
   anyway -- the same instruction-following ceiling that shows up
   elsewhere in this codebase at prompt sizes above ~2k tokens. Giving
   the model an explicit slot to justify itself in is both more
   parseable and more likely to be obeyed than demanding a bare token.

Parsing is deliberately forgiving in one direction only: anything that
isn't a clear, well-formed REUSE decision is treated as NEW. Serving
stale pre-written prose for an action it doesn't actually answer is a
visible, confusing failure; regenerating unnecessarily merely costs
time. When in doubt, spend the time.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Sequence
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DECISION_LOG_PATH = Path("logs/prose_decisions.jsonl")

# The model is asked for `DECISION: REUSE <slot>` / `DECISION: NEW`. Both the
# keyword and the slot are matched case-insensitively, and a slot may be
# absent (a bare REUSE is resolved against the slot actually offered).
#: The slot may arrive bare (`REUSE look`), bracketed (`REUSE [look]`) or
#: angled (`REUSE <look>`). Bracketed is in fact the COMMON case, because the
#: prompt itself labels each passage `[look]`, so the model copies that form --
#: an earlier version of this pattern accepted only the bare word and silently
#: failed to resolve a slot on most real responses.
#: Every optional part uses [ \t] rather than \s so the slot can never be
#: matched across a newline -- with \s the pattern happily swallowed the line
#: break after `DECISION: NEW` and captured the following `REASON` label as
#: the slot name.
_DECISION_RE = re.compile(
    r"^[ \t\"'\u201c\u2018*\[(]*DECISION[ \t]*:[ \t]*(REUSE|NEW)\b[ \t]*"
    r"(?:[\[<][ \t]*([A-Za-z_][A-Za-z_0-9]*)[ \t]*[\]>]|([A-Za-z_][A-Za-z_0-9]*))?",
    re.IGNORECASE | re.MULTILINE,
)
_REASON_RE = re.compile(r"^[\s\"'\u201c\u2018*\[(]*REASON\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
# Everything after a PROSE: marker is the replacement narration.
_PROSE_RE = re.compile(r"^\s*PROSE\s*:\s*\n?(.*)\Z", re.IGNORECASE | re.MULTILINE | re.DOTALL)


@dataclass
class ProseDecision:
    """Outcome of one reuse-or-regenerate judgement."""
    reuse: bool
    slot: str = ""
    reason: str = ""
    prose: str = ""
    #: True when the response couldn't be parsed as a decision at all. The
    #: caller still gets a usable NEW decision (with whatever text came
    #: back as prose), but this flags the prompt as needing attention
    #: rather than the model as having genuinely chosen to regenerate.
    malformed: bool = False
    raw: str = field(default="", repr=False)


def _slot_from_line(line: str, available: "Sequence[str]") -> str:
    """Find an offered slot name anywhere in a DECISION line.

    The positional capture in _DECISION_RE takes the first bare word after
    REUSE, which is wrong the moment the model writes naturally: "REUSE the
    look passage" yields the slot "the". Measured on one 33-turn replay,
    that single article accounted for 2 of 4 malformed decisions -- each one
    a perfectly good reuse thrown away, forcing a regeneration.

    Matching against the slots actually on offer is safe in a way that
    guessing is not: a name that appears in this line AND was offered is
    unambiguous. Longest-first so "search_success" wins over any shorter
    name that happens to be a prefix.
    """
    low = line.lower()
    for name in sorted(available, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name.lower())}\b", low):
            return name.lower()
    return ""


#: The fixed vocabulary of authored *location* prose slots (see
#: app/agents/narrator.py _ALWAYS_SLOTS + _SLOT_CUES and
#: app/campaign_loader/loader.py _normalize_prose). A leaked "[listen]" /
#: "[look]" tag at the head of narration is never legitimate authored text,
#: so these are always stripped even on a turn where that slot wasn't the
#: one offered -- the addressing path (narrator.py) pops scene slots like
#: "look" out of the per-turn offer, which previously left a leaked "[look]"
#: with nothing in `available` to match it. `ambient` also appears as
#: "[ambient_1]" etc; the "_N" form is handled by the regex.
_KNOWN_PROSE_SLOTS = (
    "arrival", "return", "look", "listen", "examine",
    "search_success", "search_empty", "ambient",
)


def _strip_leaked_slot_tags(text: str, available: "Sequence[str]") -> str:
    """Remove a literal "[slot]" or "[slot_N]" tag the model copied verbatim
    from the pre-written-prose prompt block instead of following the
    DECISION protocol -- narrator_user_turn (app/llm/prompts.py) labels
    each offered passage exactly this way (f"[{slot}] {value}"), and a
    weak model shown that text can echo the label along with it.

    Confirmed live: gemma4:e2b, given no DECISION line at all, opened its
    own free-form response with the exact bracketed prompt line it had
    just been shown -- reaching the player as literal "[arrival] The road
    is barely more than a track..." text, immediately followed by its own
    paraphrase of the same passage. Also seen with the tag and the reused
    prose on a SINGLE line ("[look] Middle Eastern faces fill the
    screen..."), so the tag is stripped whether or not text follows it on
    the same line.

    Strips a slot offered this turn (via `available`) OR any name from the
    fixed location-prose vocabulary (`_KNOWN_PROSE_SLOTS`) -- a bracketed
    one of those leading the narration is always a copied prompt label,
    never real text. A coincidental "[something else]" the model wrote on
    its own is still left alone -- same "don't guess" discipline as
    _slot_from_line above."""
    strip_names = set(available) | set(_KNOWN_PROSE_SLOTS)
    if not strip_names:
        return text
    names = sorted((re.escape(s) for s in strip_names), key=len, reverse=True)
    tag_re = re.compile(
        r"^[ \t]*\[(?:" + "|".join(names) + r")(?:_\d+)?\][ \t]*(\n?)",
        re.IGNORECASE | re.MULTILINE,
    )
    return tag_re.sub(r"\1", text).strip()


def parse_decision(
    raw: str,
    offered_slot: str = "",
    available: "Sequence[str]" = (),
) -> ProseDecision:
    """Parse a model response into a ProseDecision.

    Anything ambiguous resolves to NEW -- see the module docstring for why
    that asymmetry is deliberate.
    """
    text = (raw or "").strip()
    if not text:
        return ProseDecision(reuse=False, reason="empty response", malformed=True, raw=raw or "")

    reason_match = _REASON_RE.search(text)
    reason = reason_match.group(1).strip() if reason_match else ""

    decision_match = _DECISION_RE.search(text)
    if not decision_match:
        # No decision line at all. The model most likely just wrote prose
        # (the confirmed failure mode) -- take it as NEW, keep the text,
        # and mark it malformed so the log shows the prompt was ignored.
        return ProseDecision(
            reuse=False, reason=reason or "no DECISION line in response",
            prose=_strip_leaked_slot_tags(text, available), malformed=True, raw=raw,
        )

    verdict = decision_match.group(1).upper()
    # group(2) = bracketed form, group(3) = bare form; only one can match.
    slot = (
        decision_match.group(2) or decision_match.group(3) or ""
    ).strip().lower()
    # A captured slot that was never offered is usually a stray article or
    # adjective ("REUSE the look passage"), not a real choice -- rescue it
    # by looking for a genuinely offered name in the same line.
    if available and slot not in {s.lower() for s in available}:
        # The match itself ends at the captured word, so the rest of the
        # line -- where the real slot name usually sits -- is outside it.
        line_start = text.rfind("\n", 0, decision_match.start()) + 1
        line_end = text.find("\n", decision_match.start())
        decision_line = text[line_start:line_end if line_end != -1 else len(text)]
        slot = _slot_from_line(decision_line, available) or slot
    if not slot:
        slot = (offered_slot or "").strip().lower()

    if verdict == "REUSE":
        # A REUSE naming a slot that wasn't offered is not actionable --
        # there's nothing to serve -- so it falls through to NEW.
        if not slot:
            return ProseDecision(
                reuse=False, reason=reason or "REUSE with no usable slot",
                malformed=True, raw=raw,
            )
        return ProseDecision(reuse=True, slot=slot, reason=reason, raw=raw)

    prose_match = _PROSE_RE.search(text)
    prose = prose_match.group(1).strip() if prose_match else ""
    if not prose:
        # NEW but nothing usable written: strip the control lines and keep
        # whatever remains, so a model that answered in prose without the
        # PROSE: marker still produces a turn rather than an empty one.
        prose = _strip_control_lines(text)
    prose = _strip_leaked_slot_tags(prose, available)
    return ProseDecision(reuse=False, slot=slot, reason=reason, prose=prose, raw=raw)


#: A line of the control protocol. Shared with narrator.py so the
#: "player must never see this" check and the strip that enforces it can
#: never disagree about what the protocol looks like.
CONTROL_LINE_RE = re.compile(
    r"^[ \t]*(DECISION|REASON|PROSE)[ \t]*:", re.IGNORECASE | re.MULTILINE
)


def strip_control_lines(text: str) -> str:
    """Drop every DECISION/REASON/PROSE line, keeping the rest."""
    kept = [
        line for line in (text or "").splitlines()
        if not CONTROL_LINE_RE.match(line)
    ]
    return "\n".join(kept).strip()


#: Kept as a private alias: this module used the underscored name
#: internally before narrator.py needed it too.
_strip_control_lines = strip_control_lines


def log_decision(
    decision: ProseDecision,
    *,
    campaign_id: int,
    location_id: str,
    player_action: str,
    available_slots: list[str],
    path: Path | None = None,
) -> None:
    """Append one decision to the audit log.

    Only NEW decisions carry their generated prose -- a REUSE serves text
    already on file, so recording it again would bloat the log without
    adding anything reviewable. Never raises: an audit log that breaks a
    player's turn would be worse than one with a gap in it.
    """
    target = path or DECISION_LOG_PATH
    entry = {
        "ts": time.time(),
        "campaign_id": campaign_id,
        "location_id": location_id,
        "player_action": player_action[:300],
        "decision": "reuse" if decision.reuse else "new",
        "slot": decision.slot,
        "reason": decision.reason,
        "available_slots": available_slots,
        "malformed": decision.malformed,
    }
    if not decision.reuse:
        entry["generated_prose"] = decision.prose
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("Could not write prose-decision log entry", exc_info=True)


def summarize_log(path: Path | None = None, limit: int | None = None) -> dict[str, Any]:
    """Aggregate the audit log so the reasoning can be reviewed in bulk
    rather than one entry at a time -- which is the point of recording a
    reason at all. Returns counts plus the most common stated reasons for
    regenerating."""
    target = path or DECISION_LOG_PATH
    if not target.exists():
        return {"total": 0, "reuse": 0, "new": 0, "malformed": 0, "reasons": []}

    import collections

    total = reuse = new = malformed = 0
    reasons: collections.Counter = collections.Counter()
    by_slot: collections.Counter = collections.Counter()
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        total += 1
        if entry.get("decision") == "reuse":
            reuse += 1
            by_slot[entry.get("slot", "")] += 1
        else:
            new += 1
            reason = (entry.get("reason") or "(none given)").strip()
            reasons[reason[:120]] += 1
        if entry.get("malformed"):
            malformed += 1
    return {
        "total": total,
        "reuse": reuse,
        "new": new,
        "malformed": malformed,
        "reuse_rate_pct": round(reuse / total * 100, 1) if total else 0.0,
        "reasons": reasons.most_common(limit or 15),
        "slots_used": by_slot.most_common(),
    }
