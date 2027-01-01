"""Checks on a scripted reply that the small model is told about and still gets wrong.

- Nobody in particular was spoken to, yet everyone present answers: keep the first one or two.
- Someone who is only a voice or a face on a screen (campaign `remote_callers:`) is described as being in the room.
- The player is narrated walking into a room they are already standing in.
- "What happens now?" is answered with an invented task: the engine states the real objective instead.

No model calls."""
from __future__ import annotations

import re
from typing import Any

_REPORT = re.compile(r"\b(?:report|status|sitrep|sit-rep|update)\b", re.I)
_DOING = re.compile(r"^\W*I\s+(?:search|look|examine|inspect|listen|check|study|scan|survey)\b", re.I)
# The whole message, nothing else: "what are the next steps for the mech team, Royce?" is talk, and goes to the model.
_WHAT_NEXT = re.compile(
    r"^\W*(?:(?:so|ok|okay|and|well)\W+)?(?:what(?:'s|’s|\s+is)?\s+next|what\s+now|what\s+happens\s+(?:now|next)|"
    r"what\s+(?:do|should)\s+(?:we|i)\s+do\s+(?:now|next))\W*$", re.I)
_BODY = re.compile(
    r"\b(?:sit(?:s|ting)?|sat|stand(?:s|ing)?|stood|walk(?:s|ing)?|step(?:s|ping)?|lean(?:s|ing)?|nod(?:s|ding)?|"
    r"looks?\s+up|shrugs?|gestures?|reach(?:es|ing)?|hand(?:s|ing)\s|crosses|paces|rises|turns\s+to|beside|next\s+to)\b", re.I)
_PLAYER_ARRIVES = re.compile(r"^\s*You\s+(?:walk|step|stride|head|enter|come|move)s?\s+(?:in|into)\b[^.!?]*[.!?]\s*", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])(?<!\bMr\.)(?<!\bMrs\.)(?<!\bDr\.)\s+")


# Something loud or violent that nobody in the room could ignore: then everyone may react, however few were spoken to.
_STARTLING_DEED = re.compile(
    r"(?:^|\bI\s+(?:\w+ly\s+)?|\b(?:and|then)\s+(?:I\s+)?)"
    r"(?:(?:fire|discharge)\s+(?:off\s+)?(?:it\b|(?:my|the|a)\s+(?:[a-z'’-]+\s+){0,2}?(?:gun|pistol|sidearm|handgun|revolver|rifle|"
    r"shotgun|musket|blaster|cannon|weapon|shot|round)\b|(?:a\s+)?warning\s+shot)"
    r"|shoot\b|stab\b|punch\b|smash(?:\s|es)|shatter\b|detonate\b|blow\s+up\b|set\s+off\b|scream\b|slam\b"
    r"|(?:sound|trigger|pull|hit|activate)\s+(?:the\s+|an?\s+)?(?:[a-z]+\s+)?alarm\b)", re.I)
_STARTLING_NOISE = re.compile(
    r"\b(?:explosion|explodes?|exploded|detonat\w+|gunshots?|gunfire|shots?\s+(?:rings?|rang)\s+out|deafening|klaxons?|"
    r"sirens?\s+(?:wail|blare|sound|scream)\w*|alarms?\s+(?:blare|sound|ring|shriek|scream|wail|go(?:es)?\s+off)\w*|"
    r"screams?\b|screamed|shatters?\b|shattered|crash(?:es)?\s+(?:to|into|down|through))", re.I)


def startling(action: str = "", narration: str = "") -> bool:
    """A violent or very loud thing the player does (`action`), or that happens in the reply's narration."""
    said = (action or "").strip()
    deed = bool(said) and not said.endswith("?") and '"' not in said and "“" not in said and bool(_STARTLING_DEED.search(said))
    return deed or bool(_STARTLING_NOISE.search(narration or ""))


async def expected(llm, action: str, place: str, before: list[str], present: list[str]) -> bool:
    """Were the people here expecting this loud or violent thing? Asked of the model, because only the story knows: a shot
    on a firing range or one they asked for alarms no one. No answer counts as expected, so a failure changes nothing."""
    lately = "\n".join(str(x).strip()[:600] for x in before[-4:] if str(x).strip()) or "(nothing)"
    prompt = (f"Place: {place}\nPeople here: {', '.join(present)}\nWhat happened just before:\n{lately}\n\n"
              f"Now the player does this: \"{action.strip()[:300]}\"\n\n"
              "Were the people here expecting it? They were if they asked for it or ordered it, agreed to it, were warned "
              "it was coming, are already fighting, or it is the ordinary thing done in this place or job (a firing range, "
              "a hunt, a drill, planned blasting). Doing it out of the blue is not expected.\n"
              "Answer with one word: yes or no.")
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0, timeout=60)
    except Exception:
        return True
    return not str(raw or "").strip().strip('*"\' ').lower().startswith("no")


def speaker_limit(action: str, present: list[str], group_note: str, book_script: str) -> int | None:
    """How many people may answer words aimed at nobody: None for no limit (someone was asked for, or it is a book turn)."""
    from app.agents.narrator import _GROUP_WORDS, is_spoken_to
    if (book_script or group_note or len(present or []) < 3 or _GROUP_WORDS.search(action or "")
            or _REPORT.search(action or "") or any(is_spoken_to(n, action or "") for n in present)):
        return None
    return 1 if _DOING.search(action or "") else 2


def asks_what_next(action: str) -> bool:
    return bool(_WHAT_NEXT.match(action or ""))


def cap_speakers(beats: list, limit: int) -> tuple[list, bool]:
    heard: list[str] = []
    kept = []
    for b in beats:
        if b.kind == "speech" and b.speaker and b.speaker != "player":
            if b.speaker not in heard:
                heard.append(b.speaker)
            if heard.index(b.speaker) >= limit:
                continue
        kept.append(b)
    return kept, len(kept) != len(beats)


def clean_narration(beats: list, remote: list[str]) -> tuple[list, bool]:
    """Drop the narration sentences that walk the player in, or give a remote caller a body in the room."""
    from app.agents.narrator import is_spoken_to
    out: list[Any] = []
    changed = False
    for b in beats:
        if b.kind != "narration":
            out.append(b)
            continue
        text = _PLAYER_ARRIVES.sub("", b.text)
        if remote:
            text = " ".join(s for s in _SENTENCE.split(text)
                            if not (_BODY.search(s) and any(is_spoken_to(n, s) for n in remote)))
        if text != b.text:
            changed = True
            if not text.strip():
                continue
            b = type(b)("narration", text.strip())
        out.append(b)
    return out, changed
