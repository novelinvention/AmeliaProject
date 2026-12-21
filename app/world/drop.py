"""Item-dropping intent detection.

`is_drop_intent` is used to redirect typed drop phrasing ("drop the
dagger", "put the vial back") to the Drop button in the inventory panel --
dropping an item is resolved only via POST /api/items/{id}/drop
(app/api/characters.py), never from free text.
"""

from __future__ import annotations
import re

from app.world.world_engine import is_quoted_speech

_DROP_SINGLE_VERBS = re.compile(
    r"\b(drop|drops|dropped|dropping|discard|discards|discarded|discarding|"
    r"toss|tosses|tossed|tossing)\b",
    re.IGNORECASE,
)

# "drop" is also combat/movement slang: "drop him with two rounds", "the
# team drops the other three", "I drop prone / drop to the floor / drop
# back". None of those are a request to put an inventory item on the
# ground. Confirmed live: "...while my team drops the other three" during
# the plane takedown got the item-drop lockdown notice. Same idiom-
# awareness shape as world_engine._TAKE_IDIOM_RE.
_DROP_IDIOM_RE = re.compile(
    r"\b(?:drop|drops|dropped|dropping)\s+"
    r"(?:him|her|them|it|prone|down\s+prone|to\s+(?:the\s+)?(?:floor|ground|deck|dirt|knee|"
    r"a\s+knee)|back|low|flat|behind|the\s+(?:target|man|guy|shooter|escort|other|others|"
    r"last|first|nearest|three|two|rest))\b"
    r"|\b(?:team|guys|others|they|we|men|shooters?)\s+drops?\b",
    re.IGNORECASE,
)

# "put the vial back", "set the book down", "leave the torch behind" --
# these all name the object between the verb and its target word ("put the
# vial back", not "put back the vial"), so a fixed adjacent-phrase pattern
# misses them. Each of these allows up to 40 characters of gap between verb
# and target instead. The put-back lookbehind excludes "put my/your/his/
# her/their back" (a body part, not a drop).
_PUT_BACK_RE = re.compile(
    r"\bput(?:s|ting)?\b.{0,40}?"
    r"(?<!my )(?<!your )(?<!his )(?<!her )(?<!their )\bback\b",
    re.IGNORECASE,
)
_PUT_DOWN_RE = re.compile(r"\bput(?:s|ting)?\b.{0,40}?\bdown\b", re.IGNORECASE)
_SET_DOWN_RE = re.compile(r"\bset(?:s|ting)?\b.{0,40}?\bdown\b", re.IGNORECASE)
_LEAVE_BEHIND_RE = re.compile(
    r"\b(?:leave|leaves|leaving|left)\b.{0,40}?\bbehind\b", re.IGNORECASE
)


#: "put out an APB / a statement / word", "put out that ..." -- announce,
#: not set an object down. And a turn that opens by addressing someone
#: ("Jed, ...") with no bare drop verb is dialogue, not an item drop.
_PUT_OUT_RE = re.compile(r"\bput(?:s|ting)?\s+out\b", re.IGNORECASE)
_ADDRESSING_RE = re.compile(r"^\s*[\"']?[A-Z][\w'-]+,\s")
#: "put the guard down", "put him down", "put two rounds down" -- to
#: subdue/fell a person, not to set an object on the ground.
_PUT_PERSON_DOWN_RE = re.compile(
    r"\bput(?:s|ting)?\s+(?:him|her|them|"
    r"(?:the|a|an|that|this)\s+(?:guard|man|guy|shooter|target|driver|sentry|"
    r"kid|woman|dog|animal|body)|\w+\s+rounds?|\w+\s+bullets?)\s+down\b",
    re.IGNORECASE,
)


def is_drop_intent(player_action: str) -> bool:
    """True if the action text contains a drop/discard/put-back verb."""
    if is_quoted_speech(player_action):
        return False
    if _PUT_OUT_RE.search(player_action) or _PUT_PERSON_DOWN_RE.search(player_action):
        return False
    if _ADDRESSING_RE.match(player_action) and not _DROP_SINGLE_VERBS.search(player_action):
        return False
    if _DROP_IDIOM_RE.search(player_action) and not _PUT_BACK_RE.search(player_action) \
            and not _PUT_DOWN_RE.search(player_action) and not _SET_DOWN_RE.search(player_action):
        # A combat/movement "drop" -- but only when that's the ONLY drop
        # signal; "drop him and set the vial down" still has a real one.
        _dsv = _DROP_SINGLE_VERBS.findall(player_action)
        if len(_dsv) <= 1:
            return False
    return bool(
        _DROP_SINGLE_VERBS.search(player_action)
        or _PUT_BACK_RE.search(player_action)
        or _PUT_DOWN_RE.search(player_action)
        or _SET_DOWN_RE.search(player_action)
        or _LEAVE_BEHIND_RE.search(player_action)
    )
