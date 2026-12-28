"""Last cleanup of a narrator reply: leaked labels, a book's speech tag left inside the quote, and repeats."""
from __future__ import annotations

import re

_LEAK = re.compile(r"\s*\bDECISION:\s*[A-Z_]+\b[ \t]*")
_TAG_IN_QUOTE = re.compile(
    r',\s*(?:he|she|they)\s+(?:answered|said|asked|replied|cried|declared)(?:\s+\w+ly)?\.?(?=,?["\u201d])')
#: The model sometimes reads its own instructions aloud: '"Alright, here are the words from the book," he says.'
_PROMPT_ECHO = re.compile(r'"[^"\n]*\b(?:words|lines?|quotes?) from the book\b[^"\n]*"(?:[^".\n]*\.)?[ \t]*', re.IGNORECASE)
_GREETING = re.compile(r"\b(?:hello|hi|welcome|greetings)\b", re.IGNORECASE)


def _stops(text: str) -> str:
    """A book line cut at a semicolon reads 'mastermind;," he says': drop the semicolon."""
    text = re.sub(r'[;:](?=,?["\u201d])', "", text)
    # Two spoken sentences run together: '"I will sail with you That is your choice"'.
    return re.sub(r'["\u201c][^"\u201c\u201d\n]+["\u201d]',
                  lambda m: re.sub(r"(?<=[a-z]) (?=(?:That|We|He|She|It|You|They)\b)", ". ", m.group(0)), text)


def tidy_reply(text: str) -> str:
    # the script format's placeholder left in front of a line: "Name: The air", "Name: Mr. Toad: A road trip!"
    text = re.sub(r'(?m)^[ \t]*Name:[ \t]*[^:\n"]{0,60}$\n?', "", text or "")
    text = re.sub(r'(?m)^([ \t]*"?)Name:[ \t]*(?:[^:\n"]{0,60}:[ \t]*)?', r"\1", text).strip()
    text = _TAG_IN_QUOTE.sub("", _PROMPT_ECHO.sub("", _LEAK.sub(" ", text or "")))
    text = re.sub(r'("[^"\n]{8,}"[^".\n]*\.)(?:\s+\1)+', r"\1", text)   # the same attributed line twice running
    heard: set[str] = set()

    def once(m: re.Match) -> str:                                    # one attributed line, wherever it repeats
        key = re.sub(r"[^a-z ]+", "", m.group(1).lower()).strip()
        if key in heard:
            return ""
        heard.add(key)
        return m.group(0)

    text = re.sub(r'"([^"\n]{4,})"[^".\n]*?\b(?:says|asks)\.', once, text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    seen: set[str] = set()
    greeted = False
    kept = []
    for para in text.split("\n\n"):
        line = re.match(r'\s*"([^"]+)"[^"]*$', para)                 # a paragraph that is one spoken line
        if line:
            said = re.sub(r"[^a-z ]+", "", line.group(1).lower()).strip()
            greeting = len(said.split()) <= 6 and bool(_GREETING.search(said))
            if said in seen or (greeting and greeted):               # everyone saying hello in turn: one is enough
                continue
            seen.add(said)
            greeted = greeted or greeting
        kept.append(para)
    return _stops("\n\n".join(kept).strip())


def drop_absent_speakers(text: str, absent: list[str]) -> str:
    """'The King: My child, ...' while the King is in another room: the model is replaying an earlier line."""
    names = "|".join(re.escape(n) for n in sorted(absent, key=len, reverse=True) if n)
    if not names or re.search(r"\b(?:radio|channel|comms?|telephone|phone|intercom|transmission|recording|over the line)\b",
                              text or "", re.IGNORECASE):          # someone far off can still be heard
        return text
    out = re.sub(rf'(?m)(?:^|(?<=[.!?"\u201d] ))(?:{names}):[ \t][^\n]*', "", text or "").strip()
    return out or "Nothing comes of it."


#: Forcing something: "kick the green door down", "force the window open".
_FORCING = re.compile(r"(?:kick|force|break|smash|ram|pry|prise|wrench|barge)\b.*\b(?:door|window|gate|lock|hatch|lid|chest|grate)\b", re.IGNORECASE)


def failed_as_tried(text: str, action: str) -> str:
    """The roll failed but the reply opens by saying it was done ('You kick the door down.'): say it was tried."""
    m = re.match(r"\s*i\s+(.+?)[\s.!?]*$", action or "", re.IGNORECASE | re.DOTALL)
    if not m:
        return text
    body = re.sub(r"\bmy\b", "your", m.group(1), flags=re.IGNORECASE)
    if _FORCING.match(m.group(1)):     # whatever the model wrote next tends to describe the way now open
        return f"You try to {body}, but it holds."
    return re.sub(rf"\bYou {re.escape(body)}(?=[.!])", lambda _: f"You try to {body}, but it does not work",
                  text or "", count=1, flags=re.IGNORECASE)


#: The player asked to take in the room, so its description is the answer and may be repeated.
_LOOKING = re.compile(r"^\s*(?:i\s+)?(?:look|search|examine|listen)\b|\b(?:where am i|describe|surroundings|look around)\b", re.IGNORECASE)


def _is_said_back(sentence: str, action: str) -> bool:
    """"You say Otter we found your son." -- the player's own words told back to them."""
    if not re.match(r"You (?:say|ask|tell|call)\b", sentence.strip()) or re.search(r'["\u201c]', sentence):
        return False
    said = set(re.findall(r"[a-z']+", (action or "").lower()))
    words = re.findall(r"[a-z']+", sentence.lower())[2:]
    return bool(words) and sum(w in said for w in words) >= 0.8 * len(words)


def drop_room_echo(text: str, room_texts: list, player_action: str) -> str:
    """Take out sentences that only repeat the room's written description in answer to something else the player did."""
    if not text or _LOOKING.search(player_action or ""):
        return text
    plain = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    known = {plain(s) for t in room_texts if isinstance(t, str) for s in re.split(r"(?<=[.!?])\s+", t)}
    known = {k for k in known if len(k.split()) >= 4}
    paras = []
    for para in text.split("\n\n"):
        # "You stand in the small hall…", "The air here is thick with…": setting the scene again for someone already in it
        kept = [s for s in re.split(r"(?<=[.!?])[ \t]+", para)
                if plain(s) not in known and not _is_said_back(s, player_action) and not re.match(r"(?:You (?:stand|are standing) (?:in|on|at|before|inside)|The air|The room is|You wait for)\b|What (?:does|will) [^.?!]+ do\b", s)]
        if kept:
            paras.append(" ".join(kept))
    return "\n\n".join(paras) or text


def polish_reply(text: str, present: list | tuple, place: str | None) -> str:
    """Last small slips: two sentences run together, "The Tin Woodman" capitalised mid-sentence, and someone already in
    the room "entering" it again."""
    text = re.sub(r'(?<=[a-z]{2}[.!?])(?=[A-Z][a-z]+ )', " ", text or "")
    for name in present or ():
        if name.startswith("The "):
            text = re.sub(rf"(?<=[a-z,;] )The (?={re.escape(name[4:])}\b)", "the ", text)
    room = re.sub(r"^(?:the)\s+", "", (place or "").strip(), flags=re.I).split()
    if room and present:
        who = "|".join(re.escape(n) for n in present)
        entered = re.sub(rf'(?<![\w"])(?:{who}) (?:enters|walks into|steps into|comes into) (?:the )?(?:[\w\u2019\']+ )?'
                         rf'{re.escape(room[-1])}\b[^.!?"\n]*[.!?] *', "", text, flags=re.I)
        text = entered.strip() or text
    return text
