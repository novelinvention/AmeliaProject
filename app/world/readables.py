"""Things that say something when read or played (a helmet log, a note, a sign): the engine hands the narrator the exact words.

An item whose description holds `READS: <text>` has that text, and only that text, on it. When the player reads, plays,
listens to or examines it (it must be carried, or lying in the room), the narrator is told to report exactly those words.
Without this the small narrator makes up a log's contents, and the story's clue ("two ninety and falling") never reaches the player.
"""
from __future__ import annotations

import re

_MARK = re.compile(r"\bREADS:\s*(.+)$", re.S)
_VERBS = re.compile(r"\b(read|play|replay|listen|hear|examine|inspect|check|study|look at|open|watch|review|decode)\b", re.I)


def reads_text(description: str) -> str:
    m = _MARK.search(description or "")
    return m.group(1).strip() if m else ""


def item_title(name: str) -> str:
    """'Helmet Log: Rhys Calloway' -> 'helmet log'."""
    return (name or "").split(":")[0].strip().lower()


def matches_action(name: str, action: str, other_names: list[str] | None = None) -> bool:
    """The action reads/plays this item: its full title is named, or its last word alone ("the log") when no other item
    here shares that word (two logs: only the full title counts, so one is never read in place of the other)."""
    a = (action or "").lower()
    title = item_title(name)
    if not title or not _VERBS.search(a):
        return False
    if title in a:
        return True
    plain = re.sub(r"^\S+['\u2019]s\s+", "", title)          # "imre's radio log" is also "the radio log"
    words = title.split()
    if plain in a or (len(words) >= 2 and " ".join(words[-2:]) in a):
        return True
    last = title.split()[-1] if title.split() else ""
    if len(last) < 3 or re.search(rf"\b{re.escape(last)}s?\b", a) is None:
        return False
    return not any(last in item_title(o).split() for o in (other_names or []) if item_title(o) != title)


def public_description(description: str) -> str:
    """The description without the READS text (what the loot list shows)."""
    return _MARK.sub("", description or "").strip()


async def readable_texts(db, campaign_id: int, character, action: str) -> list[tuple[str, str]]:
    """[(item name, exact text)] for the things the player is reading or playing this turn."""
    if character is None or not _VERBS.search(action or ""):
        return []
    rows = []
    async with db.execute(
        "SELECT name, description FROM items WHERE campaign_id = ? AND owner_type = 'player' AND owner_id = ?",
        (campaign_id, character.id),
    ) as cur:
        rows += [dict(r) for r in await cur.fetchall()]
    async with db.execute(
        "SELECT i.name, i.description FROM items i JOIN locations l ON l.id = i.owner_id "
        "WHERE i.campaign_id = ? AND i.owner_type = 'location' AND l.campaign_id = ? AND l.location_id = ?",
        (campaign_id, campaign_id, character.current_location),
    ) as cur:
        rows += [dict(r) for r in await cur.fetchall()]
    out = []
    for r in rows:
        text = reads_text(r["description"])
        if text and matches_action(r["name"], action, [x["name"] for x in rows if x is not r]):
            out.append((r["name"], text))
    return out


_WORDS = re.compile(r"[A-Za-z0-9']+")


def _put_in_exact_text(reply: str, exact: str, ew: list[str]) -> str:
    """The reply only summarised the words ("the recording states the schedule update"). Swap the sentence that comes closest to
    them for the exact text; with no such sentence, add the text as its own paragraph."""
    key = {w for w in ew if len(w) > 3}
    cue = re.compile(r"\b(?:recording|recorded|log|logs|read|reads|reading|plays|played|says|states|stating|voice|note|message|"
                     r"entry|entries|written|writes|text|transmission|tape)\b", re.I)
    best, score = None, 1
    for m in re.finditer(r"[^.!?\n]+[.!?]+|[^.!?\n]+$", reply):
        sent_words = {w.lower() for w in _WORDS.findall(m.group(0)) if len(w) > 3}
        n = len(sent_words & key)
        if n > score and (n >= 3 or cue.search(m.group(0))):
            best, score = m, n
    if best is not None:
        head = reply[:best.start()].rstrip()
        return (head + (" " if head else "") + exact.strip() + " " + reply[best.end():].lstrip()).strip()
    return reply.rstrip() + "\n\n" + exact.strip()


def restore_exact_text(reply: str, exact: str, min_share: float = 0.6) -> str:
    """The narrator was told to report `exact` word for word and mostly did, but dropped or reworded some of it. Where the reply
    holds most of those words in order, replace that stretch of the reply with the exact text. A reply that holds the exact
    text already, or little of it, is returned unchanged. Pure; no model call."""
    import difflib
    if not reply or not exact:
        return reply
    rw = [(m.group(0).lower(), m.start(), m.end()) for m in _WORDS.finditer(reply)]
    ew = [m.group(0).lower() for m in _WORDS.finditer(exact)]
    if len(ew) < 6 or not rw:
        return reply
    sm = difflib.SequenceMatcher(None, [w[0] for w in rw], ew, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
    if not blocks or sum(b.size for b in blocks) < min_share * len(ew):
        return _put_in_exact_text(reply, exact, ew)
    first, last = blocks[0], blocks[-1]
    if first.size == 0:
        return reply
    start, end = rw[first.a][1], rw[last.a + last.size - 1][2]
    if " ".join(_WORDS.findall(reply[start:end].lower())) == " ".join(ew):
        return reply                                         # already exact
    return reply[:start] + exact.strip() + reply[end:]


async def readable_block(db, campaign_id: int, character, action: str) -> str:
    """The context block for this turn, or '' when the player is not reading anything that has words on it."""
    parts = [f"{name} says EXACTLY this and nothing else: {text}" for name, text in await readable_texts(db, campaign_id, character, action)]
    if not parts:
        return ""
    return ("═══ WHAT IS WRITTEN OR RECORDED ═══\n" + "\n".join(parts) +
            "\nReport these words as they are (a recording is heard word for word, a note is read word for word). Add no other "
            "contents, data, schematics or names. The people present may react afterwards.")


def drop_tail(reply: str, exact: str) -> str:
    """'...nothing else on it. contains operational data, MICA says.': what is left of the model's sentence after the
    exact words were put in place of its first half."""
    end = (reply or "").find(exact.strip())
    if end < 0:
        return reply
    end += len(exact.strip())
    return reply[:end] + re.sub(r"^[ \t]*[a-z][^.!?\n]*[.!?]?[\"\u201d]?", "", reply[end:], count=1)
