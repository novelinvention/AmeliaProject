"""The player claims an object they do not have ("I pull a rocket launcher out of my backpack").

The narrator used to play along and describe it. When the action names something taken out of a pocket or pack, or "my X"
to use as a tool or weapon, and nothing carried matches, the narrator is told the character has no such thing, so the
reach finds nothing. Works for any campaign: it reads only the character's own item list.
"""
from __future__ import annotations

import re

_CONTAINER = r"(?:back\s?pack|pack|pockets?|bag|satchel|belt|coat|jacket|sleeve|boot|holster|rucksack|kit|suit)"
_TAKE_OUT = re.compile(
    rf"\b(?:pull|take|draw|grab|fish|produce|retrieve|get|remove|whip|yank|dig|withdraw)\w*\s+(?:out\s+)?(?:a|an|the|my|some|one)?\s*"
    rf"(?P<noun>[a-z][a-z' -]{{1,40}}?)\s+(?:out\s+)?(?:of|from)\s+(?:my|the|your)\s+{_CONTAINER}\b", re.I)
_USE_MY = re.compile(
    r"\b(?:use|fire|aim|wield|equip|brandish|swing|point|raise|ready|draw|unholster|load|shoot with)\w*\s+my\s+"
    r"(?P<noun>[a-z][a-z' -]{1,30}?)(?=\s+(?:at|on|to|against|and|into|toward|towards|for)\b|[.,!?;]|$)", re.I)
#: What a character always has on them, so "my glove" or "my hand" is not a claim to a missing object.
_ON_THE_BODY = frozenset({"hand", "hands", "fist", "fists", "foot", "feet", "boot", "boots", "glove", "gloves", "helmet", "suit",
                          "arm", "arms", "leg", "legs", "head", "voice", "eyes", "eye", "fingers", "finger", "mouth", "teeth",
                          "body", "weight", "wits", "luck", "skills", "skill", "training", "powers", "power", "abilities",
                          "ability", "pack", "backpack", "pockets", "pocket", "gear", "equipment", "inventory"})
_WORD = re.compile(r"[a-z]{3,}")
_FILLER = frozenset({"the", "and", "old", "small", "large", "big", "little", "spare", "new", "some", "one", "another"})


def _stem(w: str) -> str:
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def claimed_noun(action: str) -> str:
    """The thing the action says the character produces or uses, or ''."""
    a = (action or "").strip()
    for rx in (_TAKE_OUT, _USE_MY):
        m = rx.search(a)
        if m:
            noun = re.sub(r"\s+", " ", m.group("noun")).strip(" '-").lower()
            words = [w for w in _WORD.findall(noun) if w not in _FILLER]
            if words and not any(w in _ON_THE_BODY for w in words):
                return noun
    return ""


def is_carried(noun: str, item_names: list[str]) -> bool:
    words = {_stem(w) for w in _WORD.findall(noun.lower()) if w not in _FILLER}
    for name in item_names:
        have = {_stem(w) for w in _WORD.findall((name or "").lower())}
        if words & have:
            return True
    return False


async def missing_item(db, campaign_id: int, character, action: str) -> tuple[str, str]:
    """(noun, context block) when the action claims an item the character does not carry, else ('', '')."""
    noun = claimed_noun(action)
    if character is None or not noun:
        return "", ""
    async with db.execute(
        "SELECT name FROM items WHERE campaign_id = ? AND owner_type = 'player' AND owner_id = ?", (campaign_id, character.id)
    ) as cur:
        names = [r["name"] for r in await cur.fetchall()]
    if is_carried(noun, names):
        return "", ""
    have = ", ".join(names) if names else "nothing but what they wear"
    return noun, (f"═══ THE PLAYER DOES NOT HAVE THIS ═══\n{character.name} is not carrying any {noun}. They reach for it and "
                  f"find nothing: say so plainly, and do not make a {noun} appear or describe it. What they do carry: {have}.")


def reach_and_find_nothing(action: str, noun: str) -> str:
    """The action the narrator is given instead: the reach happens, and the hand comes back empty."""
    return f"I reach for a {noun} but I have no {noun}; my hand comes back empty. (I was trying: {action.strip()})"
