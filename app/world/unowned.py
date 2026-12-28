"""The player claims an object they do not have ("I pull a rocket launcher out of my backpack").

The narrator used to play along and describe it. On the improvisation slider's two strict stops, when the action names something taken out of a pocket or pack, or "my X"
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
#: A tool or instrument brought out of nowhere: "I wake the otter with a trumpet".
_WITH_TOOL = re.compile(
    r"\bi\b[^.?!]*?\b(?:with|using)\s+(?:a|an|my)\s+(?:\w+\s+)?(?P<noun>trumpet|horn|drum|flute|fiddle|whistle|bell|gun|"
    r"pistol|revolver|rifle|musket|sword|axe|dagger|knife|rope|ladder|torch|lantern|key|shovel|spade|hammer|net)\b", re.I)
#: "I pocket the gold": taking something the room does not have, where the story cannot put it in the pack.
_POCKET = re.compile(r"\bi\s+(?:pocket|swipe|pinch|steal)\s+(?:the|a|an|some|all the)\s+(?P<noun>[a-z][a-z' -]{1,30}?)(?=[.,!?;\"]|$)", re.I)
#: What a character always has on them, so "my glove" or "my hand" is not a claim to a missing object.
_ON_THE_BODY = frozenset({"hand", "hands", "fist", "fists", "foot", "feet", "boot", "boots", "glove", "gloves", "helmet", "suit",
                          "arm", "arms", "leg", "legs", "head", "voice", "eyes", "eye", "fingers", "finger", "mouth", "teeth",
                          "body", "weight", "wits", "luck", "skills", "skill", "training", "powers", "power", "abilities",
                          "ability", "pack", "backpack", "pockets", "pocket", "gear", "equipment", "inventory"})
_WORD = re.compile(r"[a-z]{3,}")
#: A general word for a weapon also means a carried one of that kind ("my sword" is the cutlass).
_KINDS = {
    "sword": ("sword", "cutlass", "cutlas", "rapier", "sabre", "saber", "scimitar", "falchion", "katana", "blade"),
    "blade": ("sword", "cutlass", "rapier", "sabre", "saber", "scimitar", "dagger", "knife", "dirk", "blade"),
    "gun": ("pistol", "revolver", "rifle", "musket", "blaster", "shotgun", "gun"),
    "pistol": ("pistol", "revolver"),
    "sidearm": ("pistol", "revolver", "handgun"),
    "handgun": ("pistol", "revolver"),
    "firearm": ("pistol", "revolver", "handgun", "rifle", "musket", "shotgun"),
}
_FILLER = frozenset({"the", "and", "old", "small", "large", "big", "little", "spare", "new", "some", "one", "another"})


def _stem(w: str) -> str:
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def claimed_noun(action: str) -> str:
    """The thing the action says the character produces or uses, or ''."""
    a = (action or "").strip()
    for rx in (_TAKE_OUT, _USE_MY, _WITH_TOOL):
        m = rx.search(a)
        if m:
            noun = re.sub(r"\s+", " ", m.group("noun")).strip(" '-").lower()
            words = [w for w in _WORD.findall(noun) if w not in _FILLER]
            if words and not any(w in _ON_THE_BODY for w in words):
                return noun
    return ""


def is_carried(noun: str, item_names: list[str]) -> bool:
    words = {_stem(w) for w in _WORD.findall(noun.lower()) if w not in _FILLER}
    for w in list(words):
        for kind in _KINDS.get(w, ()):
            if any(kind in (n or "").lower() for n in item_names):
                return True
    if "weapon" in words and any(kind in (n or "").lower() for n in item_names for kind in _KINDS["blade"] + _KINDS["gun"]):
        return True
    for name in item_names:
        have = {_stem(w) for w in _WORD.findall((name or "").lower())}
        if words & have:
            return True
    return False


async def missing_item(db, campaign_id: int, character, action: str) -> tuple[str, str]:
    """(noun, context block) when the action claims an item the character does not carry, else ('', '')."""
    noun = claimed_noun(action)
    pocket = _POCKET.search((action or "").strip())
    if not noun and pocket:
        noun = pocket.group("noun").strip().lower()
    if character is None or not noun:
        return "", ""
    # Only the slider's two strict stops refuse it; higher up the player may bring things into the story.
    from app.world.improvisation import improvisation_level
    if await improvisation_level(campaign_id) > 1:
        # higher up invented things are welcome, unless this story cannot create them at all
        from app.world.game_actions import tools_off_for_campaign
        if not (pocket and "create_item" in await tools_off_for_campaign(campaign_id)):
            return "", ""
    async with db.execute(
        "SELECT name FROM items WHERE campaign_id = ? AND owner_type = 'player' AND owner_id = ?", (campaign_id, character.id)
    ) as cur:
        names = [r["name"] for r in await cur.fetchall()]
    if pocket:
        async with db.execute("SELECT i.name FROM items i JOIN locations l ON i.owner_id = l.id WHERE i.campaign_id = ? "
                              "AND i.owner_type = 'location' AND l.campaign_id = ? AND l.location_id = ?",
                              (campaign_id, campaign_id, character.current_location)) as cur:
            if is_carried(noun, [r["name"] for r in await cur.fetchall()]):
                return "", ""      # it really does lie here
    if is_carried(noun, names):
        return "", ""
    async with db.execute("SELECT description, state FROM locations WHERE campaign_id = ? AND location_id = ?",
                          (campaign_id, character.current_location)) as cur:
        room = await cur.fetchone()
    if room and _WITH_TOOL.search(action) and re.search(rf"\b{re.escape(noun)}", f"{room['description']} {room['state']}", re.I):
        return "", ""          # the room itself offers one
    have = ", ".join(names) if names else "nothing but what they wear"
    return noun, (f"═══ THE PLAYER DOES NOT HAVE THIS ═══\n{character.name} is not carrying any {noun}. They reach for it and "
                  f"find nothing: say so plainly, and do not make a {noun} appear or describe it. What they do carry: {have}.")


def reach_and_find_nothing(action: str, noun: str) -> str:
    """The action the narrator is given instead: the reach happens, and the hand comes back empty."""
    if _POCKET.search(action):
        return f"I reach for the {noun} but there is no {noun} here; my hand comes back empty. (I was trying: {action.strip()})"
    return f"I reach for a {noun} but I have no {noun}; my hand comes back empty. (I was trying: {action.strip()})"


def say_empty_handed(reply: str, noun: str) -> str:
    """The reply, led by a plain statement that the thing is not there, unless it already says so."""
    if re.search(rf"\bempty\b|\bnothing\b|\bno {re.escape(noun)}\b|\b(?:do not|don't) have\b", reply or "", re.I):
        return reply
    return f"You find no {noun}; your hand comes back empty.\n\n{reply}".strip()
