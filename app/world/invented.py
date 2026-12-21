"""What the narrator invents becomes real.

A small model adds objects the world does not have. Rather than take the text back, the object is put where the
narration showed it: in that person's hands, or on the floor of the room, where the player and the others can act on
it. Two ways in: the narrator's find after an empty search (known by name, done during the turn) and, when the game is
idle, a question to the model about what new portable things the narration showed. The one exception is an item a
quest waits for (`has_item`): a second one would skip the story, so the sentences claiming it are removed instead.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.db.database import get_db

logger = logging.getLogger(__name__)

MAX_PER_TURN = 3
MAX_PER_ROOM = 8
_QUOTED = re.compile(r'"[^"]*"|“[^”]*”')
_TALK = re.compile(r"\b(talk(s|ed|ing)? (about|of)|speak(s|ing)? (about|of)|mention(s|ed|ing)?|describ(es|ed|ing)|"
                   r"remember(s|ed|ing)?|recall(s|ed|ing)?|wants?|wanted|wish(es|ed)?|hopes?|plans?|needs?|lost|missing|"
                   r"asks? (about|for)|asked (about|for)|thinks? (about|of)|would|will)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])[\"'’”)]*\s+")


def _words(name: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z']+", (name or "").lower())      # "key", "gun" and "map" count
            if len(w) > 2 and w not in ("the", "and", "his", "her", "its", "for", "with")}


async def is_quest_item(campaign_id: int, name: str) -> bool:
    async with get_db() as db:
        async with db.execute("SELECT stages FROM quests WHERE campaign_id = ?", (campaign_id,)) as cur:
            rows = await cur.fetchall()
    for row in rows:
        try:
            stages = json.loads(row["stages"] or "[]")
        except ValueError:
            continue
        for stage in stages:
            want = ((stage or {}).get("advance_when") or {}).get("has_item") if isinstance(stage, dict) else None
            for item in want if isinstance(want, list) else [want] if want else []:
                if _words(str(item)) & _words(name):
                    return True
    return False


async def _room_features(campaign_id: int, location_id: str) -> set[str]:
    """The words of the room's own written description and prose: what is named there is part of the room."""
    async with get_db() as db:
        async with db.execute("SELECT description, state FROM locations WHERE campaign_id = ? AND location_id = ?",
                              (campaign_id, location_id)) as cur:
            row = await cur.fetchone()
    return _words(f"{row['description']} {row['state']}") if row else set()


def _shown(narration: str, words: set[str]) -> bool:
    """Whether the text puts the object in the scene: named outside speech, in a sentence that is not about talking
    of, wanting or missing something."""
    return any(words <= _words(s) and not _TALK.search(s) for s in _SENTENCES.split(_QUOTED.sub(" ", narration)))


def _handed_to_player(narration: str, words: set[str]) -> bool:
    return any(words & _words(s) and re.search(r"\b(hands?|gives?|passes|tosses|presses)\s+you\b|\byou are handed\b", s, re.I)
               for s in _SENTENCES.split(narration))


#: Words that mean the game's own screen, never something in the story world.
_INTERFACE_WORDS = {"hint", "button", "tab", "panel", "menu", "inventory", "narrator", "objective", "chat", "click"}
_META_LINE = re.compile(r"\([^()]*\b(hint button|your objective|not sure what to do)\b[^()]*\)", re.I)


def is_not_a_thing(name: str, people: list[str]) -> bool:
    """A "portable object" that is really a person in the scene (the player, someone present) or a part of the game's
    own screen (the Hint button)."""
    words = _words(name)
    if not words or words & _INTERFACE_WORDS:
        return True
    return any(_words(p) and words <= _words(p) for p in people)


def without_sentences_about(text: str, name: str) -> str:
    words = _words(name)
    return " ".join(s for s in _SENTENCES.split(text) if not words & _words(s)).strip()


async def put_in_world(campaign_id: int, location_id: str, character_id: int, name: str, holder: str = "",
                       description: str = "") -> bool:
    """Make `name` exist, unless something like it is already here or a quest waits for it. `holder`: the name of a
    person in the room, "player", or "" for the floor. Returns True if a new item was made."""
    words = _words(name)
    if not words or not location_id or await is_quest_item(campaign_id, name):
        return False
    async with get_db() as db:
        # Whatever path asks (the idle check, a search find, the hallucination guard): a person is never an item, so
        # nobody can pick up the player character or an NPC, and the game's own screen (the Hint button) is not loot.
        async with db.execute("SELECT name FROM npcs WHERE campaign_id = ?", (campaign_id,)) as cur:
            everyone = [r["name"] for r in await cur.fetchall()]
        async with db.execute("SELECT name FROM player_characters WHERE campaign_id = ?", (campaign_id,)) as cur:
            everyone += [r["name"] for r in await cur.fetchall()]
        if is_not_a_thing(name, everyone):
            return False
        async with db.execute("SELECT id FROM locations WHERE campaign_id = ? AND location_id = ?",
                              (campaign_id, location_id)) as cur:
            room = await cur.fetchone()
        if not room:
            return False
        async with db.execute("SELECT id, name FROM npcs WHERE campaign_id = ? AND location = ? AND is_alive = 1",
                              (campaign_id, location_id)) as cur:
            people = {r["name"].lower(): r["id"] for r in await cur.fetchall()}
        async with db.execute("SELECT name, owner_type, owner_id, properties FROM items WHERE campaign_id = ?",
                              (campaign_id,)) as cur:
            here = [r for r in await cur.fetchall()
                    if (r["owner_type"] == "location" and r["owner_id"] == room["id"])
                    or (r["owner_type"] == "player" and r["owner_id"] == character_id)
                    or (r["owner_type"] == "npc" and r["owner_id"] in people.values())]
        if any(words <= _words(r["name"]) or _words(r["name"]) <= words for r in here if _words(r["name"])):
            return False
        if sum('"invented"' in (r["properties"] or "") for r in here) >= MAX_PER_ROOM:
            return False
        who = holder.strip().lower()
        if who == "player":
            owner = ("player", character_id)
        elif who in people:
            owner = ("npc", people[who])
        else:
            owner = ("location", room["id"])
        await db.execute(
            "INSERT INTO items (campaign_id, name, description, item_type, properties, owner_type, owner_id, quantity) "
            "VALUES (?, ?, ?, 'misc', '{\"invented\": true}', ?, ?, 1)",
            (campaign_id, name.strip()[:60], description.strip()[:200], *owner))
        await db.commit()
    logger.info("Campaign %d: %r is now real (%s)", campaign_id, name, owner[0])
    return True


async def make_real(llm: Any, campaign_id: int, character_id: int, turn: dict[str, Any]) -> list[str]:
    """Ask what portable things this turn's narration showed, and add the ones the world did not have."""
    from app.world.improvisation import allows_improvisation
    location_id = turn.get("location_id")
    if not location_id or not await allows_improvisation(campaign_id):
        return []
    async with get_db() as db:
        async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key = 'improv_world'",
                              (campaign_id,)) as cur:
            row = await cur.fetchone()
    if row and row["value"] == "1":          # improv mode already creates what the story hands out
        return []
    narration = _META_LINE.sub(" ", turn["narration"]).strip()[:1800]       # the Hint nudge is not part of the story
    people = [*turn["present"], turn["character_name"]]
    prompt = (
        f"What happened:\n\"\"\"\n{narration}\n\"\"\"\n\n"
        f"People present: {', '.join(turn['present'])}. The player is {turn['character_name']} (\"you\").\n\n"
        "List the portable objects that this text shows are physically here and that a person could pick up and carry. "
        "Not furniture, fixtures, screens, consoles, railings, walls, floors or anything else built in or fixed in "
        "place; not materials such as metal, wire or cable that are part of the room; not scenery, clothes being "
        "worn, body parts, or things only talked about, remembered or planned. Use the words of the text for each name. \"holder\" is who has it in hand (a name above "
        "or \"player\"), or \"\" if nobody. Most texts have none.\n"
        'Reply with ONE short JSON object: {"objects": [{"name": "...", "holder": ""}]}')
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0, timeout=60)
    except Exception as exc:
        logger.warning("invented-object check failed: %s", exc)
        return []
    from app.world.mood import _json_values
    made: list[str] = []
    features = await _room_features(campaign_id, location_id)
    for value in _json_values(raw):
        objects = value.get("objects") if isinstance(value, dict) else value
        for thing in objects if isinstance(objects, list) else []:
            name = str(thing.get("name") or "").strip() if isinstance(thing, dict) else ""
            # it must really be in the text, not the model's own idea
            if not _words(name) or not _words(name) <= _words(narration) or len(made) >= MAX_PER_TURN:
                continue
            if _words(name) <= features or not _shown(narration, _words(name)) or is_not_a_thing(name, people):
                continue
            holder = "player" if _handed_to_player(narration, _words(name)) else str(thing.get("holder") or "")
            if holder.strip().lower() == "player" and not _handed_to_player(narration, _words(name)):
                holder = ""                 # into the pack only when the text puts it in the player's hands
            if await put_in_world(campaign_id, location_id, character_id, name, holder):
                made.append(name)
    return made
