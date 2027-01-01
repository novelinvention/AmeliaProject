"""Playing together on one local network.

The rules for every campaign: at most `max_players` play at once (config.yaml `app.max_players`, never above 6);
one action is answered at a time and one fight runs at a time; a new character does not take the name of anyone in
the campaign; a player who joins a game in progress starts beside the others.

Story mode (a campaign with a `protagonist_name`) also has: the first player plays the protagonist and no later
player can; the protagonist leads, and while they are away the story waits for them; the others may walk wherever the
leader could, and when the story moves to its next scene everyone starts it where the leader is.

Module mode has no protagonist and no scenes: every player walks, starts fights and moves the quests on their own,
and nobody is pulled after anyone.

"Playing" means a browser holds a live claim on the character (`Character.in_use`). A character nobody holds does
not follow the party, fight or take a turn. Requests with no `client_id` come from the project's own tools, which
claim nothing and are not held to the seat rules.
"""

from __future__ import annotations
import asyncio
import json
import logging
import re
from typing import Any

from app.config import get_config
from app.core.dice import ability_modifier, parse_roll
from app.db.repositories.world import WorldStateRepository
from app.db.database import get_db
from app.db.repositories.character import CharacterRepository, NPCRepository
from app.db.repositories.world import LocationRepository
from app.world.chapters import get_current_chapter_index, npc_beat_gate_passes

logger = logging.getLogger(__name__)

PLAYER_LIMIT = 6

_turn_locks: dict[int, asyncio.Lock] = {}
_combat_locks: dict[int, asyncio.Lock] = {}
_seat_locks: dict[int, asyncio.Lock] = {}
_waiting: set[tuple[int, int]] = set()

#: Words in a book character's name that a player's own character may still use.
_NOT_A_NAME = {"the", "and", "old", "young", "man", "woman", "boy", "girl", "mister", "mrs", "miss", "sir", "lady",
               "lord", "doctor", "captain", "king", "queen", "prince", "princess", "aunt", "uncle", "von", "van"}


def max_players() -> int:
    return max(1, min(PLAYER_LIMIT, int(getattr(get_config(), "max_players", 4))))


def turn_lock(campaign_id: int) -> asyncio.Lock:
    """One narrated action at a time; waiters are served in the order they arrived."""
    return _turn_locks.setdefault(campaign_id, asyncio.Lock())


def combat_lock(campaign_id: int) -> asyncio.Lock:
    return _combat_locks.setdefault(campaign_id, asyncio.Lock())


def seat_lock(campaign_id: int) -> asyncio.Lock:
    return _seat_locks.setdefault(campaign_id, asyncio.Lock())


def queue_action(campaign_id: int, character_id: int) -> bool:
    """False when this character already has an action being answered or waiting."""
    key = (campaign_id, character_id)
    if key in _waiting:
        return False
    _waiting.add(key)
    return True


def finish_action(campaign_id: int, character_id: int) -> None:
    _waiting.discard((campaign_id, character_id))


def held_by_another(character: Any, client_id: str | None) -> bool:
    return bool(character.in_use and character.claimed_by != client_id)


async def active_players(db: Any, campaign_id: int) -> list[Any]:
    return [c for c in await CharacterRepository(db).list_for_campaign(campaign_id) if c.in_use]


async def story_hero(db: Any, campaign_id: int) -> str:
    async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    return (json.loads(row["settings"] or "{}") if row else {}).get("protagonist_name", "") or ""


async def protagonist(db: Any, campaign_id: int) -> Any | None:
    """The protagonist's character, played right now or not. None in module mode, or before anyone has made one."""
    hero = await story_hero(db, campaign_id)
    return await CharacterRepository(db).get_protagonist(campaign_id, hero) if hero else None


async def _lead_of(db: Any, campaign_id: int, players: list[Any]) -> Any | None:
    """Who the others join, and whom companions stay with: the protagonist, else whoever sat down first."""
    if hero := await protagonist(db, campaign_id):
        return hero
    if not players:
        return None
    async with db.execute("SELECT id, joined_at FROM player_characters WHERE campaign_id = ?", (campaign_id,)) as cur:
        joined = {r["id"]: r["joined_at"] or "" for r in await cur.fetchall()}
    return min(players, key=lambda c: (joined.get(c.id, ""), c.id))


async def leader(db: Any, campaign_id: int) -> Any | None:
    return await _lead_of(db, campaign_id, await active_players(db, campaign_id))


async def keeps_company(db: Any, campaign_id: int, character_id: int) -> bool:
    """Do the campaign's travelling companions come along when this character walks? They stay with one player."""
    players = await active_players(db, campaign_id)
    if not players:
        return True
    return (await _lead_of(db, campaign_id, players)).id == character_id


async def may_lead(db: Any, campaign_id: int, character_id: int) -> tuple[bool, str]:
    """(may this character drive the story, the leader's name). Everyone may in module mode, and the tools (nobody
    claimed) may anywhere."""
    players = await active_players(db, campaign_id)
    if not players or not await story_hero(db, campaign_id):
        return True, ""
    lead = await _lead_of(db, campaign_id, players)
    return lead.id == character_id, lead.name


_HONORIFICS = ("Captain", "Commander", "Admiral", "General", "Colonel", "Major", "Lieutenant", "Sergeant", "Inspector",
               "Detective", "Professor", "Doctor", "Chief", "Skipper", "Boss", "Lord", "Lady", "Princess", "Prince",
               "King", "Queen", "Sir")


async def protagonist_forms(db: Any, campaign_id: int, hero: str) -> list[str]:
    """What the story's people call the protagonist: the name and its parts, and any title the campaign's own text puts
    before it ("Captain Daniels"). `protagonist_titles` in the campaign settings adds to them."""
    async with db.execute("SELECT settings, description FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
        row = await cur.fetchone()
    settings = json.loads(row["settings"] or "{}") if row else {}
    text = [row["description"] or "", row["settings"] or ""] if row else []
    for sql in ("SELECT stages FROM quests WHERE campaign_id = ?",
                "SELECT notable_quotes || ' ' || history || ' ' || known_relationships FROM npcs WHERE campaign_id = ?",
                "SELECT description FROM locations WHERE campaign_id = ?"):
        async with db.execute(sql, (campaign_id,)) as cur:
            text += [str(r[0] or "") for r in await cur.fetchall()]
    words = [w for w in (hero or "").split() if len(w) > 2]
    forms = {hero, *words}
    if words:
        named = "|".join(map(re.escape, words))
        for title in re.findall(rf"\b({'|'.join(_HONORIFICS)})\s+(?:{named})\b", " ".join(text)):
            forms |= {title, *(f"{title} {w}" for w in [hero, *words])}
    forms |= {str(t) for t in settings.get("protagonist_titles") or []}
    return sorted((f for f in forms if f), key=len, reverse=True)


def as_heard(text: str, speaker: str) -> str:
    """The acting player's reply as someone else reads it: the speech tag on their line names them ("..." you say)."""
    return re.sub(r"([\"\u201d]\s+)[Yy]ou (say|ask|reply|call|shout|whisper|answer|tell)\b",
                  lambda m: f"{m.group(1)}{speaker} {m.group(2)}s", text)


async def revive_downed(campaign_id: int, fighters: list[int]) -> None:
    """After a fight the players won, one lying at no hit points comes round with 1, not left behind for good."""
    async with get_db() as db:
        repo = CharacterRepository(db)
        for character in [await repo.get(i) for i in fighters]:
            if character and character.hp <= 0:
                await repo.update_hp(character.id, 1)
                await repo.update_conditions(character.id, [c for c in character.conditions or [] if c != "unconscious"])


async def to_a_player(db: Any, campaign_id: int, character: Any, action: str) -> str:
    """The answer when `action` calls on another player by name or title ("Captain, what now?"): the other speaks for
    themself, so the narrator never does it for them. "" when no player is addressed."""
    from app.world.absent_addressed import not_here_reply
    others = [c for c in await active_players(db, campaign_id) if c.id != character.id]
    hero = await protagonist(db, campaign_id)
    for other in others:
        forms = [other.name, *(w for w in other.name.split() if len(w) > 2)]
        if hero and hero.id == other.id:
            forms = await protagonist_forms(db, campaign_id, other.name)
        who = "|".join(map(re.escape, sorted(forms, key=len, reverse=True)))
        # only words said TO them: "Captain, ..." / "..., Captain?" -- not "did you tell the captain ...?"
        if re.search(rf"(?:^|[.!?\"']\s*)(?:(?:hey|hi|hello|yes|no|ok|okay)[\s,]+)?(?:{who})\s*[,:!?]|,\s*(?:{who})\s*[.!?]*[\"']?$",
                     action.strip(), re.I):
            if other.current_location == character.current_location:
                return f"{other.name} hears you. The answer is theirs to give."
            return not_here_reply(other.name, [])
    return ""


def not_the_hero(text: str, forms: list[str]) -> str:
    """Take the protagonist's name and titles out of words spoken TO someone who is not the protagonist. Only words
    calling a person are removed ("Yes, Captain." / "Captain, ..."), not talk about them."""
    if not forms:
        return text
    who = "(?:" + "|".join(map(re.escape, forms)) + ")"

    def spoken(words: str) -> str:
        words = re.sub(rf",\s*{who}(?=\s*(?:[,.!?;:…—]|$))", "", words)
        return re.sub(rf"(^\s*|[.!?…]\s+){who}\s*[,!:—]\s*(\w)", lambda m: m.group(1) + m.group(2).upper(), words)

    out = []
    for line in (text or "").split("\n"):
        label = re.match(r"^(\s*(?!YOU\b)[^:>\n\"“]{1,40}:\s)(.*)$", line)
        if label:                       # a "Name: words" line of the script format
            line = label.group(1) + spoken(label.group(2))
        else:
            line = re.sub(r'(["“])([^"“”]*)(["”])', lambda m: m.group(1) + spoken(m.group(2)) + m.group(3), line)
        out.append(line)
    return "\n".join(out)


async def hero_if_follower(db: Any, campaign_id: int, character_id: int) -> str:
    """The protagonist's name when this character is somebody else in a story, else ""."""
    hero = await story_hero(db, campaign_id)
    lead = await protagonist(db, campaign_id) if hero else None
    return lead.name if lead and lead.id != character_id else ""


async def follower_note(db: Any, campaign_id: int, character: Any, hero: str) -> str:
    lead = await protagonist(db, campaign_id)
    here = bool(lead and lead.in_use and lead.current_location == character.current_location)
    titles = [f for f in await protagonist_forms(db, campaign_id, hero) if f in _HONORIFICS]
    return ("═══ WHO IS ACTING ═══\n"
            f"The person acting now is {character.name}, a separate person from {hero}. {character.name} holds no rank or "
            f"title and has none of {hero}'s history, family, cabin, belongings or duties. Nobody calls them by {hero}'s "
            f"name or title, reports to them, or takes them for the one in charge; people answer them as they would a "
            f"newcomer. Where the notes say \"you\" or \"your\", they mean {hero}. The story's next step is {hero}'s: "
            f"do not tell {character.name} what to do next or send them to anyone.\n"
            + (f"When anyone here says \"the {titles[0].lower()}\", they mean {hero}. " if titles else "")
            + (f"{hero} is here too." if here else f"{hero} is NOT here: nobody speaks to {hero} or answers as if "
               f"{hero} could hear."))


def _sprung_key(character_id: int, encounter: dict[str, Any]) -> str:
    return f"sprung_{character_id}_{encounter.get('id', '')}"


async def foe_undecided(db: Any, campaign_id: int, character_id: int, encounter: dict[str, Any]) -> bool:
    """A player on their own, away from the protagonist, meets a foe that has not yet gone for them: the model
    chooses what it does. The protagonist, and anyone with them, meets the encounter as written."""
    if not await hero_if_follower(db, campaign_id, character_id):
        return False
    lead = await protagonist(db, campaign_id)
    me = await CharacterRepository(db).get(character_id)
    if lead and me and lead.in_use and lead.current_location == me.current_location:
        return False
    return not await WorldStateRepository(db).get(campaign_id, _sprung_key(character_id, encounter))


async def sprung(db: Any, campaign_id: int, character_id: int, encounter: dict[str, Any]) -> None:
    ws = WorldStateRepository(db)
    await ws.set(campaign_id, _sprung_key(character_id, encounter), "1")
    # walking in left "no fight here" waiting to be read; it would hide the attack from this same turn
    waiting = await ws.get(campaign_id, f"pending_entry_{character_id}")
    if waiting and not (json.loads(waiting) or {}).get("encounter"):
        await ws.set(campaign_id, f"pending_entry_{character_id}", "")


def foe_names(encounter: dict[str, Any]) -> list[str]:
    return [str(n) for n in [encounter.get("npc_participant"),
                             *(c.get("name") for c in encounter.get("creatures") or [])] if n]


def _foes_here(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [e for e in (state or {}).get("encounters", [])
            if e.get("trigger", "on_enter") == "on_enter" and not e.get("consumed") and not e.get("resolved")]


async def unseen_names(db: Any, campaign_id: int, character_id: int, location_id: str) -> set[str]:
    """Who is in this room but has not let this lone player see them (lower-cased). Until the model has chosen,
    a foe is out of sight."""
    loc = await LocationRepository(db).get(campaign_id, location_id)
    hidden: set[str] = set()
    for enc in _foes_here((loc or {}).get("state")):
        if (await foe_undecided(db, campaign_id, character_id, enc)
                and not await WorldStateRepository(db).get(campaign_id, f"seen_{_sprung_key(character_id, enc)}")):
            hidden.update(n.lower() for n in foe_names(enc))
    return hidden


async def _yes(llm: Any, question: str, default: bool) -> bool:
    try:
        raw = await llm.chat([{"role": "user", "content": question + "\nAnswer with one word: yes or no."}],
                             temperature=0.0, timeout=60)
    except Exception:
        return default
    answer = str(raw or "").strip().strip('*"\' ').lower()
    return True if answer.startswith("yes") else False if answer.startswith("no") else default


async def choose(llm: Any, encounter: dict[str, Any], action: str, seen: bool) -> str:
    """The model's choice for the foe: "attack", "show" (in view, holding back) or "hide". Asked as yes/no questions: a
    small model given the choices all at once picks the same one every time. Unclear answers hold back."""
    scene = (f"The scene: {str(encounter.get('situation', ''))[:600]}\n"
             f"How the ones there behave: {str(encounter.get('behavior', ''))[:400]}\n")
    does = f"A person on their own does this: \"{(action or '').strip()[:300]}\"\n"
    hiding = not seen and await _yes(
        llm, scene + "Is anyone in this scene hiding, so that a newcomer would not see them at first?", True)
    if hiding and not await _yes(
            llm, scene + does + "Does this take the person right to where the hidden one is, or search that spot?", False):
        return "hide"
    attacks = await _yes(llm, scene + does + "You decide for the ones there. Do they attack this person now?", False)
    return "attack" if attacks else "show"


async def foes_act(llm: Any, campaign_id: int, character_id: int, location_id: str, beat_order: int | None,
                   action: str, roll: Any = None) -> str:
    """One turn of a lone player's: the model chooses what each undecided foe in the room does. An attack is then
    sprung by the ordinary arrival code; returns a note for the narrator about foes just noticed, or ""."""
    async with get_db() as db:
        if location_id in await fights_at(db, campaign_id):
            return ""               # they are already fighting
        loc = await LocationRepository(db).get(campaign_id, location_id)
        me = await CharacterRepository(db).get(character_id)
        undecided = [e for e in _foes_here((loc or {}).get("state"))
                     if npc_beat_gate_passes(e.get("from_order"), beat_order)
                     and await foe_undecided(db, campaign_id, character_id, e)]
    noticed: list[str] = []
    for enc in undecided:
        key = _sprung_key(character_id, enc)
        async with get_db() as db:
            seen = bool(await WorldStateRepository(db).get(campaign_id, f"seen_{key}"))
            rolled = bool(await WorldStateRepository(db).get(campaign_id, f"rolled_{key}"))
        choice = await choose(llm, enc, action, seen)
        logger.info("A lone player's foe %s: %s on %r", foe_names(enc), choice, action[:80])
        if choice == "hide" and not seen and not rolled:      # they may yet be spotted: one try per foe
            total = (roll or _d20)() + ability_modifier(me.wis_score)
            logger.info("Perception check to notice %s: %d vs DC %d", foe_names(enc), total, encounter_dc(enc))
            async with get_db() as db:
                await WorldStateRepository(db).set(campaign_id, f"rolled_{key}", "1")
            choice = "show" if total >= int(encounter_dc(enc)) else "hide"
        async with get_db() as db:
            if choice == "attack":
                await sprung(db, campaign_id, character_id, enc)
            if choice in ("attack", "show") and not seen:
                await WorldStateRepository(db).set(campaign_id, f"seen_{key}", "1")
                noticed += foe_names(enc)
    return f"{me.name} now notices here: {', '.join(noticed)}." if noticed else ""


_SPOT_DC = 12


def encounter_dc(encounter: dict[str, Any]) -> int:
    """How hard the ones here are to spot: the encounter's own `spot_dc`, or an ordinary difficulty."""
    return int(encounter.get("spot_dc") or _SPOT_DC)


def _d20() -> int:
    return parse_roll("1d20").total


async def story_items(db: Any, campaign_id: int) -> set[str]:
    """The items a story step waits on (`has_item`), lower-cased."""
    async with db.execute("SELECT stages FROM quests WHERE campaign_id = ?", (campaign_id,)) as cur:
        rows = await cur.fetchall()
    names: set[str] = set()
    for row in rows:
        for stage in json.loads(row[0] or "[]"):
            want = (stage.get("advance_when") or {}).get("has_item")
            names.update(str(w).strip().lower() for w in (want if isinstance(want, list) else [want]) if w)
    return names


_SEARCHING = re.compile(r"\b(search\w*|look\w* for|find|where(?:'s| is| are))\b", re.IGNORECASE)


async def hand_over_story_items(campaign_id: int, action: str = "", event_bus: Any = None) -> list[str]:
    """A story item another player picked up must reach the protagonist, or the story can stick. It passes to them
    when the two are in the same room, when that player has left, or when the protagonist searches for it."""
    async with get_db() as db:
        lead = await protagonist(db, campaign_id) if await story_hero(db, campaign_id) else None
        if not lead or not (wanted := await story_items(db, campaign_id)):
            return []
        others = {c.id: c for c in await CharacterRepository(db).list_for_campaign(campaign_id) if c.id != lead.id}
        async with db.execute("SELECT id, name, owner_id FROM items WHERE campaign_id = ? AND owner_type = 'player'",
                              (campaign_id,)) as cur:
            items = await cur.fetchall()
        moved = []
        for item in items:
            holder = others.get(item["owner_id"])
            name = item["name"].strip().lower()
            if not holder or name not in wanted:
                continue
            asked = bool(_SEARCHING.search(action or "")) and any(w in action.lower() for w in _words(name) if len(w) > 3)
            if holder.current_location == lead.current_location or not holder.in_use or asked:
                await db.execute("UPDATE items SET owner_id = ?, is_equipped = 0 WHERE id = ?", (lead.id, item["id"]))
                moved.append(item["name"])
        await db.commit()
        players = [c.id for c in await active_players(db, campaign_id)] if moved else []
    if event_bus and moved:     # said on every screen: one player's pocket has changed
        await event_bus.publish(campaign_id, {"type": "party_story", "character_id": 0, "to": players,
                                              "text": f"{lead.name} now has: {', '.join(moved)}."})
    return moved


_FILLER = frozenset("about after again anything could did does from have just know much said say says tell that "
                    "their them then there they this told was were what when where which who with would your you the "
                    "and for his her him she are".split())


def _said_words(text: str) -> set[str]:
    # the first four letters, so that "signing" finds "signature" and "reports" finds "report"
    return {w.rstrip("s")[:4] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _FILLER}


def heard_block(events: list[dict[str, Any]], character_id: int, action: str = "", budget: int = 2400) -> str:
    """What others said and did within this player's hearing, for the narrator: the lines that bear on what is asked,
    however long ago, and the latest ones."""
    turns = [as_heard((e.get("data") or {}).get("full") or e["description"],     # "you say" -> who said it
                      (e.get("data") or {}).get("actor") or "the other player")
             for e in events
             if e.get("character_id") not in (None, character_id)
             and character_id in (e.get("data") or {}).get("heard_by", [])]
    lines = [line.strip() for turn in turns for line in turn.split("\n") if line.strip()]
    if not lines:
        return ""
    wanted = _said_words(action)
    score = {i: len(wanted & _said_words(line)) for i, line in enumerate(lines)}
    keep: set[int] = set()
    size = 0
    best = [j for i in sorted((i for i in score if score[i]), key=lambda i: (-score[i], -i))
            for j in (i, i - 1, i + 1)]          # with the line before and after: a question and its answer
    closest = sorted((i for i in score if score[i] > 1 and not lines[i].startswith("[")),
                     key=lambda i: (-score[i], -i))[:3]
    latest = range(len(lines) - 1, max(-1, len(lines) - 7), -1)
    for i in [*best, *latest]:
        if 0 <= i < len(lines) and i not in keep and size + len(lines[i]) <= budget:
            keep.add(i)
            size += len(lines[i])
    return ("═══ SAID AND DONE EARLIER (the player heard it) ═══\n" + "\n".join(lines[i] for i in sorted(keep))
            + ("\nClosest to what is asked now:\n" + "\n".join(lines[i] for i in sorted(closest)) if closest else "")
            + "\nIf the player asks what was said, answer only from these lines. If it is not in them, the person asked "
            "says they do not recall it: never make something up.")


_ASKS_WHAT_WAS_SAID = re.compile(r"\b(?:what|did|who)\b[^?]*\b(?:say|said|tell|told|mention\w*|require\w*|order\w*|answer\w*)\b",
                                 re.I)
_SPOKEN = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{8,})[\"\u201d]\s*,?\s*([A-Z][\w' .-]*?)\s+(?:says|asks|replies|calls|"
                     r"shouts|answers|whispers|tells)\b")


def recall_answer(events: list[dict[str, Any]], character_id: int, action: str, present: list[str]) -> str:
    """"What did the captain tell Beck?" answered from the record of what this player heard, not by the model, which
    makes things up. Someone asked who was not there when it was said says so. "" when the record has no clear match."""
    if not _ASKS_WHAT_WAS_SAID.search(action or ""):
        return ""
    asked = re.match(r"\s*(?:(?:hey|hi|so|and),?\s+)?([A-Z][\w'-]+)\s*,", action)
    asked_npc = next((n for n in present if asked and asked.group(1).lower() in n.lower().split()), "")
    question = action[asked.end():] if asked else action
    lines = []      # (speaker, words, the turn it was said in)
    retelling: set = set()      # who just asked what was said: the reply to that is hearsay, not the record
    for e in events:
        if e.get("event_type") == "action":
            (retelling.add if _ASKS_WHAT_WAS_SAID.search(e.get("description") or "")
             else retelling.discard)(e.get("character_id"))
            continue
        if e.get("character_id") in retelling:
            continue
        data = e.get("data") or {}
        if not data.get("heard_by") or not (character_id in data["heard_by"] or e.get("character_id") == character_id):
            continue
        actor = data.get("actor") or ""
        text = data.get("full") or e.get("description") or ""
        if e.get("character_id") != character_id:
            text = as_heard(text, actor)
        lines += [(m.group(2).strip(), m.group(1).strip().rstrip(","), data) for m in _SPOKEN.finditer(text)]
    if not lines:
        return ""
    names = set()
    for speaker, _, data in lines:
        for name in (speaker, data.get("actor") or "", *present, *(data.get("present") or [])):
            names |= _said_words(name)
    names |= _said_words("captain")
    stems = [_said_words(words) | _said_words(speaker) for speaker, words, _ in lines]
    asked_for = _said_words(question)
    freq = {w: sum(w in s for s in stems) for w in asked_for}
    # someone asked about an exchange they had no part in, even one named only by who was talking
    turns: dict[int, set] = {}      # the words of each exchange, in the order they happened
    for i, (_, _, data) in enumerate(lines):
        turns.setdefault(id(data), set()).update(stems[i])
    best_turn = max(reversed(turns), key=lambda t: len(asked_for & turns[t]))     # the latest of the best matches
    if asked_npc and len(asked_for & turns[best_turn]) >= 2 and not any(
            asked_npc == speaker or asked_npc in (data.get("present") or [])
            for speaker, _, data in lines if id(data) == best_turn):
        return f'"I was not there for that," {asked_npc} says.'
    scored = []
    for i, s in enumerate(stems):
        shared = asked_for & s
        if len(shared) >= 2 and shared - names:      # a word about the matter, not only who was talking
            scored.append((sum(1 / freq[w] for w in shared), i))
    if not scored:
        return ""
    best, i = max(scored)
    if best < 0.6:
        return ""
    speaker, words, data = lines[i]
    if asked_npc:
        if speaker == asked_npc:
            return f'"What I said was this: {words}" {asked_npc} says.'
        if asked_npc not in (data.get("present") or []):
            return f'"I was not there for that," {asked_npc} says.'
        return f'"I heard it. {speaker} said: \'{words}\'" {asked_npc} says.'
    return f'You remember {speaker} saying: "{words}"'


async def dead_names(db: Any, campaign_id: int) -> set[str]:
    async with db.execute("SELECT name FROM npcs WHERE campaign_id = ? AND is_alive = 0", (campaign_id,)) as cur:
        return {r[0] for r in await cur.fetchall()}


def drop_dead_lines(script: str, dead: set[str]) -> str:
    """The book's lines for an exchange, without those of people who are no longer alive."""
    if not script or not dead:
        return script
    who = "|".join(map(re.escape, dead))
    return re.sub(rf"(?m)^[ \t]*(?:{who})\s*(?:says)?\s*:.*(?:\n|$)", "", script).strip()


async def _fighting(db: Any, campaign_id: int) -> set[int]:
    """Characters in a fight that is still going on."""
    async with db.execute("SELECT participants FROM combat_encounters WHERE campaign_id = ? AND is_active = 1",
                          (campaign_id,)) as cur:
        rows = await cur.fetchall()
    return {c.get("db_id") for r in rows for c in json.loads(r[0] or "[]") if c.get("combatant_type") == "player"}


async def fight_location(db: Any, combatants: list[dict[str, Any]]) -> str:
    """Where a fight is: the room its enemies are in."""
    for c in combatants:
        if c.get("combatant_type") != "player" and c.get("db_id"):
            async with db.execute("SELECT location FROM npcs WHERE id = ?", (c["db_id"],)) as cur:
                row = await cur.fetchone()
            if row and row[0]:
                return row[0]
    return ""


async def fights_at(db: Any, campaign_id: int) -> set[str]:
    """The rooms where a fight is going on."""
    async with db.execute("SELECT participants FROM combat_encounters WHERE campaign_id = ? AND is_active = 1",
                          (campaign_id,)) as cur:
        rows = await cur.fetchall()
    return {where for r in rows if (where := await fight_location(db, json.loads(r[0] or "[]")))}


def is_story_notice(text: str) -> bool:
    """A system line that tells the story (everyone's), not one about the reader's own hands or pockets."""
    return text.lstrip().startswith(("──", "The story moves forward")) or text.rstrip().endswith("has died.")


async def share(event_bus: Any, campaign_id: int, actor_id: int, text: str, everyone: bool = False) -> None:
    """Show the other players something the one acting was shown: those in the same room, or `everyone` for a change
    of scene, which takes them all along."""
    if not event_bus or not text:
        return
    async with get_db() as db:
        players = await active_players(db, campaign_id)
        actor = await CharacterRepository(db).get(actor_id)
    to = [c.id for c in players if c.id != actor_id
          and (everyone or (actor and c.current_location == actor.current_location))]
    if to:
        await event_bus.publish(campaign_id, {"type": "party_story", "character_id": actor_id, "to": to, "text": text})


_left_behind: set[tuple[int, int]] = set()      # could not come to the new scene: they were mid-fight


def _others(players: list[Any], client_id: str, character_id: int | None = None) -> list[Any]:
    return [c for c in players if c.claimed_by != client_id and c.id != character_id]


def _full(others: list[Any]) -> str | None:
    if len({c.claimed_by for c in others}) < max_players():
        return None
    return f"The game is full ({max_players()} players)."


async def claim_refusal(db: Any, character: Any, client_id: str) -> str | None:
    """Why this browser may not play this character now, or None."""
    others = _others(await active_players(db, character.campaign_id), client_id, character.id)
    if full := _full(others):
        return full
    lead = await protagonist(db, character.campaign_id)
    if not lead:
        return None
    if not others and character.id != lead.id:
        return f"The first player plays {lead.name}. Others can join once someone is playing them."
    if others and character.id == lead.id:
        async with db.execute("SELECT last_player FROM player_characters WHERE id = ?", (lead.id,)) as cur:
            owner = (await cur.fetchone())["last_player"]
        if owner and owner != client_id:
            return f"Only the first player plays {lead.name}."
    return None


def _words(name: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", (name or "").casefold())


def takes_book_name(name: str, book_names: list[str]) -> str | None:
    """The book character whose name `name` takes: the whole name, or one real name word on its own."""
    mine = _words(name)
    for other in book_names:
        theirs = _words(other)
        if mine == theirs or (len(mine) == 1 and len(mine[0]) > 2 and mine[0] not in _NOT_A_NAME and mine[0] in theirs):
            return other
    return None


async def creation_refusal(db: Any, campaign_id: int, name: str, source_name: str | None,
                           client_id: str) -> str | None:
    """Why a player may not create this character, or None."""
    others = _others(await active_players(db, campaign_id), client_id)
    if full := _full(others):
        return full
    hero = await story_hero(db, campaign_id)
    repo = CharacterRepository(db)
    if source_name:
        if others:
            return f"Only the first player plays {source_name}."
        if await repo.get_protagonist(campaign_id, source_name):
            return f"{source_name} already has a player character. Pick it from the list."
        return None
    npcs = NPCRepository(db)
    if not others:
        if lead := await protagonist(db, campaign_id):
            return f"The first player plays {lead.name}."
        if hero and await npcs.get_by_name(campaign_id, hero):
            return f"The first player plays {hero}."
    taken = takes_book_name(name, [n.name for n in await npcs.list_for_campaign(campaign_id)] + ([hero] if hero else []))
    if taken:
        return f"{taken} is someone in the story. Choose a name of your own."
    return None


async def note_joined(db: Any, character_id: int, client_id: str, rejoining: bool) -> None:
    """A browser has taken a seat."""
    if not rejoining:
        await db.execute("UPDATE player_characters SET joined_at = datetime('now') WHERE id = ?", (character_id,))
    await db.execute("UPDATE player_characters SET last_player = ? WHERE id = ?", (client_id, character_id))
    await db.commit()


async def release_other_seats(db: Any, campaign_id: int, character_id: int, client_id: str) -> None:
    """One browser, one seat: choosing another character frees the one it held."""
    await db.execute(
        "UPDATE player_characters SET claimed_by = NULL, claimed_at = NULL "
        "WHERE campaign_id = ? AND claimed_by = ? AND id != ?", (campaign_id, client_id, character_id))
    await db.commit()


async def _move(campaign_id: int, movers: list[Any], destination: str, event_bus: Any) -> None:
    from app.agents.narrator import clear_history_for_character
    from app.world.world_engine import place_scene_npcs_for_location, relocate_traveling_npcs
    movers = [c for c in movers if c.current_location != destination]
    if not movers:
        return
    async with get_db() as db:
        busy = await _fighting(db, campaign_id)
        _left_behind.update((campaign_id, c.id) for c in movers if c.id in busy)
        movers = [c for c in movers if c.id not in busy]
        for c in movers:
            await db.execute("UPDATE player_characters SET current_location = ? WHERE id = ?", (destination, c.id))
        await relocate_traveling_npcs(db, campaign_id, destination)
        await place_scene_npcs_for_location(db, campaign_id, destination)
        await db.commit()
    for c in movers:
        clear_history_for_character(c.id)
        if event_bus:
            await event_bus.publish(campaign_id, {
                "type": "player_move", "character_id": c.id, "character_name": c.name, "direction": "",
                "from_location_id": c.current_location, "to_location_id": destination,
            })


async def join_party(campaign_id: int, character_id: int, event_bus: Any = None) -> None:
    """A player who joins a game in progress appears where the party is."""
    async with get_db() as db:
        players = await active_players(db, campaign_id)
        lead = await _lead_of(db, campaign_id, [c for c in players if c.id != character_id])
    joiner = [c for c in players if c.id == character_id]
    if lead and joiner and lead.id != character_id:
        await _move(campaign_id, joiner, lead.current_location, event_bus)


async def with_leader(db: Any, campaign_id: int, character_id: int) -> bool:
    """Is this character the leader, or standing with a leader who is being played?"""
    players = await active_players(db, campaign_id)
    if not players or not await story_hero(db, campaign_id):
        return True
    lead = await _lead_of(db, campaign_id, players)
    actor = await CharacterRepository(db).get(character_id)
    return lead.id == character_id or bool(lead.in_use and actor and actor.current_location == lead.current_location)


async def _held(db: Any, campaign_id: int) -> bool:
    """A scene change waiting on the player's Continue button: the next scene has not begun yet."""
    async with db.execute("SELECT 1 FROM world_state WHERE campaign_id = ? AND key LIKE 'scene_held_%' "
                          "AND value != '' LIMIT 1", (campaign_id,)) as cur:
        return bool(await cur.fetchone())


async def scene(campaign_id: int, actor_id: int) -> dict[str, Any] | None:
    """Where the story stands before a request, for follow_scene to compare against."""
    async with get_db() as db:
        lead = await leader(db, campaign_id)
        actor = await CharacterRepository(db).get(actor_id)
        if not lead or not actor:
            return None
        return {"chapter": await get_current_chapter_index(db, campaign_id), "leader": lead.id,
                "held": await _held(db, campaign_id),
                "leader_at": lead.current_location, "actor_at": actor.current_location}


async def follow_scene(campaign_id: int, actor_id: int, before: dict[str, Any] | None, event_bus: Any = None) -> None:
    """Story mode, after a request: if the story reached its next scene, everyone goes to the leader. An ordinary walk, through any
    door, moves only the walker."""
    if not before:
        return
    await _gather(campaign_id, actor_id, before, event_bus)
    await hand_over_story_items(campaign_id, event_bus=event_bus)


async def _gather(campaign_id: int, actor_id: int, before: dict[str, Any], event_bus: Any) -> None:
    async with get_db() as db:
        players = await active_players(db, campaign_id)
        if not players or not await story_hero(db, campaign_id):
            return
        lead = await _lead_of(db, campaign_id, players)
        actor = await CharacterRepository(db).get(actor_id)
        locations = LocationRepository(db)
        busy = await _fighting(db, campaign_id)
        late = [c for c in players if (campaign_id, c.id) in _left_behind and c.id not in busy]
        _left_behind.difference_update((campaign_id, c.id) for c in late)

        async def carried(old: str, new: str) -> bool:      # not a step through a door: the story took them
            return new != old and new not in (await locations.get_connections(campaign_id, old)).values()

        anchor = lead
        held = await _held(db, campaign_id)
        released = before.get("held", False) and not held
        changed = released or (not held and await get_current_chapter_index(db, campaign_id) != before["chapter"])
        if lead.id == before["leader"]:
            changed = changed or await carried(before["leader_at"], lead.current_location)
        stray = None
        if actor and actor.id != lead.id and await carried(before["actor_at"], actor.current_location):
            if changed:             # what a follower did turned the chapter: everyone goes where they were taken
                anchor = actor
            else:                   # woke up somewhere after a fall: back to the party
                stray = actor
    if stray and not changed:
        await _move(campaign_id, [stray], lead.current_location, event_bus)
    if changed:
        await _move(campaign_id, [c for c in players if c.id != anchor.id], anchor.current_location, event_bus)
    elif late:
        await _move(campaign_id, [c for c in late if c.id != lead.id], lead.current_location, event_bus)
