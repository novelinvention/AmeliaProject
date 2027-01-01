"""How a turn changed what each NPC feels about the player's character, judged by the model, not by keywords.

Word matching reads "Can we execute?" (a contract) as a killing and "you look stunning" as an attack. So no keyword decides
anyone's mood. Instead:

  1. At the end of every turn the narrator only REMEMBERS the turn (remember_turn): the player's action, the narration and
     who was present. That costs nothing.
  2. When the game is idle the page asks for the mood check (POST /api/world/{campaign_id}/mood-check). The model reads the
     last exchange and answers one simple question per person: did it make them feel better about the player ("up"),
     worse ("down"), or no different? It also names anyone the player physically attacked.
  3. The game keeps each NPC's current mood as a level (app/world/attitude.py: hostile, annoyed, neutral, warm, friendly).
     A trend moves it ONE level, never more. Only an attack sends the person attacked straight to hostile (everyone else
     who saw it drops one level).

Anything the model gets wrong or fails to answer changes nothing: the safe answer is "no different".
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any

from app.db.database import get_db

logger = logging.getLogger(__name__)

#: A turn waiting for its mood check, per (campaign, character); only the newest few are kept.
_PENDING: dict[tuple[int, int], deque] = {}
_LOCKS: dict[tuple[int, int], asyncio.Lock] = {}
MAX_PENDING = 3

#: The model's word for a trend -> one step up (+1) or down (-1). "Warmer"/"colder" are accepted too.
TREND_STEP = {"up": 1, "better": 1, "warmer": 1, "down": -1, "worse": -1, "colder": -1, "hostile": -1}


def remember_turn(campaign_id: int, character_id: int, session_id: int, character_name: str, action: str,
                  narration: str, present_names: list[str], place: str = "", told: list[str] | None = None,
                  location_id: str = "", already_down: list[str] | None = None) -> None:
    """Queue a finished turn for its mood check. Cheap; never raises."""
    try:
        if not present_names or not (action or "").strip() or not (narration or "").strip():
            return
        q = _PENDING.setdefault((int(campaign_id), int(character_id)), deque(maxlen=MAX_PENDING))
        q.append({"session_id": session_id, "character_name": character_name, "action": action,
                  "narration": narration, "present": list(present_names), "place": place or "",
                  "told": list(told or []), "location_id": location_id or "",
                  "already_down": list(already_down or []), "ts": time.time()})
    except Exception:  # pragma: no cover
        logger.debug("mood: could not remember turn", exc_info=True)


def pending_count(campaign_id: int, character_id: int) -> int:
    return len(_PENDING.get((int(campaign_id), int(character_id)), ()))


def build_prompt(turn: dict[str, Any], people: list[dict[str, str]]) -> str:
    who = turn["character_name"]
    lines = "\n".join(
        f"- {p['name']}" + (f" ({p['about']})" if p.get("about") else "") + f": {p['mood']}" for p in people)
    forced = turn.get("story_fight") or []
    forced_text = (
        f"IMPORTANT: {who} was forced into a fight with {', '.join(forced)} by the story. Defending themselves against "
        f"them is never an attack, and it never makes anyone feel worse about {who}: leave that fight out of "
        f"\"attacked\" and out of \"moves\". Only what {who} does to OTHER people counts.\n\n") if forced else ""
    return (
        f"You are tracking how people feel about {who}, the player's character.\n\n{forced_text}"
        f"{who} did or said: \"{turn['action'].strip()[:400]}\"\n\n"
        f"What happened (the narration):\n\"\"\"\n{turn['narration'].strip()[:1800]}\n\"\"\"\n\n"
        f"People present, and their mood towards {who} right now:\n{lines}\n\n"
        f"Question: for each person, did {who}'s LAST words or actions make that person feel better about {who} "
        f"(\"up\"), worse (\"down\"), or no different? Judge by what {who} said or did, never by how curt or cold "
        f"the reply happened to be: if {who} was polite or neutral, nobody moves down. List ONLY the people whose mood "
        f"moved. Ordinary orders, questions, reports and small talk move no one. Praise, thanks, trust or kindness taken "
        f"well is \"up\". An insult, harsh criticism, a threat, a betrayal or a slight is \"down\", even if the person "
        f"stays professional.\n"
        f"Anything said TO a person that insults, blames or harshly criticises them ALWAYS moves that person \"down\", "
        f"whatever their calm reaction.\n"
        f"Also list in \"attacked\" anyone {who} physically attacked or killed in this exchange (real violence done to a "
        f"person). Words about contracts, orders or machinery are never an attack.\n\n"
        f"Examples (other people, other scenes):\n"
        f"- The player thanks Ann for fixing the pump and Ann smiles: moves = Ann up.\n"
        f"- The player calls Bob lazy and useless and Bob goes cold and silent: moves = Bob down.\n"
        f"- The player asks Cy what the status is and Cy answers: moves = none.\n"
        f"- The player praises the whole team and two people look pleased: moves = those two up.\n"
        f"- The player punches Dan: attacked = Dan.\n\n"
        f"Reply with ONE short JSON object and nothing else. Usually nothing moved:\n"
        f"{{\"attacked\": [], \"moves\": []}}\n"
        f"When someone moved:\n"
        f"{{\"attacked\": [], \"moves\": [{{\"name\": \"Paul Bell\", \"trend\": \"up\", "
        f"\"why\": \"thanked him for the repair\"}}]}}"
    )


def _json_values(raw: str) -> list[Any]:
    """Every JSON object or array in `raw`, in order: the model sometimes answers with a list, or with two objects."""
    out: list[Any] = []
    dec = json.JSONDecoder()
    i = 0
    text = raw or ""
    while i < len(text):
        if text[i] in "{[":
            try:
                value, end = dec.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            out.append(value)
            i = end
        else:
            i += 1
    return out


def parse_assessment(raw: str, present_names: list[str]) -> dict[str, Any] | None:
    """{"attacked": [names], "moves": {name: +1 | -1}} from the model's reply, or None if there is no JSON in it. Unknown
    names, unknown trends and duplicate entries are ignored."""
    objects: list[dict] = []
    for value in _json_values(raw):
        objects += [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, dict)]
    if not objects:
        return None
    canon = {n.lower(): n for n in present_names}
    attacked: list[str] = []
    moves: dict[str, int] = {}
    why: dict[str, str] = {}
    for obj in objects:
        for t in obj.get("attacked") or []:
            name = canon.get(str(t).strip().lower())
            if name and name not in attacked:
                attacked.append(name)
        for m in obj.get("moves") or obj.get("changes") or obj.get("people") or []:
            if not isinstance(m, dict):
                continue
            name = canon.get(str(m.get("name") or "").strip().lower())
            step = TREND_STEP.get(str(m.get("trend") or m.get("change") or "").strip().lower())
            if name and step and name not in moves:
                moves[name] = step
                if str(m.get("why") or "").strip():
                    why[name] = str(m["why"]).strip()[:300]
    return {"attacked": attacked, "moves": moves, **({"why": why} if why else {})}


async def _people_for_prompt(campaign_id: int, character_id: int, names: list[str]) -> list[dict[str, str]]:
    from app.world.attitude import attitude_for_npc
    out: list[dict[str, str]] = []
    async with get_db() as db:
        for name in names:
            async with db.execute(
                    "SELECT id, npc_class, personality FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE "
                    "AND is_alive = 1", (campaign_id, name)) as cur:
                row = await cur.fetchone()
            if not row:
                continue
            try:
                pers = json.loads(row["personality"] or "{}")
            except (TypeError, ValueError):
                pers = row["personality"]
            traits = (pers.get("traits") if isinstance(pers, dict) else str(pers or "")) or ""
            about = "; ".join(x for x in (row["npc_class"] or "", str(traits)[:90]) if x)
            att = await attitude_for_npc(db, row["id"], character_id)
            out.append({"name": name, "about": about, "mood": att["label"].lower()})
    return out


async def apply_assessment(campaign_id: int, character_id: int, turn: dict[str, Any], result: dict[str, Any]) -> int:
    """Write what the model decided; returns how many NPCs it touched."""
    present = turn["present"]
    forced = {n.lower() for n in turn.get("story_fight") or []}
    result = {**result, "attacked": [n for n in result["attacked"] if n.lower() not in forced]}
    if result["attacked"]:
        # An attack: the person attacked goes straight to hostile, everyone who saw it drops one level (and remembers it).
        from app.world.witness import record_witnessed_event
        return await record_witnessed_event(
            campaign_id, character_id, turn["session_id"], turn["character_name"], "fight", result["attacked"],
            present, turn["action"], turn["narration"])
    from app.world.attitude import set_mood_level
    touched = 0
    counted = {n.lower() for n in turn.get("already_down") or []}     # the engine moved them for this turn already
    async with get_db() as db:
        for name, step in result["moves"].items():
            if step < 0 and name.lower() in counted:
                continue
            async with db.execute(
                    "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                    (campaign_id, name)) as cur:
                row = await cur.fetchone()
            if not row:
                continue
            from app.world.attitude import excerpt_about
            await set_mood_level(db, row["id"], character_id, delta=step, cause={
                "source": "talk", "action": turn["action"], "excerpt": excerpt_about(turn["narration"], name),
                "reason": result.get("why", {}).get(name) or ""})
            note = f"Their mood towards {turn['character_name']} went {'up' if step > 0 else 'down'} after this exchange."
            await db.execute(
                "INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (row["id"], character_id, turn["session_id"], campaign_id, note, "positive" if step > 0 else "negative"))
            touched += 1
        await db.commit()
    return touched


async def assess_turn(llm: Any, campaign_id: int, character_id: int, turn: dict[str, Any]) -> dict[str, Any] | None:
    people = await _people_for_prompt(campaign_id, character_id, turn["present"])
    if not people:
        return None
    try:
        from app.world.witness import story_fight_enemies
        turn["story_fight"] = await story_fight_enemies(campaign_id, character_id)
    except Exception:
        logger.warning("story-fight lookup failed", exc_info=True)
    try:
        raw = await llm.chat([{"role": "user", "content": build_prompt(turn, people)}], temperature=0.0, timeout=90)
    except Exception as exc:
        logger.warning("mood check call failed: %s", exc)
        return None
    return parse_assessment(raw, [p["name"] for p in people])


async def check_pending(llm: Any, campaign_id: int, character_id: int) -> int:
    """Run the mood check for every waiting turn of this character. Returns how many turns were assessed. One at a
    time per character: a second caller just finds nothing left to do."""
    key = (int(campaign_id), int(character_id))
    lock = _LOCKS.setdefault(key, asyncio.Lock())
    done = 0
    async with lock:
        q = _PENDING.get(key)
        while q:
            turn = q.popleft()
            from app.world.memory import remember_exchange
            result = await assess_turn(llm, campaign_id, character_id, turn)
            await remember_exchange(llm, campaign_id, character_id, turn)
            try:
                from app.world.conditions import check_flags
                await check_flags(llm, campaign_id, turn)
            except Exception:
                logger.warning("story flag check failed", exc_info=True)
            try:
                from app.world.invented import make_real
                await make_real(llm, campaign_id, character_id, turn)
            except Exception:
                logger.warning("invented-object check failed", exc_info=True)
            if result is None:
                continue
            try:
                await apply_assessment(campaign_id, character_id, turn, result)
                done += 1
            except Exception:
                logger.warning("mood check could not be applied", exc_info=True)
    return done
