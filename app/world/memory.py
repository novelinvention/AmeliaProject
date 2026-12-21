"""What each character remembers about the player's character (NPC_AND_EVENTS_PLAN.md step 3).

A meeting used to be remembered only as the first 200 characters of the narration. Here the model is asked, when the
game is idle (the same moment as the mood check, app/world/mood.py), what in the last exchange is worth remembering:
a promise, something said or asked, something done. Each memory belongs to the people who saw or heard it, and follows
them to later scenes. Anything the model gets wrong or fails to answer records nothing.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.db.database import get_db

logger = logging.getLogger(__name__)

KINDS = ("promised", "said", "did", "asked")
MAX_PER_TURN = 3
MAX_WHAT = 160

_PAST_QUESTION = re.compile(
    r"\b(remember|recall|forg[eo]t)\b|\b(what|did|have|when|where|why|how|who)\b.*\b(i|we)\b.*"
    r"\b(say|said|tell|told|promised?|ask|asked|mention|mentioned|did|do)\b", re.I)
_QUESTION_START = re.compile(r"^(what|did|do you|have i|when|where|why|how|who|remember|recall)\b", re.I)
#: "I ..." that is the player doing something rather than telling something.
_DEED = re.compile(
    r"^I(?:'ll| will| am going to|'m going to)? (?:now |then |quickly |slowly |quietly )?"
    r"(?:look|walk|go|head|attack|open|take|grab|draw|search|examine|inspect|ask|turn|sit|stand|move|enter|leave|"
    r"approach|nod|give|show|read|use|check|pick|put|pull|push|run|climb|wait|listen|follow|smile|shrug|wave|hit|"
    r"shoot|call|try|want to|would like to)\b", re.I)


def _sentences(said: str) -> list[str]:
    text = re.sub(r"[\"“”]", "", said or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 1]


def _unaddressed(sentence: str) -> str:
    """Without the name it opens with ("Dana, ...") or "I tell Dana that"."""
    s = re.sub(r"^[A-Z][\w'’-]*(?: [A-Z][\w'’-]*)?, ", "", sentence)
    return re.sub(r"^I (?:tell|say to) .{0,40}?\bthat ", "", s)


def asks_about_past(said: str) -> bool:
    """The player only asks what was said or done before: nothing new to remember."""
    lines = [_unaddressed(s) for s in _sentences(said)]
    return bool(lines) and all((s.endswith("?") or _QUESTION_START.match(s)) and _PAST_QUESTION.search(s)
                               for s in lines)


def self_talk(said: str) -> list[str]:
    """The player's own statements about themselves ("my ...", "I ..."), word for word."""
    out = []
    for s in map(_unaddressed, _sentences(said)):
        if (len(s.split()) >= 4 and not s.endswith("?") and not _QUESTION_START.match(s) and not _DEED.match(s)
                and re.search(r"\b(I|I'm|I've|I’m|I’ve|[Mm]y|[Mm]ine)\b", s)):
            out.append(s)
    return out[:MAX_PER_TURN]


def build_prompt(turn: dict[str, Any]) -> str:
    who = turn["character_name"]
    return (
        f"You keep the memories of the people around {who}, the player's character.\n\n"
        f"{who} did or said: \"{turn['action'].strip()[:400]}\"\n\n"
        f"What happened (the narration):\n\"\"\"\n{turn['narration'].strip()[:1800]}\n\"\"\"\n\n"
        f"People present: {', '.join(turn['present'])}\n\n"
        f"Question: what here would one of these people still remember days from now? Count only a promise, a request, "
        f"something important that was told or revealed, or a deed that matters. Greetings, ordinary questions, scenery "
        f"and small talk are NOT worth remembering, so most exchanges have nothing.\n"
        # 3: personal things count
        f"Something personal {who} tells someone about their own life, family or belongings IS worth remembering.\n"
        f"If {who} is only asking about, or repeating, something already said or done, record nothing for it. Never "
        f"swap who said, did or promised a thing.\n"
        f"Write each memory as one short sentence starting with {who}'s name or the speaker's name, stating only what "
        f"was actually said or done. In \"who\" list the people present who heard or saw it. \"importance\" is 1 "
        f"(minor), 2 or 3 (a promise, a threat, a secret, anything life or death).\n\n"
        f"Examples (other people, other scenes):\n"
        f"- {{\"memories\": [{{\"who\": [\"Ann\"], \"kind\": \"promised\", \"what\": \"{who} promised to bring Ann's brother "
        f"home\", \"importance\": 3}}]}}\n"
        f"- The player asks what the status is and gets an answer: {{\"memories\": []}}\n\n"
        f"Reply with ONE short JSON object and nothing else."
    )


def parse(raw: str, present: list[str]) -> list[dict[str, Any]]:
    """[{who: [names], kind, what, importance}] from the model's reply. Unknown people, kinds and empty text are ignored."""
    from app.world.mood import _json_values
    canon = {n.lower(): n for n in present}
    out: list[dict[str, Any]] = []
    for value in _json_values(raw):
        items = value.get("memories") if isinstance(value, dict) else value
        for m in items if isinstance(items, list) else []:
            if not isinstance(m, dict):
                continue
            who = m.get("who")
            who = [who] if isinstance(who, str) else (who or [])
            names = list(dict.fromkeys(canon[str(n).strip().lower()] for n in who if str(n).strip().lower() in canon))
            what = re.sub(r"\s+", " ", str(m.get("what") or "")).strip()[:MAX_WHAT]
            kind = str(m.get("kind") or "").strip().lower()
            if not names or not what or kind not in KINDS:
                continue
            try:
                importance = max(1, min(3, int(m.get("importance") or 1)))
            except (TypeError, ValueError):
                importance = 1
            out.append({"who": names, "kind": kind, "what": what, "importance": importance})
    return out[:MAX_PER_TURN]


def _gist(what: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9']+", what.lower()) if w.isdigit() or (len(w) >= 4 and w not in _COMMON)}


def _same(a: str, b: str) -> bool:
    """Nearly the same words: a retelling, often with who did it turned round. The first telling is the one kept."""
    x, y = _gist(a), _gist(b)
    return bool(x and y) and len(x & y) / len(x | y) >= 0.8


async def record(campaign_id: int, character_id: int, turn: dict[str, Any], memories: list[dict[str, Any]]) -> int:
    """One row per person per memory; the same words are not stored twice. Returns rows written."""
    written = 0
    async with get_db() as db:
        for m in memories:
            for name in m["who"]:
                async with db.execute(
                        "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                        (campaign_id, name)) as cur:
                    row = await cur.fetchone()
                if not row:
                    continue
                async with db.execute("SELECT what FROM npc_memories WHERE npc_id = ? AND character_id = ?",
                                      (row["id"], character_id)) as cur:
                    if any(_same(m["what"], r["what"]) for r in await cur.fetchall()):
                        continue
                cursor = await db.execute(
                    "INSERT OR IGNORE INTO npc_memories (npc_id, character_id, campaign_id, kind, what, importance, place) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (row["id"], character_id, campaign_id, m["kind"], m["what"], m["importance"], turn.get("place") or ""))
                written += max(0, cursor.rowcount)
        await db.commit()
    return written


async def remember_exchange(llm: Any, campaign_id: int, character_id: int, turn: dict[str, Any]) -> int:
    """What the model finds worth remembering, then the player's own words about themselves for the people told."""
    said = turn["action"]
    if asks_about_past(said):
        return 0
    memories: list[dict[str, Any]] = []
    written = 0
    try:
        raw = await llm.chat([{"role": "user", "content": build_prompt(turn)}], temperature=0.0, timeout=90)
        memories = parse(raw, turn["present"])
        written = await record(campaign_id, character_id, turn, memories)
    except Exception as exc:
        logger.warning("memory check failed: %s", exc)
    try:
        told = [n for n in turn.get("told") or [] if n in turn["present"]]
        own = []
        for line in self_talk(said) if told else []:
            words = _words(line)
            # skip what the model has already put in its own words
            if words and any(len(words & _words(m["what"])) / len(words) >= 0.6 for m in memories):
                continue
            own.append({"who": told, "kind": "said", "importance": 1,
                        "what": f'{turn["character_name"]} said: "{line}"'[:MAX_WHAT]})
        written += await record(campaign_id, character_id, turn, own)
    except Exception as exc:
        logger.warning("memory of the player's words failed: %s", exc)
    return written


_COMMON = frozenset("about after again anything been being could does doing down from going have here into just know like "
                    "make many more much need only other over said some tell than that their them then there they thing "
                    "think this those time very want well were what when where which while will with would your".split())


def _words(text: str) -> set[str]:
    """The telling words of a line, cut to five letters so "promise" meets "promised"."""
    return {w[:5] for w in re.findall(r"[a-z']+", (text or "").lower().replace("_", " "))
            if len(w) >= 4 and w not in _COMMON}


def pick(rows: list[tuple[str, str]], limit: int, said: str) -> list[int]:
    """Which of `rows` (what, place; already most important and newest first) to send. When they do not all fit, a
    third of the places (at least one) go to memories that share words with what the player just said."""
    if len(rows) <= limit:
        return list(range(len(rows)))
    reserved = max(1, limit // 3)
    texts = [_words(f"{what} {place}") for what, place in rows]
    # words in most of the memories (the player's name) say nothing about the topic
    topic = {w for w in _words(said) if sum(w in t for t in texts) <= len(rows) / 2}
    top = list(range(limit - reserved))
    matches = sorted((i for i in range(len(rows)) if i not in top and texts[i] & topic),
                     key=lambda i: -len(texts[i] & topic))                   # ties keep importance, then newest
    chosen = top + matches[:reserved]
    chosen += [i for i in range(len(rows)) if i not in chosen][:limit - len(chosen)]
    return sorted(chosen)


async def recall(npc_id: int, character_id: int, limit: int, said: str = "") -> list[str]:
    """This person's memories of this character as lines for the narrator: the most important and newest, plus any
    about what the player is saying now."""
    async with get_db() as db:
        async with db.execute(
                "SELECT what, place FROM npc_memories WHERE npc_id = ? AND character_id = ? "
                "ORDER BY importance DESC, id DESC LIMIT 200", (npc_id, character_id)) as cur:
            rows = [(r["what"], r["place"]) for r in await cur.fetchall()]
    return [what + (f" (at {place.replace('_', ' ')})" if place else "")
            for what, place in (rows[i] for i in pick(rows, limit, said))]
