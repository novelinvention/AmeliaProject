"""A question an NPC asked the player that the player never answered.

When a person here ends their turn by asking the player something, the game
remembers it. If the player then walks away, or goes about unrelated physical
business for two turns without saying anything to them, that person takes it as
rude: a "colder" memory is recorded (the same npc_encounters mechanism the
narrator's [[npc_attitude]] tag uses, so their later replies reflect it) and
the narrator is told to show it in how they speak.

Deliberately cautious: only clear cases count. Anything that might be an
answer (any speech, a yes/no, a line naming the person, a quoted line) clears
the question. Only a plain physical action with no speech and no mention of
the person counts as ignoring it, and then only after two such turns; walking
out of the room counts at once. No model call is made.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.db.database import get_db
from app.world.witness import _names_in

logger = logging.getLogger(__name__)

STRIKES_TO_IGNORE = 2
MIN_QUESTION_WORDS = 4

_QUOTE_RE = re.compile(r'“([^”]+)”|"([^"]+)"')
_SENT_END = re.compile(r"(?<=[.!?])\s+")

# What counts as an answer or any engagement with the person. When in doubt, a
# line is treated as an answer.
_ANSWER_START = re.compile(
    r"^\s*(?:i\s+)?(?:say|said|tell|told|answer|reply|respond|explain|admit|confess|lie|whisper|shout|"
    r"ask|greet|thank|apologi[sz]e|refuse|agree|nod|shake|shrug|yes|no|yeah|yep|nope|sure|ok|okay|maybe|"
    r"well|um|uh|hello|hi|hey)\b", re.I)
# A plain physical action that has nothing to do with answering.
_PHYSICAL_START = re.compile(
    r"^\s*(?:i\s+)?(?:go|walk|run|head|move|step|leave|exit|enter|climb|open|close|pick|take|grab|search|"
    r"examine|inspect|look|read|use|unlock|equip|drop|rest|sleep|eat|drink|cast|north|south|east|west|up|down)\b", re.I)


def _strip_quote_marks(s: str) -> str:
    return s.strip().strip('"“”').strip()


def find_question(narration: str, present_names: list[str], player_name: str = "") -> tuple[str, str] | None:
    """(speaker, question) when the narration ends on a present person asking
    the player a direct question, else None.

    The question must be the LAST quoted line, end in '?', have a handful of
    words, leave only a short tail after it, name exactly one present person
    as the speaker next to it, and not name a second person inside it (that
    would be addressed to them, not to the player)."""
    if not narration or not present_names:
        return None
    spans = list(_QUOTE_RE.finditer(narration))
    if not spans:
        return None
    last = spans[-1]
    text = (last.group(1) or last.group(2) or "").strip()
    if not text.rstrip(" .\"”'").endswith("?"):
        return None
    if len(text.split()) < MIN_QUESTION_WORDS:
        return None
    # the final sentence of the quote must itself be the question
    if not _SENT_END.split(text)[-1].rstrip(" \"”'").endswith("?"):
        return None
    tail = narration[last.end():].strip()
    if len(tail) > 200 or "?" in tail or _QUOTE_RE.search(tail):
        return None
    inside = set(_names_in(text, present_names))
    if inside:
        return None  # addressed to another person
    before = narration[max(0, last.start() - 160):last.start()]
    before = before.split("\n")[-1]
    around = before[-160:] + " " + tail.split("\n")[0]
    speakers = [n for n in _names_in(around, present_names) if n not in inside]
    if len(speakers) != 1:
        return None
    return speakers[0], text


_TAG_QUESTION = re.compile(r",\s*(?:isn[’']t it|is it not|aren[’']t they|don[’']t you think|right|eh)\s*\?\W*$", re.IGNORECASE)


def classify_response(action: str, npc_name: str, left: bool = False) -> str:
    """'ignored_now' | 'strike' | 'answered' | 'unclear' for the player's next move."""
    if left:
        return "ignored_now"
    a = (action or "").strip()
    if not a:
        return "unclear"
    if '"' in a or "“" in a or "”" in a or "'" in a and a.count("'") >= 2:
        return "answered"
    if _names_in(a, [npc_name]):
        return "answered"
    if _ANSWER_START.match(a):
        return "answered"
    if "?" in a:
        return "answered"
    if _PHYSICAL_START.match(a):
        return "strike"
    return "unclear"


async def record_new_question(campaign_id: int, session_id: int, character_id: int, location: str,
                              narration: str, present_names: list[str], player_name: str = "") -> str | None:
    found = find_question(narration, present_names, player_name)
    if not found or _TAG_QUESTION.search(found[1]):      # "A fine day, isn't it?" is small talk, not a question owed
        return None
    name, question = found
    async with get_db() as db:
        async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                              (campaign_id, name)) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        await db.execute("UPDATE npc_pending_questions SET status = 'dropped' WHERE npc_id = ? AND character_id = ? "
                         "AND status = 'open'", (row["id"], character_id))
        await db.execute(
            "INSERT INTO npc_pending_questions (campaign_id, session_id, character_id, npc_id, question, location) "
            "VALUES (?, ?, ?, ?, ?, ?)", (campaign_id, session_id, character_id, row["id"], question[:300], location))
        await db.commit()
    return name


async def resolve_pending(campaign_id: int, session_id: int, character_id: int, player_action: str,
                          present_names: list[str], current_location: str) -> list[dict[str, str]]:
    """Judge every open question against what the player just did. Returns one
    {"npc", "question"} per question that was just counted as ignored."""
    ignored: list[dict[str, str]] = []
    present_low = {n.lower() for n in present_names}
    async with get_db() as db:
        async with db.execute(
            "SELECT q.id, q.npc_id, q.question, q.location, q.strikes, n.name AS npc_name "
            "FROM npc_pending_questions q JOIN npcs n ON n.id = q.npc_id "
            "WHERE q.campaign_id = ? AND q.character_id = ? AND q.status = 'open'",
            (campaign_id, character_id)) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        for r in rows:
            moved_away = bool(r["location"]) and r["location"] != current_location
            here = r["npc_name"].lower() in present_low
            if here and moved_away:      # they came along: nobody was walked out on, and there is time to answer
                await db.execute("UPDATE npc_pending_questions SET location = ? WHERE id = ?", (current_location, r["id"]))
                moved_away = False
            if not here and not moved_away:
                await db.execute("UPDATE npc_pending_questions SET status = 'dropped' WHERE id = ?", (r["id"],))
                continue  # they left; nothing to hold against the player
            verdict = classify_response(player_action, r["npc_name"], left=moved_away)
            if verdict == "answered":
                await db.execute("UPDATE npc_pending_questions SET status = 'answered' WHERE id = ?", (r["id"],))
            elif verdict == "unclear":
                continue
            else:
                strikes = r["strikes"] + 1
                if verdict == "ignored_now" or strikes >= STRIKES_TO_IGNORE:
                    how = ("walked away without answering" if verdict == "ignored_now"
                           else "went about your own business without answering")
                    from app.world.attitude import set_mood_level
                    await set_mood_level(db, r["npc_id"], character_id, delta=-1, cause={      # before the row: not counted twice
                        "source": "ignored_question", "action": player_action,
                        "excerpt": f"{r['npc_name']} had asked: \"{r['question']}\"",
                        "reason": f"You {how}. They took it as rude."})
                    await db.execute(
                        "INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment) "
                        "VALUES (?, ?, ?, ?, ?, 'negative')",
                        (r["npc_id"], character_id, session_id, campaign_id,
                         f"You ignored a question {r['npc_name']} asked you (\"{r['question']}\"): you {how}. "
                         f"They took it as rude."))
                    await db.execute("UPDATE npc_pending_questions SET status = 'ignored', strikes = ? WHERE id = ?",
                                     (strikes, r["id"]))
                    ignored.append({"npc": r["npc_name"], "question": r["question"]})
                else:
                    await db.execute("UPDATE npc_pending_questions SET strikes = ? WHERE id = ?", (strikes, r["id"]))
        await db.commit()
    return ignored


async def build_unanswered_block(campaign_id: int, character_id: int, present_names: list[str]) -> str:
    """Narrator-prompt lines for open and freshly-ignored questions of people here, or ""."""
    if not present_names:
        return ""
    lines: list[str] = []
    async with get_db() as db:
        async with db.execute(
            "SELECT q.id, q.question, q.strikes, q.status, n.name FROM npc_pending_questions q "
            "JOIN npcs n ON n.id = q.npc_id WHERE q.campaign_id = ? AND q.character_id = ? "
            "AND q.status IN ('open', 'ignored')", (campaign_id, character_id)) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        present_low = {n.lower() for n in present_names}
        for r in rows:
            if r["name"].lower() not in present_low:
                continue
            if r["status"] == "open":
                wait = "is still waiting" if r["strikes"] else "is waiting"
                lines.append(f"- {r['name']} asked the player: \"{r['question']}\" and {wait} for an answer. If the "
                             f"player still does not answer, they may repeat it, press for it, or grow impatient, "
                             f"in character. Do not answer it for the player.")
            else:
                lines.append(f"- {r['name']} is annoyed: the player ignored their question \"{r['question']}\". "
                             f"Show it, once, in how they speak and act toward the player, in character.")
                await db.execute("UPDATE npc_pending_questions SET status = 'told' WHERE id = ?", (r["id"],))
        await db.commit()
    if not lines:
        return ""
    return "UNANSWERED QUESTIONS\n" + "\n".join(lines)
