"""How each NPC feels about the player's character, as one number the page can colour green to red.

Every change of mood level is recorded with its cause (npc_mood_changes), and the narrator is told each present person's
mood (build_mood_block). Every interaction with an NPC already writes a row to `npc_encounters` with a sentiment
(positive / negative / hostile / neutral): from what the player did, from the narrator's [[npc_attitude]] tags, from an
ignored question, from witnessing a fight or a death. The story itself can also set an NPC's standing with the party
(`npcs.relationships["party"]`, written by a reaction's `npc_disposition`). This module turns those into a score:

    -1.0 (furious) ... 0 (neutral) ... +1.0 (devoted)

Recent events weigh most: each older one fades a little, so a good run of encounters repairs an early quarrel (and a
fresh betrayal outweighs a long friendship). The story's own setting is added on top, so a chapter that turns a friend
into an enemy shows at once.
"""
from __future__ import annotations

import json
import re
from typing import Any

#: How much one event moves the score, by the sentiment the game recorded for it.
SENTIMENT_VALUE = {"positive": 0.30, "negative": -0.35, "hostile": -0.60, "neutral": 0.0}
#: How much of the score survives each newer event (older events fade).
FADE = 0.90

#: Words a story reaction can use for an NPC's standing with the party -> a starting offset.
_STANDING_WORDS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(hate|hated|enemy|hostile|furious|vengeful|murderous|sworn)\b", re.I), -0.70),
    (re.compile(r"\b(angry|resent|resentful|betrayed|suspicious|distrust\w*|wary|cold|colder|cool)\b", re.I), -0.35),
    (re.compile(r"\b(devoted|loyal|beloved|best friend|adore\w*|sworn ally)\b", re.I), 0.70),
    (re.compile(r"\b(friend|friendly|friendlier|trust\w*|warm|warmer|grateful|ally|allied|fond|respect\w*)\b", re.I), 0.35),
]


def standing_from_text(text: str | None) -> float:
    """A story-set standing ("hostile", "friendly", ...) as a score offset; 0 when it says nothing we know."""
    t = (text or "").strip()
    if not t:
        return 0.0
    for pattern, value in _STANDING_WORDS:
        if pattern.search(t):
            return value
    return 0.0


def score_from_sentiments(sentiments: list[str], standing: float = 0.0) -> float:
    """The attitude score for `sentiments` (oldest first) plus the story's own `standing`, clamped to -1..1."""
    s = 0.0
    for sent in sentiments:
        s = max(-1.0, min(1.0, s * FADE + SENTIMENT_VALUE.get(sent, 0.0)))
    return max(-1.0, min(1.0, s + standing))


def describe(score: float, known: bool) -> str:
    """A short word for the score, for the tooltip."""
    if not known:
        return "No opinion yet"
    if score >= 0.55:
        return "Friendly"
    if score >= 0.20:
        return "Warm"
    if score > -0.20:
        return "Neutral"
    if score > -0.50:
        return "Annoyed"
    return "Hostile"


# ---- the stored mood level --------------------------------------------------------------------------------------
#: Five steps. A person's mood moves at most ONE step per turn, up or down, unless the player attacks them (then they
#: go straight to hostile), so no single word or turn swings anyone from friendly to furious.
LEVEL_MIN, LEVEL_MAX = -2, 2
LEVEL_LABELS = {-2: "Hostile", -1: "Annoyed", 0: "Neutral", 1: "Warm", 2: "Friendly"}


def level_from_score(score: float) -> int:
    """The nearest level for a -1..1 score (the older history-based score, or a story-set standing)."""
    return max(LEVEL_MIN, min(LEVEL_MAX, int(score * 2 + (0.5 if score >= 0 else -0.5))))


def standing_level(text: str | None) -> int:
    """The level a story-set standing means: hostile -2, wary/cold -1, friendly +1, devoted +2, anything else 0."""
    return {-0.70: -2, -0.35: -1, 0.35: 1, 0.70: 2}.get(standing_from_text(text), 0)


def describe_level(level: int, known: bool) -> str:
    return LEVEL_LABELS[level] if known else "No opinion yet"


def _state_key(npc_id: int, character_id: int) -> str:
    return f"npc_mood:{npc_id}:{character_id}"


def _resolve_level(stored: str | None, standing_text: str, sentiments: list[str]) -> tuple[int, bool]:
    """(level, known). A stored level wins; when the STORY has changed the NPC's standing since it was stored, the story
    wins. With nothing stored (a save from before levels), start from what the history says."""
    standing = (standing_text or "").strip()
    story = standing_from_text(standing)
    state = None
    if stored:
        try:
            state = json.loads(stored)
        except (TypeError, ValueError):
            state = None
    if isinstance(state, dict) and isinstance(state.get("level"), int):
        level = max(LEVEL_MIN, min(LEVEL_MAX, state["level"]))
        if state.get("standing", "") != standing and story != 0.0:
            level = standing_level(standing)
        return level, True
    level = level_from_score(score_from_sentiments(sentiments)) + standing_level(standing)
    return max(LEVEL_MIN, min(LEVEL_MAX, level)), bool(sentiments) or story != 0.0


def _entry(level: int, known: bool, encounters: int) -> dict[str, Any]:
    return {"score": round(level / 2, 3), "level": level, "label": describe_level(level, known), "known": known,
            "encounters": encounters}


async def attitudes_for_campaign(db, campaign_id: int, character_id: int | None = None) -> dict[int, dict[str, Any]]:
    """{npc id: {"score", "level", "label", "known", "encounters"}} for every living NPC of the campaign.

    `character_id` limits the history to that character's own encounters and moods."""
    if character_id is not None:
        sql = ("SELECT npc_id, sentiment FROM npc_encounters WHERE campaign_id = ? "
               "AND (character_id = ? OR character_id IS NULL) ORDER BY id")
        args: tuple = (campaign_id, character_id)
    else:
        sql = "SELECT npc_id, sentiment FROM npc_encounters WHERE campaign_id = ? ORDER BY id"
        args = (campaign_id,)
    history: dict[int, list[str]] = {}
    async with db.execute(sql, args) as cur:
        for row in await cur.fetchall():
            history.setdefault(row["npc_id"], []).append(row["sentiment"])
    stored: dict[str, str] = {}
    if character_id is not None:
        async with db.execute("SELECT key, value FROM world_state WHERE campaign_id = ? AND key LIKE ?",
                              (campaign_id, f"npc_mood:%:{character_id}")) as cur:
            stored = {row["key"]: row["value"] for row in await cur.fetchall()}

    out: dict[int, dict[str, Any]] = {}
    async with db.execute("SELECT id, relationships, is_alive FROM npcs WHERE campaign_id = ?", (campaign_id,)) as cur:
        for row in await cur.fetchall():
            if not row["is_alive"]:
                continue
            try:
                party = (json.loads(row["relationships"] or "{}") or {}).get("party")
            except (TypeError, ValueError):
                party = None
            sentiments = history.get(row["id"], [])
            level, known = _resolve_level(stored.get(_state_key(row["id"], character_id or 0)) if character_id is not None else None,
                                          party if isinstance(party, str) else "", sentiments)
            out[row["id"]] = _entry(level, known, len(sentiments))
    return out


async def _npc_state(db, npc_id: int, character_id: int | None):
    """(campaign_id, standing text, sentiments, stored value) for one NPC, or None if there is no such NPC."""
    async with db.execute("SELECT campaign_id, relationships FROM npcs WHERE id = ?", (npc_id,)) as cur:
        row = await cur.fetchone()
    if not row:
        return None
    try:
        party = (json.loads(row["relationships"] or "{}") or {}).get("party")
    except (TypeError, ValueError):
        party = None
    if character_id is not None:
        sql = ("SELECT sentiment FROM npc_encounters WHERE npc_id = ? "
               "AND (character_id = ? OR character_id IS NULL) ORDER BY id")
        args: tuple = (npc_id, character_id)
    else:
        sql, args = "SELECT sentiment FROM npc_encounters WHERE npc_id = ? ORDER BY id", (npc_id,)
    async with db.execute(sql, args) as cur:
        sentiments = [r["sentiment"] for r in await cur.fetchall()]
    stored = None
    if character_id is not None:
        async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key = ?",
                              (row["campaign_id"], _state_key(npc_id, character_id))) as cur:
            srow = await cur.fetchone()
        stored = srow["value"] if srow else None
    return row["campaign_id"], party if isinstance(party, str) else "", sentiments, stored


async def attitude_for_npc(db, npc_id: int, character_id: int | None = None) -> dict[str, Any]:
    """The same entry as attitudes_for_campaign, for one NPC."""
    st = await _npc_state(db, npc_id, character_id)
    if st is None:
        return _entry(0, False, 0)
    _cid, standing, sentiments, stored = st
    level, known = _resolve_level(stored, standing, sentiments)
    return _entry(level, known, len(sentiments))


async def hostile_npcs(db, campaign_id: int, character_id: int, names: list[str]) -> list[str]:
    """Which of these people are hostile to this character: the ones who may break into someone else's conversation."""
    levels = await attitudes_for_campaign(db, campaign_id, character_id)
    async with db.execute("SELECT id, name FROM npcs WHERE campaign_id = ? AND is_alive = 1", (campaign_id,)) as cur:
        ids = {r["name"]: r["id"] for r in await cur.fetchall()}
    return [n for n in names or [] if levels.get(ids.get(n), {}).get("level", 0) <= -2]


async def set_mood_level(db, npc_id: int, character_id: int, level: int | None = None, delta: int = 0,
                         cause: dict[str, str] | None = None) -> int | None:
    """Move an NPC's mood towards `character_id`: to exactly `level` (an attack), or by `delta` steps (-1 / +1), clamped
    to the five levels. Does not commit. Returns the new level (None if there is no such NPC).

    `cause` ({"source", "action", "excerpt", "reason"}) is why; every real change of level is recorded with it."""
    st = await _npc_state(db, npc_id, character_id)
    if st is None:
        return None
    campaign_id, standing, sentiments, stored = st
    current, _known = _resolve_level(stored, standing, sentiments)
    new = max(LEVEL_MIN, min(LEVEL_MAX, level if level is not None else current + delta))
    await db.execute(
        "INSERT INTO world_state (campaign_id, key, value) VALUES (?, ?, ?) "
        "ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')",
        (campaign_id, _state_key(npc_id, character_id), json.dumps({"level": new, "standing": standing.strip()})))
    if new != current:
        await record_change(db, campaign_id, npc_id, character_id, current, new, cause)
    return new


# ---- why the mood is what it is ---------------------------------------------------------------------------------
async def record_change(db, campaign_id: int, npc_id: int, character_id: int, from_level: int, to_level: int,
                        cause: dict[str, str] | None) -> None:
    """One row per change of level. Does not commit."""
    c = cause or {}
    await db.execute(
        "INSERT INTO npc_mood_changes (npc_id, character_id, campaign_id, from_level, to_level, source, action, "
        "excerpt, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (npc_id, character_id, campaign_id, from_level, to_level, str(c.get("source") or "")[:40],
         str(c.get("action") or "").strip()[:500], str(c.get("excerpt") or "").strip()[:500],
         str(c.get("reason") or "").strip()[:300]))


def excerpt_about(narration: str, name: str, limit: int = 320) -> str:
    """The part of the narration that shows this person's reaction: the sentences naming them, else its opening."""
    text = " ".join((narration or "").split())
    first = (name or "").split()[0] if (name or "").strip() else ""
    if first:
        hits = [s for s in re.split(r"(?<=[.!?\"\u201d])\s+", text) if re.search(rf"\b{re.escape(first)}\b", s, re.I)]
        if hits:
            text = " ".join(hits)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "\u2026"


async def _legacy_steps(db, npc_id: int, character_id: int, standing: str, level: int,
                        before: str | None) -> list[dict[str, Any]]:
    """What explains a mood from before changes were recorded: the story's own standing, and the remembered encounters
    that counted for or against."""
    steps: list[dict[str, Any]] = []
    if standing_level(standing):
        steps.append({"source": "story", "action": "", "excerpt": "", "timestamp": "",
                      "reason": f"The story set their attitude towards you: {standing.strip()}",
                      "from_label": None, "to_label": None})
    sql = ("SELECT description, sentiment, timestamp FROM npc_encounters WHERE npc_id = ? "
           "AND (character_id = ? OR character_id IS NULL) AND sentiment != 'neutral'")
    args: list = [npc_id, character_id]
    if before:
        sql += " AND timestamp < ?"
        args.append(before)
    async with db.execute(sql + " ORDER BY id DESC LIMIT 8", args) as cur:
        rows = await cur.fetchall()
    for r in reversed(rows):
        steps.append({"source": "earlier", "action": "", "excerpt": r["description"], "timestamp": r["timestamp"],
                      "reason": "Counted in your favour." if r["sentiment"] == "positive" else "Counted against you.",
                      "from_label": None, "to_label": None})
    if not steps:
        steps.append({"source": "unknown", "action": "", "excerpt": "", "timestamp": "",
                      "reason": f"This mood ({LEVEL_LABELS[level].lower()}) was set before the game kept a record of why.",
                      "from_label": None, "to_label": None})
    return steps


async def mood_history(db, npc_id: int, character_id: int) -> dict[str, Any] | None:
    """{"npc_id", "name", "label", "level", "known", "steps"}: the changes that took this person from neutral to the mood
    they are in now, oldest first. No steps when they are neutral. None if there is no such NPC."""
    async with db.execute("SELECT name FROM npcs WHERE id = ?", (npc_id,)) as cur:
        npc = await cur.fetchone()
    st = await _npc_state(db, npc_id, character_id)
    if not npc or st is None:
        return None
    _cid, standing, sentiments, stored = st
    level, known = _resolve_level(stored, standing, sentiments)
    out = {"npc_id": npc_id, "name": npc["name"], "level": level, "label": describe_level(level, known),
           "known": known, "steps": []}
    if level == 0:
        return out
    async with db.execute("SELECT * FROM npc_mood_changes WHERE npc_id = ? AND character_id = ? ORDER BY id",
                          (npc_id, character_id)) as cur:
        rows = [dict(r) for r in await cur.fetchall()]
    for i in range(len(rows) - 1, -1, -1):
        if rows[i]["to_level"] == 0:
            rows = rows[i + 1:]
            break
    complete = bool(rows) and rows[0]["from_level"] == 0 and rows[-1]["to_level"] == level
    steps = [{"source": r["source"], "action": r["action"], "excerpt": r["excerpt"], "reason": r["reason"],
              "timestamp": r["timestamp"], "from_label": LEVEL_LABELS.get(r["from_level"]),
              "to_label": LEVEL_LABELS.get(r["to_level"])} for r in rows]
    if not complete:
        steps = await _legacy_steps(db, npc_id, character_id, standing, level,
                                    rows[0]["timestamp"] if rows else None) + steps
    out["steps"] = steps
    return out


# ---- telling the narrator ---------------------------------------------------------------------------------------
MOOD_GUIDE = {
    -2: ("talks with open hostility: curt, cold or threatening, no pleasantries",
         "refuses favours, volunteers nothing, will not follow or help; may walk out, obstruct or act against the player"),
    -1: ("talks short and guarded, with some edge; no warmth or jokes",
         "does only what duty requires, grudgingly; offers no extra help and wants a reason before agreeing"),
    0: ("talks in their ordinary manner",
        "acts on their own goals; helps when it is reasonable"),
    1: ("talks warmly and openly",
        "gives the player the benefit of the doubt and is ready to help"),
    2: ("talks with real affection and trust, in their own style",
        "volunteers help and information, takes the player's side, will take some risk for them"),
}


async def build_mood_block(campaign_id: int, character_id: int, present_names: list[str],
                           shown: dict[str, str] | None = None) -> str:
    """The narrator block giving each present person's current mood towards the player, or ""."""
    from app.db.database import get_db
    lines: list[str] = []
    shown = shown or {}
    async with get_db() as db:
        for name in present_names or []:
            async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE "
                                  "AND is_alive = 1", (campaign_id, name)) as cur:
                row = await cur.fetchone()
            if not row:
                continue
            att = await attitude_for_npc(db, row["id"], character_id)
            level = att["level"] if att["known"] else 0
            talk, act = MOOD_GUIDE[level]
            line = f"- {shown.get(name, name)}: {LEVEL_LABELS[level].upper()}. Dialog: {talk}. Actions: {act}."
            if level:
                hist = await mood_history(db, row["id"], character_id)
                last = (hist["steps"] or [{}])[-1]
                why = last.get("action") and f'the player said or did: "{last["action"][:160]}"'
                why = why or (last.get("reason") or last.get("excerpt") or "")[:200]
                if why:
                    line += f" Why: {why}"
            for real, alias in shown.items():
                line = re.sub(rf"\b{re.escape(real)}\b", lambda _m: alias, line)
            lines.append(line)
    if not lines:
        return ""
    return ("═══ MOODS TOWARD THE PLAYER ═══\n"
            "How each person here feels about the player right now. Their words AND what they choose to do must match it, "
            "in their own voice. Show it; never name the mood.\n" + "\n".join(lines))


async def mark_present_known(db, campaign_id: int, character_id: int, names: list[str]) -> int:
    """Everyone who was in the room for the player's turn heard it, so each now has a mood towards the player (shown as a
    colour, not as grey "no opinion yet"), starting from what their history says (neutral for a first meeting). Someone who
    already has a stored mood is left alone. Does not commit. Returns how many were newly marked."""
    marked = 0
    for name in names or []:
        async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                              (campaign_id, name)) as cur:
            row = await cur.fetchone()
        if not row:
            continue
        async with db.execute("SELECT 1 FROM world_state WHERE campaign_id = ? AND key = ?",
                              (campaign_id, _state_key(row["id"], character_id))) as cur:
            if await cur.fetchone():
                continue
        await set_mood_level(db, row["id"], character_id, delta=0)
        marked += 1
    return marked


#: At or below this score the person is cool towards the player and may speak sharply, on purpose.
SHARP_TONGUE_BELOW = -0.2


def manner_toward_player(score: float, known: bool, hostile_by_nature: bool = False) -> str:
    """One line telling the narrator how this NPC may speak to the player. Anyone who is not already unfriendly (or
    hostile by nature) speaks respectfully: a friendly or neutral person does not make sarcastic, snide or insubordinate
    remarks that would sour things for no reason."""
    if hostile_by_nature or (known and score <= SHARP_TONGUE_BELOW):
        return ("cool, guarded or openly hostile, as their feelings towards the player warrant; sharp or insolent words "
                "are in character, said on purpose.")
    return ("courteous and respectful to the player, whether friend, stranger or subordinate: no sarcasm, snide digs, "
            "insubordination or jabs about past mistakes. Before any line, think how the player will take it.")
