"""What the people in a room remember about the player's character.

When the captain does something unexpected -- starts an argument, throws a punch, kills a crew member --
everyone physically in the room sees it. Each of them keeps that memory (a row in npc_encounters, which already
follows an NPC from scene to scene) and the narrator is told, every turn they are present, what they
witnessed and that they must react the way their own personality would. People who were not in the room
know nothing about it.

Detection is deliberately plain (verbs in what the player did, plus whether the narration says someone died)
so it is predictable; the narrator's prompt does the in-character reacting.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from app.db.database import get_db

logger = logging.getLogger(__name__)

MARK = "[WITNESSED"
HEARD = "[HEARD"
CONFIRMED = "[CONFIRMED"      # a rumour the person has since seen with their own eyes

# A fight the story forced on the player (an ambush, a scripted encounter) is not the player's doing: the people who
# watch it must not hold it against them. The enemies are remembered for a while, because the narration and the
# mood check come after the fight, not during it.
STORY_FIGHT_WINDOW = 30 * 60


def _story_fight_key(character_id: int) -> str:
    return f"story_fight_{int(character_id)}"


async def mark_story_fight(campaign_id: int, character_id: int, enemies: list[str]) -> None:
    from app.db.repositories.world import WorldStateRepository
    async with get_db() as db:
        await WorldStateRepository(db).set(campaign_id, _story_fight_key(character_id),
                                           json.dumps({"enemies": list(enemies), "at": time.time()}))


async def clear_story_fight(campaign_id: int, character_id: int) -> None:
    """The player started a fight of their own: the earlier forced one no longer excuses anything."""
    from app.db.repositories.world import WorldStateRepository
    async with get_db() as db:
        repo = WorldStateRepository(db)
        if await repo.get(campaign_id, _story_fight_key(character_id)):
            await repo.set(campaign_id, _story_fight_key(character_id), "")


async def story_fight_enemies(campaign_id: int, character_id: int) -> list[str]:
    """Who the player was forced to fight, while that still excuses it; [] otherwise."""
    from app.db.repositories.world import WorldStateRepository
    try:
        async with get_db() as db:
            raw = await WorldStateRepository(db).get(campaign_id, _story_fight_key(character_id))
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return []
    if not data or time.time() - float(data.get("at") or 0) > STORY_FIGHT_WINDOW:
        return []
    return [str(n) for n in data.get("enemies") or []]


def forced_fight_note(actor: str, enemies: list[str]) -> str:
    return (f"{actor} was forced into a fight with {', '.join(enemies)} by the story. The fight was not {actor}'s "
            f"doing: nobody else in the scene holds it against {actor}, resents it, fears {actor} for it or turns "
            f"cold because of it, and nobody blames {actor} for defending themselves. Bystanders may be frightened, "
            f"relieved or grateful, but their feelings about {actor} are what they were before the fight.")


def _names_in(text: str, names: list[str]) -> list[str]:
    """Which of `names` the text mentions: the full name, a first/last name word (4+ letters), or a clipped
    nickname of one ("Dom" for Dominic)."""
    found = []
    words = set(re.findall(r"[a-z']+", text.lower()))
    low = text.lower()
    for n in names:
        parts = [p.lower() for p in re.split(r"\s+", n) if p]
        hit = n.lower() in low
        for p in parts:
            if hit:
                break
            if len(p) >= 3 and p in words:
                hit = True
            elif any(len(w) >= 3 and len(w) < len(p) and p.startswith(w) for w in words) and parts.index(p) == 0:
                hit = True
        if hit:
            found.append(n)
    return found


def _describe(kind: str, actor: str, targets: list[str], action: str) -> str:
    who = " and ".join(targets) if targets else "someone"
    said = re.sub(r"\s+", " ", action or "").strip()[:140]
    if kind == "kill":
        return f"{MARK} kill] {actor} killed {who} in front of you. (What {actor} did: \"{said}\")"
    if kind == "fight":
        return f"{MARK} fight] {actor} turned violent against {who} in front of you. (What {actor} did: \"{said}\")"
    return f"{MARK} argument] {actor} got into a bitter argument with {who} in front of you. (What {actor} said or did: \"{said}\")"


async def record_witnessed_event(
    campaign_id: int, character_id: int, session_id: int, actor_name: str, kind: str,
    targets: list[str], witness_names: list[str], action: str = "", narration: str = "",
) -> int:
    """One npc_encounters row per witness (the targets included -- they remember it too). Returns rows written."""
    if not witness_names:
        return 0
    sentiment = "hostile" if kind in ("kill", "fight") else "negative"
    desc = _describe(kind, actor_name, targets, action)
    n = 0
    async with get_db() as db:
        for name in witness_names:
            async with db.execute(
                "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE", (campaign_id, name)
            ) as cur:
                row = await cur.fetchone()
            if not row:
                continue
            # Mood level (set BEFORE this event's row is written, so the row is not counted twice): whoever was attacked
            # goes straight to hostile; everyone else who saw it drops one level.
            from app.world.attitude import excerpt_about, set_mood_level
            hit = any(name.lower() == t.lower() for t in targets)
            if kind in ("kill", "fight"):
                reason = f"{actor_name} attacked them." if hit else f"They saw {actor_name} turn violent."
            else:
                reason = f"{actor_name} quarrelled bitterly with them."
            cause = {"source": "attack" if hit and kind in ("kill", "fight") else "witnessed", "action": action,
                     "excerpt": excerpt_about(narration, name), "reason": reason}
            if kind in ("kill", "fight"):
                if hit:
                    await set_mood_level(db, row["id"], character_id, level=-2, cause=cause)
                else:
                    await set_mood_level(db, row["id"], character_id, delta=-1, cause=cause)
            elif hit:
                await set_mood_level(db, row["id"], character_id, delta=-1, cause=cause)
            await db.execute(
                """INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (row["id"], character_id, session_id, campaign_id, desc, sentiment),
            )
            # a rumour of the same kind that this person had only heard is now something they have SEEN
            async with db.execute(
                "SELECT id, description FROM npc_encounters WHERE npc_id = ? AND character_id = ? AND description LIKE ?",
                (row["id"], character_id, HEARD + " " + kind + "]%"),
            ) as hc:
                for h in await hc.fetchall():
                    await db.execute(
                        "UPDATE npc_encounters SET description = ?, sentiment = ? WHERE id = ?",
                        (h["description"].replace(HEARD, CONFIRMED, 1) + f" Since then you have seen {actor_name} do it yourself, so now you know it is true.",
                         sentiment, h["id"]))
            n += 1
        await db.commit()
    return n


def _core(description: str) -> str:
    """'Gil Dawson killed Dominic Nevazel' -- the event itself, without the marker or the aside."""
    return re.sub(r"^\[(?:WITNESSED|HEARD|CONFIRMED) \w+\]\s*", "", description).split(" in front of you")[0].split(", so ")[0].split(" (What")[0].strip()


async def spread_hearsay(campaign_id: int, character_id: int, session_id: int, present_names: list[str]) -> int:
    """Word of mouth, one hop only: a person who SAW something tells the others in the room, who did not.
    Those listeners get a second-hand memory -- no proof -- that the narrator is told to treat as rumour."""
    if len(present_names) < 2:
        return 0
    written = 0
    async with get_db() as db:
        witnessed: dict[str, list[tuple[str, str]]] = {}      # name -> [(kind, core)]
        for name in present_names:
            async with db.execute(
                """SELECT e.description FROM npc_encounters e JOIN npcs n ON n.id = e.npc_id
                   WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE
                     AND e.description LIKE ?""",
                (campaign_id, character_id, name, MARK + "%"),
            ) as cur:
                rows = await cur.fetchall()
            for r in rows:
                kind = re.match(r"^\[WITNESSED (\w+)\]", r["description"]).group(1)
                witnessed.setdefault(name, []).append((kind, _core(r["description"])))
        if not witnessed:
            return 0
        for listener in present_names:
            async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                                  (campaign_id, listener)) as cur:
                lrow = await cur.fetchone()
            if not lrow:
                continue
            async with db.execute(
                "SELECT description FROM npc_encounters WHERE npc_id = ? AND character_id = ? "
                "AND (description LIKE ? OR description LIKE ? OR description LIKE ?)",
                (lrow["id"], character_id, MARK + "%", HEARD + "%", CONFIRMED + "%"),
            ) as cur:
                known = {_core(r["description"]) for r in await cur.fetchall()}
            for teller, events in witnessed.items():
                if teller.lower() == listener.lower():
                    continue
                for kind, core in events:
                    if core in known:
                        continue
                    known.add(core)
                    await db.execute(
                        """INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment)
                           VALUES (?, ?, ?, ?, ?, 'negative')""",
                        (lrow["id"], character_id, session_id, campaign_id,
                         f"{HEARD} {kind}] {core}, so {teller} told you. You did not see it yourself and have no proof of it."))
                    written += 1
        await db.commit()
    return written


async def build_witness_block(campaign_id: int, character_id: int, present_names: list[str],
                              actor_name: str = "the captain") -> str:
    """The narrator-prompt section listing what each person here remembers, or "" when nobody remembers anything."""
    if not present_names:
        return ""
    lines: list[str] = []
    async with get_db() as db:
        for name in present_names:
            async with db.execute(
                """SELECT n.name, n.personality, e.description FROM npc_encounters e
                   JOIN npcs n ON n.id = e.npc_id
                   WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE
                     AND e.description LIKE ? ORDER BY e.id DESC LIMIT 4""",
                (campaign_id, character_id, name, MARK + "%"),
            ) as cur:
                rows = await cur.fetchall()
            if not rows:
                continue
            pers = ""
            try:
                p = json.loads(rows[0]["personality"] or "null")
                pers = p if isinstance(p, str) else (", ".join(f"{k}: {v}" for k, v in p.items()) if isinstance(p, dict) else "")
            except (TypeError, ValueError):
                pers = rows[0]["personality"] or ""
            mem = "; ".join(re.sub(r"^\[WITNESSED \w+\]\s*", "", r["description"]).split(" (What")[0] for r in rows)
            async with db.execute(
                """SELECT e.description FROM npc_encounters e JOIN npcs n ON n.id = e.npc_id
                   WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE AND e.description LIKE ?
                   ORDER BY e.id DESC LIMIT 3""",
                (campaign_id, character_id, name, CONFIRMED + "%"),
            ) as cc:
                confirmed = [_core(c["description"]) for c in await cc.fetchall()]
            if confirmed:
                mem += ("; and what they had only been told before (" + "; ".join(confirmed) +
                        ") is now CONFIRMED: they have seen for themselves that it is true, and doubt it no more")
            lines.append(f"- {rows[0]['name']}" + (f" (their nature: {pers[:140]})" if pers else "") + f": remembers that {mem}")
    heard: list[str] = []
    async with get_db() as db:
        for name in present_names:
            async with db.execute(
                """SELECT n.name, n.personality, e.description FROM npc_encounters e JOIN npcs n ON n.id = e.npc_id
                   WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE
                     AND e.description LIKE ? ORDER BY e.id DESC LIMIT 4""",
                (campaign_id, character_id, name, HEARD + "%"),
            ) as cur:
                hrows = await cur.fetchall()
            if hrows:
                mem = "; ".join(re.sub(r"^\[HEARD \w+\]\s*", "", r["description"]) for r in hrows)
                pers = hrows[0]["personality"] or ""
                try:
                    pj = json.loads(pers or "null")
                    pers = pj if isinstance(pj, str) else (", ".join(f"{k}: {v}" for k, v in pj.items()) if isinstance(pj, dict) else "")
                except (TypeError, ValueError):
                    pass
                async with db.execute(
                    """SELECT 1 FROM npc_encounters e JOIN npcs n ON n.id = e.npc_id
                       WHERE e.campaign_id = ? AND e.character_id = ? AND n.name = ? COLLATE NOCASE
                         AND (e.description LIKE ? OR e.description LIKE ?) LIMIT 1""",
                    (campaign_id, character_id, name, MARK + " kill]%", MARK + " fight]%"),
                ) as vc:
                    saw_violence = (await vc.fetchone()) is not None
                extra = (" (they have since seen the captain turn violent themselves, so this rumour is much easier to "
                         "believe -- though they did not see that act, and it is still not proof)") if saw_violence and "kill" in hrows[0]["description"][:12] else ""
                heard.append(f"- {hrows[0]['name']}" + (f" (their nature: {pers[:140]})" if pers else "") + f": has only heard that {mem}{extra}")
    out = []
    forced = await story_fight_enemies(campaign_id, character_id)
    if forced and any(n.lower() not in {f.lower() for f in forced} for n in present_names):
        out.append("═══ A FIGHT THE STORY FORCED ON THE PLAYER ═══\n" + forced_fight_note(actor_name, forced))
    if lines:
        out.append(
            "═══ WHAT PEOPLE HERE REMEMBER ═══\n"
            f"These people saw what {actor_name} did and have not forgotten it -- not in this scene, not in later ones. "
            "Each reacts as THEIR OWN personality, loyalties and fears would (anger, fear, grief, a duty to report it, "
            "refusing an order, keeping their distance, standing up for the captain, going quiet), differently from one "
            "another, and only in ways that are possible for them right now. Never write them as if it had not happened. "
            "People who were not in the room at the time do not know about it unless someone tells them.\n"
            + "\n".join(lines))
    if heard:
        out.append(
            "═══ WHAT PEOPLE HERE HAVE ONLY HEARD (RUMOUR, NOT PROOF) ═══\n"
            "These people were not there. They have only been told, second-hand. Rumour can make them uneasy, wary, "
            "curious or cold toward the captain, and they may ask about it, but they KNOW they have no proof until they see "
            "it themselves, so they do not treat it as fact and do not act on it like a witness would. In particular, "
            "rumour alone never turns a crew against its captain: a mutiny, a violent move against the captain or a "
            "refusal of every order would need far more than hearsay, and each person's own loyalty and trust in the "
            "captain weigh against it. The captain can answer, deny or explain, and their reply can calm or inflame the doubt.\n"
            + "\n".join(heard))
    return "\n\n".join(out)
