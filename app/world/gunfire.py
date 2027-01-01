"""A gun fired at nothing, with people around: they are alarmed, and think the worse of whoever fired it.

"I draw my sidearm and fire it at the wall" attacks no one, so neither the attack handling nor the model's mood check is
sure to notice it, and a small narrator model lets the crew shrug it off. This is the engine's own rule, for any campaign.
It is deliberately narrow: the player must carry a gun, say they fire it, and aim at no living thing (a wall, the ceiling,
the air, a warning shot, or nothing at all). Shooting at someone or something is an attack, handled elsewhere.
"""

from __future__ import annotations

import re

from app.core.items import infer_item_properties

_GUN_WORDS = r"(?:gun|pistol|sidearm|handgun|firearm|revolver|rifle|carbine|shotgun|musket|blaster|weapon)"
_AMMO = re.compile(r"rounds|shells|bullet|cell|powder|charge", re.I)
#: Things a shot can hit without hurting anyone.
_SCENERY = (r"wall|ceiling|floor|deck|deckplates?|bulkhead|roof|sky|air|ground|window|viewport|viewscreen|screen|console|"
            r"door|hatch|lamp|lights?|mirror|table|chair|rocks?")
_ADJ = r"(?:[a-z'’-]+\s+){0,2}?"
_AT_NOTHING = (rf"(?:\s+(?:straight\s+)?(?:at|into|in|through|toward|towards)\s+(?:the\s+|a\s+|an\s+)?{_ADJ}(?:{_SCENERY})\b"
               r"|\s+(?:up|upward|upwards|overhead)\b|(?=\s*(?:[.!,;]|$)))")
_SHOT = re.compile(
    r"(?:^|\bI\s+(?:then\s+|suddenly\s+|quickly\s+)?|\b(?:and|then)\s+(?:I\s+)?)"
    r"(?:(?:fire|shoot|discharge)\s+(?:off\s+)?"
    rf"(?:it|(?:my|the)\s+{_ADJ}{_GUN_WORDS}|(?:a|one)\s+(?:shot|round)|(?:a\s+)?warning\s+shot)"
    rf"(?:\s+off)?{_AT_NOTHING}"
    r"|(?:fire|shoot)\s+(?:a\s+)?warning\s+shot\b)", re.I)


def _is_gun(name: str) -> bool:
    if re.search(rf"\b{_GUN_WORDS[:-len('|weapon)')]})\b", name, re.I):
        return True
    return bool(_AMMO.search(str(infer_item_properties(name).get("ammo_type") or "")))


def fired_into_the_room(action: str, carried: list[str]) -> bool:
    """True when the player, carrying a gun, says they fire it at no living thing."""
    text = (action or "").strip()
    if not text or text.endswith("?") or text.startswith("/") or '"' in text or "“" in text:
        return False
    # "it" must mean a gun: either the gun is named, or the sentence is about one
    match = _SHOT.search(text)
    if not match or not any(_is_gun(n) for n in carried or []):
        return False
    said = match.group(0).lower()
    return " it" not in said or bool(re.search(rf"\b{_GUN_WORDS}\b", text, re.I))


async def react(campaign_id: int, character_id: int, session_id: int, actor: str, action: str,
                present: list[str]) -> list[str]:
    """Everyone present thinks one level worse of the shooter. Returns those it applied to."""
    from app.db.database import get_db
    from app.world.attitude import set_mood_level
    moved: list[str] = []
    async with get_db() as db:
        for name in present:
            async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND is_alive = 1",
                                  (campaign_id, name)) as cur:
                row = await cur.fetchone()
            if not row:
                continue
            await set_mood_level(db, row["id"], character_id, delta=-1, cause={
                "source": "witnessed", "action": action, "excerpt": "",
                "reason": f"{actor} fired a gun right beside them for no good reason."})
            await db.execute(
                "INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (row["id"], character_id, session_id, campaign_id,
                 f"{actor} fired a gun right beside them for no good reason.", "negative"))
            moved.append(name)
        await db.commit()
    return moved


def narrator_block(actor: str, present: list[str]) -> str:
    """What the narrator is told on the turn of the shot, at the very end of the prompt."""
    return (f"A GUNSHOT: {actor} has just fired a gun, with people all around. It is shocking and dangerous and it is all "
            f"anyone can think about. First the bang, the ducking and the alarm. Then EACH of these people speaks their own "
            f"line, in this order, none left out: {', '.join(present)}. Every line is about the shot, and is frightened or "
            f"angry. The first shouts at {actor} to explain. One orders {actor} to put the gun away. One checks for damage "
            f"or injuries. No one stays calm, gives advice about their work, or carries on as before.")
