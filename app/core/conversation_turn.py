"""A short prompt for turns that are only talk (NPC_AND_EVENTS_PLAN.md step 4).

The full narrator prompt is mostly rules about rooms, items, fights and travel. When the player only speaks to someone,
the same model gets this instead: who it is playing, what they remember, the scene and the words said. It answers in the
same script format with the same hidden tags, so every check on a reply still applies. On unless
`narration.conversation_turn` is false.
"""
from __future__ import annotations

import re

#: Saying something AND doing something with consequences stays with the narrator.
_DOING = re.compile(
    r"(^\s*|\bI\s+(then\s+|also\s+)?|\b(and|then)\s+(I\s+)?)"
    r"(draw|attack|hit|punch|kick|shoot|stab|fire|cast|take|grab|steal|pick|drop|give|hand|open|close|unlock|break|"
    r"use|go|walk|move|head|run|climb|leave|enter|follow|search|look|examine|inspect|read|push|pull|hide|sneak|rest|"
    r"sleep|buy|sell|pay|equip|wear|drink|eat|arrest|cuff|tie)\b", re.I)

#: The hidden tags a conversation can need.
TOOLS_KEPT = {"give_item", "take_item", "npc_attitude", "move_npc", "npc_follows", "npc_stays", "create_item", "move_item"}


def is_plain_talk(action: str) -> bool:
    text = (action or "").strip()
    return bool(text) and not text.startswith("/") and not _DOING.search(text)


def build_messages(*, campaign_name: str, tone: str, player: str, location: str, present: list[str], npc_context: str,
                   player_action: str, history: list, carrying: list[str] | None, objective: str, who_answers: str,
                   world_events: list[str], script_format: str, game_tags: str, rules: list[str] | None,
                   young: bool, support: str) -> list[dict]:
    system = (
        f"You play the people in \"{campaign_name}\" ({tone}) as they talk with {player}, the player's character. "
        f"Answer as them: each in their own voice, from what they know, want and remember. A person only knows what "
        f"their own notes say. Reply to what was actually said, briefly (one to four sentences each), with at most a "
        f"short action. Invent no objects, places or events. Never speak, act or decide for {player}.")
    if young:
        system += (" The players are school-aged children: clear short sentences, plain words, and be kind and fair; "
                   "answer how the player seems to feel too.")
    if rules:
        system += "\nCampaign rules:\n" + "\n".join(f"- {r}" for r in rules)
    system += game_tags
    parts = [f"Where: {location}. Here with {player}: {', '.join(present)}."]
    if carrying is not None:
        parts.append(f"{player} is carrying: {', '.join(carrying[:25]) or 'nothing'}.")
    parts.append(npc_context)
    if world_events:
        parts.append("Just happened:\n" + "\n".join(world_events))
    if objective:
        parts.append(f"The story's next step (steer towards it only if it fits): {objective}")
    if support:
        parts.append(support)
    if who_answers:
        parts.append(who_answers)
    parts.append(f"{player} says: {player_action.strip()}")
    parts.append(script_format)
    return [{"role": "system", "content": system}, *history[-4:],
            {"role": "user", "content": "\n\n".join(p for p in parts if p)}]
