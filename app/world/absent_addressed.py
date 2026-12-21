"""The player speaks to, orders or hands something to someone who is not in the room ("I ask the Emissary for a sandwich" at a
dock the Emissary has never been to).

Without this a person who IS here (the broker) answers for them. When the action addresses a known character who is elsewhere,
and no one present is addressed, the narrator is given an action where nobody answers, plus a note. The suit's AI
(`powers.ai_name`) is always with the player and is never treated as absent. Works for any campaign.
"""
from __future__ import annotations

import json
import re

_ADDRESS_VERBS = (r"(?:ask|tell|order|command|demand|beg|request|question|call(?: out)? to|greet|thank|hug|hail|"
                  r"speak (?:to|with)|talk (?:to|with)|say to|whisper to|shout (?:at|to)|give|hand|show|offer|bow to|salute|kneel to)")
_THROW_VERBS = r"(?:throw|toss|hurl|fire|aim|point|shoot)"
#: Someone can be reached from afar: a call, a radio, a message. Those are never "nobody answers".
_FROM_AFAR = re.compile(r"\b(?:radio|relay|transmit\w*|comm\w*|channel|frequency|signal|phone|call(?:ing)?|ring|page|hail\w*|"
                        r"message|msg|text|video|broadcast|over)\b", re.I)


def _alternation(aliases: list[str]) -> str:
    return "|".join(re.escape(a) for a in sorted({a.lower() for a in aliases if a}, key=len, reverse=True))


def addresses(action: str, aliases: list[str]) -> bool:
    """The action speaks to or acts on this person directly (not merely mentions them)."""
    alts = _alternation(aliases)
    if not alts:
        return False
    a = (action or "").lower()
    name = rf"(?:the\s+)?(?:{alts})\b"
    return bool(
        re.search(rf"(?:^|[.!?\"']\s*){name}\s*[,:]", a)
        or re.search(rf"\b{_ADDRESS_VERBS}\s+{name}", a)
        or re.search(rf"\b{_THROW_VERBS}\b.{{0,40}}?\b(?:at|to)\s+{name}", a)
    )


def absent_addressed(all_npcs: list, npcs_here: list[str], action: str, skip: str = "") -> str:
    """The name of a character the action addresses who is not here (and nobody here is addressed), else ''."""
    from app.agents.narrator import npc_alias_in_text, npc_name_aliases, npcs_named_in_action
    if _FROM_AFAR.search(action or "") or npcs_named_in_action(all_npcs, npcs_here, action):
        return ""                       # someone present is named too: leave it to the normal path
    here = set(npcs_here or [])
    for n in all_npcs:
        name = getattr(n, "name", "")
        if not name or name in here or not getattr(n, "location", "") or name.lower() == (skip or "").strip().lower():
            continue
        if not npc_alias_in_text(name, action, getattr(n, "appearance", "")):
            continue
        if addresses(action, npc_name_aliases(name, getattr(n, "appearance", ""))):
            return name
    return ""


async def suit_ai_name(db, campaign_id: int) -> str:
    try:
        async with db.execute("SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)) as cur:
            row = await cur.fetchone()
        raw = (json.loads((row["settings"] if row else "") or "{}").get("powers") or {})
        return str(raw.get("ai_name") or "")
    except Exception:
        return ""


def nobody_answers(action: str, name: str) -> str:
    """The action the narrator is given: the player speaks, and the one they spoke to is not there."""
    return (f"I say or do this toward {name}, but {name} is not here and no one else answers for them: nothing comes back. "
            f"(I was trying: {action.strip()})")


def absent_note(name: str, here: list[str]) -> str:
    who = ", ".join(here) if here else "no one"
    return (f"═══ THEY ARE NOT HERE ═══\n{name} is not in this place. Do not have anyone answer for {name} or speak as them, and "
            f"do not bring {name} in. The player gets no reply from {name}. Present here: {who}.")
