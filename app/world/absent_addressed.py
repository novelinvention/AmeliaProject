"""The player speaks to, orders or hands something to someone who is not in the room ("I ask the Emissary for a sandwich" at a
dock the Emissary has never been to).

The engine answers itself ("The Emissary is not here.") -- left to the model, a person who IS here answers for them, or the
room is described and the absence never said. That covers a character of the story who is elsewhere, and a name the story
does not know at all. The suit's AI (`powers.ai_name`) is always with the player and is never treated as absent. Works for
any campaign.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

_ADDRESS_VERBS = (r"(?:ask|tell|order|command|demand|beg|request|question|call (?:out )?(?:to|for)|greet|thank|hug|hail|"
                  r"(?:speak|talk|chat) (?:to|with)|chat up|say (?:hello |hi |goodbye )?to|reply to|answer|address|"
                  r"whisper to|shout (?:at|to|for)|wave (?:to|at)|give|hand|show|offer|bow to|salute|kneel to)")
_GREETING = r"(?:hello|hi|hey|greetings|good ?bye|farewell|thank you|thanks|good (?:morning|evening|day|night))"
_THROW_VERBS = r"(?:throw|toss|hurl|fire|aim|point|shoot)"
#: Someone can be reached from afar: a call, a radio, a message. Those are never "nobody answers".
_FROM_AFAR = re.compile(r"\b(?:radio|relay|transmit\w*|comm(?:s|link|unicator)?|channel|frequency|signal|phone|"
                        r"call(?:ing)?(?! (?:out|for)\b)|ring|I page|hail\w*|message|msg|text|video|broadcast)\b|"
                        r"\bover[.!\"']*\s*$", re.I)
#: Words after "talk to" that are nobody in particular.
_NOT_A_NAME = {"I", "God", "Gods", "Everyone", "Everybody", "Someone", "Somebody", "Anyone", "Anybody", "Nobody", "Him",
               "Her", "Them", "Me", "Myself", "Yourself", "Narrator", "Dm", "Gm", "The", "A", "An", "My", "This", "That"}
_UNKNOWN = re.compile(r"(?i:\b(?:(?:speak|talk|chat) (?:to|with)|greet|say (?:hello|hi|goodbye) to)\s+)"
                      r"([A-Z][a-z'\u2019-]+(?:\s+[A-Z][a-z'\u2019-]+)*)")


def _alternation(aliases: list[str]) -> str:
    return "|".join(re.escape(a) for a in sorted({a.lower() for a in aliases if a}, key=len, reverse=True))


def addresses(action: str, aliases: list[str]) -> bool:
    """The action speaks to or acts on this person directly (not merely mentions them)."""
    alts = _alternation(aliases)
    if not alts:
        return False
    a = (action or "").lower()
    name = rf"(?:the\s+)?(?:{alts})\b"
    # "Come with us and ask Oz for a heart": an invitation to whoever is listening, not words to Oz
    a = re.sub(rf"\b((?:come|join)\b[^.!?]*?\band\s+)(?:ask|tell)\s+{name}", r"\1", a)
    return bool(
        re.search(rf"(?:^|[.!?\"']\s*){name}\s*[,:]", a)
        or re.search(rf"\b{_ADDRESS_VERBS}\s+{name}", a)
        or re.search(rf"(?:^|[\"']|\b(?:say|shout|call)\s+)\s*{_GREETING}\b[\s,]*{name}", a)
        or re.search(rf"\b{_THROW_VERBS}\b.{{0,40}}?\b(?:at|to)\s+{name}", a)
    )


def yaml_aliases(template_name: str | None, campaigns_path: str = "campaigns") -> dict[str, list[str]]:
    """Each character's other names (`aliases:` on the NPC in campaign.yaml: "Doc", "XO"). Never raises."""
    if not template_name:
        return {}
    try:
        data = yaml.safe_load((Path(campaigns_path) / template_name / "campaign.yaml").read_text()) or {}
        return {str(n["name"]): [str(a).lower() for a in n["aliases"]] for n in data.get("npcs") or [] if n.get("aliases")}
    except (OSError, yaml.YAMLError, AttributeError, TypeError, KeyError):
        return {}


def absent_addressed(all_npcs: list, npcs_here: list[str], action: str, skip: str = "",
                     aliases: dict[str, list[str]] | None = None) -> str:
    """The name of a character the action addresses who is not here (and nobody here is addressed), else ''."""
    from app.agents.narrator import npc_alias_in_text, npc_name_aliases, npcs_named_in_action
    if _FROM_AFAR.search(action or "") or npcs_named_in_action(all_npcs, npcs_here, action):
        return ""                       # someone present is named too: leave it to the normal path
    here = set(npcs_here or [])
    typed = (action or "").lower()
    # someone called by their whole name first: "The King" is not "The Goblin King"
    for n in sorted(all_npcs, key=lambda x: -len(x.name) if x.name.lower() in typed else 0):
        name = getattr(n, "name", "")
        if not name or name in here or not getattr(n, "location", "") or name.lower() == (skip or "").strip().lower():
            continue
        other = (aliases or {}).get(name, [])
        if other and addresses(action, other):
            return name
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


def unknown_addressed(all_npcs: list, known_here: list[str], action: str) -> str:
    """A capitalised name the player talks to that belongs to nobody in the story and nothing here, else ''.
    `known_here`: every other word that could be meant -- the player's and party's names, the room, its creatures."""
    from app.agents.narrator import npc_name_aliases
    m = _UNKNOWN.search(action or "")
    if not m or _FROM_AFAR.search(action or ""):
        return ""
    name = m.group(1)
    if name.split()[0].title() in _NOT_A_NAME:
        return ""
    known = [str(k) for k in known_here]
    for n in all_npcs:
        known += [getattr(n, "name", ""), getattr(n, "appearance", "")]
        known += npc_name_aliases(getattr(n, "name", ""), getattr(n, "appearance", ""))
    wanted = name.lower()
    return "" if any(re.search(rf"\b{re.escape(wanted)}\b", k.lower()) for k in known if k) else name


def as_typed(action: str, name: str, appearance: str = "") -> str:
    """The words the player used for them, so a name they have not learned is not given away."""
    if not appearance:              # nothing to hide: say their name in full
        return name
    from app.agents.narrator import npc_name_aliases
    bare = re.sub(r"^(?:an?|the)\s+", "", appearance, flags=re.I)      # "an old tinker" is typed "the old tinker"
    for alias in sorted({name, bare, *npc_name_aliases(name, appearance)}, key=len, reverse=True):
        m = re.search(rf"\b(?:the\s+)?{re.escape(alias)}\b", action or "", re.I)
        if m:
            said = m.group(0)
            return said[0].upper() + said[1:]
    return name


def not_here_reply(who: str, present: list[str]) -> str:
    if not present:
        return f"{who} is not here. There is no one here to answer."
    listed = ", ".join(present[:-1]) + (" and " if len(present) > 1 else "") + present[-1]
    return f"{who} is not here. Only {listed} {'is' if len(present) == 1 else 'are'} here."
