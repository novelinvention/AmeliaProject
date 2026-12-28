"""Refuse a typed action that uses something the player's character does not have.

"I pull out a laser cannon and blast the rock" was narrated as if it worked: the model is told what the character carries
and says yes anyway. This is the engine's own check, for any campaign. It is deliberately narrow, because a wrong refusal
is worse than a missed one: it looks only at phrasings that claim possession (producing a thing, or using "my" thing), and
lets the action through if the thing is carried, is one of the character's abilities, is part of anyone's body or kit, or
has been mentioned anywhere in the scene. It applies only when the improvisation slider is at Match the book or
Faithful; above that the narrator decides, and a player may talk their way into things.
"""

from __future__ import annotations

import re

_WHO = r"(?:^|\bI\s+(?:then\s+|quickly\s+|slowly\s+)?|\b(?:and|then)\s+(?:I\s+)?)"
_END = r"(?=\s+(?:and|to|at|on|onto|into|in|from|of|with|out|off|toward|towards|so|then|before|after|while|as)\b|\s*[,.;:!]|\s*$)"
_THING = r"(?P<thing>(?:[A-Za-z][\w'’-]*\s+){0,3}?[A-Za-z][\w'’-]*)" + _END
_CLAIMS = [
    # producing a thing: "I pull out a laser cannon", "I take my sword out"
    re.compile(_WHO + r"(?:pull|take|get|whip|bring)\s+out\s+(?:a|an|my)\s+" + _THING, re.I),
    re.compile(_WHO + r"(?:pull|take|get|whip|bring)\s+(?:a|an|my)\s+" + _THING.replace(_END, r"(?=\s+out\b)"), re.I),
    # using a thing of one's own: "I fire my blaster", "I use my cloaking field"
    re.compile(_WHO + r"(?:draw|unholster|brandish|wield|fire|throw|swing|aim|raise|activate|deploy|use|switch\s+on|turn\s+on)"
               r"\s+my\s+" + _THING, re.I),
    re.compile(_WHO + r"(?:shoot|blast|hit|stab|cut|slash|strike|burn|smash|attack|open|pry)\b[^.!?\"]*?\bwith\s+my\s+"
               + _THING, re.I),
]
#: Words after the thing that are not part of it ("swing my legs over", "aim my shot carefully").
_TRAILING = {"over", "up", "down", "around", "back", "forward", "again", "now", "here", "there", "too", "instead"}
#: Heads that are never "an item you don't have": bodies, things of the mind, and the generic words for one's own kit.
_ALWAYS = set("""
hand hands arm arms leg legs foot feet eye eyes ear ears head mouth nose face voice breath body fist fists finger fingers
shoulder shoulders elbow knee knees teeth tongue back chest senses
charm wits mind brain knowledge training experience skill skills instinct instincts judgment imagination memory strength
speed agility intuition powers power ability abilities authority name rank turn time moment chance look seat step
weapon weapons gun blade tool tools gear kit equipment supplies belongings stuff item items suit helmet visor glove gloves
boot boots belt pocket pockets pack bag backpack clothes coat jacket radio comms light lamp headlamp flashlight map notes watch
frustration anger fear doubt hope concern idea question point case opinion objection shot aim attention effort option
chance advantage discretion permission access credentials
""".split())


#: A general word for a thing, and the carried things it can mean: "my sidearm" is the Captain's Pistol.
_KINDS = {
    "sidearm": {"pistol", "revolver", "handgun"},
    "handgun": {"pistol", "revolver"},
    "firearm": {"pistol", "revolver", "handgun", "rifle", "carbine", "shotgun", "musket"},
    "blade": {"sword", "knife", "dagger", "cutlass"},
}


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _words(text: str) -> set[str]:
    return {_singular(w) for w in re.findall(r"[a-z]+", (text or "").lower())}


def unheld_item(action: str, carried: list[str], known_text: list[str] = ()) -> str | None:
    """The thing the action claims to use and the character does not have, or None.

    carried: names of items and abilities the character has. known_text: anything else the thing could legitimately
    come from (the room, its features, what the narrator has said)."""
    action = (action or "").strip()
    if not action or action.endswith("?") or action.startswith("/") or '"' in action or "“" in action:
        return None
    have = _words(" ".join(carried))
    have_joined = " ".join(carried).lower()
    seen = _words(" ".join(known_text))
    for pattern in _CLAIMS:
        for match in pattern.finditer(action):
            thing = " ".join(match.group("thing").split())
            parts = [_singular(w) for w in re.findall(r"[a-z]+", thing.lower())]
            while parts and (parts[-1] in _TRAILING or (len(parts[-1]) > 4 and parts[-1].endswith("ly"))):
                parts.pop()
            if not parts:
                continue
            head = parts[-1]
            if head in _ALWAYS or head in have or head in seen or _KINDS.get(head, set()) & have:
                continue
            if len(head) >= 4 and head in have_joined:      # "my sword" while carrying a "Longsword"
                continue
            return thing
    return None


def refusal(thing: str, items: list[str]) -> str:
    article = "an" if thing[:1].lower() in "aeiou" else "a"
    carrying = f" You are carrying: {', '.join(items)}." if items else " You are not carrying anything."
    named = thing if thing.lower().endswith("s") else f"{article} {thing}"
    return f"You don't have {named}.{carrying}"
