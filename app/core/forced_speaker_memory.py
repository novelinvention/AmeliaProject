"""Remember who said which quote, per campaign, for as long as the server runs.

The first synthesis of a turn gets the narrator's own speaker labels (and the book's player lines) as a `forced`
map. A replay that misses the audio cache (different speed, voice, trailing hint text...) is synthesised again
WITHOUT that map and the splitter has to guess, which once handed the player's line to the NPC named just before
it. Replaying the remembered labels keeps the same attribution every time the same quote is voiced.
"""
from __future__ import annotations

from collections import OrderedDict

_MAX_PER_CAMPAIGN = 400
_memory: dict[int, "OrderedDict[str, str]"] = {}


def remember(campaign_id: int, forced: dict[str, str] | None) -> None:
    if not forced:
        return
    mem = _memory.setdefault(int(campaign_id or 0), OrderedDict())
    for quote, speaker in forced.items():
        mem.pop(quote, None)
        mem[quote] = speaker
    while len(mem) > _MAX_PER_CAMPAIGN:
        mem.popitem(last=False)


def recall(campaign_id: int) -> dict[str, str]:
    return dict(_memory.get(int(campaign_id or 0), {}))
