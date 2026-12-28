"""Things a room says no to, before the model can play along with them.

A location's `refusals` (or the campaign's top-level `refusals`, which apply everywhere):

    refusals:
    - match: "^i\\b.*\\bswim"       # regular expression, tried on the player's words, ignoring case
      say: The river is too wide to swim.
      unless_item: Raft            # optional: no refusal while the character carries this
"""
from __future__ import annotations

import re


def refusal_for(refusals: list | None, action: str, items_held: list[str]) -> str:
    held = {str(i).strip().lower() for i in items_held}
    said = (action or "").strip()
    for r in refusals or []:
        if not isinstance(r, dict) or not r.get("match") or not r.get("say"):
            continue
        if str(r.get("unless_item") or "").strip().lower() in held - {""}:
            continue
        try:
            if re.search(str(r["match"]), said, re.IGNORECASE):
                return str(r["say"]).strip()
        except re.error:
            continue
    return ""
