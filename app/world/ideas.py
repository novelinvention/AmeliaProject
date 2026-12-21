"""Ideas: clever solutions that beat an obstacle without a roll (POWERS_SYSTEM_PLAN.md 3.6).

A barrier lists the physics or logic behind a clever way past it:

    entry_barrier:
      name: the gap
      no_force: true
      ideas:
        - id: momentum_throw
          any_of: [throw, toss, hurl, recoil, momentum]      # one of these ...
          also_any_of: [cell, tank, wrench, spare, mass]      # ... and (optional) one of these
          insight: "Newton did the work."                      # the narrator's reason it works
          opened_prose: "You are across."

The engine only matches words. It never tells the player the idea: the barrier's own prose gives the facts, and the
player has to see it. Matching is deterministic; a plan that matches no idea falls through to the ordinary rules.
"""
from __future__ import annotations

import re
from typing import Any


def _word_re(phrase: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase.strip().lower()) + r"[a-z]{0,3}(?![a-z0-9])")


def _hit(words: list, text: str) -> bool:
    return any(str(w).strip() and _word_re(str(w)).search(text) for w in words or [])


def match_idea(ideas: list | None, action: str) -> dict | None:
    """The first idea whose any_of (and also_any_of, if given) both appear in the action. Words in a fully quoted
    line the player is only speaking aloud do not count."""
    text = (action or "").strip().lower()
    if not text or (text.startswith(('"', "\u201c")) and text.endswith(('"', "\u201d"))):
        return None
    for idea in ideas or []:
        if not isinstance(idea, dict) or not _hit(idea.get("any_of"), text):
            continue
        if idea.get("also_any_of") and not _hit(idea["also_any_of"], text):
            continue
        return idea
    return None


def validate_ideas(ideas: Any, where: str) -> list[str]:
    """Problems with an `ideas:` list, for --check-campaign."""
    if ideas in (None, []):
        return []
    if not isinstance(ideas, list):
        return [f"{where}: ideas must be a list"]
    out, seen = [], set()
    for i, idea in enumerate(ideas):
        if not isinstance(idea, dict):
            out.append(f"{where}: idea #{i + 1} is not a mapping")
            continue
        iid = str(idea.get("id") or "")
        if not iid:
            out.append(f"{where}: idea #{i + 1} has no id")
        elif iid in seen:
            out.append(f"{where}: duplicate idea id '{iid}'")
        seen.add(iid)
        if not idea.get("any_of"):
            out.append(f"{where}: idea '{iid}' has no any_of words")
        if not idea.get("insight"):
            out.append(f"{where}: idea '{iid}' has no insight (the reason it works)")
    return out
