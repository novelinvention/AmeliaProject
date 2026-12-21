"""The story draft: a flat list of items, each marked as the user's or the model's suggestion.

Code, not the model, decides what counts as the user's and what may be changed.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

#: One of each. The order is the order they are shown in.
SINGLE = ("title", "premise", "protagonist", "protagonist_goal", "antagonist", "antagonist_motive", "stakes",
          "setting", "tone", "length", "balance", "fights", "content_limits", "learning_theme")
#: Any number, ids are "section:slug".
LISTS = ("character", "place", "act", "ending", "detail")
OPTIONAL = ("learning_theme",)
#: The story cannot be built without these, so they can be changed but never removed for good.
REQUIRED = tuple(s for s in SINGLE if s not in OPTIONAL)
#: Fewest entries a list needs before the draft can be built from.
MINIMUM = {"character": 4, "place": 3, "act": 1, "ending": 3}
#: Items the user is asked to confirm or replace, most consequential first.
CORE = ("protagonist", "protagonist_goal", "antagonist", "antagonist_motive", "stakes", "tone", "length",
        "balance", "content_limits")

YOURS, SUGGESTED = "yours", "suggested"


def normalize(text: Any) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).split())


def slug(text: Any) -> str:
    return normalize(text).replace(" ", "_")[:40]


def clean_id(raw: Any, name: Any = "") -> str | None:
    """A valid item id, or None. Accepts "character:Old Tom" and returns "character:old_tom"."""
    section, _, rest = str(raw or "").strip().partition(":")
    section = section.strip().lower()
    if section in SINGLE:
        return section
    if section in LISTS:
        key = slug(rest) or slug(name)
        return f"{section}:{key}" if key else None
    return None


def was_said(said: Any, corpus: str) -> bool:
    """True when `said` is really a run of the user's own words -- the model's claim is not enough."""
    needle = normalize(said)
    return len(needle) >= 4 and f" {needle} " in f" {normalize(corpus)} "


def mostly_from(text: str, words: str) -> bool:
    """True when most of an item's longer words are the user's. Otherwise the model added to what they said."""
    mine = [t for t in normalize(text).split() if len(t) > 3]
    theirs = set(normalize(words).split())
    return not mine or sum(t in theirs for t in mine) / len(mine) >= 0.6


@dataclass
class Draft:
    items: dict[str, dict] = field(default_factory=dict)   #: id -> {name, text, source, locked, settled}
    removed: list[str] = field(default_factory=list)       #: ids the user threw out
    user_text: list[str] = field(default_factory=list)     #: everything the user has written, verbatim
    asked: list[str] = field(default_factory=list)         #: questions already put to the user

    def to_dict(self) -> dict:
        return copy.deepcopy({"items": self.items, "removed": self.removed, "user_text": self.user_text,
                              "asked": self.asked})

    @classmethod
    def from_dict(cls, data: dict) -> "Draft":
        data = copy.deepcopy(data or {})
        return cls(data.get("items") or {}, data.get("removed") or [], data.get("user_text") or [],
                   data.get("asked") or [])

    def ordered(self) -> list[tuple[str, dict]]:
        order = {s: i for i, s in enumerate(SINGLE + LISTS)}
        return sorted(self.items.items(), key=lambda kv: order[kv[0].partition(":")[0]])

    def put(self, item_id: str, name: str, text: str, source: str, expanded: bool = False) -> None:
        old = self.items.get(item_id, {})
        if item_id in SINGLE and item_id not in ("protagonist", "antagonist"):
            name = ""           # only people have names; a model likes to repeat the title here
        self.items[item_id] = {
            "name": name or old.get("name", ""),
            "text": text,
            "source": YOURS if YOURS in (source, old.get("source")) else SUGGESTED,
            "locked": bool(old.get("locked")),
            "settled": source == YOURS or bool(old.get("settled")),
            "expanded": expanded,      #: theirs, but the model added to their words
        }
        if item_id in self.removed:
            self.removed.remove(item_id)

    def remove(self, item_id: str) -> None:
        if self.items.pop(item_id, None) is not None and item_id not in self.removed:
            self.removed.append(item_id)

    def protected(self, item_id: str) -> bool:
        item = self.items.get(item_id)
        return bool(item) and (item["locked"] or item["source"] == YOURS)

    def missing(self) -> list[str]:
        """What still has to be filled before the story can be built."""
        out = [s for s in REQUIRED if not self.items.get(s, {}).get("text")]
        for section, least in MINIMUM.items():
            have = sum(1 for i in self.items if i.startswith(section + ":"))
            if have < least:
                out.append(f"{least - have} more {section} item(s)")
        acts = {int(n) for i in self.items if (n := i.partition("act:")[2]).isdigit()}
        out.extend(f"act {n}" for n in range(1, max(acts, default=0)) if n not in acts)
        return out

    def unsettled_core(self) -> list[str]:
        return [s for s in CORE if s in self.items and not self.items[s]["settled"]]


def apply_ops(draft: Draft, ops: Any, request: str = "", answered: tuple[str, ...] = ()) -> tuple[list[str], list[dict]]:
    """Apply the model's changes. Returns (changed ids, held ops).

    A change to an item that is the user's or locked is never applied here: it is returned as held, for the user
    to allow or refuse. An item counts as the user's only if `said` quotes `request`, or it answers a question
    the user answered in words.
    """
    changed: list[str] = []
    held: list[dict] = []
    for op in ops if isinstance(ops, list) else []:
        if not isinstance(op, dict):
            continue
        name = str(op.get("name") or "").strip()
        item_id = clean_id(op.get("id"), name)
        if not item_id:
            continue
        kind = str(op.get("op") or "set").lower()
        text = str(op.get("text") or "").strip()
        theirs = item_id in answered or was_said(op.get("said"), request)
        if kind == "remove":
            if item_id not in draft.items or item_id in REQUIRED:
                continue
            if draft.protected(item_id):
                held.append({"op": "remove", "id": item_id})
                continue
            draft.remove(item_id)
        else:
            if not text or (item_id in draft.removed and not theirs and item_id not in REQUIRED):
                continue
            old = draft.items.get(item_id)
            if old and normalize(old["text"]) == normalize(text) and (not name or name == old["name"]):
                continue
            if draft.protected(item_id):
                held.append({"op": "set", "id": item_id, "name": name, "text": text})
                continue
            expanded = theirs and item_id not in answered and not mostly_from(text, request)
            draft.put(item_id, name, text, YOURS if theirs else SUGGESTED, expanded)
        changed.append(item_id)
    return changed, held


def apply_held(draft: Draft, op: dict) -> None:
    """The user allowed this change to one of their own items; it stays theirs."""
    if op["op"] == "remove":
        draft.remove(op["id"])
    else:
        draft.put(op["id"], op.get("name", ""), op["text"], YOURS)
