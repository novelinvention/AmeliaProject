"""What "playable" and "worth playing" mean, as checks on the model's plan. Pure functions; each returns the
reasons a plan is not good enough, in words the model can act on."""
from __future__ import annotations

import re
from typing import Any

from . import draft as d

KINDS = ("fight", "talk", "investigate", "journey")


def find(name: Any, names: list[str]) -> str:
    """The listed name the model meant, or "". Tolerates a first name or different case."""
    want = d.normalize(name)
    if not want:
        return ""
    exact = [n for n in names if d.normalize(n) == want]
    if exact:
        return exact[0]
    close = [n for n in names if f" {want} " in f" {d.normalize(n)} "]
    return close[0] if len(close) == 1 else ""


def cast_problems(people: list[dict]) -> list[str]:
    out = []
    names = [d.normalize(p.get("name")) for p in people]
    if not 4 <= len(people) <= 14:
        out.append("list 6 to 9 people")
    if len(set(names)) != len(names) or not all(names):
        out.append("every person needs a different name")
    for role in ("protagonist", "antagonist"):
        if sum(p.get("role") == role for p in people) != 1:
            out.append(f"exactly one person has the role {role}")
    return out


def places_problems(places: list[dict]) -> list[str]:
    names = [d.normalize(p.get("name")) for p in places]
    out = []
    if len(places) < 6:
        out.append("list 8 to 10 places")
    if len(set(names)) != len(names) or not all(names):
        out.append("every place needs a different name")
    if not all(str(p.get("description") or "").strip() for p in places):
        out.append("every place needs a description")
    return out


def plot_problems(plot: dict, people: list[dict], places: list[dict], creatures: list[str]) -> list[str]:
    """Reasons the plot would not play. Tidies names in place as it goes."""
    beats = [b for b in plot.get("beats") or [] if isinstance(b, dict)]
    plot["beats"] = beats
    if not 4 <= len(beats) <= 12:
        return ["write 6 to 9 beats"]
    cast = [p["name"] for p in people]
    hero = next(p["name"] for p in people if p.get("role") == "protagonist")
    rooms = [p["name"] for p in places]
    out: list[str] = []
    used: list[str] = []
    talks: set[tuple[str, str]] = set()
    previous = ""
    finds: set[str] = set()
    for n, b in enumerate(beats, 1):
        kind = str(b.get("kind") or "").lower()
        b["kind"] = kind
        b["place"] = find(b.get("place"), rooms) or str(b.get("place") or "")
        b["people"] = [hit for x in b.get("people") or [] if (hit := find(x, cast))]
        here = f"beat {n}"
        if kind not in KINDS:
            out.append(f"{here}: kind must be one of {', '.join(KINDS)}")
        if kind == previous:
            out.append(f"{here}: {kind} twice in a row")
        previous = kind
        if not str(b.get("objective") or "").strip():
            out.append(f"{here}: needs an objective")
        if len([w for w in b.get("ways") or [] if str(w).strip()]) < 2:
            out.append(f"{here}: needs two ways through")
        if b["place"] not in rooms:
            out.append(f"{here}: \"{b['place']}\" is not one of the places")
        elif kind == "fight" and b["place"] in used:
            out.append(f"{here}: a fight needs a place no earlier beat used")
        elif kind in ("investigate", "journey") and used and b["place"] == used[-1]:
            out.append(f"{here}: {kind} must be somewhere else than the beat before")
        used.append(b["place"])
        if kind == "talk":
            b["talk_to"] = find(b.get("talk_to"), cast)
            words = str(b.get("topic") or "").split()
            b["topic"] = max(words, key=len).strip(".,'\"").lower() if words else ""
            if not b["talk_to"] or b["talk_to"] == hero or not b["topic"]:
                out.append(f"{here}: talk needs talk_to (not {hero}) and a topic")
            if (b["talk_to"], b["topic"]) in talks:
                out.append(f"{here}: asks the same person about the same topic as an earlier beat")
            talks.add((b["talk_to"], b["topic"]))
        if kind in ("investigate", "journey"):
            b["find"] = " ".join(str(b.get("find") or "").split()).strip(".")
            if not 1 <= len(b["find"].split()) <= 6:
                out.append(f"{here}: {kind} needs \"find\", a short name for the thing the player must get there")
            elif d.normalize(b["find"]) in finds:
                out.append(f"{here}: two beats find the same thing")
            finds.add(d.normalize(b["find"]))
        if kind == "fight":
            foe = find(b.get("foe"), cast)
            b["foe"] = "" if foe == hero else foe
            b["creature"] = d.slug(b.get("creature"))
            if not b["foe"] and b["creature"] not in creatures:
                out.append(f"{here}: a fight needs a foe from the cast or a creature from the list")
    beaten: set[str] = set()
    for n, b in enumerate(beats, 1):
        if b["kind"] == "talk" and b.get("talk_to") in beaten:
            out.append(f"beat {n}: {b['talk_to']} was fought earlier and may be dead; talk to someone else")
        if b["kind"] == "fight" and b.get("foe"):
            beaten.add(b["foe"])
    if beats[0]["kind"] != "talk":
        out.append("beat 1 must be a talk that forces a hard choice")
    seen = [x for b in beats for x in set(b["people"]) | {b.get("talk_to"), b.get("foe")}]
    for p in people:
        if p.get("role") in ("antagonist", "ally") and seen.count(p["name"]) < 2:
            out.append(f"{p['name']} must appear in at least two beats")
    truths = plot.get("revelations") or []
    if not truths:
        out.append("give at least one essential truth with three clues")
    for r in truths:
        clues = [c for c in (r.get("clues") or []) if isinstance(c, dict) and find(c.get("place"), rooms)]
        if len({d.normalize(c.get("clue")) for c in clues}) < 3:
            out.append(f"\"{r.get('truth')}\" needs three separate clues, each in a listed place")
    return out


NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4}


def fights_wanted(items: dict) -> int:
    """How many fights against enemies the player's Fights setting calls for. The first act holds four at most."""
    text = str((items.get("fights") or {}).get("text") or "").lower()
    if not text or re.search(r"\bno (fights?|fighting|combat)\b|^none\b", text):
        return 0
    count = re.search(r"\b(\d+|one|two|three|four)\s+(?:\w+\s+)?(?:fights?|battles?|combats?)\b", text)
    if count:
        return min(NUMBERS.get(count[1]) or int(count[1]), 4)
    if re.search(r"\b(frequent|many|several|lots|plenty|constant|numerous|regular|often|heavy)", text):
        return 3
    return 2 if re.search(r"\b(some|few|couple)\b", text) else 1


def fight_problems(plot: dict, wanted: int) -> list[str]:
    fights = [b for b in plot.get("beats") or [] if isinstance(b, dict) and b.get("kind") == "fight"]
    found = sum(1 for b in fights if not b.get("foe"))
    if found >= wanted:
        return []
    return [f"the player asked for fights: at least {wanted} fight beats against enemies (\"creature\" and "
            f"\"enemy\", with \"foe\" empty), not {found}"]


def critic_problems(data: Any) -> list[str]:
    scores = data.get("scores") if isinstance(data, dict) else None
    low = [k for k, v in (scores or {}).items() if isinstance(v, (int, float)) and v < 3]
    if not low:
        return []
    return [str(p) for p in data.get("problems") or []] or [f"weak: {', '.join(low)}"]
