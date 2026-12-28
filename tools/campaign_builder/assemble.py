"""Turn the finished plan into a campaign.yaml dict. The model wrote the words; every id, connection, quest order,
trigger and stat block is made here."""
from __future__ import annotations

import re
from typing import Any

from app.core.encounter_budget import classify_encounter

from . import draft as d
from .rules import find

#: The size fights are built for: one new character.
PARTY = [1]
SKILLS = {"Athletics": "str", "Acrobatics": "dex", "Stealth": "dex", "Sleight of Hand": "dex", "Arcana": "int",
          "History": "int", "Investigation": "int", "Nature": "int", "Religion": "int", "Insight": "wis",
          "Medicine": "wis", "Perception": "wis", "Survival": "wis", "Animal Handling": "wis", "Persuasion": "cha",
          "Deception": "cha", "Intimidation": "cha", "Performance": "cha"}
STANDINGS = ("family", "partner", "friend", "mentor", "protege", "ally", "colleague", "superior", "subordinate",
             "rival", "enemy", "acquaintance", "stranger")


def _cr(value: Any) -> float:
    top, _, bottom = str(value).partition("/")
    return int(top) / int(bottom or 1)


def easy_creatures(bestiary: dict) -> list[str]:
    """Creatures a single new character can face."""
    return [k for k, v in bestiary.items() if _cr(v.get("cr", 99)) <= 0.5]


def fight_size(ref: str, count: int, bestiary: dict, finale: bool) -> tuple[str, int]:
    """The asked-for fight, cut down until it is survivable. Only the finale may be "deadly" on paper."""
    count = max(1, min(int(count or 1), 2))
    worst = ("trivial", "easy", "medium", "hard") + (("deadly",) if finale else ())
    while classify_encounter([str(bestiary[ref]["cr"])] * count, PARTY)["difficulty"] not in worst:
        if count > 1:
            count -= 1
        else:
            weaker = sorted((k for k, v in bestiary.items() if _cr(v["cr"]) < _cr(bestiary[ref]["cr"])),
                            key=lambda k: -_cr(bestiary[k]["cr"]))
            if not weaker:
                break
            alike = [k for k in weaker if bestiary[k].get("type") == bestiary[ref].get("type")]
            ref = "bandit" if "bandit" in alike else (alike or weaker)[0]
    return ref, count


def reskin(ref: str, beat: dict, bestiary: dict, own: dict) -> tuple[str, str]:
    """The story's own enemy, with a stock creature's strength. Added to the campaign's bestiary."""
    name = _text(beat.get("enemy"))
    key = d.slug(name)
    if not key or key in bestiary:
        return ref, bestiary[ref]["name"]
    base = bestiary[ref]
    block = {k: v for k, v in base.items() if k not in ("loot", "currency")}
    attacks = [dict(a) for a in base.get("attacks") or []][:1]
    if attacks and _text(beat.get("attack")):
        attacks[0]["name"] = _text(beat["attack"])
    block.update(name=name, attacks=attacks, traits=_text(beat.get("looks")))
    if own.get(key, block) != block:          # same name, different strength: two entries
        key = f"{key}_{ref}"
    own[key] = block
    return key, name


def _text(value: Any) -> str:
    return str(value or "").strip()


def _clean_description(value: Any) -> str:
    """The model sometimes writes its instruction into the text the player reads ("No people.")."""
    return re.sub(r"\s*\bNo (people|one)( (are|is) (here|present))?\.", "", _text(value)).strip()


def _ids(names: list[str], prefix: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        key = d.slug(name) or prefix
        base, n = key, 2
        while key in out.values():
            key, n = f"{base}_{n}", n + 1
        out[name] = key
    return out


def _alt(data: Any) -> dict:
    """A way past a fight. Always present: a missing or bad one is replaced by a plain one."""
    data = data if isinstance(data, dict) else {}
    skill = _text(data.get("skill")).title().replace(" Of ", " of ")
    skill = skill if skill in SKILLS else "Persuasion"
    try:
        dc = max(8, min(int(data.get("dc")), 15))
    except (TypeError, ValueError):
        dc = 12
    out = {"name": _text(data.get("name")) or "Talk them down", "skill": skill, "ability": SKILLS[skill], "dc": dc,
           "success": _text(data.get("success")) or "They lower their guard and let you pass.",
           "failure": _text(data.get("failure")) or "It does not work, and they come at you."}
    if _text(data.get("failure_forces_combat")).lower().startswith("n"):
        out["failure_forces_combat"] = False
    return out


def _outcomes(data: Any) -> dict:
    data = data if isinstance(data, dict) else {}
    return {"decisive_win": _text(data.get("decisive_win")) or "The fight is over and the way is open.",
            "merciful_or_partial_win": _text(data.get("merciful_or_partial_win")),
            "loss_or_flight": _text(data.get("loss_or_flight")) or "You are driven back, hurt but alive."}


def assemble(title: str, plan: dict, bestiary: dict) -> dict:
    """plan: {brief, antagonist, cast: {genre, people, equipment}, places, plot, scenes}."""
    items = plan["brief"]["items"]
    people, places, plot = plan["cast"]["people"], plan["places"], plan["plot"]
    beats, scenes = plot["beats"], plan["scenes"]
    item = lambda key: _text(items.get(key, {}).get("text"))
    names = [p["name"] for p in people]
    hero = next(p["name"] for p in people if p["role"] == "protagonist")
    room_names = [p["name"] for p in places]
    # The map is one path, in the order the story first needs each place.
    order = list(dict.fromkeys([b["place"] for b in beats] + room_names))
    room_id = _ids(order, "place")
    start = room_id[beats[0]["place"]]

    locations: dict[str, dict] = {}
    for i, name in enumerate(order):
        src = places[room_names.index(name)]
        connections = {}
        if i:
            connections["previous"] = room_id[order[i - 1]]
        if i + 1 < len(order):
            connections["next"] = room_id[order[i + 1]]
        locations[name] = {"id": room_id[name], "name": name, "type": _text(src.get("type")) or "room",
                           "description": _clean_description(src.get("description")), "connections": connections,
                           "dm_notes": _text(src.get("lore")), "encounters": [], "features": [], "inventory": []}

    for r in plot.get("revelations") or []:
        for c in r.get("clues") or []:
            where = find(c.get("place"), room_names)
            if where:
                feats = locations[where]["features"]
                feats.append({"id": f"{locations[where]['id']}_clue_{len(feats) + 1}", "kind": "secret",
                              "name": _text(c.get("thing")) or f"a scrap of evidence {len(feats) + 1}",
                              "detect_dc": 10, "effect": _text(c.get("clue"))})

    stages, appears, own = [], {}, {}
    for n, (b, scene) in enumerate(zip(beats, scenes), 1):
        room = locations[b["place"]]
        here = [x for x in dict.fromkeys(b["people"] + [b.get("talk_to"), b.get("foe")]) if x in names and x != hero]
        for x in here:
            appears.setdefault(x, []).append((n, room["id"]))
        lines = "\n".join(f"{_text(l.get('who'))}: \"{_text(l.get('line'))}\""
                          for l in scene.get("lines") or [] if isinstance(l, dict) and _text(l.get("line")))
        notes = [f"Beat {n}, {_text(b.get('title'))}. {_text(scene.get('dm_notes'))}",
                 "Ways through: " + " / ".join(_text(w) for w in b["ways"])] + ([lines] if lines else [])
        room["dm_notes"] = "\n".join(x for x in [room["dm_notes"], *notes] if x)

        when: dict[str, Any] = {"location": room["id"]}
        objective = _text(b["objective"])
        if b["kind"] in ("investigate", "journey"):
            # Arriving is not enough: the thing has to be in the player's hands.
            thing = _text(b["find"])
            when = {"has_item": thing}
            hidden = b["kind"] == "investigate"
            if d.normalize(thing) not in d.normalize(objective):
                objective += f" {'Search for' if hidden else 'Get'} {thing}."
            if hidden:
                room["features"].append({"id": f"{room['id']}_find_{n}", "kind": "secret", "name": thing,
                                         "detect_dc": 10, "effect": _text(b.get("change"))})
            else:
                room["inventory"].append({"name": thing, "description": _text(b.get("change")), "item_type": "misc",
                                          "quantity": 1})
        elif b["kind"] == "talk":
            when = {"talked_to": b["talk_to"], "topic": b["topic"]}
        elif b["kind"] == "fight":
            eid = f"beat_{n}_{d.slug(b.get('title')) or 'fight'}"
            enc: dict[str, Any] = {"id": eid, "trigger": "on_enter", "once": True, "from_order": n,
                                   "behavior": _text(scene.get("behavior")),
                                   "situation": _text(scene.get("situation")),
                                   "alt_approach": _alt(scene.get("alt")),
                                   "outcomes": _outcomes(scene.get("outcomes"))}
            if b.get("foe"):
                enc["npc_participant"] = b["foe"]
            else:
                ref, count = fight_size(b["creature"], b.get("count"), bestiary, n == len(beats))
                ref, shown = reskin(ref, b, bestiary, own)
                enc["creatures"] = [{"ref": ref, "count": count, "name": shown}]
            room["encounters"].append(enc)
            when["encounter"] = eid
        stages.append({"description": objective, "order": n, "advance_when": when,
                       "dm_notes": _text(b.get("change")), "completed": False})

    foes = {b["foe"]: n == len(beats) for n, b in enumerate(beats, 1) if b["kind"] == "fight" and b.get("foe")}
    npcs = []
    for p in people:
        name = p["name"]
        ref = d.slug(p.get("fights_like"))
        ref = ref if ref in bestiary else "commoner"
        ref, _count = fight_size(ref, 1, bestiary, foes.get(name, False))
        chassis = bestiary[ref]
        voice = _text(p.get("voice"))
        said = [_text(x) for x in p.get("sample_lines") or [] if _text(x)]
        if said:
            voice += " For example: " + " ".join(f"\"{x}\"" for x in said)
        seen = appears.get(name, [])
        npc: dict[str, Any] = {
            "name": name, "race": _text(p.get("race")) or "Human", "appearance": _text(p.get("appearance")),
            "personality": _text(p.get("personality")), "goals": [_text(p.get("wants"))],
            "secrets": [_text(p.get("secret"))], "history": _text(p.get("history")), "voice": voice,
            "dm_notes": f"Fears: {_text(p.get('fears'))}. Role: {_text(p.get('purpose'))}",
            "location": start if name == hero else (seen[0][1] if seen else room_id[order[-1]]),
            "hp": int(chassis["hp"]), "max_hp": int(chassis["hp"]), "armor_class": int(chassis["ac"]),
            "challenge_rating": str(chassis["cr"]),
        }
        if name in foes:
            npc["combat_profile"] = {"attacks": chassis.get("attacks", []), "traits": chassis.get("traits", "")}
        rooms = list(dict.fromkeys(r for _n, r in seen))
        if len(rooms) > 1:
            npc["scene_locations"] = rooms
        if seen and seen[0][0] > 1:
            npc["present_from_order"] = seen[0][0]
        ties = []
        for t in p.get("relationships") or []:
            other = find(t.get("npc"), names) if isinstance(t, dict) else ""
            if not other or other == name or not _text(t.get("description")):
                continue
            standing = _text(t.get("standing")).lower()
            ties.append({"npc": other, "description": _text(t["description"]), "source": "story bible",
                         "standing": standing if standing in STANDINGS else "acquaintance",
                         "known_before_story": bool(t.get("known_before_story")),
                         **({"address_as": _text(t["address_as"])} if _text(t.get("address_as")) else {})})
        npc["known_relationships"] = ties
        npcs.append(npc)

    gear = [{"name": _text(g.get("name")), "description": _text(g.get("description")),
             "item_type": g.get("item_type") if g.get("item_type") in ("weapon", "armor", "misc") else "misc",
             "properties": {}, "quantity": 1}
            for g in plan["cast"].get("equipment") or [] if isinstance(g, dict) and _text(g.get("name"))][:2]
    genre = _text(plan["cast"].get("genre")).lower()
    for room in locations.values():
        for key in ("encounters", "features", "inventory", "dm_notes"):
            if not room[key]:
                del room[key]
    return {
        "schema_version": 2,
        "name": title,
        "description": _text(plot.get("summary")) or item("premise"),
        "setting": item("setting"),
        "tone": item("tone"),
        "genre": genre if genre in ("fantasy", "historical", "childrens", "sci-fi", "horror", "modern") else "fantasy",
        "starting_location": start,
        "protagonist_name": hero,
        "protagonist_starting_equipment": gear,
        "world_lore": [{"key": "premise", "value": item("premise")}, {"key": "stakes", "value": item("stakes")}],
        "locations": list(locations.values()),
        "npcs": npcs,
        **({"bestiary": own} if own else {}),
        "quests": [{"name": _text(plot.get("act_name")) or title, "description": _text(plot.get("summary")),
                    "stages": stages, "rewards": {"gp": 25, "xp": 300, "items": []}}],
    }
