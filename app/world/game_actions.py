"""Game actions the narrator can take, written as hidden tags at the very end of its reply.

    [[move_npc: Hunter Beck -> The Bridge]]     [[npc_follows: Teo Toscani]]     [[npc_stays: Teo Toscani]]
    [[give_item: Marco Vela -> Hologram Table Remote]]   [[take_item: Marco Vela <- Ship's Tablet]]
    [[npc_attitude: Paul Bell = warmer]]          [[reveal_clue: The cage failure was not an accident.]]
    [[start_combat: Hunter Beck]]

The tags are stripped from the text before the player sees or hears it (strip_game_actions). Each one is checked
against the real game state before it does anything (apply_game_actions): unknown names, absent NPCs, items nobody
holds, and anything off the list are logged and ignored. The narrator can never advance the story, complete a quest or
change the chapter through these."""
from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Any

from app.db.database import get_db

logger = logging.getLogger(__name__)

TOOLS = ("move_npc", "npc_follows", "npc_stays", "give_item", "take_item", "npc_attitude", "reveal_clue", "start_combat",
         "create_npc", "kill_npc", "create_item", "move_item", "alter_npc", "web_search")

_TOOL_ALT = "|".join(TOOLS)
# [[tool: args]] -- a single-bracket slip ([tool: args]) is accepted for the known tool names only.
_TAG_RE = re.compile(rf"[ \t]*\[\[?\s*({_TOOL_ALT})\s*:\s*([^\]\n]*?)\s*\]\]?", re.IGNORECASE)
_ANY_DOUBLE_RE = re.compile(r"[ \t]*\[\[[^\]\n]*\]\]")
_UNCLOSED_RE = re.compile(r"[ \t]*\[\[[^\]]*$")

ATTITUDES = {"warmer": "positive", "friendlier": "positive", "trusting": "positive", "grateful": "positive",
             "colder": "negative", "wary": "negative", "angry": "negative", "distrustful": "negative",
             "hostile": "hostile"}


def extract_game_actions(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(text with every action tag removed, [(tool, args)] in order)."""
    if not text or "[" not in text:
        return text, []
    actions = [(m.group(1).lower(), m.group(2).strip()) for m in _TAG_RE.finditer(text)]
    return strip_game_actions(text), actions


def strip_game_actions(text: str) -> str:
    """Remove action tags (known or not, and an unfinished one at the end) so none can reach the player."""
    if not text or "[" not in text:
        return text
    out = _TAG_RE.sub("", text)
    out = _ANY_DOUBLE_RE.sub("", out)
    out = _UNCLOSED_RE.sub("", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out if out else text


def extract_web_search(actions: list[tuple[str, str]]) -> tuple[str | None, list[tuple[str, str]]]:
    """(the narrator's search query or None, the other actions). `web_search` is not a game action: it asks the engine to look
    something up and then let the narrator finish the reply (see the narrator's web-search follow-up), so it never reaches
    apply_game_actions. Only the first query counts; it is trimmed to something short enough to search."""
    query = None
    rest: list[tuple[str, str]] = []
    for tool, args in actions or []:
        if tool == "web_search":
            if query is None:
                query = re.sub(r"\s+", " ", args).strip()[:120] or None
            continue
        rest.append((tool, args))
    return query, rest


_FOUND_VERB_RE = re.compile(
    r"\byou(?:r)?\b[^.!?]*\b(?:find|found|spot|spotted|pick|picked|take|took|grab|grabbed|close around|closed around|"
    r"retrieve|retrieved|pull|pulled|lift|lifted|pocket|pocketed|slip|slipped|obtain|obtained|come up with|unearth|unearthed|"
    r"fish|fished|uncover|uncovered|clutch|clutched|hold|holding|hands? (?:close|wrap)|fingers? (?:close|wrap|brush))",
    re.IGNORECASE)


def _found_by_player(narration: str | None, item_name: str) -> bool:
    """True when a sentence of the narration names the item and has the player finding or taking it."""
    key = _norm(re.sub(r"[\[\]]", "", item_name or ""))
    if not narration or len(key) < 3:
        return False
    for sent in re.split(r"(?<=[.!?])\s+", narration):
        if key in _norm(sent) and _FOUND_VERB_RE.search(sent):
            return True
    return False


_COIN_CP = {"cp": 1, "sp": 10, "ep": 50, "gp": 100, "pp": 1000}


def _price_to_cp(text: str) -> int:
    """"5 gp" / "12sp" / "30" (copper) -> copper pieces; anything else is 0 (price by agreement)."""
    m = re.match(r"\s*(\d{1,6})\s*(cp|sp|ep|gp|pp)?\b", text or "", re.IGNORECASE)
    return int(m.group(1)) * _COIN_CP.get((m.group(2) or "cp").lower(), 1) if m else 0


async def _item_exists(db, campaign_id: int, item_name: str) -> bool:
    """Whether any item in the campaign already bears this name (held by anyone, or lying anywhere)."""
    key = _norm(re.sub(r"[\[\]]", "", item_name or ""))
    async with db.execute("SELECT name FROM items WHERE campaign_id = ?", (campaign_id,)) as cur:
        return any(_norm(r["name"]) == key for r in await cur.fetchall())


async def _story_item_names(db, campaign_id: int) -> set[str]:
    """Normalised names of every item the campaign's reactions put in a room (spawn_item), spawned yet or not, plus any
    existing story-evidence item: the narrator may not make a second copy of one."""
    names: set[str] = set()
    async with db.execute("SELECT value FROM world_state WHERE campaign_id = ? AND key = 'reactions'", (campaign_id,)) as cur:
        row = await cur.fetchone()
    try:
        for r in json.loads(row["value"]) if row else []:
            for a in (r.get("then") or []):
                if isinstance(a, dict) and a.get("type") == "spawn_item" and a.get("name"):
                    names.add(_norm(str(a["name"])))
    except (TypeError, ValueError, AttributeError):
        pass
    async with db.execute("SELECT name, properties FROM items WHERE campaign_id = ?", (campaign_id,)) as cur:
        for r in await cur.fetchall():
            if _is_evidence(r["properties"]):
                names.add(_norm(r["name"]))
    return names


def _is_evidence(properties) -> bool:
    """Story evidence (put in a room by the story itself) is the engine's to place; the narrator may not move it."""
    try:
        return bool(json.loads(properties or "{}").get("evidence"))
    except (TypeError, ValueError, AttributeError):
        return False


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (s or "").lower().replace("’", "'")).strip()


def _match_name(want: str, names: list[str]) -> str | None:
    w = _norm(want)
    if not w:
        return None
    for n in names:
        if _norm(n) == w:
            return n
    for n in names:
        nn = _norm(n)
        if w in nn.split() or nn in w or w in nn:
            return n
    return None


_WORDS = {
    "move_npc": r"head|go|goes|went|walk|hurr|leav|left|depart|make[s]? (?:his|her|their) way|set[s]? off|stride|jog|rush|return|proceed|exit|slip|step[s]? out|disappear",
    "npc_follows": r"follow|come[s]? with|join|accompan|tag[s]? along|along with|with you",
    "npc_stays": r"stay|remain|behind|wait|not (?:come|go)",
    "kill_npc": r"die[sd]?|dead|death|kill|lifeless|collaps|slain|corpse|body|last breath|shot|stab|murder|fall[s]? still|crumple",
    "give_item": r"hand|give|gave|pass|slide|slid|toss|offer|hold[s]? out|press|drop[s]? into|set[s]? .{0,20}in your",
    "take_item": r"take[s]?|took|accept|receiv|pocket|grab|reach[es]? for|hand[s]? over",
    # A fight is only offered when the narration shows violence: a blow, a drawn weapon, a charge, a shot, a grapple.
    "start_combat": r"\b(?:attack|strikes?|struck|stabs?|stabbed|slash|swings?|swung|punch|hits?\b|kicks?|shoots?|shot\b|fires\b|fired\b|"
                    r"lunge|charges?\b|charged|draws? (?:a|his|her|their)|drew|unsheath|brandish|aims?\b|weapon|blade|sword|knife|"
                    r"gun\b|pistol|rifle|club\b|fist|tackle|grapple|wrestle|shoves?|seiz|lash)",
}


def _corroborated(tool: str, npc_name: str, narration: str | None, player_action: str | None) -> bool:
    """A tag must be backed by the story text: some sentence names the NPC and uses a word for that act (or, for a
    spoken order, the player's own words name them). Stops the model tagging things it merely mentioned, such as
    telling the player which room to go to. A caller with no narration (Arch) is trusted."""
    if narration is None:
        return True
    pat = _WORDS.get(tool)
    if not pat:
        return True
    first = npc_name.split()[0].lower()
    full = npc_name.lower()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", narration):
        low = sent.lower()
        # quoted words addressed to the player ("you'll need to head to the bridge") do not count as the NPC acting
        if (full in low or re.search(rf"\b{re.escape(first)}\b", low)) and re.search(pat, low):
            if tool == "move_npc" and re.search(r"\byou(?:'ll| will| should| need| must)?\b[^.]{0,25}\b(?:head|go|need to|should)\b", low) and not re.search(
                    rf"\b{re.escape(first)}\b[^.]{{0,30}}\b(?:head|go|goes|went|walk|leav|left|depart|hurr|rush|return)", low):
                continue
            return True
    return False


def _player_parts_with(item_name: str, narration: str | None, player_action: str | None) -> bool:
    """Whether an item may leave the player's pack: the player offers it up, or one sentence of the story names it
    changing hands. The model otherwise hands the player's things to whoever they happen to be talking to. A caller
    with no narration (Arch) is trusted."""
    if narration is None:
        return True
    words = _norm(item_name).split()
    if not words:
        return False
    thing = rf"\b{re.escape(words[-1])}"                   # "pistol", not "captain's": that names everyone's captain
    parting = r"\b(?:give|gives|hand|hands|pass|drop|leave|put|set|lay|toss|throw|lend|trade|sell|offer|pay|surrender|return)\b"
    said = (player_action or "").lower()
    if re.search(parting, said) and re.search(rf"{thing}|\b(?:it|this|that|these|those|them)\b", said):
        return True
    gone = (rf"{parting}|\b(?:takes?|took|taken|gave|given|handed|dropped|left|confiscat\w*|snatch\w*|grab\w*|pocket\w*|"
            r"seiz\w*|steals?|stole|accepts?|accepted)\b")
    return any(re.search(thing, s) and re.search(gone, s)
               for s in re.split(r"(?<=[.!?])\s+|\n+", narration.lower()))


def _story_moves(item_name: str, narration: str | None, player_action: str | None) -> bool:
    """Whether the turn shows this thing changing hands or place. The model otherwise has people pick up, drop and
    collect things nobody mentioned, while answering something else. A caller with no narration (Arch) is trusted."""
    if narration is None or _player_parts_with(item_name, narration, player_action):
        return True
    words = _norm(item_name.split(",")[0]).split()
    if not words:
        return False
    thing = rf"\b{re.escape(words[-1])}"
    moving = (r"\b(?:pick\w*|takes?|took|taken|grab\w*|get|gets|got|collect\w*|retriev\w*|receiv\w*|carr(?:y|ies|ied)|"
              r"draws?|drew|pulls?|pulled|tuck\w*|stow\w*|buys?|bought|sells?|sold|hands?|handed|gives?|gave|places?|"
              r"placed|puts?|sets?|drops?|dropped|leaves|left|lays?|laid|toss\w*|pass\w*|offers?|offered|accepts?|accepted|"
              r"borrow\w*|fetch\w*|brings?|brought|slides?|slid|pockets|pocketed|snatch\w*|seiz\w*|steals?|stole)\b")
    said = (player_action or "").lower()
    if re.search(moving, said) and re.search(rf"{thing}|\b(?:it|this|that|these|those|them)\b", said):
        return True
    return any(re.search(thing, s) and re.search(moving, s)
               for s in re.split(r"(?<=[.!?])\s+|\n+", narration.lower()))


def _split_args(args: str, seps: tuple[str, ...]) -> tuple[str, str] | None:
    for sep in seps:
        if sep in args:
            a, b = args.split(sep, 1)
            return a.strip(), b.strip()
    return None


def _resolve_place(locs: list[dict], text: str, current_id: str) -> dict | None:
    """The room the tag names: an exact (or "The"-less / "Place, "-less) name first, then the fuzzy matcher."""
    from app.agents.narrator import find_mentioned_far_location
    want = re.sub(r"^(the|a|an)\s+", "", _norm(text))
    for loc in locs:
        if loc["location_id"] == current_id:
            continue
        name = _norm(loc["name"])
        bare = re.sub(r"^(the|a|an)\s+", "", name)
        short = re.sub(r"^(the|a|an)\s+", "", _norm(loc["name"].split(", ", 1)[-1]))
        if want and want in (name, bare, short):
            return loc
    return find_mentioned_far_location(locs, current_id, set(), text)


_ALTER_TEXT = {"appearance", "race", "npc_class", "faction", "alignment", "history", "dm_notes", "voice", "challenge_rating"}
_ALTER_INT = {"hp": (0, 999), "max_hp": (1, 999), "armor_class": (1, 40), "str_score": (1, 30), "dex_score": (1, 30),
              "con_score": (1, 30), "int_score": (1, 30), "wis_score": (1, 30), "cha_score": (1, 30)}
_ALTER_ALIAS = {"class": "npc_class", "ac": "armor_class", "str": "str_score", "dex": "dex_score", "con": "con_score",
                "int": "int_score", "wis": "wis_score", "cha": "cha_score", "strength": "str_score", "dexterity": "dex_score",
                "constitution": "con_score", "intelligence": "int_score", "wisdom": "wis_score", "charisma": "cha_score",
                "maxhp": "max_hp", "max_hp": "max_hp", "hit_points": "hp", "health": "hp", "look": "appearance",
                "description": "appearance", "background": "history", "notes": "dm_notes", "cr": "challenge_rating",
                "memories": "memory", "follows": "travels_with_player", "alive": "is_alive", "goal": "goals", "secret": "secrets"}


async def _alter_npc(db, campaign_id: int, character: Any, session_id: int, npc: dict, field: str, value: str,
                     locs: list[dict]) -> bool:
    """Change one attribute of one NPC. Returns False for an unknown field or an unusable value."""
    f = _norm(field).replace(" ", "_")
    f = _ALTER_ALIAS.get(f, f)
    nid = npc["id"]
    truthy = _norm(value) in ("true", "yes", "1", "on", "alive")
    if f in _ALTER_TEXT:
        await db.execute(f"UPDATE npcs SET {f} = ? WHERE id = ?", (value[:2000], nid))
    elif f in _ALTER_INT:
        m = re.search(r"-?\d+", value)
        if not m:
            return False
        lo, hi = _ALTER_INT[f]
        n = max(lo, min(hi, int(m.group())))
        if f == "hp":
            await db.execute("UPDATE npcs SET hp = ?, is_alive = ? WHERE id = ?", (n, 1 if n > 0 else 0, nid))
        elif f == "max_hp":
            await db.execute("UPDATE npcs SET max_hp = ?, hp = MIN(hp, ?) WHERE id = ?", (n, n, nid))
        else:
            await db.execute(f"UPDATE npcs SET {f} = ? WHERE id = ?", (n, nid))
    elif f == "name":
        new = re.sub(r"[\[\]]", "", value).strip()
        async with db.execute("SELECT 1 FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND id != ?",
                              (campaign_id, new, nid)) as cur:
            if not (2 <= len(new) <= 60) or await cur.fetchone():
                return False
        await db.execute("UPDATE npcs SET name = ? WHERE id = ?", (new, nid))
    elif f == "personality":
        async with db.execute("SELECT personality FROM npcs WHERE id = ?", (nid,)) as cur:
            row = await cur.fetchone()
        try:
            p = json.loads(row["personality"] or "{}")
        except ValueError:
            p = {}
        if not isinstance(p, dict):
            p = {}
        p["traits"] = value[:600]
        await db.execute("UPDATE npcs SET personality = ? WHERE id = ?", (json.dumps(p), nid))
    elif f in ("goals", "secrets"):
        async with db.execute(f"SELECT {f} FROM npcs WHERE id = ?", (nid,)) as cur:
            row = await cur.fetchone()
        try:
            cur_list = json.loads(row[f] or "[]")
        except ValueError:
            cur_list = []
        add = value.startswith("+")
        items = [x.strip() for x in value.lstrip("+").split(";") if x.strip()]
        new_list = (cur_list + items) if add else items
        await db.execute(f"UPDATE npcs SET {f} = ? WHERE id = ?", (json.dumps(new_list[:20]), nid))
    elif f == "location":
        dest = _resolve_place(locs, value, "") if _norm(value) not in ("here", "this room") else \
            next((l for l in locs if l["location_id"] == character.current_location), None)
        if not dest:
            return False
        await db.execute("UPDATE npcs SET location = ?, travels_with_player = 0 WHERE id = ?", (dest["location_id"], nid))
    elif f == "travels_with_player":
        await db.execute("UPDATE npcs SET travels_with_player = ? WHERE id = ?", (1 if truthy else 0, nid))
    elif f == "is_alive":
        await db.execute("UPDATE npcs SET is_alive = ?, hp = CASE WHEN ? = 1 AND hp <= 0 THEN 1 ELSE hp END WHERE id = ?",
                         (1 if truthy else 0, 1 if truthy else 0, nid))
    elif f == "memory":
        await db.execute(
            "INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment) "
            "VALUES (?, ?, ?, ?, ?, 'neutral')", (nid, character.id, session_id, campaign_id, value[:500]))
    elif f in ("forget_memories", "forget"):
        await db.execute("DELETE FROM npc_encounters WHERE npc_id = ?", (nid,))
        await db.execute("DELETE FROM npc_memories WHERE npc_id = ?", (nid,))
    elif f == "knowledge":
        k, sep, v = value.partition("=")
        if not sep or not k.strip() or not v.strip():
            return False
        await db.execute(
            "INSERT INTO npc_knowledge (npc_id, campaign_id, key, value) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(npc_id, key) DO UPDATE SET value = excluded.value, learned_at = datetime('now')",
            (nid, campaign_id, k.strip()[:80], v.strip()[:500]))
    elif f == "relationship":
        who, sep, desc = value.partition(":")
        if not sep or not who.strip() or not desc.strip():
            return False
        async with db.execute("SELECT known_relationships FROM npcs WHERE id = ?", (nid,)) as cur:
            row = await cur.fetchone()
        try:
            rels = json.loads(row["known_relationships"] or "[]")
        except ValueError:
            rels = []
        entry = next((r for r in rels if _norm(r.get("npc", "")) == _norm(who)), None)
        if entry is None:
            entry = {"npc": who.strip(), "description": "", "source": "", "standing": "", "address_as": "",
                     "known_before_story": False}
            rels.append(entry)
        entry["description"] = desc.strip()[:400]
        await db.execute("UPDATE npcs SET known_relationships = ? WHERE id = ?", (json.dumps(rels), nid))
    else:
        return False
    return True


def _resolve_holder(text: str, character: Any, locs: list[dict], npcs: list[dict]) -> tuple[str, int, str] | None:
    """Where an item can go: "here" / a room name -> the floor of that room; "player" / "inventory" / the player's name
    -> the player's pack; an NPC's name -> that NPC. Returns (owner_type, owner_id, label) or None."""
    t = _norm(text)
    if not t:
        return None
    if t in ("player", "inventory", "you", "the player", "the captain", "captain", "pack", _norm(character.name)):
        return ("player", character.id, character.name)
    if t in ("here", "this room", "the floor", "floor", "the room"):
        for loc in locs:
            if loc["location_id"] == character.current_location:
                return ("location", loc["id"], loc["name"])
        return None
    npc = next((n for n in npcs if _norm(n["name"]) == t), None)
    if npc:
        return ("npc", npc["id"], npc["name"])
    loc = _resolve_place(locs, text, "")
    if loc:
        return ("location", loc["id"], loc["name"])
    first = next((n for n in npcs if t in _norm(n["name"]).split()), None)
    return ("npc", first["id"], first["name"]) if first else None


@asynccontextmanager
async def _maybe_db(db):
    if db is not None:
        yield db
    else:
        async with get_db() as d:
            yield d


async def apply_game_actions(campaign_id: int, character: Any, session_id: int, actions: list[tuple[str, str]],
                             npcs_here: list[str], db: Any = None, anywhere: bool = False,
                             narration: str | None = None, player_action: str | None = None,
                             off: "set[str] | None" = None) -> dict[str, Any]:
    """Run the valid actions. Returns {"done": [description...], "ignored": [reason...], "combat_offered": bool}."""
    result: dict[str, Any] = {"done": [], "ignored": [], "combat_offered": False, "notices": []}
    if not actions:
        return result
    from app.db.repositories.campaign import SessionRepository
    async with _maybe_db(db) as db:
        async with db.execute(
                "SELECT id, name, location, is_alive, travels_with_player, is_protagonist_alias FROM npcs WHERE campaign_id = ?",
                (campaign_id,)) as cur:
            npcs = [dict(r) for r in await cur.fetchall()]
        async with db.execute("SELECT id, location_id, name FROM locations WHERE campaign_id = ?", (campaign_id,)) as cur:
            locs = [dict(r) for r in await cur.fetchall()]
        by_name = {n["name"]: n for n in npcs}
        here_loc_row = next((l["id"] for l in locs if l["location_id"] == character.current_location), None)
        here_names = [n for n in by_name if by_name[n]["is_alive"]] if anywhere else [n for n in npcs_here if n in by_name]

        def present(arg: str):
            nm = _match_name(arg, here_names)
            n = by_name.get(nm) if nm else None
            return n if n and n["is_alive"] and (anywhere or n["location"] == character.current_location) else None

        for tool, args in actions:
            try:
                if tool == "web_search":
                    continue                      # answered by the narrator's follow-up, not a game change
                if off and tool in off:
                    result["ignored"].append(f"{tool}: switched off for this campaign")
                    continue
                if narration is not None and tool in _WORDS:
                    who = _split_args(args, ("->", "<-", "→", "←", "="))
                    who = who[0] if who else args
                    nm0 = _match_name(who, list(by_name))
                    if (tool == "give_item" and nm0 and who and not _corroborated(tool, nm0, narration, player_action)):
                        # Wrong tool for an object the player simply found ("your fingers close around a tarnished
                        # data-slate"). An object the narrator invents becomes a real object lying in the room (LOOT HERE)
                        # for the player to pick up; one already lying here that the narration shows the player taking
                        # moves to their pack.
                        _pair = _split_args(args, ("->", "→"))
                        if _pair and _pair[1] and _found_by_player(narration, _pair[1]):
                            _key = _norm(re.sub(r"[\[\]]", "", _pair[1]))
                            async with db.execute("SELECT id, name, properties FROM items WHERE campaign_id = ? AND owner_type = 'location' "
                                                  "AND owner_id = ?", (campaign_id, here_loc_row)) as _cur:
                                _floor = [dict(r) for r in await _cur.fetchall() if anywhere or not _is_evidence(r["properties"])]
                            _lying = next((f for f in _floor if _norm(f["name"]) == _key or _key in _norm(f["name"])), None)
                            if _lying:
                                await db.execute("UPDATE items SET owner_type = 'player', owner_id = ?, is_equipped = 0 WHERE id = ?",
                                                 (character.id, _lying["id"]))
                                result["done"].append(f"{_lying['name']}: location -> player")
                                result["notices"].append(f"You picked up {_lying['name']}.")
                                continue
                            if not (off and "create_item" in off) and not await _item_exists(db, campaign_id, _pair[1]) \
                                    and _norm(_pair[1]) not in await _story_item_names(db, campaign_id) and here_loc_row:
                                from app.db.repositories.character import ItemRepository
                                from app.models.character import ItemCreate
                                _name = re.sub(r"[\[\]]", "", _pair[1]).strip()[:60]
                                await ItemRepository(db).create(ItemCreate(
                                    campaign_id=campaign_id, name=_name, description="",
                                    owner_type="location", owner_id=here_loc_row))
                                result["done"].append(f"created item {_name} with {character.current_location}")
                                result["notices"].append(f"{_name} is now here.")
                                continue
                    if nm0 and not _corroborated(tool, nm0, narration, player_action):
                        result["ignored"].append(f"{tool} {args!r}: the narration does not show it happening")
                        continue
                if tool == "move_npc":
                    parts = _split_args(args, ("->", "→", " to "))
                    dest = _resolve_place(locs, parts[1], character.current_location) if parts else None
                    # "A, B and C -> PLACE": everyone named who is here goes
                    movers = [x for x in (present(w) for w in re.split(r",|\band\b|&", parts[0])) if x] if parts else []
                    if not (movers and dest):
                        result["ignored"].append(f"move_npc {args!r}: unknown or absent NPC, or unknown place")
                        continue
                    for extra in movers[1:]:
                        await db.execute("UPDATE npcs SET location = ?, travels_with_player = 0 WHERE id = ?",
                                         (dest["location_id"], extra["id"]))
                        old_x = extra["location"]
                        extra["location"] = dest["location_id"]
                        result["done"].append(f"{extra['name']} moved to {dest['name']}")
                        result["notices"].append(f"{extra['name']} left for {dest['name']}." if old_x == character.current_location
                                                 else f"{extra['name']} is now at {dest['name']}.")
                    npc = movers[0]
                    await db.execute("UPDATE npcs SET location = ?, travels_with_player = 0 WHERE id = ?",
                                     (dest["location_id"], npc["id"]))
                    old_loc = npc["location"]
                    npc["location"] = dest["location_id"]
                    result["done"].append(f"{npc['name']} moved to {dest['name']}")
                    here_id = character.current_location
                    result["notices"].append(f"{npc['name']} left for {dest['name']}." if old_loc == here_id
                                             else f"{npc['name']} is now at {dest['name']}.")
                elif tool in ("npc_follows", "npc_stays"):
                    npc = present(args)
                    if not npc:
                        result["ignored"].append(f"{tool} {args!r}: NPC not here")
                        continue
                    if tool == "npc_follows":
                        from app.world.attitude import attitude_for_npc
                        att = await attitude_for_npc(db, npc["id"], character.id)
                        if att["known"] and att["level"] <= -2:
                            result["ignored"].append(f"{tool} {args!r}: they are hostile to the player")
                            continue
                    # Nobody stops travelling with the player unless something said was about staying or going.
                    if tool == "npc_stays" and player_action is not None and not re.search(r"\b(?:stay|wait|remain|stop|leave|here|behind|go on|go without|"
                                                             r"alone|goodbye|farewell)\b", player_action or "", re.IGNORECASE):
                        result["ignored"].append(f"npc_stays {args!r}: the player did not ask them to")
                        continue
                    await db.execute("UPDATE npcs SET travels_with_player = ? WHERE id = ?",
                                     (1 if tool == "npc_follows" else 0, npc["id"]))
                    result["done"].append(f"{npc['name']} {'follows' if tool == 'npc_follows' else 'stays'}")
                    result["notices"].append(f"{npc['name']} is now travelling with you." if tool == "npc_follows"
                                             else f"{npc['name']} stays behind.")
                elif tool in ("give_item", "take_item"):
                    parts = _split_args(args, ("<-", "->", "→", "←"))
                    # A small narrator tags "take_item: <player> <- ITEM" for the player picking something up off the
                    # floor. That is a pick-up from this place, not a trade with a person.
                    if (tool == "take_item" and parts and len(parts) > 1 and parts[1]
                            and _norm(parts[0]) in (_norm(character.name), "player", "you") and here_loc_row):
                        async with db.execute(
                                "SELECT id, name FROM items WHERE campaign_id = ? AND owner_type = 'location' AND owner_id = ?",
                                (campaign_id, here_loc_row)) as cur:
                            floor = [dict(r) for r in await cur.fetchall()]
                        item = next((h for h in floor if _norm(h["name"]) == _norm(parts[1])), None) or \
                            next((h for h in floor if _norm(parts[1]) in _norm(h["name"])
                                  or _norm(h["name"]) in _norm(parts[1])), None)
                        if not item:
                            result["ignored"].append(f"{tool} {args!r}: nothing like that lies here")
                            continue
                        await db.execute("UPDATE items SET owner_type = 'player', owner_id = ?, is_equipped = 0 WHERE id = ?",
                                         (character.id, item["id"]))
                        result["done"].append(f"{item['name']}: picked up")
                        result["notices"].append(f"You pick up {item['name']}.")
                        continue
                    npc = present(parts[0]) if parts else None
                    if not (npc and parts and parts[1]):
                        result["ignored"].append(f"{tool} {args!r}: NPC not here or no item named")
                        continue
                    src_type, src_id, dst_type, dst_id = (
                        ("npc", npc["id"], "player", character.id) if tool == "give_item"
                        else ("player", character.id, "npc", npc["id"]))
                    async with db.execute(
                            "SELECT id, name, properties FROM items WHERE campaign_id = ? AND owner_type = ? AND owner_id = ?",
                            (campaign_id, src_type, src_id)) as cur:
                        held = [dict(r) for r in await cur.fetchall() if anywhere or not _is_evidence(r["properties"])]
                    item = next((h for h in held if _norm(h["name"]) == _norm(parts[1])), None) or \
                        next((h for h in held if _norm(parts[1]) in _norm(h["name"]) or _norm(h["name"]) in _norm(parts[1])), None)
                    if not item:
                        result["ignored"].append(f"{tool} {args!r}: the giver does not hold that item")
                        continue
                    if tool == "take_item" and not _player_parts_with(item["name"], narration, player_action):
                        result["ignored"].append(f"{tool} {args!r}: the player did not part with it")
                        continue
                    await db.execute("UPDATE items SET owner_type = ?, owner_id = ?, is_equipped = 0 WHERE id = ?",
                                     (dst_type, dst_id, item["id"]))
                    result["done"].append(f"{item['name']}: {src_type} -> {dst_type}")
                    result["notices"].append(f"{npc['name']} gave you {item['name']}." if tool == "give_item"
                                             else f"You gave {item['name']} to {npc['name']}.")
                elif tool == "npc_attitude":
                    parts = _split_args(args, ("=", ":", "->"))
                    npc = present(parts[0]) if parts else None
                    sentiment = ATTITUDES.get(_norm(parts[1])) if parts else None
                    if not (npc and sentiment):
                        result["ignored"].append(f"npc_attitude {args!r}: NPC not here or unknown attitude")
                        continue
                    # The narrator may only warm someone. It also writes their replies, and it took its own curt lines as
                    # a reason to turn people hostile after polite questions. Drops come from what the PLAYER did: the
                    # mood check (app/world/mood.py), violence (witness.py), ignored questions and the story itself.
                    if sentiment != "positive":
                        result["ignored"].append(f"npc_attitude {args!r}: only the mood check may lower a mood")
                        continue
                    from app.world.attitude import excerpt_about, set_mood_level
                    # the level first, so the row below is not counted twice
                    await set_mood_level(db, npc["id"], character.id, delta=1, cause={
                        "source": "narrator", "action": player_action,
                        "excerpt": excerpt_about(narration, npc["name"]),
                        "reason": f"What happened made them {_norm(parts[1])} towards you."})
                    await db.execute(
                        "INSERT INTO npc_encounters (npc_id, character_id, session_id, campaign_id, description, sentiment) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (npc["id"], character.id, session_id, campaign_id,
                         f"Their opinion of {character.name} became {_norm(parts[1])} after what just happened.", sentiment))
                    result["done"].append(f"{npc['name']} attitude {sentiment}")
                    result["notices"].append(f"{npc['name']}'s attitude toward you has become {_norm(parts[1])}.")
                elif tool == "reveal_clue":
                    clue = args.strip().strip('"')
                    if len(clue) < 8:
                        result["ignored"].append("reveal_clue: empty")
                        continue
                    await SessionRepository(db).log_event(
                        session_id, campaign_id, "discovery", f"Learned: {clue[:300]}",
                        character_id=character.id, location_id=character.current_location)
                    result["done"].append(f"clue: {clue[:60]}")
                    result["notices"].append(f"New clue: {clue[:200]}")
                elif tool == "create_npc":
                    parts = [p.strip() for p in args.split("|")]
                    name = re.sub(r"[\[\]]", "", parts[0]).strip() if parts else ""
                    if not (2 <= len(name) <= 60) or any(_norm(n["name"]) == _norm(name) for n in npcs):
                        result["ignored"].append(f"create_npc {args!r}: bad or duplicate name")
                        continue
                    if sum(1 for d in result["done"] if d.startswith("created NPC")) >= 2:
                        result["ignored"].append("create_npc: at most two per reply")
                        continue
                    place = parts[2] if len(parts) > 2 and parts[2] else "here"
                    if _norm(place) in ("here", "this room"):
                        dest = next((l for l in locs if l["location_id"] == character.current_location), None)
                    else:
                        dest = _resolve_place(locs, place, "")
                    if not dest:
                        result["ignored"].append(f"create_npc {args!r}: unknown place")
                        continue
                    from app.db.repositories.character import NPCRepository
                    from app.models.character import NPCCreate
                    desc = (parts[1] if len(parts) > 1 else "")[:300]
                    created = await NPCRepository(db).create(NPCCreate(
                        campaign_id=campaign_id, name=name, location=dest["location_id"],
                        personality={"traits": desc, "ideals": "", "bonds": "", "flaws": ""},
                        dm_notes="Created by the narrator during play."))
                    npcs.append({"id": created.id, "name": name, "location": dest["location_id"], "is_alive": 1,
                                 "travels_with_player": 0, "is_protagonist_alias": 0})
                    by_name[name] = npcs[-1]
                    result["done"].append(f"created NPC {name} at {dest['name']}")
                    result["notices"].append(f"{name} is here." if dest["location_id"] == character.current_location
                                             else f"{name} is now at {dest['name']}.")
                elif tool == "kill_npc":
                    nm = _match_name(args, [n["name"] for n in npcs if n["is_alive"] and not n["is_protagonist_alias"]])
                    if not nm:
                        result["ignored"].append(f"kill_npc {args!r}: no such living NPC")
                        continue
                    await db.execute("UPDATE npcs SET hp = 0, is_alive = 0, travels_with_player = 0 WHERE id = ?",
                                     (by_name[nm]["id"],))
                    by_name[nm]["is_alive"] = 0
                    result["done"].append(f"{nm} killed")
                    result["notices"].append(f"{nm} has died.")
                elif tool == "create_item":
                    parts = [p.strip() for p in args.split("|")]
                    name = re.sub(r"[\[\]]", "", parts[0]).strip() if parts else ""
                    if not (2 <= len(name) <= 60):
                        result["ignored"].append(f"create_item {args!r}: bad name")
                        continue
                    if sum(1 for d in result["done"] if d.startswith("created item")) >= 3:
                        result["ignored"].append("create_item: at most three per reply")
                        continue
                    if not anywhere and _norm(name) in await _story_item_names(db, campaign_id):
                        result["ignored"].append(f"create_item {args!r}: that is a piece of story evidence the story places itself")
                        continue
                    holder = _resolve_holder(parts[2] if len(parts) > 2 and parts[2] else "here", character, locs, npcs)
                    if not holder:
                        result["ignored"].append(f"create_item {args!r}: unknown place or holder")
                        continue
                    from app.db.repositories.character import ItemRepository
                    from app.models.character import ItemCreate
                    await ItemRepository(db).create(ItemCreate(
                        campaign_id=campaign_id, name=name, description=(parts[1] if len(parts) > 1 else "")[:300],
                        value_cp=_price_to_cp(parts[3]) if len(parts) > 3 else 0,
                        owner_type=holder[0], owner_id=holder[1]))
                    result["done"].append(f"created item {name} with {holder[2]}")
                    result["notices"].append(
                        f"You received {name}." if holder[0] == "player"
                        else f"{name} is now here." if holder[0] == "location" and holder[1] == here_loc_row
                        else f"{holder[2]} now has {name}." if holder[0] == "npc"
                        else f"{name} now lies in {holder[2]}.")
                elif tool == "move_item":
                    parts = _split_args(args, ("->", "→", " to "))
                    holder = _resolve_holder(parts[1], character, locs, npcs) if parts else None
                    if not (parts and holder):
                        result["ignored"].append(f"move_item {args!r}: unknown item holder or place")
                        continue
                    async with db.execute("SELECT id, name, owner_type, owner_id, properties FROM items WHERE campaign_id = ?",
                                          (campaign_id,)) as cur:
                        every = [dict(r) for r in await cur.fetchall() if anywhere or not _is_evidence(r["properties"])]
                    if not anywhere:
                        # Only what is within reach of this scene can change hands: the player's own things, the floor here,
                        # and what someone present carries. Never a thing another, absent person is holding (an item with
                        # the same name somewhere else must not be taken from its owner without them being there).
                        present_ids = {by_name[n]["id"] for n in here_names if n in by_name}
                        every = [i for i in every if i["owner_type"] == "player"
                                 or (i["owner_type"] == "location" and i["owner_id"] == here_loc_row)
                                 or (i["owner_type"] == "npc" and i["owner_id"] in present_ids)]
                    want = _norm(parts[0])
                    item = next((i for i in every if _norm(i["name"]) == want), None) or \
                        next((i for i in every if want and (want in _norm(i["name"]) or _norm(i["name"]) in want)), None)
                    if not item:
                        result["ignored"].append(f"move_item {args!r}: no such item within reach of this scene")
                        continue
                    if item["owner_type"] == holder[0] and item["owner_id"] == holder[1]:
                        result["ignored"].append(f"move_item {args!r}: already there")     # no change, so no notice
                        continue
                    if (item["owner_type"] == "player" and holder[0] != "player"
                            and not _player_parts_with(item["name"], narration, player_action)):
                        result["ignored"].append(f"move_item {args!r}: the player did not part with it")
                        continue
                    if not anywhere and not _story_moves(item["name"], narration, player_action):
                        result["ignored"].append(f"move_item {args!r}: nothing in this turn shows it moving")
                        continue
                    await db.execute("UPDATE items SET owner_type = ?, owner_id = ?, is_equipped = 0 WHERE id = ?",
                                     (holder[0], holder[1], item["id"]))
                    result["done"].append(f"{item['name']} moved to {holder[2]}")
                    if holder[0] == "player" and item["owner_type"] != "player":
                        result["notices"].append(f"You received {item['name']}.")
                    elif item["owner_type"] == "player" and holder[0] != "player":
                        result["notices"].append(f"You no longer have {item['name']}.")
                    elif holder[0] == "npc":
                        result["notices"].append(f"{holder[2]} now has {item['name']}.")
                    else:
                        result["notices"].append(f"{item['name']} was moved to {holder[2]}.")
                elif tool == "alter_npc":
                    parts = [p.strip() for p in args.split("|", 2)]
                    nm = _match_name(parts[0], [n["name"] for n in npcs if not n["is_protagonist_alias"]]) if parts else None
                    if not (nm and len(parts) == 3 and parts[1] and parts[2]):
                        result["ignored"].append(f"alter_npc {args!r}: expected NAME | FIELD | VALUE with a known NPC")
                        continue
                    done = await _alter_npc(db, campaign_id, character, session_id, by_name[nm], parts[1], parts[2], locs)
                    if done:
                        fld = _ALTER_ALIAS.get(_norm(parts[1]).replace(" ", "_"), _norm(parts[1]).replace(" ", "_"))
                        result["notices"].append(
                            f"{nm} will remember this." if fld == "memory"
                            else f"{nm} has forgotten you." if fld in ("forget", "forget_memories")
                            else f"{nm} is now {parts[2][:40]}." if fld == "location"
                            else f"{nm} has changed ({fld.replace('_', ' ')}).")
                    result["done" if done else "ignored"].append(
                        f"{nm}: {parts[1]} changed" if done else f"alter_npc {args!r}: unknown field or bad value")
                elif tool == "start_combat":
                    from app.world.story_progress import is_asking_for_help
                    if is_asking_for_help(player_action or ""):
                        result["ignored"].append(f"start_combat {args!r}: the player asked for help, not for a fight")
                        continue
                    npc = present(args)
                    if not npc:
                        result["ignored"].append(f"start_combat {args!r}: NPC not here")
                        continue
                    from app.db.repositories.world import WorldStateRepository
                    from app.world.room_fights import authored_fight_waiting
                    # An authored encounter is already waiting here (its creatures are in the bestiary): a fight the narrator
                    # makes up must not replace it, or the real opponents are lost and the player faces whoever was named.
                    waiting = await WorldStateRepository(db).get(campaign_id, f"last_encounter_{character.id}")
                    try:
                        waiting_creatures = bool((json.loads(waiting) if waiting else {}).get("creatures"))
                    except (TypeError, ValueError):
                        waiting_creatures = False
                    if waiting_creatures or await authored_fight_waiting(db, campaign_id, character):
                        result["ignored"].append(f"start_combat {args!r}: an encounter is already waiting here")
                        continue
                    await WorldStateRepository(db).set(
                        campaign_id, f"last_encounter_{character.id}",
                        json.dumps({"id": f"narrated_{npc['id']}", "name": npc["name"], "npc_participant": npc["name"],
                                    "creatures": [], "mandatory": False}))
                    result["combat_offered"] = True
                    result["done"].append(f"combat offered against {npc['name']}")
                    result["notices"].append(f"{npc['name']} moves to attack you. Begin the encounter when you are ready.")
            except Exception as exc:
                logger.warning("Game action %s %r failed: %s", tool, args, exc)
                result["ignored"].append(f"{tool} {args!r}: error {exc}")
        await db.commit()
    if result["done"] or result["ignored"]:
        logger.info("Narrator game actions: done=%s ignored=%s", result["done"], result["ignored"])
    return result


_PROMPT_BLOCK_FULL = """

GAME ACTIONS (hidden from the player)
When what you narrate makes one of these things really happen in the game, add the matching tag on its own line at the very END of your reply, after all of the story text. The game removes the tags before anyone sees or hears them, so never mention, explain, quote or describe a tag in the story, and never use one for something that did not happen in your narration.
  [[move_npc: NAME -> PLACE]]        a person present here leaves for another place (use the exact place name)
  [[npc_follows: NAME]]              a person present here agrees to travel with the player from now on
  [[npc_stays: NAME]]                a person who was travelling with the player stops and stays behind
  [[give_item: NAME -> ITEM]]        a person here hands the player an item that person actually carries
  [[take_item: NAME <- ITEM]]        the player hands a person here an item the player actually carries
  [[npc_attitude: NAME = warmer]]    what the player just did made that person like them more
  [[reveal_clue: one plain sentence]]              the player learned an important fact in this reply
  [[start_combat: NAME]]             a person here physically attacks the player or the player physically attacks them (a blow, a drawn weapon): never for an order, a report, a question or ordinary talk
  [[create_npc: NAME | one-sentence description | PLACE]]   a new person who is not in the game yet appears (PLACE: a room name or "here")
  [[kill_npc: NAME]]                 that person dies right now, as part of what you narrated
  [[create_item: NAME | one-sentence description | PLACE | PRICE]]   a new object comes into existence (PLACE: a room name, "here", "player", or a person's name; PRICE, optional, e.g. 5 gp)
  [[alter_npc: NAME | FIELD | VALUE]]   change anything about a person: appearance, personality, history, voice, goals or secrets (start with + to add), hp, armor_class, str/dex/con/int/wis/cha, location, name, faction, race, alive, memory (they now remember this), forget_memories, knowledge (key = fact), relationship (OTHER NAME: how they stand)
  [[move_item: ITEM -> PLACE]]       an existing object ends up somewhere else (a room name, "here", "player", or a person's name)
  [[web_search: short query]]        ONLY when you truly need a real-world fact you do not know (what a real place, thing, animal or word is). Reply with this tag ALONE and nothing else; the player is asked whether to allow it, and you are then asked to continue. Never use it for anything the story already tells you.
Every object YOU invent in the story (something the player finds, spots, notices or sees lying about) must be created in that same reply with [[create_item: NAME | one-sentence description | here]], using the same name your story text uses. It then lies in the room under LOOT HERE for the player to pick up, so do not hand it to the player yourself. When the player takes an object that lies here, tag [[move_item: NAME -> player]]. give_item is only for something a person here already carries.
Nobody's things change hands without them agreeing: only tag a move OUT of someone's belongings when that person hands it over, sells, trades or gives it in your story (or the player openly takes it by force and they react to it). A person never gives up or loses an item silently, and never one that belongs to someone who is not in the scene.\nEveryone owns things: a person's BELONGINGS line lists everything they carry, and they know it exactly. They can use, show, trade, sell, give or drop any of it, and they may come by new things. Record it: a person picks something up or acquires it with [[move_item: ITEM -> HIS NAME]] (or [[create_item: NAME | description | HIS NAME | PRICE]] for something new, such as a shopkeeper taking in goods); trading with the player uses [[give_item: HIS NAME -> ITEM]] and [[take_item: HIS NAME <- ITEM]]; passing something to another person uses [[move_item: ITEM -> OTHER NAME]]; dropping or leaving something uses [[move_item: ITEM -> here]].
Use the exact names from this prompt. At most three tags per reply; most replies need none. Do not use tags for anything else.
If a person says they are going somewhere ("I'll head to the bridge") and the story has them leave, use [[move_npc: NAME -> PLACE]]; npc_follows is only for someone who agrees to travel WITH the player.
If two or more people leave together, name them all in one tag: [[move_npc: Teo Toscani, Hunter Beck -> The Bridge]].
A tag records something that physically HAPPENS in your narration. Telling the player where to go, what is available, or what they could do is NOT an action: never tag a person for moving, following, giving or dying unless your story text shows that person doing it. Answering a question about an item or a place needs no tag. Never write meta replies such as "Narrator: ..."; always answer inside the story."""


def prompt_block(off: "set[str] | frozenset[str] | None" = None) -> str:
    """The GAME ACTIONS instructions for the narrator, without the tools a campaign switched off."""
    off = set(off or ())
    if not off:
        return _PROMPT_BLOCK_FULL
    kept = []
    for line in _PROMPT_BLOCK_FULL.split("\n"):
        m = re.match(r"\s*\[\[(\w+):", line)
        if m and m.group(1) in off:
            continue
        if "create_item" in off and line.startswith("Every object YOU invent"):
            continue
        kept.append(line)
    return "\n".join(kept)


PROMPT_BLOCK = _PROMPT_BLOCK_FULL


async def tools_off_for_campaign(campaign_id: int | None) -> set[str]:
    """Tools this campaign's yaml turns off (`narrator_tools_off: [reveal_clue, npc_attitude]`). Never raises."""
    if not campaign_id:
        return set()
    from app.world.improvisation import BOOK_ONLY_OFF, allows_improvisation
    strict = set() if await allows_improvisation(campaign_id) else set(BOOK_ONLY_OFF)
    try:
        import yaml
        from pathlib import Path
        from app.config import get_config
        from app.world.scene_art import get_campaign_template_name
        async with get_db() as db:
            template = await get_campaign_template_name(db, campaign_id)
        if not template:
            return strict
        data = yaml.safe_load((Path(get_config().campaigns_path) / template / "campaign.yaml").read_text(encoding="utf-8")) or {}
        return strict | {str(t) for t in (data.get("narrator_tools_off") or []) if str(t) in TOOLS}
    except Exception:
        return strict
