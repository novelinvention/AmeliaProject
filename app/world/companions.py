"""Companion requests -- a player asking a co-located NPC to travel with
them, or asking a current traveling companion to stay behind, resolved by
a bounded LLM judgment call grounded in that NPC's own personality/goals/
secrets and their real relationship history with the player. Deterministic
code (this module) does target resolution and applies the actual
travels_with_player change; the LLM call (prompts/companion_request_
judgment.txt) only ever decides yes/no and a one-sentence in-character
reason -- same "narrator never decides, only narrates" split as the rest
of this codebase's mechanics (e.g. app/world/theft.py's steal resolution,
which this module's shape deliberately mirrors).

travels_with_player itself is not new (app.models.character.NPCCreate,
app/world/world_engine.py's relocate_traveling_npcs) -- until this module,
it was only ever set once, by the campaign author, at import time. This
is the missing piece that lets a PLAYER'S in-game request toggle it.
"""
from __future__ import annotations
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.character import NPCRepository
from app.world.world_engine import is_quoted_speech

logger = logging.getLogger(__name__)

# "leave" is checked first: a line like "join me, but you should stay
# here, Sam" would otherwise match the join pattern's "join me" fragment
# too, and the trailing clause is the one that actually names the intent.
_LEAVE_PATTERN = re.compile(
    r"\b(stay (here|behind)|go on without (me|us)|leave (me|us)|"
    r"part ways|you should stay|wait here|i'll go alone|we'll go alone|"
    r"go back|head back without (me|us))\b",
    re.IGNORECASE,
)
_JOIN_PATTERN = re.compile(
    r"\b(come with (me|us)|join (me|us)|travel with (me|us)|"
    r"will you (come|join)|come along|accompany (me|us)|follow (me|us)|walk with (me|us)|"
    r"come on|tag along|let'?s (go|head|move|walk|get going)|(go|head|walk) with (me|us))\b",
    re.IGNORECASE,
)


_VISIT = re.compile(r"\b(?:will you come|come along|come)\s+(?:and|to)\s+(?:see|look|visit|meet|hear)\b", re.IGNORECASE)


def detect_companion_request(player_action: str) -> str | None:
    """'join', 'leave', or None. Quoted speech is never treated as a real
    request -- same guard app/world/theft.py's is_steal_intent uses, for
    the same reason: a line of dialogue ABOUT asking someone to come along
    ("She begged him to come with them") is not the player themselves
    making the request."""
    if is_quoted_speech(player_action):
        return None
    if _LEAVE_PATTERN.search(player_action):
        return "leave"
    # "Will you come and see my garden?" asks for a visit, not for them to join the party.
    if _JOIN_PATTERN.search(_VISIT.sub(" ", player_action)):
        return "join"
    return None


async def resolve_companion_request(
    campaign_id: int, character: Any, player_action: str, request_type: str, llm: Any,
) -> dict[str, Any] | None:
    """Resolve a detected companion request against whoever is actually
    co-located with `character` right now.

    Target resolution mirrors app/world/theft.py's resolve_steal exactly:
    an NPC named in the action text wins; failing that, if there is
    exactly one eligible candidate present, they're the target by
    default; more than one un-named candidate is too ambiguous to guess
    and returns None so the turn just narrates normally instead.

    Eligibility is direction-specific: a "join" request can only be asked
    of someone not already traveling with the party; a "leave" request
    only makes sense for someone who currently is. This also means the
    common case (an NPC who isn't a companion at all, asked to "leave")
    correctly resolves to nothing here, rather than misfiring on a
    coincidental phrase.

    Returns None when there's nothing to resolve (no eligible/resolvable
    target). Otherwise a dict describing what happened -- {npc_name,
    request_type, agreed, reason} -- for the caller to fold into this
    turn's narration context, the same way app/world/theft.py's
    steal_results_str already works.
    """
    async with get_db() as db:
        npc_repo = NPCRepository(db)
        from app.world.chapters import filter_present_npcs
        npcs_here = [
            n for n in await npc_repo.list_for_campaign(campaign_id)
            if n.is_alive and n.location == character.current_location
        ]
        npcs_here = await filter_present_npcs(db, campaign_id, npcs_here)

    if request_type == "join":
        candidates = [n for n in npcs_here if not n.travels_with_player]
    else:
        candidates = [n for n in npcs_here if n.travels_with_player]
    if not candidates:
        return None

    action_lower = player_action.lower()
    named = [n for n in candidates if n.name.lower() in action_lower]
    if named:
        target = named[0]
    elif len(candidates) == 1:
        target = candidates[0]
    else:
        return None

    from app.agents.npc_agent import NPCAgent
    context = await NPCAgent().build_companion_judgment_context(target.id, character.id)
    if not context:
        return None

    # Someone hostile to the player does not agree to come along, whatever the model might say.
    if request_type == "join" and await _is_hostile(target.id, character.id):
        agreed, reason = False, "is hostile towards them and refuses outright."
    else:
        agreed, reason = await _judge_companion_request(
            llm, context, request_type, character.name, player_action,
        )

    if agreed:
        async with get_db() as db:
            await db.execute(
                "UPDATE npcs SET travels_with_player = ? WHERE id = ?",
                (1 if request_type == "join" else 0, target.id),
            )
            await db.commit()

    return {
        "npc_name": target.name,
        "request_type": request_type,
        "agreed": agreed,
        "reason": reason,
    }


async def _is_hostile(npc_id: int, character_id: int) -> bool:
    from app.world.attitude import attitude_for_npc
    async with get_db() as db:
        att = await attitude_for_npc(db, npc_id, character_id)
    return att["known"] and att["level"] <= -2


async def _judge_companion_request(
    llm: Any, context: dict[str, Any], request_type: str,
    character_name: str, player_action: str,
) -> tuple[bool, str]:
    """The one LLM call this whole mechanic makes: given this NPC's own
    profile and their established relationship with the player, would
    they actually agree? Fails closed (agreed=False, a generic in-
    character-neutral reason) on ANY error -- an NPC declining is always
    a safe, unsurprising outcome; silently granting party membership on a
    parse failure would not be."""
    import json
    from app.llm.prompt_loader import load_prompt
    from app.agents.npc_agent import _join_text

    personality = context.get("personality") or {}
    if isinstance(personality, dict):
        personality_text = personality.get("traits") or "—"
    else:
        personality_text = str(personality).strip() or "—"

    prompt = load_prompt("companion_request_judgment.txt").format(
        npc_name=context["name"],
        race=context.get("race", "Human"),
        npc_class=context.get("npc_class", ""),
        personality=personality_text,
        goals=_join_text(context.get("goals")) or "—",
        secrets=_join_text(context.get("secrets"), limit=2) or "—",
        relationship_summary=context.get("relationship_summary", ""),
        request_type=request_type,
        character_name=character_name,
        player_action=player_action,
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}])
        m = re.search(r"\{[\s\S]*\}", raw or "")
        if not m:
            raise ValueError("no JSON object in response")
        data = json.loads(m.group())
        agreed = bool(data.get("agrees"))
        reason = str(data.get("reason", "")).strip()
        if not reason:
            reason = "declines, for reasons of their own." if not agreed else "agrees."
        return agreed, reason
    except Exception as exc:
        logger.warning("Companion request judgment call failed: %s", exc)
        return False, "hesitates and doesn't commit either way."


# ---- sending someone away: "Hunter, go to the bridge" ---------------------------------------------------------
_GO_PHRASE = re.compile(
    r"\b(go|head|report|proceed|return|move|walk|run|get)\b[^.?!]{0,15}?\b(to|back to|over to|into|toward|towards)\b"
    r"|\bmeet (me|us) (at|in|on)\b", re.IGNORECASE)
_DIRECTIVE = re.compile(r"\b(tell|ask|order|have|send|want|need|get|please)\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"^\W*(i|i'll|i'm|we|we'll|let'?s)\b", re.IGNORECASE)


def detect_send_request(player_action: str, npc_names: list[str]) -> list[str]:
    """Names of NPCs the player is TELLING to go somewhere ("Hunter, go to the bridge", "tell Teo to head to the
    mech bay"). Empty when the player is only describing their own movement or the line is quoted speech."""
    if is_quoted_speech(player_action) or not _GO_PHRASE.search(player_action):
        return []
    low = player_action.lower()
    named = [n for n in npc_names
             if n.lower() in low or (n.split()[0].lower() in re.findall(r"[a-z']+", low) and len(n.split()[0]) > 2)]
    if not named:
        return []
    vocative = any(re.match(rf"^\W*(?:ok(?:ay)?,?\s+|hey,?\s+)?{re.escape(n.split()[0].lower())}\b[,:]", low) for n in named)
    if _FIRST_PERSON.match(player_action) and not _DIRECTIVE.search(player_action):
        return []
    if not (vocative or _DIRECTIVE.search(player_action) or not _FIRST_PERSON.match(player_action)):
        return []
    return named


async def resolve_send_request(campaign_id: int, character: Any, player_action: str, llm: Any) -> dict[str, Any] | None:
    """Ask each named NPC standing here whether they will go to the place the action names (the same bounded,
    profile-grounded judgment call as a join request), and move only those who agree.
    Returns {location_name, went: [names], refused: [(name, reason)]} or None."""
    from app.agents.narrator import find_mentioned_far_location
    from app.agents.npc_agent import NPCAgent
    async with get_db() as db:
        npc_repo = NPCRepository(db)
        from app.world.chapters import filter_present_npcs
        here = [n for n in await npc_repo.list_for_campaign(campaign_id)
                if n.is_alive and n.location == character.current_location]
        here = await filter_present_npcs(db, campaign_id, here)
        names = detect_send_request(player_action, [n.name for n in here])
        if not names:
            return None
        async with db.execute("SELECT location_id, name FROM locations WHERE campaign_id = ?", (campaign_id,)) as cur:
            locs = [dict(r) for r in await cur.fetchall()]
    dest = find_mentioned_far_location(locs, character.current_location, set(), player_action)
    if not dest:
        return None
    went, refused = [], []
    for n in here:
        if n.name not in names:
            continue
        context = await NPCAgent().build_companion_judgment_context(n.id, character.id)
        agreed, reason = (False, "hesitates and doesn't commit either way.")
        if context:
            agreed, reason = await _judge_companion_request(llm, context, "go", character.name, player_action)
        if agreed:
            went.append(n)
        else:
            refused.append((n.name, reason))
    if went:
        async with get_db() as db:
            for n in went:
                await db.execute("UPDATE npcs SET location = ?, travels_with_player = 0 WHERE id = ?",
                                 (dest["location_id"], n.id))
            await db.commit()
    return {"location_name": dest["name"], "went": [n.name for n in went], "refused": refused}


# ---- the narration is authoritative: if it says an NPC goes somewhere, they go -----------------------------------
_MOVE_VERB = re.compile(
    r"\b(?:head(?:s|ed|ing)?|go(?:es|ing)?|went|walk(?:s|ed|ing)?|hurr(?:y|ies|ied|ying)|leav(?:e|es|ing)|left|"
    r"depart(?:s|ed|ing)?|makes? (?:his|her|their) way|sets? off|set off|stride[sd]?|jog(?:s|ged|ging)?|"
    r"rush(?:es|ed|ing)?|return(?:s|ed|ing)?|will meet|meets?|proceed(?:s|ed|ing)?|report(?:s|ed|ing)? to|"
    r"move[sd]?|moving)\b", re.IGNORECASE)
_TOWARD = re.compile(r"\b(?:to|toward|towards|for|into|back to|over to)\b", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:not|never|refuses?|refused|declines?|declined|won'?t|wouldn'?t|doesn'?t|didn'?t|can'?t)\b|n't\b",
                      re.IGNORECASE)


_INTENT = re.compile(
    r"\b(?:i'?ll|i will|i shall|i'?m going to|i am going to|i'?m heading|i am heading|i'?m off to|i'?m headed|i am headed|"
    r"i'?ll be (?:going|heading)|let me (?:go|head)|i must (?:go|head|return)|i should (?:go|head|return)|"
    r"i(?:'ll| will) (?:go|head|return|walk|report|get back|make my way))\b[^.?!]{0,30}?"
    r"\b(?:to|toward|towards|back to|into|for)\b", re.IGNORECASE)


def narrated_npc_moves(text: str, npc_names: list[str], locations: list[dict], current_location_id: str) -> list[tuple[str, str]]:
    """[(npc name, destination location_id)] for NPCs the narration itself sends somewhere ("Hunter heads for the
    bridge"). Quoted speech is ignored; the NPC must come before the movement verb (so "looking toward Kelulen Rosarka"
    never moves Paul); a negated sentence ("refuses to go") moves nobody."""
    from app.agents.narrator import find_mentioned_far_location
    if not text or not npc_names:
        return []
    out: dict[str, str] = {}
    # An NPC who SAYS they are going somewhere ("I'll return to the bridge") is going: the speaker of that quote moves.
    try:
        from app.core.dialogue_split import split_dialogue
        for seg in split_dialogue(text, npc_names):
            if seg.role != "speaker" or seg.speaker not in npc_names:
                continue
            line = seg.text
            if _INTENT.search(line) and not _NEGATED.search(line) and not line.rstrip().endswith("?"):
                dest = find_mentioned_far_location(locations, current_location_id, set(), line[_INTENT.search(line).end():])
                if dest:
                    out[seg.speaker] = dest["location_id"]
    except Exception:
        pass
    plain = re.sub(r"[\"“][^\"”]*[\"”]", " ", text)
    for sent in re.split(r"(?<=[.!?])\s+|\n+", plain):
        mv = _MOVE_VERB.search(sent)
        if not mv or _NEGATED.search(sent):
            continue
        tail = sent[mv.end():]
        if not _TOWARD.search(tail):
            continue
        dest = find_mentioned_far_location(locations, current_location_id, set(), tail)
        if not dest:
            continue
        head = sent[:mv.start()].lower()
        for name in npc_names:
            words = [w for w in name.lower().split() if len(w) > 2]
            if name.lower() in head or any(re.search(rf"\b{re.escape(w)}\b", head) for w in words):
                out[name] = dest["location_id"]
    return list(out.items())


async def apply_narrated_moves(campaign_id: int, current_location_id: str, text: str, npc_names: list[str]) -> list[tuple[str, str]]:
    """Move every NPC the finished narration sent somewhere. Returns the (name, location_id) pairs applied."""
    async with get_db() as db:
        async with db.execute("SELECT location_id, name FROM locations WHERE campaign_id = ?", (campaign_id,)) as cur:
            locs = [dict(r) for r in await cur.fetchall()]
        moves = narrated_npc_moves(text, npc_names, locs, current_location_id)
        for name, lid in moves:
            await db.execute(
                "UPDATE npcs SET location = ?, travels_with_player = 0 WHERE campaign_id = ? AND name = ? AND location = ?",
                (lid, campaign_id, name, current_location_id))
        if moves:
            await db.commit()
    return moves


# ---- an all-hands call: "I use the intercom to order everyone to the bridge" -------------------------------------
_EVERYONE = re.compile(
    r"\b(?:all hands|everyone|everybody|all (?:of )?(?:you|the crew|crew|personnel|staff)|the (?:entire |whole )?crew|"
    r"entire crew|whole crew|ship-?wide|over the (?:intercom|pa|comm))\b", re.IGNORECASE)
_SUMMON = re.compile(r"\b(?:summon|call|order|send|bring|report|come|gather|assemble|muster|head|go|get|meet|convene|rendezvous)\b", re.IGNORECASE)


def detect_broadcast_summon(player_action: str) -> bool:
    """True for an order to everybody ("all hands to the bridge", "summon the whole crew over the intercom")."""
    if not player_action or is_quoted_speech(player_action):
        return False
    return bool(_EVERYONE.search(player_action) and _SUMMON.search(player_action)) or bool(
        re.search(r"\b(?:intercom|\bpa\b|loudspeaker|comm(?:s)? system)\b", player_action, re.I)
        and re.search(r"\b(?:summon|call|order|tell|ask|get)\b", player_action, re.I) and _SUMMON.search(player_action))


async def resolve_broadcast_summon(campaign_id: int, character: Any, player_action: str) -> dict[str, Any] | None:
    """Everyone else in the same kind of place (every room of the ship, say) comes to the named room, or to the
    player's own room for "to me" / "here". Returns {location_name, went, here} or None."""
    if not detect_broadcast_summon(player_action):
        return None
    from app.agents.narrator import _place_norm
    async with get_db() as db:
        async with db.execute("SELECT location_id, name, location_type FROM locations WHERE campaign_id = ?",
                              (campaign_id,)) as cur:
            locs = [dict(r) for r in await cur.fetchall()]
        text = f" {_place_norm(player_action)} "
        dest, best = None, 0
        for loc in locs:
            names = {loc["name"], loc["name"].split(", ", 1)[-1]}
            for nm in list(names):
                names.add(re.sub(r"^(?:the|a|an)\s+", "", nm.strip(), flags=re.I))
            for nm in names:
                c = _place_norm(nm)
                if len(c) >= 4 and f" {c} " in text and len(c) > best:
                    dest, best = loc, len(c)
        if dest is None and re.search(r"\b(?:here|to me|my (?:room|location|position)|where i am)\b", player_action, re.I):
            dest = next((l for l in locs if l["location_id"] == character.current_location), None)
        if dest is None:
            return None
        zone = {l["location_id"] for l in locs if l["location_type"] == dest["location_type"]}
        npcs = await NPCRepository(db).list_for_campaign(campaign_id)
        from app.world.chapters import filter_present_npcs
        npcs = await filter_present_npcs(db, campaign_id, [n for n in npcs if n.is_alive and not n.is_protagonist_alias])
        went = [n for n in npcs if n.location in zone and n.location != dest["location_id"]]
        for n in went:
            await db.execute("UPDATE npcs SET location = ?, travels_with_player = 0 WHERE id = ?",
                             (dest["location_id"], n.id))
        await db.commit()
    if not went:
        return None
    return {"location_name": dest["name"], "went": [n.name for n in went],
            "here": dest["location_id"] == character.current_location}
