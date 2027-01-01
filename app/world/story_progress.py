"""Deterministic story progression, and the explicit "what to do next" hint
that story mode needs.

WHY THIS EXISTS
---------------
Two gaps found while acting on playtest feedback (2026-07-29):

1. Nothing advanced a quest stage during play. `advance_quest_stage` existed
   but its only caller was an admin API endpoint, so `current_stage` sat at 0
   for an entire session no matter what the player did. Any hint derived from
   it would therefore have said the same thing forever.

2. The hint itself was written to be deliberately vague -- its prompt says
   "do not flatly announce the full answer -- point toward it". That is the
   right instinct for a puzzle module and the wrong one for story mode, where
   the player is following a known narrative and being lost is not a puzzle,
   it is a dead end.

DESIGN: DECLARED TRIGGERS, NOT INFERENCE
----------------------------------------
A stage advances when a `advance_when` trigger it declares is satisfied by
observable state -- the location the character is in, the NPC they just held
a conversation with, an item they hold, the chapter the story has reached.

The alternative, inferring completion by matching a stage's prose against the
turn's narration, was rejected: this codebase has repeatedly measured that
kind of fuzzy text matching producing false positives, and a wrongly-advanced
story cannot be walked back by the player.

Triggers are OR, not AND. A player stuck one stage behind is a worse failure
than a story that moves half a beat early, and OR keeps augaromong cheap --
most stages need exactly one condition.

Campaigns with no `advance_when` anywhere behave exactly as before: the
progression call is a no-op and the hint falls back to the LLM nudge.
"""

from __future__ import annotations

import difflib
import json
import re
import logging
from dataclasses import dataclass, field, replace
from typing import Any

logger = logging.getLogger(__name__)

#: Recognised trigger keys. Anything else in an `advance_when` block is
#: ignored rather than treated as unsatisfiable -- an unknown key is an
#: augaromong typo, and failing closed there would silently wedge the story.
#: `encounter` narrows `location` the same way `topic` narrows `talked_to`
#: -- not a trigger on its own, just which specific mandatory encounter
#: (by id) that location's arrival is gated on when more than one shares
#: the same location_id (see _location_has_unresolved_mandatory_encounter).
TRIGGER_KEYS = ("location", "talked_to", "topic", "has_item", "chapter", "encounter")
#: Not a trigger but a modifier of `talked_to`: the number of exchanges with that person (each message that matches
#: the trigger counts) before the beat completes -- a scene that lasts, instead of ending on the first "hello".
MIN_EXCHANGES_KEY = "min_exchanges"


def is_story_mode(settings: dict[str, Any] | None) -> bool:
    """Story-mode campaigns are the ones imported from prose.

    `protagonist_name` is the marker: the story importer sets it (the player
    steps into a character who already exists in the book), and module
    imports never do. Checked instead of `chapters` because two story
    campaigns -- an example novel and the Hunter import -- have a protagonist but no
    chapter list.
    """
    if not isinstance(settings, dict):
        return False
    return bool(str(settings.get("protagonist_name") or "").strip())


async def campaign_is_story_mode(db, campaign_id: int) -> bool:
    """is_story_mode against the campaigns row.

    Reads `settings` straight from the table because the Campaign pydantic
    model does not carry it -- the repository drops the column. Same approach
    as app/world/chapters.py's get_campaign_chapters, which needs the same
    field for the same reason.
    """
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    try:
        return is_story_mode(json.loads(row["settings"] or "{}"))
    except (TypeError, ValueError):
        return False


@dataclass
class TurnContext:
    """What was observably true on the turn just taken."""
    location_id: str = ""
    talked_to: str = ""          #: NPC name, from the narrator's conversation tracking
    #: The player's own words this turn. `topic` triggers are matched as a
    #: SUBSTRING of this rather than compared for equality -- the caller has
    #: the raw action ("I ask Pip what the conch is for"), not a tidy topic
    #: key, and demanding equality would mean no topic trigger ever fired.
    topic: str = ""
    items_held: list[str] = field(default_factory=list)
    chapter: str = ""            #: current chapter title, if the campaign uses them

    def _norm_items(self) -> set[str]:
        return {str(i).strip().lower() for i in self.items_held if str(i).strip()}


def _matches(value: Any, actual: str) -> bool:
    """Case-insensitive compare that accepts a single value or a list."""
    actual_l = (actual or "").strip().lower()
    if not actual_l:
        return False
    candidates = value if isinstance(value, list) else [value]
    return any(str(c).strip().lower() == actual_l for c in candidates)


def _min_exchanges(advance_when: dict[str, Any] | None) -> int:
    try:
        return max(0, int((advance_when or {}).get(MIN_EXCHANGES_KEY) or 0))
    except (TypeError, ValueError):
        return 0


def exchange_completes(advance_when: dict[str, Any] | None, ctx: "TurnContext", exchanges_so_far: int) -> bool:
    """Would THIS message complete the beat, counting `min_exchanges`? (the read-only twin of advance_story's rule, used
    by the narrator before it writes the reply)"""
    need = _min_exchanges(advance_when)
    if not need:
        return stage_satisfied(advance_when, ctx)
    base = {k: v for k, v in (advance_when or {}).items() if k != MIN_EXCHANGES_KEY}
    return stage_satisfied(base, ctx) and exchanges_so_far + 1 >= need


def _mentions(value: Any, text: str) -> bool:
    """True when any candidate appears as a substring of `text`.

    Used only for `topic`, where the observed value is the player's whole
    sentence rather than a single identifier.
    """
    text_l = (text or "").strip().lower()
    if not text_l:
        return False
    candidates = value if isinstance(value, list) else [value]
    # From the start of a word: "cross" is in "crossing", not in "across".
    return any(re.search(r"(?<![a-z])" + re.escape(str(c).strip().lower()), text_l) for c in candidates if str(c).strip())


#: `request: true` on a talked_to trigger: the beat is something ASKED of them, so a taunt or remark that merely names
#: the topic ("I bet you are too scared to jump that") does not do it.
_REQUEST_RE = re.compile(
    r"\?|\b(?:please|ask|talk to|tell|can (?:you|we|he|she|they)|could (?:you|we)|will you|would you|let'?s|we need|help)\b"
    r"|^(?:[\w' ]+,\s*)?(?:build|make|take|carry|jump|chop|save)\b", re.IGNORECASE)


#: "I will not sail with you" names the topic only to turn it down.
_DECLINE = (r"(?:\b(?:i|we)\s+(?:will not|won'?t|would not|wouldn'?t|shall not|shan'?t|do not want to|don'?t want to|refuse to|"
            r"am not going to|never)|\b(?:i'?m not|i am not|ignore|forget(?: about)?|never mind|not going to))"
            r"\s+(?!you\b)(?:(?!(?:until|unless|without|sure|certain)\b)[\w']+\s+){0,6}")


#: "I eat the letters" names the thing to destroy it, not to show or discuss it.
_NONE_OF = r"\bno\s+(?:more\s+)?"      # "go away, no carols"
_SPOIL = (r"\bi\s+(?:will\s+)?(?:eat|burn|tear up|tear|rip up|rip|destroy|swallow|throw away|shred|lick)\s+"
          r"(?:(?:the|my|these|those|all|[\w-]+'s)\s+){0,3}")


def _declines(value: Any, text: str) -> bool:
    candidates = value if isinstance(value, list) else [value]
    text_l = (text or "").lower().replace("\u2019", "'")
    return any(re.search(pre + re.escape(str(c).strip().lower()), text_l)
               for c in candidates if str(c).strip() for pre in (_DECLINE, _SPOIL, _NONE_OF))


def _without_address(text: str, who: Any) -> str:
    """'Curdie, do you like it here?' without the 'Curdie,': calling someone by name says nothing about the subject."""
    m = re.match(r"\s*((?:(?:mr|mrs|ms|dr)\.\s*)?[^,?.!]{1,40}),", text or "", re.IGNORECASE)
    names = who if isinstance(who, list) else [who]
    words = {w for n in names for w in str(n).lower().split() if len(w) > 2 and w not in ("the", "mr.", "mrs.")}
    return text[m.end():] if m and words & set(m.group(1).lower().split()) else (text or "")


def in_place(advance_when: dict[str, Any] | None, ctx: TurnContext) -> bool:
    """`at: <location id>` limits a trigger to that room: unlike `location`, it is never enough on its own."""
    at = advance_when.get("at") if isinstance(advance_when, dict) else None
    return not at or _matches(at, ctx.location_id)


def stage_satisfied(
    advance_when: dict[str, Any] | None, ctx: TurnContext,
    location_has_pending_mandatory_encounter: bool = False,
) -> bool:
    """True when any declared trigger is satisfied by `ctx`.

    An empty or absent block is never satisfied -- a stage with no trigger
    simply doesn't auto-advance, which is how a campaign opts out of this
    whole mechanism.

    A `location` trigger is deliberately NOT satisfied by merely standing
    there while that same location still has an unconsumed mandatory
    on_enter encounter (location_has_pending_mandatory_encounter) -- see
    advance_story's own docstring for the real incident this guards
    against. Only the location trigger is gated this way: `talked_to`/
    `has_item`/`chapter` triggers are unaffected, since none of them can
    be satisfied merely by arriving somewhere.
    """
    if not isinstance(advance_when, dict) or not advance_when:
        return False
    if not in_place(advance_when, ctx):
        return False

    if (
        _matches(advance_when.get("location"), ctx.location_id)
        and not location_has_pending_mandatory_encounter
    ):
        return True
    if _matches(advance_when.get("chapter"), ctx.chapter):
        return True

    if "has_item" in advance_when:
        want = advance_when["has_item"]
        wanted = want if isinstance(want, list) else [want]
        held = ctx._norm_items()
        if any(str(w).strip().lower() in held for w in wanted):
            return True

    if "talked_to" in advance_when:
        if _matches(advance_when["talked_to"], ctx.talked_to):
            # `topic` NARROWS talked_to rather than standing alone: "talked to
            # Pip about the conch" is one condition, not two independent
            # ones, so a chat about the weather can't tick off a plot beat.
            if advance_when.get("request") and not _REQUEST_RE.search((ctx.topic or "").strip()):
                return False
            required_topic = advance_when.get("topic")
            if required_topic is None:
                return True
            said = _without_address(ctx.topic, advance_when["talked_to"])
            if _mentions(required_topic, said) and not _declines(required_topic, said):
                return True

    return False


#: A quest in one of these states has no unfinished work left in it. Its
#: stages are RESOLVED even when not individually flagged complete.
_SETTLED_QUEST_STATUS = ("completed", "failed")


def story_progress_counts(quests: list[Any]) -> tuple[int, int]:
    """(resolved beats, total beats) for the player-facing progress badge.

    The denominator is everything that has to be settled for the story to be
    finished, and it does not move. Two decisions follow from that:

    * Counts STAGES, not quests, because a stage is what one hint asks for
      and therefore what the player experiences as a single step. Seven
      quests reading "2/7" would badly understate someone twenty of
      thirty-eight beats in.

    * A FAILED quest's remaining stages count as resolved. They can never be
      completed -- QuestRepository.fail() is terminal -- so leaving them
      merely unfinished would strand the badge below 100% for the rest of the
      campaign with nothing the player could do about it. Dropping them from
      the total instead would shrink the denominator mid-story, which reads
      as the goal moving. A failed quest is a story OUTCOME, not an
      outstanding task: in this novel, failing to keep the signal fire
      alight is the plot, not a missed objective.
    """
    done = total = 0
    for quest in quests:
        stages = _stage_field(quest, "stages") or []
        current = _stage_field(quest, "current_stage", 0) or 0
        settled = str(_stage_field(quest, "status", "") or "").lower() \
            in _SETTLED_QUEST_STATUS
        for i, stage in enumerate(stages):
            total += 1
            # Done if the quest is settled, the stage is flagged complete, or
            # the quest has moved past it. advance_story sets the flag AND
            # current_stage, but a quest advanced through the admin endpoint
            # only moves current_stage.
            if settled or _stage_field(stage, "completed", False) or i < current:
                done += 1
    return done, total


def _beat_key(quest_pos: int, stage_index: int, stage: Any) -> tuple[int, int, int]:
    """Sort key placing a stage in the campaign's single global sequence.

    An explicit `order:` on the stage wins. Stages without one fall back to
    (quest position, stage index), which keeps a campaign that has authored no
    ordering at all deterministic instead of dict-ordered -- it just won't
    interleave its quests. Unordered stages sort AFTER ordered ones so a
    half-authored campaign still leads with the beats it did order.
    """
    order = None
    if isinstance(stage, dict):
        order = stage.get("order")
    else:
        order = getattr(stage, "order", None)
    if isinstance(order, int):
        return (0, order, stage_index)
    return (1, quest_pos, stage_index)


def _stage_field(stage: Any, name: str, default: Any = None) -> Any:
    """Read a field off a stage that may be a dict (DB row) or a model."""
    if isinstance(stage, dict):
        return stage.get(name, default)
    return getattr(stage, name, default)


def ordered_beats(quests: list[Any]) -> list[tuple[Any, int, Any]]:
    """(quest, stage_index, stage) for every INCOMPLETE stage, in story order.

    Only a quest's own current stage onward is eligible: a quest tracks its
    own progress with `current_stage`, and re-offering a stage it has already
    passed would walk the story backwards.
    """
    beats: list[tuple[tuple[int, int, int], Any, int, Any]] = []
    for quest_pos, quest in enumerate(quests):
        stages = _stage_field(quest, "stages") or []
        current = _stage_field(quest, "current_stage", 0) or 0
        for i, stage in enumerate(stages):
            if i < current or _stage_field(stage, "completed", False):
                continue
            beats.append((_beat_key(quest_pos, i, stage), quest, i, stage))
    beats.sort(key=lambda b: b[0])
    return [(q, i, st) for _, q, i, st in beats]


def current_beat(quests: list[Any]) -> tuple[Any, int, Any] | None:
    """The ONE beat the player should be working on, or None.

    The story is a single ordered sequence, not seven parallel checklists:
    showing every active quest's current objective at once (which is what the
    first version did) put all of Chapter One on screen simultaneously and
    told the player nothing about what came first.
    """
    beats = ordered_beats(quests)
    return beats[0] if beats else None


async def get_current_beat_order(db, campaign_id: int) -> int | None:
    """The current global beat's own `order` value, or None if there is no
    active quest/beat at all (no story authored, or every quest settled).

    Used by app/world/chapters.py's npc_beat_gate_passes -- a finer-
    grained sibling to the chapter gate, keyed to quest-beat order rather
    than chapter, for NPCs whose own quest hasn't come up yet. Movement
    itself is deliberately NOT gated this way: a strict per-location
    beat-order lock was tested against real campaign data and found to
    deadlock outright (a location an EARLIER beat needs can sit
    physically AFTER one only a LATER beat needs on a linear map, so
    locking the later one can permanently stall the earlier one). Gating
    NPC presence instead sidesteps that entirely, since it never touches
    movement or the chain's own topology.
    """
    async with db.execute(
        "SELECT id, name, stages, current_stage FROM quests "
        "WHERE campaign_id = ? AND status = 'active' ORDER BY id",
        (campaign_id,),
    ) as cur:
        rows = await cur.fetchall()

    quests: list[dict[str, Any]] = []
    for row in rows:
        try:
            stages = json.loads(row["stages"] or "[]")
        except (TypeError, ValueError):
            continue
        quests.append({
            "id": row["id"], "name": row["name"],
            "stages": stages, "current_stage": row["current_stage"],
        })

    beat = current_beat(quests)
    if beat is None:
        return None
    _quest, _idx, stage = beat
    order = _stage_field(stage, "order")
    return order if isinstance(order, int) else None


async def _talked_to_target_is_permanently_unreachable(
    db, campaign_id: int, value: Any,
) -> bool:
    """True if EVERY NPC name in an advance_when.talked_to value (a single
    name or a list of acceptable ones) is confirmed dead -- meaning this
    stage's only way to complete is now permanently blocked, since a dead
    NPC can never appear in npcs_here and therefore never in
    _active_conversations/TurnContext.talked_to.

    Fails open (treats the stage as satisfied) rather than leaving the
    story stuck forever -- same "a missed check costs nothing, a
    permanent block costs everything" reasoning as
    _location_has_unresolved_mandatory_encounter's own unknown-encounter-id
    case. Confirmed real: "Accept the contract from Corvin" stayed
    required after Corvin was killed in an earlier, unrelated encounter
    (a valid, fully-authored combat outcome), permanently blocking a
    second, independent quest that also needed him alive.

    An UNKNOWN name (no NPC by that name exists at all) does NOT count as
    unreachable here -- that is a data/typo problem worth surfacing, not
    something to silently paper over the same way a confirmed death is.
    Only definite confirmation of death fails this open.
    """
    candidates = value if isinstance(value, list) else [value]
    names = [str(c).strip() for c in candidates if str(c).strip()]
    if not names:
        return False
    for name in names:
        async with db.execute(
            "SELECT is_alive FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
            (campaign_id, name),
        ) as cur:
            row = await cur.fetchone()
        if not row or row["is_alive"]:
            return False
    return True


async def _location_has_unresolved_mandatory_encounter(
    db, campaign_id: int, location_id: str, encounter_id: str | None = None,
) -> bool:
    """True if `location_id` still holds an unresolved on_enter, mandatory
    (default True, matching app/api/world.py's own triggered_encounter.get(
    "mandatory", True)) encounter (enc.get("resolved") is falsy) this
    stage's own beat actually cares about.

    Checks `resolved`, NOT `consumed` -- consumed is set the instant the
    encounter is NARRATED (WorldEngine.mark_encounter_consumed, so the
    on_enter ambush doesn't get re-described every time the player looks
    around), while `resolved` is set only once the player actually wins
    the fight or succeeds at its alt_approach (WorldEngine.
    mark_encounter_resolved). Confirmed real: checking `consumed` here
    let "Defend yourself against the sudden assault in the tavern"
    complete the moment the brawl was narrated, with the fight itself
    never begun -- exactly the bug this whole function exists to prevent,
    just gated on the wrong flag.

    When `encounter_id` is given (advance_when's own "encounter" key,
    set by tools/import_adventure.py's generate_missing_encounter_stages
    for every stage it generates), ONLY that specific encounter's resolved
    flag is checked -- a location can host several distinct mandatory
    encounters, each its own separate beat (e.g. harrow_dining_hall has
    three: Corvin's outburst, the courtyard footsteps, and the wraith's
    flight), and an EARLIER beat completing must never be held hostage by
    a LATER one at the same location that hasn't come up yet. Confirmed
    real: "Navigate a tense conversation with Corvin" (order 2) refused
    to complete once Corvin's own encounter was resolved, because
    "Investigate the mysterious footsteps" (order 3, same location) still
    had its own, unrelated encounter sitting unresolved.

    Falls back to the broader "does ANY mandatory on_enter encounter here
    remain unresolved" check when no `encounter_id` is given -- the
    correct, conservative behavior for a hand-authored campaign (or a
    stage generated before this field existed) that has no way to name
    which encounter it means.

    Used by advance_story to stop a bare `location` trigger from
    completing a beat just because the character is standing there -- see
    that function's own docstring for the real incident this exists to
    prevent. Deliberately independent of any one character_id: a
    mandatory on_enter encounter is a property of the LOCATION, not of
    who's currently in it, so this only needs the encounter's own
    `resolved` flag, not a character-scoped pending/owed lookup.
    """
    if not location_id:
        return False
    async with db.execute(
        "SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?",
        (campaign_id, location_id),
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    try:
        state = json.loads(row["state"] or "{}")
    except (TypeError, ValueError):
        return False
    for enc in state.get("encounters") or []:
        if encounter_id:
            if enc.get("id") == encounter_id:
                return not enc.get("resolved")
            continue
        if enc.get("trigger", "on_enter") != "on_enter":
            continue
        if not enc.get("mandatory", True):
            continue
        if not enc.get("resolved"):
            return True
    return False


def beat_is_reachable_from_chapter(stages: list, stage_index: int, campaign_chapters: list[str],
                                   current_chapter_index: int) -> bool:
    """False when beat `stage_index` belongs to a chapter LATER than the one the player is in.

    A stage's `chapter` is where the story lands when that beat finishes, so the beat itself happens in the
    chapter the previous stage landed in. If the chapter shown on screen is still earlier than that, the beat's
    book lines are from the book's later pages and must not be played yet. A beat with no earlier chaptered stage
    (the first one) is always reachable; so is one whose chapter names are unknown."""
    for prev in range(stage_index - 1, -1, -1):
        st = stages[prev]
        name = str((st.get("chapter") if isinstance(st, dict) else getattr(st, "chapter", "")) or "").strip()
        if not name:
            continue
        if name not in campaign_chapters:
            return True
        return campaign_chapters.index(name) <= current_chapter_index
    return True


def _beat_jumps_chapter_forward(stage: dict, ctx: TurnContext, campaign_chapters: list[str]) -> bool:
    """True if completing this beat moves the story into a LATER chapter --
    i.e. its completion carries a scene jump / teleport."""
    nxt = str(stage.get("chapter") or "").strip()
    if not nxt or nxt not in campaign_chapters or not ctx.chapter:
        return False
    try:
        return campaign_chapters.index(nxt) > campaign_chapters.index(ctx.chapter)
    except ValueError:
        return False


async def completes_current_beat(db, campaign_id: int, ctx: TurnContext) -> bool:
    """Would this message finish the story step? Then no dice: a failed roll must not sit beside a step that counts."""
    async with db.execute("SELECT stages, current_stage FROM quests WHERE campaign_id = ? AND status = 'active' "
                          "ORDER BY id", (campaign_id,)) as cur:
        quests = [{"stages": json.loads(r["stages"] or "[]"), "current_stage": r["current_stage"]}
                  for r in await cur.fetchall()]
    beat = current_beat(quests)
    when = (beat[2].get("advance_when") or {}) if beat and isinstance(beat[2], dict) else {}
    return "talked_to" in when and exchange_completes(when, ctx, int(beat[2].get("exchanges", 0) or 0))


#: "Tin Woodman, chop down the tree": asking someone to do something is no reason for them to attack.
_ASKING_RE = re.compile(
    r"^\s*(?:[\w' ]+,\s*)(?:please\b|can\b|could\b|will\b|would\b|build|make|take|carry|chop|help|mend|jump|come|open)|\bplease\b",
    re.IGNORECASE)


def is_asking_for_help(action: str) -> bool:
    return bool(_ASKING_RE.search(action or ""))


async def not_yet_here(db, campaign_id: int, location_id: str, action: str) -> str:
    """The reply when the player asks for the current step's talk before reaching the room it happens in (`at`), else ''.
    Left to the model, the person answers about a thing that is not there."""
    async with db.execute("SELECT stages, current_stage FROM quests WHERE campaign_id = ? AND status = 'active' "
                          "ORDER BY id", (campaign_id,)) as cur:
        quests = [{"stages": json.loads(r["stages"] or "[]"), "current_stage": r["current_stage"]}
                  for r in await cur.fetchall()]
    beat = current_beat(quests)
    when = (beat[2].get("advance_when") or {}) if beat and isinstance(beat[2], dict) else {}
    at, who = str(when.get("at") or ""), when.get("talked_to")
    if not (at and who) or at == location_id or not when.get("topic") or not _mentions(when["topic"], action):
        return ""
    names = [str(n) for n in (who if isinstance(who, list) else [who])]
    said = action.lower()
    heard = re.findall(r"[a-z]+", said)       # near enough counts: "woodsman" for the Tin Woodman
    name = next((n for n in names if any(difflib.get_close_matches(w, heard, 1, 0.85)
                                         for w in n.lower().split() if w != "the")), "")
    if not name and re.match(r"\s*(?:please|build|make|take|carry|chop|can you|will you|could you)\b", said):
        name = names[0]                         # a request with no name is still asked of them
    if not name:
        return ""
    from app.db.repositories.world import LocationRepository
    from app.world.chapters import walkable_view
    rooms = await walkable_view(db, campaign_id, await LocationRepository(db).list_for_campaign(campaign_id))
    titles = {str(r["location_id"]): r["name"] for r in rooms}
    way = _go_to_phrase(at, titles.get(at, at), location_id, titles, rooms)
    side = next((d for r in rooms if r["location_id"] == location_id
                 for d, to in (r.get("connections") or {}).items() if to == at), "")
    return f"That is not something to settle here. {way}{f' It is {side} of here.' if side else ''} Then ask {name}."


async def apply_departures(db, campaign_id: int, departs: Any, location_id: str) -> list[str]:
    """Move each person a finished stage sends away (`departs: [{npc, to, text}]`) and return the lines to narrate.
    Only someone alive and standing where the player is can walk out in front of them."""
    lines: list[str] = []
    for d in departs or []:
        if not isinstance(d, dict):
            continue
        name, to = str(d.get("npc", "")).strip(), str(d.get("to", "")).strip()
        if not (name and to and location_id):
            continue
        cur = await db.execute(
            "UPDATE npcs SET location = ? WHERE campaign_id = ? AND name = ? COLLATE NOCASE AND location = ? "
            "AND is_alive = 1", (to, campaign_id, name, location_id))
        if not cur.rowcount:
            continue
        if d.get("gone"):       # left for good: no later scene or chapter brings them back
            await db.execute("UPDATE npcs SET scene_locations = '[]', location_by_chapter = '{}' "
                             "WHERE campaign_id = ? AND name = ? COLLATE NOCASE", (campaign_id, name))
        # They have left this room: walking back into it must not pull them there again (scene_locations).
        async with db.execute("SELECT id, scene_locations FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                              (campaign_id, name)) as rows:
            for row in await rows.fetchall():
                scenes = json.loads(row["scene_locations"] or "[]")
                if location_id in scenes:
                    await db.execute("UPDATE npcs SET scene_locations = ? WHERE id = ?",
                                     (json.dumps([s for s in scenes if s != location_id]), row["id"]))
        if str(d.get("text", "")).strip():
            lines.append(str(d["text"]).strip())
    return lines


async def advance_story(
    db, campaign_id: int, ctx: TurnContext, *, force: bool = False,
) -> list[dict[str, Any]]:
    """Advance the story if `ctx` satisfies the ONE beat currently in play.

    A bare `location` trigger does NOT complete a beat while that same
    location still has an unresolved mandatory on_enter encounter sitting
    in it (see _location_has_unresolved_mandatory_encounter) -- this
    function runs on EVERY turn, not just the one that first arrives
    somewhere (app/agents/narrator.py calls it on every typed action), so
    without this a stage tied to "you are in the right place, deal with
    what's here" silently completed itself on any later turn taken while
    merely standing in the room, whether or not the forced fight the beat
    exists for ever actually happened. Confirmed real via a live report,
    twice: once while this check still didn't exist at all, and again
    after it was added but wired to `consumed` (set at narration time)
    instead of `resolved` (set only once the fight is actually won or its
    alt_approach succeeds) -- "I haven't done anything yet."

    Returns a single-item list describing what moved (or [] for nothing):
    {"quest", "completed_stage", "next_step", "quest_complete", "chapter",
    "relocate_to"} -- the last two are "" unless this beat also completed
    a chapter (see app/world/chapters.py's get_chapter_starting_locations
    for what "relocate_to" means and when it's populated).

    Strictly one beat at a time, in the campaign's global order. Gating
    ADVANCEMENT and not just the hint is deliberate: with only the hint gated,
    wandering into a location belonging to beat 20 would fire "the story moves
    forward" for a beat the player was never pointed at, while the hint still
    showed beat 3 -- the notice and the hint would contradict each other.

    Does not commit: callers already inside a transaction commit once.
    """
    # With several players, whoever picked a story item up, the party has it: the protagonist is not left stuck.
    async with db.execute(
        "SELECT i.name FROM items i JOIN player_characters p ON i.owner_type = 'player' AND i.owner_id = p.id "
        "WHERE p.campaign_id = ? AND p.last_player IS NOT NULL", (campaign_id,),
    ) as cur:
        ctx = replace(ctx, items_held=list(ctx.items_held) + [r[0] for r in await cur.fetchall()])
    async with db.execute(
        "SELECT id, name, stages, current_stage FROM quests "
        "WHERE campaign_id = ? AND status = 'active' ORDER BY id",
        (campaign_id,),
    ) as cur:
        rows = await cur.fetchall()

    # Shape the rows like the quest objects ordered_beats expects, keeping the
    # parsed stage list so the write below edits the same structure.
    quests: list[dict[str, Any]] = []
    for row in rows:
        try:
            stages = json.loads(row["stages"] or "[]")
        except (TypeError, ValueError):
            continue
        quests.append({
            "id": row["id"], "name": row["name"],
            "stages": stages, "current_stage": row["current_stage"],
        })

    beat = current_beat(quests)
    if beat is None:
        return []
    quest, idx, stage = beat
    if not isinstance(stage, dict):
        return []
    advance_when = stage.get("advance_when") or {}
    location_pending = await _location_has_unresolved_mandatory_encounter(
        db, campaign_id, ctx.location_id, advance_when.get("encounter"),
    )
    talked_to_unreachable = (
        "talked_to" in advance_when
        and await _talked_to_target_is_permanently_unreachable(
            db, campaign_id, advance_when["talked_to"],
        )
    )
    need = _min_exchanges(advance_when)
    if need:
        # Count this message toward the beat and keep the beat open until the Nth matching exchange.
        base = {k: v for k, v in advance_when.items() if k != MIN_EXCHANGES_KEY}
        if stage_satisfied(base, ctx, location_pending):
            have = int(stage.get("exchanges", 0) or 0)
            if have + 1 < need and not force and not talked_to_unreachable:
                stage["exchanges"] = have + 1
                await db.execute("UPDATE quests SET stages = ? WHERE id = ?", (json.dumps(quest["stages"]), quest["id"]))
                await db.commit()          # the caller only commits when a beat advances; the count must survive this turn
                return []
        elif not talked_to_unreachable:
            return []
    elif not stage_satisfied(advance_when, ctx, location_pending) and not talked_to_unreachable:
        return []
    if not force and not in_place(advance_when, ctx):
        return []

    # ── Defer the teleport on a scene-jumping quiet beat ─────────────
    # The stage, the hint and the chapter marker all advance right now --
    # the beat IS finished. What we hold back is only the physical
    # relocation + the "── new place ──" modal, so the player isn't
    # yanked out of the scene mid-sentence ("literary whiplash" from a
    # playtest). A "Continue to the next scene" button (POST .../advance-scene)
    # does the move the instant they're ready; if they ignore it, the
    # narrator catches them up on their next turn.
    #
    # Applies to the QUIET beats -- a `talked_to` conversation or a bare
    # `location` "the scene plays out here" beat. NOT an `encounter` beat:
    # a won fight is its own hard scene break and the post-combat chapter
    # modal already frames the move, so deferring there would just add a
    # second click for no gain.
    _defer_relocate = False
    _is_quiet_beat = ("talked_to" in advance_when) or (
        "location" in advance_when and "encounter" not in advance_when
    )
    if not force and not talked_to_unreachable and _is_quiet_beat:
        from app.world.chapters import get_campaign_chapters as _gcc
        _defer_relocate = _beat_jumps_chapter_forward(
            stage, ctx, await _gcc(db, campaign_id)
        )

    stages = quest["stages"]
    stage["completed"] = True
    next_idx = next(
        (i for i, st in enumerate(stages)
         if isinstance(st, dict) and not st.get("completed")),
        len(stages),
    )
    all_done = next_idx >= len(stages)

    await db.execute(
        "UPDATE quests SET stages = ?, current_stage = ? WHERE id = ?",
        (json.dumps(stages), next_idx, quest["id"]),
    )
    if all_done:
        await db.execute(
            "UPDATE quests SET status = 'completed', "
            "completed_at = datetime('now') WHERE id = ?",
            (quest["id"],),
        )
        # A finished quest can open the next one (reaction `quest_complete:<quest>` -> reveal_quest): later quests stay
        # out of the Quests panel until their parent is done, because their names and goals give the story away.
        try:
            from app.world.chapters import fire_db_reactions, _trigger_slug
            await fire_db_reactions(db, campaign_id, {"quest_complete:" + _trigger_slug(quest["name"])})
        except Exception as exc:                       # never block the story on a reaction
            logger.warning("quest_complete reactions failed: %s", exc)
        # A finished quest leaves the pool, so re-read what the next beat is
        # from whatever is still active rather than from this quest.
        quests = [q for q in quests if q["id"] != quest["id"]]

    departures = await apply_departures(db, campaign_id, _stage_field(stage, "departs", []), ctx.location_id)
    told = str(_stage_field(stage, "then_tell", "") or "").strip()
    if told:                      # what happens next, narrated word for word (someone leaving comes after it)
        departures.insert(0, told)
    ride = str(_stage_field(stage, "move_to", "") or "").strip()
    if ride and ctx.location_id:
        await db.execute("UPDATE player_characters SET current_location = ? WHERE campaign_id = ? AND current_location = ?",
                         (ride, campaign_id, ctx.location_id))
        from app.world.world_engine import place_scene_npcs_for_location, relocate_traveling_npcs
        await relocate_traveling_npcs(db, campaign_id, ride)
        await place_scene_npcs_for_location(db, campaign_id, ride)

    # Completing a beat can move the story into a new chapter. Chapters are
    # narrative time rather than place: this campaign returns to the Platform
    # in most of its twelve chapters, so location tags could never express
    # "we are now in Chapter Five" -- and in practice its import tagged 3 of
    # 14 locations, two of them Chapter One, leaving the badge stuck on
    # Chapter One for a whole playthrough.
    chapter_moved = ""
    relocate_to = ""
    from_chapter_index: int | None = None
    stage_chapter = str(_stage_field(stage, "chapter", "") or "").strip()
    if stage_chapter:
        try:
            from app.world.chapters import (
                advance_to_chapter, get_chapter_starting_locations,
                get_current_chapter_index,
            )
            # Captured BEFORE the marker moves -- chapter_transition_note
            # needs to know what the story's high-water mark was a moment
            # ago, to name whatever chapter(s) this jump skips over.
            from_chapter_index = await get_current_chapter_index(db, campaign_id)
            chapter_moved = await advance_to_chapter(
                db, campaign_id, stage_chapter, defer_reactions=_defer_relocate
            ) or ""
            if chapter_moved:
                # A book's chapter break is often a scene jump, not just
                # the next stop down the corridor -- see
                # get_chapter_starting_locations's own docstring. No entry
                # for this chapter (never derived, or genuinely picks up
                # right where the last one left off) means no relocation.
                starts = await get_chapter_starting_locations(db, campaign_id)
                relocate_to = starts.get(chapter_moved, "")
        except Exception as exc:
            logger.warning("Chapter advance error (non-fatal): %s", exc)

    quest["current_stage"] = next_idx
    following = current_beat(quests)
    next_step = (
        str(_stage_field(following[2], "description", "") or "").strip()
        if following else ""
    )

    logger.info(
        "Story advanced: quest=%r stage %d -> %d%s",
        quest["name"], idx, next_idx, " (quest complete)" if all_done else "",
    )
    step = {
        "quest": quest["name"],
        "completed_stage": str(stage.get("description") or "").strip(),
        "next_step": next_step,
        "quest_complete": all_done,
        "chapter": chapter_moved,
        "relocate_to": relocate_to,
        "from_chapter_index": from_chapter_index,
        "departures": departures,
    }
    # A chapter-jumping conversation: the beat/hint/chapter all advance
    # now, but the caller should hold the physical relocation + the "new
    # place" modal until the player's "Continue to the next scene" button (or the
    # narrator's next-turn catch-up). See apply_advance_steps / the
    # narrator's advance loop.
    # The chapter's own reactions (people who follow the player, events) were held back with the move: they run when the
    # player presses Continue, or at once if no scene is held after all.
    _held_reactions: list[str] = []
    if _defer_relocate and chapter_moved:
        try:
            from app.world.chapters import get_campaign_chapters
            _chs = await get_campaign_chapters(db, campaign_id)
            if _chs and from_chapter_index is not None and chapter_moved in _chs:
                _held_reactions = _chs[from_chapter_index + 1:_chs.index(chapter_moved) + 1]
        except Exception as exc:
            logger.warning("held chapter reactions lookup failed: %s", exc)
    if _defer_relocate and chapter_moved and relocate_to:
        step["defer_relocate"] = True
        await db.execute(
            "INSERT INTO world_state (campaign_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(campaign_id, key) DO UPDATE SET value = excluded.value",
            (campaign_id, f"scene_held_{quest['id']}",
             json.dumps({
                 "loc": relocate_to, "chapter": chapter_moved,
                 "from_chapter_index": from_chapter_index,
                 "reactions": _held_reactions,
             })),
        )
    elif _held_reactions:
        from app.world.chapters import fire_chapter_reactions
        await fire_chapter_reactions(db, campaign_id, _held_reactions)
    return [step]


def _go_to_phrase(target_id: str, target_name: str, here: str,
                   location_names: dict[str, str],
                   all_locations: list[dict[str, Any]] | None,
                   suffix: str = "",
                   open_barriers: set[str] | None = None) -> str:
    """"Go to X." (optionally "Go to X <suffix>.", e.g. "...to find Pip.")
    enriched with the intermediate stops when X isn't an immediate exit from
    here -- otherwise a hint naming a location several hops away reads as
    broken/nonexistent, since nothing in the player's current exits matches
    it (confirmed live: a hint sent the player to a real, correctly-
    connected location three hops away with no indication of the path, and
    it looked exactly like a hallucinated place name). Falls back to the
    plain phrasing when no location list was given, or when no path exists
    (a genuinely disconnected map) -- never claims a route that isn't real."""
    tail = f" {suffix}" if suffix else ""
    if all_locations:
        from app.world.world_engine import shortest_location_path
        route = shortest_location_path(all_locations, here, target_id)
        # The first step of the route may be an exit that is shut (an
        # entry_barrier). "Go to X" would then be refused by the engine, and
        # the player is left with a hint that contradicts the game -- say
        # what the way is blocked by instead (found in self-play: the
        # sealed Door Room, Hint said "Go to" and the move was refused).
        # The first step may cross a chapter seam. There is no exit button for that: the story moves you across it.
        if route and len(route) > 1:
            def _chapter(lid):
                loc = next((l for l in all_locations if l.get("location_id") == lid), None)
                st = (loc or {}).get("state")
                return st.get("chapter") if isinstance(st, dict) else None
            ch_here, ch_next = _chapter(route[0]), _chapter(route[1])
            if ch_here and ch_next and ch_here != ch_next:
                return f"Go to {target_name}{tail}: press the \u25b6 Continue to the next scene button when it lights up."
        if route and len(route) > 1:
            nxt = next((l for l in all_locations if l.get("location_id") == route[1]), None)
            b = ((nxt or {}).get("state") or {}).get("entry_barrier")
            if (isinstance(b, dict) and b.get("name")
                    and route[1] not in (open_barriers or set())
                    and (not b.get("blocks_from") or here in {str(x) for x in b["blocks_from"]})):
                nm = location_names.get(route[1], route[1])
                return (f"The way to {nm} is shut by {b['name']}. "
                        f"Type what you do, like \"push the wall\". If it doesn't give, just try again.")
        if route and len(route) > 2:
            stops = " → ".join(location_names.get(r, r) for r in route[1:-1])
            return f"Go to {target_name} (via {stops}){tail}."
    return f"Go to {target_name}{tail}."


def _trigger_directions(advance_when: dict[str, Any] | None,
                        location_names: dict[str, str],
                        here: str,
                        npc_locations: dict[str, str] | None = None,
                        all_locations: list[dict[str, Any]] | None = None,
                        open_barriers: set[str] | None = None,
                        item_locations: dict[str, str] | None = None) -> list[str]:
    """Concrete, actionable lines derived from a stage's own trigger.

    This is what makes the story-mode hint an instruction rather than a
    restatement: the stage description says what the beat IS, the trigger says
    what physically satisfies it.

    Crucially it also says WHERE, because a hint-driven playtest found the
    omission fatal: 20 of an example novel' 38 beats name an NPC who is not
    where the previous beat left the player. The run halted at beat 4 --
    "Talk to Pip about the fire" while standing on an empty mountain, Pip
    being down at the platform -- and no amount of retrying could satisfy it.
    An instruction that cannot be carried out where the player is standing is
    not an instruction.

    `all_locations` (optional, the full location list with `connections`) is
    what lets a "Go to X" line show the actual multi-hop route when X isn't
    an immediate exit -- see _go_to_phrase. Omit it and directions fall back
    to the plain "Go to X." they always used to be.
    """
    if not isinstance(advance_when, dict):
        return []
    npc_locations = npc_locations or {}
    out: list[str] = []

    loc = advance_when.get("location")
    if loc:
        targets = loc if isinstance(loc, list) else [loc]
        pretty = [location_names.get(str(t), str(t)) for t in targets]
        if any(str(t) == here for t in targets):
            if "encounter" in advance_when:
                # there is a specific thing staged here to resolve
                out.append(f"You are in the right place ({pretty[0]}) — deal with what's here.")
            else:
                # a "the scene plays out here" beat: it completes on the
                # player's next action, and (if it jumps a chapter) the
                # relocation is then held for the Continue-the-story button
                out.append(
                    f"You are where this needs to happen ({pretty[0]}). "
                    "Play the moment out — the story moves on from your next action."
                )
        elif len(pretty) == 1:
            out.append(_go_to_phrase(str(targets[0]), pretty[0], here, location_names, all_locations,
                                     open_barriers=open_barriers))
        else:
            out.append("Go to " + " or ".join(pretty) + ".")

    at = str(advance_when.get("at") or "")
    if at and at != here:
        out.append(_go_to_phrase(at, location_names.get(at, at), here, location_names, all_locations,
                                 open_barriers=open_barriers))

    who = advance_when.get("talked_to")
    if who and not (at and at != here):      # offering "Talk to X" before they are at that room gets a reply that goes nowhere
        names = who if isinstance(who, list) else [who]
        topic = advance_when.get("topic")
        topics = (topic if isinstance(topic, list) else [topic]) if topic else []
        for name in names:
            # Send the player to them first when they're elsewhere. Emitted as
            # a SEPARATE direction rather than one combined sentence so each
            # line stays a single executable step.
            target = npc_locations.get(str(name), "")
            if target and target != here:
                out.append(_go_to_phrase(
                    target, location_names.get(target, target), here, location_names,
                    all_locations, suffix=f"to find {name}",
                    open_barriers=open_barriers,
                ))
            if topics and (str(topics[0]).lower().split() or [""])[0] not in _ACTION_WORDS:      # "about the begin" is nonsense
                # Topic triggers are stored as the bare distinctive keyword so
                # they match whatever the player types ("conch" catches both
                # "the conch" and "about the conch"). Read back to the player
                # with an article so it scans as a sentence.
                subject = str(topics[0])
                # A topic that is a PERSON ("naoki", "vex") reads as a name, not as an object with "the" in front.
                sl = subject.strip().lower()
                # a whole name, one word of a name, or a short form of a first name ("dom" for Dominic)
                person = next((n for n in npc_locations
                               if sl == str(n).lower() or sl in str(n).lower().split()
                               or (len(sl) >= 3 and any(w.startswith(sl) and len(w) > len(sl) for w in str(n).lower().split()[:1]))), None)
                if person:
                    subject = str(person) if subject.strip().lower() == str(person).lower() else subject.strip().title()
                elif not subject[:1].isupper():
                    subject = f"the {subject}"
                out.append(f"Talk to {name} about {subject}.")
            else:
                out.append(f"Talk to {name}.")

    item = advance_when.get("has_item")
    if item:
        items = item if isinstance(item, list) else [item]
        lies = (item_locations or {}).get(str(items[0]).strip().lower(), "")
        if lies and lies != here:      # "press Take" is no use in a room that hasn't got it
            out.append(_go_to_phrase(lies, location_names.get(lies, lies), here, location_names, all_locations,
                                     suffix=f"to find the {items[0]}", open_barriers=open_barriers))
        else:
            out.append(f"Get hold of the {items[0]} (press Take beside it under Loot Here).")

    return out


#: A topic key beginning with one of these is a thing to do, not a thing to talk about: the hint just says "Talk to X."
_ACTION_WORDS = {"begin", "start", "initiate", "commence", "run", "go", "come", "wait", "help", "carry", "mend",
                 "fix", "chop", "send", "cross", "ask", "tell", "give", "take", "open", "follow", "leave"}


def story_hint(
    quests: list[Any],
    location_names: dict[str, str],
    here: str,
    chapter: str = "",
    npc_locations: dict[str, str] | None = None,
    all_locations: list[dict[str, Any]] | None = None,
    open_barriers: set[str] | None = None,
    item_locations: dict[str, str] | None = None,
) -> str:
    """The ONE thing to do next, or "" if this campaign can't produce one.

    Deliberately a single beat. The first version listed the current stage of
    every active quest, which put seven objectives on screen at once and left
    the player to guess the order -- the opposite of "exactly what to do next".
    Later beats stay hidden until the one before them is done, so the hint
    reads as a sequence.

    Returning "" is the signal to fall back to the LLM nudge, so a story
    campaign with no authored stages is no worse off than before.

    `all_locations` is optional and purely additive (see
    _trigger_directions/_go_to_phrase) -- omit it and "Go to X" directions
    fall back to their original plain phrasing.
    """
    beat = current_beat(quests)
    if beat is None:
        return ""
    quest, _idx, stage = beat
    desc = str(_stage_field(stage, "description", "") or "").strip()
    if not desc:
        return ""

    lines: list[str] = []
    if chapter:
        lines.append(f"**{chapter}**")
    lines.append(f"**Next:** {desc}")
    directions = _trigger_directions(
        _stage_field(stage, "advance_when"), location_names, here,
        npc_locations=npc_locations, all_locations=all_locations,
        open_barriers=open_barriers, item_locations=item_locations,
    )
    lines.extend(f"  \u2192 {d}" for d in directions)

    quest_name = str(_stage_field(quest, "name", "") or "").strip()
    if quest_name:
        lines.append(f"*({quest_name})*")
    return "\n".join(lines)


def current_objective_detail(quests: list[Any]) -> dict[str, Any] | None:
    """The current beat's stage objective PLUS the quest-level context behind
    it, or None if this campaign can't produce a beat (module mode, or no
    advance_when-tagged stage anywhere).

    Built for a structured "why" popup (as opposed to story_hint's plain-text
    line): a stage's own `description` is usually just the immediate action
    ("Travel to the cabin..."), while the owning quest's `description` is
    where the broader motivation lives ("Reed is tasked with rescuing a
    target..."). Both are already player-facing (the same text the Quests
    panel shows), unlike a stage's `dm_notes` -- deliberately never
    included here, since that's the hidden solution text the party is
    meant to discover through play, not read off a popup.

    `target_location` (the stage's `advance_when.location`, or None if this
    beat doesn't have one) is exposed too -- not for display, but so a
    caller (see app/api/world.py's ask_objective_question) can look up
    that location's own description/dm_notes/NPCs as EXTRA context for an
    LLM answer. Confirmed live: asking "who is the lone male?" got a
    correct-but-useless "not established" back from campaign/quest/stage
    text alone, while the target location's own dm_notes ("the meeting
    place for the protagonist and a lone male contact... Moscow is taking
    a risk activating the protagonist") had real, relevant substance the
    popup never saw.
    """
    beat = current_beat(quests)
    if beat is None:
        return None
    quest, _idx, stage = beat
    objective = str(_stage_field(stage, "description", "") or "").strip()
    if not objective:
        return None
    advance_when = _stage_field(stage, "advance_when", {}) or {}
    target_location = advance_when.get("location") if isinstance(advance_when, dict) else None
    if isinstance(target_location, list):
        target_location = target_location[0] if target_location else None
    return {
        "objective": objective,
        "quest_name": str(_stage_field(quest, "name", "") or "").strip(),
        "quest_description": str(_stage_field(quest, "description", "") or "").strip(),
        "target_location": target_location,
    }


#: Looking for something: "I search both suits", "I look inside the helmet", "I check the desk drawer".
_SEARCHING = re.compile(r"\b(?:search|check|examine|inspect|rummage|turn\s+(?:\w+\s+){0,3}over|look\s+(?:in|inside|into|through|under|behind)|"
                        r"open|take|grab|pick\s+up)\b", re.IGNORECASE)


async def searching_for_step_item(db, campaign_id: int, location_id: str, action: str) -> bool:
    """The current step asks for an item that is in this room and the player is looking for it: the story must not hang
    on a dice roll."""
    if not _SEARCHING.search(action or ""):
        return False
    async with db.execute("SELECT stages, current_stage FROM quests WHERE campaign_id = ? AND status = 'active' "
                          "ORDER BY id", (campaign_id,)) as cur:
        quests = [{"stages": json.loads(r["stages"] or "[]"), "current_stage": r["current_stage"]}
                  for r in await cur.fetchall()]
    beat = current_beat(quests)
    wanted = str(((_stage_field(beat[2], "advance_when", {}) or {}) if beat else {}).get("has_item") or "")
    if not wanted:
        return False
    async with db.execute("SELECT 1 FROM items i JOIN locations l ON l.id = i.owner_id WHERE i.campaign_id = ? "
                          "AND i.owner_type = 'location' AND l.location_id = ? AND i.name = ? COLLATE NOCASE",
                          (campaign_id, location_id, wanted)) as cur:
        return await cur.fetchone() is not None
