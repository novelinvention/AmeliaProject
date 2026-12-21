"""Render a story-mode campaign's extracted data into a paper-playable
module document -- a GM's toolkit, not a fully-specified module (see
UNRESOLVED_ITEMS.md's paper-module Correction 2): evocative location
write-ups seeded with secrets/traps/NPCs/encounters only where the
material actually has them, an overall goal and hook up front, lore notes,
compact encounter stat tables. The DM improvises everything else live.

Consumes the SAME campaign dict tools/import_adventure.py already
assembles (post validate_and_fix, post location-prose/story-hook
generation) -- per Correction 1, it simply never reads the fields that
only exist to gate the LIVE software engine (present_from_order,
chapter_starting_locations, discovered flags). Nothing here talks to a
database or Ollama, and no live campaign the software might have open.
The one exception is optional, opt-in map generation (Phase 4, see
app/core/dungeon_map.py) -- a plain HTTP call to a separately-running
local dungeongen server, made ONLY when a caller explicitly passes
`maps_dir`; the default (`maps_dir=None`) makes no network calls at all.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.core.dungeon_map import generate_location_map
from app.core.encounter_budget import classify_encounter
from app.core.module_overview import build_adventure_overview
from app.core.ruleset_conversion import Ruleset
from app.core.stat_table import render_stat_table


def _linearize_locations(campaign: dict[str, Any]) -> list[dict[str, Any]]:
    """Locations in reading order: walk the next/previous chain from
    starting_location (same chain tools/import_adventure.py's own
    _linearize_story_locations builds at import time), falling back to
    the raw list order for anything the chain never reaches -- a location
    with a broken/missing connection shouldn't just vanish from the
    document, it should still show up, just at the end.

    First walks BACKWARD from starting_location via "previous" links to
    find the true chain head, and starts the forward walk there instead --
    confirmed real via a live full-pipeline rebuild that starting_location
    is a live-GAMEPLAY concept (where the player's own adventure begins)
    that can legitimately sit partway into the book's own chain (e.g. "The
    Fox Inn", chain position 3 of 27, when the overview's own guessed
    start name happened to name that specific scene) -- correct for
    gameplay, but rendering the PRINTED module starting there wrapped the
    book's actual opening two locations around to the very end of the
    document, after the entire rest of the story. A paper module is read
    start-to-finish regardless of where a given playthrough begins, so the
    document's own reading order should always open at the true head. Safe
    for module mode too: those locations rarely carry "previous" links at
    all (compass directions, not a linear chain), so the backward walk
    immediately stops and starting_location is used unchanged, exactly
    like before this existed.
    """
    locations = campaign.get("locations") or []
    by_id = {loc.get("id"): loc for loc in locations if loc.get("id")}
    start = campaign.get("starting_location")

    seen_backward: set[str] = set()
    head = start
    while head and head in by_id and head not in seen_backward:
        seen_backward.add(head)
        prev = (by_id[head].get("connections") or {}).get("previous")
        if not prev or prev not in by_id:
            break
        head = prev
    start = head

    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    current = start
    while current and current in by_id and current not in seen:
        loc = by_id[current]
        ordered.append(loc)
        seen.add(current)
        current = (loc.get("connections") or {}).get("next")

    for loc in locations:
        if loc.get("id") not in seen:
            ordered.append(loc)

    return ordered


# Story mode's own linear chain (see _linearize_locations above) labels
# its two connection keys "next"/"previous" rather than a compass
# direction -- phrased specially here so the rendered line still reads
# naturally ("Onward to X") instead of the literal, meaningless "Next to
# X". Any other key (module mode's real directions: north/south/east/
# west/up/down/...) is title-cased and used as-is.
_CONNECTION_PHRASES = {
    "next": "Onward to {name}",
    "previous": "Back to {name}",
}


def _render_exits(loc: dict[str, Any], campaign: dict[str, Any]) -> str:
    """'**Exits:** Onward to Narakort Inn; Back to Harrow Gate.' -- the
    campaign dict always HAS this connection data (world_engine.py's own
    live movement graph is built from the exact same field), but nothing
    ever surfaced it as visible module text: a GM reading the printed
    page had a location's description and nothing telling them where the
    party could actually go next. Confirmed real and needed: every
    location in a real generated module had this gap.
    """
    connections = loc.get("connections") or {}
    if not connections:
        return ""
    names_by_id = {
        other.get("id"): other.get("name", other.get("id"))
        for other in campaign.get("locations") or []
    }
    phrases = []
    for direction, target_id in connections.items():
        target_name = names_by_id.get(target_id, target_id)
        template = _CONNECTION_PHRASES.get(direction)
        phrases.append(template.format(name=target_name) if template else f"{direction.title()} to {target_name}")
    return f"**Exits:** {'; '.join(phrases)}."


def _npcs_at_location(campaign: dict[str, Any], location_id: str) -> list[dict[str, Any]]:
    return [n for n in (campaign.get("npcs") or []) if n.get("location") == location_id]


def _npc_by_name(campaign: dict[str, Any], name: str) -> dict[str, Any] | None:
    for n in campaign.get("npcs") or []:
        if n.get("name") == name:
            return n
    return None


def _creature_dict_from_npc(npc: dict[str, Any]) -> dict[str, Any]:
    """Adapt a story-mode NPC dict (hp/armor_class/challenge_rating,
    see app/models/character.py) into stat_table.py's expected 5e-shaped
    input. Attack bonus/save DC aren't extracted for NPCs at all (only
    hp/ac/cr are -- confirmed real, see RULESET_CONVERSION.md's context
    on this session's paper-module work), so those fall back to the
    documented approximate CR curve rather than a fabricated exact value.
    """
    from app.core.ruleset_conversion import approximate_cr_stats, parse_cr

    cr = parse_cr(str(npc.get("challenge_rating", "0")))
    approx = approximate_cr_stats(cr)
    return {
        "name": npc.get("name", "Unnamed"),
        "ac": npc.get("armor_class", approx["ac"]),
        "attack_bonus": approx["attack_bonus"],
        "save_dc": approx["save_dc"],
        "hp": npc.get("hp"),
        "cr": cr,
        "notes": npc.get("role", "") or npc.get("faction", ""),
    }


def _creature_dict_from_bestiary_ref(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Adapt a bestiary creature (see app/world/bestiary.py's get_monster)
    into stat_table.py's expected input, for an ENCOUNTER's `creatures`
    list (anonymous monsters, as opposed to a named npc_participant).
    Returns None if the ref doesn't resolve -- the caller falls back to
    listing the creature by name only, not a fabricated stat row.
    """
    from app.world.bestiary import get_monster
    from app.core.ruleset_conversion import approximate_cr_stats, parse_cr

    ref = spec.get("ref", "")
    monster = get_monster(ref) if ref else None
    if not monster:
        return None
    cr = parse_cr(str(monster.get("cr", "0")))
    approx = approximate_cr_stats(cr)
    attack_bonus = approx["attack_bonus"]
    attacks = monster.get("attacks") or []
    if attacks and isinstance(attacks[0], dict) and attacks[0].get("attack_bonus") is not None:
        attack_bonus = attacks[0]["attack_bonus"]
    count = spec.get("count", 1)
    name = spec.get("name") or monster.get("name", ref)
    return {
        "name": f"{name} (x{count})" if count and count != 1 else name,
        "ac": monster.get("ac", approx["ac"]),
        "attack_bonus": attack_bonus,
        "save_dc": approx["save_dc"],
        "hp": monster.get("hp"),
        "cr": cr,
        "notes": "",
    }


def _render_encounter(
    enc: dict[str, Any], campaign: dict[str, Any], ruleset: Ruleset, party_levels: list[int] | None,
) -> str:
    lines: list[str] = []
    behavior = (enc.get("behavior") or "").strip()
    situation = (enc.get("situation") or "").strip()
    if situation:
        # generate_encounter_branches() (tools/import_adventure.py) --
        # a richer, present-tense reframing of `behavior` when present;
        # falls back to the original flat line below when it isn't.
        lines.append(f"**Situation:** {situation}")
    elif behavior:
        # "Tactics:" -- exact label both sample modules use for this same
        # kind of content (when/why/how a monster or NPC fights),
        # confirmed by reading both, not assumed.
        lines.append(f"**Tactics:** {behavior}")

    alt_approach = enc.get("alt_approach")
    if isinstance(alt_approach, dict) and alt_approach.get("name"):
        # Rendered BEFORE the stat table, matching the hand-authored gold
        # standard's own diplomacy-before-violence placement (campaigns/
        # example_campaign/module.md's Old Tavern scene).
        lines.append("")
        lines.append(
            f"**Alternate approach -- {alt_approach['name']} "
            f"({alt_approach.get('skill', '')} DC {alt_approach.get('dc', '')}):**"
        )
        if alt_approach.get("success"):
            lines.append(f"- Success: {alt_approach['success']}")
        if alt_approach.get("failure"):
            lines.append(f"- Failure: {alt_approach['failure']}")

    creature_dicts: list[dict[str, Any]] = []
    monster_crs: list[str] = []

    npc_name = enc.get("npc_participant")
    if npc_name:
        npc = _npc_by_name(campaign, npc_name)
        if npc:
            cd = _creature_dict_from_npc(npc)
            creature_dicts.append(cd)
            monster_crs.append(str(npc.get("challenge_rating", "0")))
    else:
        for spec in enc.get("creatures") or []:
            cd = _creature_dict_from_bestiary_ref(spec)
            count = spec.get("count", 1)
            if cd:
                creature_dicts.append(cd)
                monster_crs.extend([str(cd["cr"])] * (count or 1))
            else:
                name = spec.get("name") or spec.get("ref", "creature")
                lines.append(f"- {count}x {name} *(no stat block available)*")

    if creature_dicts:
        table = render_stat_table(creature_dicts, ruleset)
        if table:
            lines.append("")
            lines.append(table)

    outcomes = enc.get("outcomes")
    if isinstance(outcomes, dict):
        outcome_lines = []
        if outcomes.get("decisive_win"):
            outcome_lines.append(f"- **If the party wins decisively:** {outcomes['decisive_win']}")
        if outcomes.get("merciful_or_partial_win"):
            outcome_lines.append(
                f"- **If the party wins without killing:** {outcomes['merciful_or_partial_win']}"
            )
        if outcomes.get("loss_or_flight"):
            outcome_lines.append(f"- **If the party loses or flees:** {outcomes['loss_or_flight']}")
        if outcome_lines:
            lines.append("")
            lines.append("**Outcomes:**")
            lines.extend(outcome_lines)

    # Difficulty labeling is deliberately skipped for npc_participant
    # encounters. Confirmed real against an example novel: an
    # npc_participant encounter is, by this schema's own definition (see
    # story_chunk_extract.txt's ENCOUNTER guidance), "a NAMED character
    # meets their demise" -- a scripted, narratively pivotal beat, not a
    # fair fight the players are meant to win on the math. CR-based
    # classification has no way to represent that: Pip's and Simon's
    # deaths both came back "Trivial" (mechanically correct -- they're
    # unarmed ordinary children) sitting right beside GM notes describing
    # two of the book's most devastating scenes. A misleading mechanical
    # label there is worse than no label -- the prose already carries the
    # real weight. `creatures`-list encounters (a genuine fight against
    # anonymous monsters) keep the label; that's exactly the case it's
    # actually useful for.
    if monster_crs and party_levels and not npc_name:
        result = classify_encounter(monster_crs, party_levels)
        lines.append("")
        lines.append(
            f"**Difficulty:** {result['difficulty'].title()} "
            f"(for {result['party_size']} characters)"
        )

    canon_note = (enc.get("canon_note") or "").strip()
    if canon_note:
        # A bare blockquote, no preceding "*Read aloud:*" cue -- that cue
        # is specific to player-facing boxed text elsewhere in this file
        # (_render_location's read-aloud block, module_overview.py's
        # hook); this is GM-only reference, matching the gold standard's
        # own "In the book:" callouts (no cue line precedes them either).
        lines.append("")
        lines.append(f"> **In the book:** {canon_note}")

    return "\n".join(lines)


# entity_summarize.txt explicitly instructs the model to write these
# literal words when the evidence has nothing real to say ("write
# 'Unknown' if the evidence doesn't say" / "write 'None' if there is
# nothing beyond the description") -- a well-defined answer for the
# EXTRACTION step, deliberately, so the model never has to guess or
# invent a goal/secret/note that isn't there. But nothing at RENDER time
# ever filtered these back out, so a real generated module printed
# "*Wants:* Unknown" / "*Secret:* None" / "**GM Notes:** None" wherever
# the source material simply never said more -- confirmed real, 29
# occurrences across one real chapter's own module. A GM gains nothing
# from being told a field is unknown; omitting the line entirely reads
# as "nothing to report" the same way a real module just leaves it out.
#
# An exact-match set against hand-picked example strings was tried first
# and confirmed insufficient by TWO separate live end-to-end verification
# runs: each run's model phrased "nothing to report" in yet another new
# way the set hadn't seen ("None apparent in this excerpt.", "Unknown at
# this time.", then a second run's "None stated in this excerpt.", "None
# mentioned in this excerpt.") -- a fixed literal-string list is
# structurally whack-a-mole against open-ended model phrasing. Matched
# by SHAPE instead: a short negation head (unknown/none/n/a/not X)
# optionally followed by one of a small set of hedging qualifiers, with
# nothing else in the string. Anchored end-to-end (not a prefix match)
# so a genuine secret that happens to start with "None" -- e.g. "None of
# the villagers know he's a vampire" -- still isn't touched: the
# unrecognized tail ("of the villagers know...") stops the match.
_PLACEHOLDER_FIELD_RE = re.compile(
    r"^(?:unknown|none|n/a|not (?:stated|specified|applicable|mentioned|given|apparent|known))"
    r"(?:\s+(?:at this time|in (?:this|the)?\s*excerpt|stated|mentioned|apparent|noted|known|given|specified))*"
    r"$",
    re.IGNORECASE,
)


def _is_placeholder_field(text: str) -> bool:
    normalized = text.strip().rstrip(".!").strip()
    return bool(_PLACEHOLDER_FIELD_RE.match(normalized))


def _render_npc(npc: dict[str, Any]) -> str:
    lines = [f"**{npc.get('name', 'Unnamed')}**"]
    tag_bits = [b for b in (npc.get("race"), npc.get("role")) if b]
    if tag_bits:
        lines[0] += f" — {', '.join(tag_bits)}"

    personality = npc.get("personality")
    if isinstance(personality, dict):
        traits = personality.get("traits", "")
    else:
        traits = personality or ""
    if traits:
        lines.append(f"{traits}")

    goals = npc.get("goals")
    if goals:
        goals_text = ", ".join(goals) if isinstance(goals, list) else goals
        if not _is_placeholder_field(goals_text):
            lines.append(f"*Wants:* {goals_text}")

    secrets = npc.get("secrets")
    if secrets:
        secrets_text = ", ".join(secrets) if isinstance(secrets, list) else secrets
        if not _is_placeholder_field(secrets_text):
            lines.append(f"*Secret:* {secrets_text}")

    quote_text = _best_quote_text(npc.get("notable_quotes") or [])
    if quote_text:
        lines.append(f"> \"{quote_text}\"")

    return "\n".join(lines)


_MIN_STANDALONE_QUOTE_WORDS = 5

# A quote OPENING on one of these reads as a reply to something unstated --
# meaningless read cold, however evocative it might be in its original
# scene. Deliberately scoped to SUBJECT pronouns/demonstratives (the ones
# that can actually open a sentence as an unresolved referent) -- "I"/"you"
# are excluded on purpose: the speaker and the person they're addressing
# are never ambiguous the way "he"/"it"/"that" are.
_UNRESOLVED_REFERENCE_STARTS = {
    "he", "he's", "she", "she's", "it", "it's", "they", "they're",
    "this", "that", "that's", "these", "those", "there", "there's",
}


def _reads_standalone(text: str) -> bool:
    """Whether `text` would mean something to a reader with NO surrounding
    context -- the actual bar a "notable quote" needs to clear, not just
    "is it long." Confirmed real: a real import's own `notable_quotes`
    routinely includes lines like "There's none," or "It's true." that are
    long enough to not look like a fragment but are still pure replies to
    an unstated question, meaningless alone. Two checks, both required:
    long enough to plausibly carry a complete thought, and not OPENING on
    an unresolved third-person pronoun/demonstrative (see
    _UNRESOLVED_REFERENCE_STARTS) -- the actual signal that a quote
    depends on something the reader was never shown.
    """
    words = text.split()
    if len(words) < _MIN_STANDALONE_QUOTE_WORDS:
        return False
    first_word = words[0].strip("\"'“”,.!?").lower()
    return first_word not in _UNRESOLVED_REFERENCE_STARTS


def _best_quote_text(quotes: list[Any]) -> str | None:
    """Picks the most substantial quote that ALSO reads as meaningful in
    isolation (see _reads_standalone) to feature for an NPC, rather than
    always the first one in reading order or the merely-longest one.
    Returns None -- omitting the quote block entirely -- if NONE of an
    NPC's quotes clear that bar; showing a vague fragment because it's
    the best of a bad set is worse than showing nothing (same fail-open
    philosophy as the rest of this module's optional-content handling).
    """
    best_text: str | None = None
    best_word_count = -1
    for q in quotes:
        text = (q.get("text") if isinstance(q, dict) else q) or ""
        text = text.strip()
        if not text or not _reads_standalone(text):
            continue
        word_count = len(text.split())
        if word_count > best_word_count:
            best_text = text
            best_word_count = word_count
    return best_text


def _render_location(
    loc: dict[str, Any], campaign: dict[str, Any], ruleset: Ruleset,
    party_levels: list[int] | None, number: int,
    maps_dir: Path | None = None, dungeongen_url: str = "http://localhost:5050",
) -> str:
    """Number every location heading ("N. Name") -- borrowed directly from
    professional module layout (both H1 Keep on the Shadowfell and The
    Forgotten Forge number their areas this way, confirmed by reading
    both, not assumed): lets a GM cross-reference "go check Area 7"
    without needing to search the whole document by name.
    """
    name = loc.get("name", loc.get("id", "Unnamed Location"))
    parts: list[str] = [f"### {number}. {name}"]

    if maps_dir is not None:
        # Phase 4 (see app/core/dungeon_map.py): only makes a network
        # call at all when the caller opted in by passing maps_dir. Fails
        # open (generate_location_map returns None, nothing rendered) on
        # an excluded location type, an unreachable server, or any other
        # error -- a missing map must never break the rest of the
        # document, same contract as every other optional enrichment in
        # this file.
        map_result = generate_location_map(loc, dungeongen_url)
        if map_result:
            svg_path = maps_dir / f"{loc.get('id', number)}_map.svg"
            maps_dir.mkdir(parents=True, exist_ok=True)
            svg_path.write_text(map_result["svg"], encoding="utf-8")
            # Every real caller (tools/import_adventure.py) passes
            # maps_dir = out_dir / "maps" while the doc itself is saved to
            # out_dir / "module.md" -- a bare svg_path.name here silently
            # produced a broken link (confirmed real: campaigns/hunter_
            # ropers_gate_module/module.md referenced "guardhouse_chamber_
            # map.svg" from its own directory, but the file only exists
            # under its maps/ subfolder). "maps/" is hardcoded rather than
            # derived from maps_dir's actual name so this stays correct
            # even if a caller passes a maps_dir with a different on-disk
            # name than "maps".
            parts.append(f"![Map of {name}](maps/{svg_path.name})")
            parts.append("\n".join(map_result["legend"]))

    prose = loc.get("prose") or {}
    read_aloud = (prose.get("arrival") or loc.get("description") or "").strip()
    if read_aloud:
        # "Read aloud:" cue immediately before a blockquote -- borrowed
        # directly from both sample modules' own convention ("As the
        # characters travel along the road, read:" in H1; "Read:" in The
        # Forgotten Forge), confirmed by reading both, not assumed. The
        # blockquote is markdown's closest equivalent to a module's
        # printed boxed-text border -- visually distinct from GM-only
        # text the same way a real boxed-text rule is.
        parts.append("*Read aloud:*")
        parts.append("\n".join(f"> {line}" for line in read_aloud.splitlines()))

    dm_notes = (loc.get("dm_notes") or "").strip()
    if dm_notes and not _is_placeholder_field(dm_notes):
        parts.append(f"**GM Notes:** {dm_notes}")

    secrets = loc.get("secrets")
    if secrets:
        secrets_text = ", ".join(secrets) if isinstance(secrets, list) else str(secrets)
        if secrets_text and not _is_placeholder_field(secrets_text):
            parts.append(f"**Secrets:** {secrets_text}")

    exits = _render_exits(loc, campaign)
    if exits:
        parts.append(exits)

    for feat in loc.get("features") or []:
        kind = (feat.get("kind") or "feature").title()
        name = feat.get("name", "Unnamed")
        bits = []
        if feat.get("detect_dc"):
            bits.append(f"detect DC {feat['detect_dc']}")
        if feat.get("dc"):
            bits.append(f"{feat.get('ability', 'DEX')} DC {feat['dc']}")
        if feat.get("damage"):
            bits.append(f"{feat['damage']} damage")
        detail = f" ({', '.join(bits)})" if bits else ""
        effect = f" — {feat['effect']}" if feat.get("effect") else ""
        parts.append(f"**{kind}: {name}{detail}**{effect}")

    npcs_here = _npcs_at_location(campaign, loc.get("id", ""))
    named_in_encounters = {
        enc.get("npc_participant") for enc in (loc.get("encounters") or []) if enc.get("npc_participant")
    }
    for npc in npcs_here:
        if npc.get("name") in named_in_encounters:
            continue  # rendered as part of its encounter below, not twice
        parts.append(_render_npc(npc))

    for enc in loc.get("encounters") or []:
        rendered = _render_encounter(enc, campaign, ruleset, party_levels)
        if rendered:
            parts.append(rendered)

    return "\n\n".join(parts)


def _render_lore(campaign: dict[str, Any]) -> str:
    lore = campaign.get("world_lore") or []
    if not lore:
        return ""
    parts = ["## Lore", ""]
    for entry in lore:
        # Prefer the dedicated `title` field (a real, distinct heading
        # the model was asked to write -- see
        # tools/entity_extract.py's classify_lore_candidate) over the
        # older fallback of Title-Casing `key` (a slugified, truncated
        # restatement of `value` itself -- confirmed real and awkward:
        # "**Addas Incestuous Relationship Resulted:**" immediately
        # followed by that exact sentence spelled out in full). `key`
        # remains the fallback for any older campaign.yaml written
        # before this field existed, so nothing already-imported breaks.
        title = (entry.get("title") or "").strip() or entry.get("key", "").replace("_", " ").title()
        value = (entry.get("value") or "").strip()
        if value:
            parts.append(f"**{title}:** {value}")
            parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def _describe_trigger(advance_when: Any, campaign: dict[str, Any]) -> str:
    """A stage's `advance_when` in flat, GM-scannable prose for a static
    document table -- 'Talk to Corvin', 'Reach the Crypt' -- matching
    the hand-authored gold standard's own Quest Track column style.
    Deliberately NOT app/world/story_progress.py's story_hint() /
    _go_to_phrase(): those are LIVE-gameplay functions needing runtime
    context this renderer doesn't have (the player's current location,
    for "you are already here" / pathfinding phrasing) -- a flat,
    context-free description is exactly what a printed table needs
    instead. Mirrors the same trigger vocabulary (Talk to/Reach/Obtain)
    for consistency with what a player actually sees in play.
    """
    if not isinstance(advance_when, dict):
        return "—"
    names_by_id = {
        loc.get("id"): loc.get("name", loc.get("id"))
        for loc in campaign.get("locations") or []
    }

    who = advance_when.get("talked_to")
    if who:
        name = who[0] if isinstance(who, list) else who
        topic = advance_when.get("topic")
        if topic:
            subject = topic[0] if isinstance(topic, list) else topic
            return f"Talk to {name} about {subject}"
        return f"Talk to {name}"

    loc = advance_when.get("location")
    if loc:
        loc_id = loc[0] if isinstance(loc, list) else loc
        return f"Reach {names_by_id.get(loc_id, loc_id)}"

    item = advance_when.get("has_item")
    if item:
        name = item[0] if isinstance(item, list) else item
        return f"Obtain {name}"

    chapter = advance_when.get("chapter")
    if chapter:
        return f"Reach Chapter {chapter}"

    return "—"


def _render_quest_track(quest: dict[str, Any], campaign: dict[str, Any]) -> str:
    """'## Quest Track — <name>' -- a cross-referenced #/Chapter/Stage/
    Trigger table, matching the hand-authored gold standard's own table
    (campaigns/example_campaign/module.md). Deliberately no
    "Branches on" column (the gold standard's own richest column) --
    that needs genuinely new per-stage branching-consequence content
    this pipeline doesn't generate yet (see
    QUEST_FRAGMENTATION_CONSOLIDATION_PLAN.md's own note on this being a
    separate, larger increment); every other column here is a flat
    rendering of data the pipeline already has, no invention involved.
    """
    stages = quest.get("stages") or []
    if not stages:
        return ""
    parts = [f"## Quest Track — {quest.get('name', 'Untitled Quest')}", ""]

    rewards = quest.get("rewards") or {}
    gp = rewards.get("gp") or 0
    items = rewards.get("items") or []
    if gp or items:
        bits = []
        if gp:
            bits.append(f"{gp} orens")
        if items:
            bits.append(", ".join(items))
        parts.append(f"*Reward: {' + '.join(bits)}*")
        parts.append("")

    parts.append("| # | Chapter | Stage | Trigger |")
    parts.append("|---|---|---|---|")
    for i, stage in enumerate(stages, 1):
        chapter = stage.get("chapter") or "—"
        description = (stage.get("description") or "").strip() or "—"
        trigger = _describe_trigger(stage.get("advance_when"), campaign)
        parts.append(f"| {i} | {chapter} | {description} | {trigger} |")
    parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def render_module_document(
    campaign: dict[str, Any],
    ruleset: Ruleset = "5e",
    party_levels: list[int] | None = None,
    maps_dir: Path | str | None = None,
    dungeongen_url: str = "http://localhost:5050",
) -> str:
    """Render `campaign` (the same dict tools/import_adventure.py already
    assembles) into a single markdown paper-module document.

    `party_levels` is optional and deliberately never auto-derived from
    campaign["target_level"] (a free-text string like "3rd-5th level",
    module-mode-only and not a clean list of individual levels) -- how
    many characters, at what levels, is genuinely the DM's own choice for
    a specific table, not something baked into the book.

    `maps_dir`, if given, opts into Phase 4 map generation (see
    app/core/dungeon_map.py) -- SVG files get written there and embedded
    by relative filename, so the returned markdown must be saved
    alongside that directory for the image links to resolve. Left as
    None (the default), render_module_document makes no network calls at
    all, exactly as it did before Phase 4 existed.
    """
    if isinstance(maps_dir, str):
        maps_dir = Path(maps_dir)
    parts: list[str] = [f"# {campaign.get('name', 'Untitled Adventure')}", ""]

    author = campaign.get("author")
    if author:
        parts.append(f"*by {author}*")
        parts.append("")
    setting = campaign.get("setting")
    tone = campaign.get("tone")
    if setting or tone:
        meta = " · ".join(b for b in (setting, tone) if b)
        parts.append(f"*{meta}*")
        parts.append("")

    parts.append(build_adventure_overview(campaign))
    parts.append("")

    parts.append("## Locations")
    parts.append("")
    # Chapter headings emitted ON CHANGE, not one heading per declared
    # chapter -- avoids an empty section for any of a story's chapters
    # that never got a location tagged to it (confirmed real: 5 of Lord
    # of the Flies' own 12 chapters have zero tagged locations), while
    # still giving locations that DO carry a chapter tag a real, grouped
    # section header the way a professional module groups areas under a
    # named region/part rather than a flat, unbroken list.
    #
    # Two guards, both confirmed real via a live full-pipeline rebuild
    # (user-reported: "a numeral one in a heading by itself which means
    # nothing" and "chapters out of order"):
    #
    # 1. A location's own `chapter` field is NOT guaranteed to be one of
    #    campaign["chapters"]' own declared titles -- a chunk can tag a
    #    location with a stray value ("1", or "THE HUNTER", the book's
    #    own title, not a chapter) that was never independently declared
    #    via its own "## CHAPTER:" block. Printing THAT verbatim as a
    #    "## 1" section heading is meaningless to a reader; only emit a
    #    heading for a chapter that's actually in the declared list.
    #
    # 2. Even among declared chapters, nothing stops the SAME chapter
    #    from tagging two locations that aren't adjacent in reading
    #    order (e.g. "The Wraith" recurring at three separate, non-
    #    consecutive points in the linearized chain) -- printing a
    #    second "## The Wraith" heading later reads as the story jumping
    #    backward. Track position in the declared list instead of the
    #    raw string, and only advance the heading forward, never repeat
    #    or backtrack -- a later location whose own tag names an earlier
    #    (or already-seen) chapter simply continues under whichever
    #    heading is already showing, rather than interrupting it.
    declared_chapters = campaign.get("chapters") or []
    chapter_index = {title: i for i, title in enumerate(declared_chapters)}
    last_chapter_idx: int | None = None
    for number, loc in enumerate(_linearize_locations(campaign), start=1):
        chapter = loc.get("chapter")
        idx = chapter_index.get(chapter) if chapter else None
        if idx is not None and (last_chapter_idx is None or idx > last_chapter_idx):
            parts.append(f"## {chapter}")
            parts.append("")
            last_chapter_idx = idx
        parts.append(_render_location(
            loc, campaign, ruleset, party_levels, number, maps_dir, dungeongen_url,
        ))
        parts.append("")

    lore_section = _render_lore(campaign)
    if lore_section:
        parts.append(lore_section)

    for quest in campaign.get("quests") or []:
        track = _render_quest_track(quest, campaign)
        if track:
            parts.append(track)

    return "\n".join(parts).rstrip() + "\n"
