"""Prompt templates for each agent role.

The actual prompt TEXT lives in plain-text files under the top-level
`prompts/` directory (see prompts/README.md), loaded via
app.llm.prompt_loader -- this module only assembles the pieces (which
sections apply this turn, formatting dynamic lists) and exposes the same
names/functions callers already imported before that split.
"""

from __future__ import annotations

from app.llm.prompt_loader import load_prompt
from app.core.genre_catalog import GENRE_LABELS, NO_MAGIC_GENRES

NARRATOR_SYSTEM = load_prompt("narrator_system.txt")
RULES_SYSTEM = load_prompt("rules_system.txt")
COMBAT_NARRATOR_SYSTEM = load_prompt("combat_narrator_system.txt")
QUEST_SUMMARISER_SYSTEM = load_prompt("quest_summariser_system.txt")


def combat_turn_context(
    hints: list[str], round_number: int,
    location_name: str = "", roster: str = "",
) -> str:
    """Build a user-turn message for the combat narrator from a list of
    mechanical hints, plus (so the narrator stops inventing terrain and
    resurrecting the dead) where the fight is and exactly who is in it."""
    lines = [f"=== ROUND {round_number} ==="]
    if location_name:
        lines.append(f"SETTING: {location_name} — narrate the fight here, not somewhere invented.")
    if roster:
        lines.append(
            f"COMBATANTS: {roster}. These are the ONLY people in this fight — "
            f"do not add others. Anyone marked [down] is unconscious/dead and takes no action."
        )
    lines.extend(hints)
    return "\n".join(lines)


#: Rare, paired Unicode brackets that never occur in ordinary English
#: prose -- kept in sync with app/core/dialogue_split.py's
#: SPEAKER_MARK_OPEN/SPEAKER_MARK_CLOSE (imported, not redefined, so a
#: future change to one can't silently drift from the other).
def _speaker_marker_instruction() -> str:
    from app.core.dialogue_split import SPEAKER_MARK_OPEN as O, SPEAKER_MARK_CLOSE as C
    return (
        f"\n\nSpeaker tagging: immediately before the opening quotation mark of "
        f"EVERY line (or fragment of a line, if one character's own speech is "
        f"interrupted mid-sentence by a brief action beat and then continues) "
        f"spoken by a named character in this scene, insert that character's "
        f"exact name wrapped between {O} and {C}, with nothing else inside the "
        f"brackets -- for example: {O}Dana Reyes{C}\"We have chatter,\" she says. "
        f"Use the character's exact name as it appears in the scene. Tag every "
        f"single spoken fragment this way, including a second fragment of the "
        f"same character's own interrupted line. Never wrap the PLAYER "
        f"character's own dialogue this way -- only named cast members. This "
        f"tagging is invisible to the player and removed before they see it, so "
        f"it never breaks immersion -- write the surrounding prose exactly as "
        f"naturally as you otherwise would."
    )


def narrator_system(
    campaign_name: str, setting: str, tone: str, genre: str = "",
    campaign_rules: list[str] | None = None, speaker_markers: bool = False, script_format: bool = False,
    game_actions: bool = False,
    game_actions_off: "set[str] | None" = None,
) -> str:
    base = NARRATOR_SYSTEM.format(
        campaign_name=campaign_name,
        setting=setting,
        tone=tone,
    )
    try:
        addendum = load_prompt("narrator_tone_addenda.txt", section=tone.lower())
    except KeyError:
        addendum = ""
    if addendum:
        base += f"\n\nTone guidance: {addendum}"
    # genre (fantasy/sci-fi/horror/modern -- app/agents/genre_classifier.py)
    # is appended rather than baked into NARRATOR_SYSTEM.txt's own .format()
    # call, same reasoning as the tone addendum above: keeps the base
    # template's token budget and every existing no-genre caller (e.g.
    # tests/test_narrator_system_prompt.py's 3-arg call) byte-identical to
    # before this was added. Covers NPC dialogue too -- it's generated in
    # this same call, there's no separate LLM call for spoken NPC lines.
    if genre:
        base += (
            f"\n\nGenre: {_genre_words(genre)}. Keep every physical detail -- weapons, "
            f"technology, dialogue idiom, environments -- consistent with "
            f"this genre; never describe a firearm as a blade or bow, or "
            f"medieval trappings in a modern or sci-fi setting, or vice versa."
        )
    # Set via Arch's set_campaign_rule/remove_campaign_rule tools
    # (app/api/arch.py, app/world/campaign_rules.py) -- appended the same
    # conditional way genre is, so every existing caller that doesn't pass
    # this stays byte-identical (tests/test_narrator_system_prompt.py's
    # module-level PROMPT constant depends on that). This is the actual
    # enforcement point: NPC dialogue has no separate LLM call (same note
    # as the genre comment above), so a rule injected here alone already
    # covers it on every future turn with no other wiring.
    if campaign_rules:
        rules_text = "\n".join(f"- {r}" for r in campaign_rules)
        base += (
            f"\n\nStanding campaign rules (apply to EVERY turn, including "
            f"NPC dialogue, without exception, until removed):\n{rules_text}"
        )
    # config.yaml's narration.enable_speaker_markers -- see
    # app/core/dialogue_split.py's extract_speaker_markers for what
    # consumes this on the way back out. Appended the same conditional
    # way genre/campaign_rules are, so the off-by-default case (every
    # existing caller/test) stays byte-identical.
    if speaker_markers:
        base += _speaker_marker_instruction()
    if script_format:
        base += ("\n\nREPLY FORMAT: write every reply as the labelled script described at the end of each turn (\"> \" lines for "
                 "narration, \"Name: words\" for a person speaking). That format replaces the rules above about quotation marks "
                 "and naming the speaker in the sentence: the game adds those itself.")
    # Hidden action tags (app/world/game_actions.py) -- off for every caller that doesn't ask, so existing
    # callers and tests stay byte-identical.
    if game_actions:
        from app.world.game_actions import prompt_block
        base += prompt_block(game_actions_off)
    return base


def _genre_words(genre: str) -> str:
    """The genre as the narrator should read it, with the no-magic rule where the genre has one."""
    words = GENRE_LABELS.get(genre, genre)
    return f"{words} (the player cannot cast spells; add no magic that the story itself does not have)" if genre in NO_MAGIC_GENRES else words


def combat_narrator_system(genre: str = "") -> str:
    """COMBAT_NARRATOR_SYSTEM, optionally with a genre paragraph appended --
    same conditional-append pattern as narrator_system's own genre/tone
    handling, so the no-genre case (and any caller that hasn't been
    updated) stays byte-identical to the raw loaded constant."""
    base = COMBAT_NARRATOR_SYSTEM
    if genre:
        base += (
            f"\n\nThis is a {_genre_words(genre)} campaign. Describe attacks, weapons, "
            f"and violence in language that fits {_genre_words(genre)} -- never fantasy "
            f"sword-and-spell flourishes in a sci-fi, horror, or modern "
            f"setting, or vice versa."
        )
    return base


def _section(name: str) -> str:
    return load_prompt("narrator_user_turn_sections.txt", section=name)


def narrator_user_turn(
    character_name: str,
    character_class: str,
    level: int,
    hp: int,
    max_hp: int,
    armor_class: int,
    location_name: str,
    location_description: str,
    conditions: list[str],
    active_quests: list[str],
    recent_events: list[str],
    player_action: str,
    dice_results: str = "",
    memory_context: str = "",
    npc_context: str = "",
    spell_context: str = "",
    item_context: str = "",
    power_context: str = "",
    party_present: list[str] | None = None,
    npcs_present: list[str] | None = None,
    time_context: str = "",
    world_events: list[str] | None = None,
    available_exits: list[str] | None = None,
    path_to_destination: str = "",
    dm_notes: str = "",
    location_mechanics: list[str] | None = None,
    entry_events: list[str] | None = None,
    encounter_context: str = "",
    condition_mechanics: list[str] | None = None,
    flee_context: str = "",
    steal_context: str = "",
    break_context: str = "",
    barrier_context: str = "",
    companion_context: str = "",
    stationary_this_turn: bool = False,
    protagonist_redirect: str = "",
    require_location_confirmation: bool = False,
    scene_established: bool = False,
    prewritten_prose: dict[str, Any] | None = None,
    current_objective: str = "",
    scene_resolves: bool = False,
    brief_reply: bool = False,
    group_reply: str = "",
    script_format: bool = False,
    voices: list[dict] | None = None,
    carrying: list[str] | None = None,
    audience_young: bool = False,
    support_context: str = "",
    book_dialogue: str = "",
    scene_staging: str = "",
) -> str:
    conditions_str = ", ".join(conditions) if conditions else "None"
    quests_str = (
        "\n".join(f"  • {q}" for q in active_quests)
        if active_quests else f"  {_section('active_quests_empty')}"
    )
    events_str = (
        "\n".join(f"  [{i + 1}] {e}" for i, e in enumerate(recent_events))
        if recent_events else f"  {_section('recent_events_empty')}"
    )

    parts = [
        _section("game_state_header"),
        f"Character : {character_name} ({character_class}, Level {level})",
        f"HP        : {hp}/{max_hp}  |  AC : {armor_class}",
        f"Conditions: {conditions_str}",
        f"Location  : {location_name}",
    ]
    if audience_young:
        # Primary audience is school-aged children (developer, 2026-10-04).
        parts.append("Audience  : school-aged children -- clear, short sentences and plain words (say what an "
                     "unusual word means). You are a kind, supportive, fair grown-up narrator: notice how the player "
                     "feels in their chat and answer that too. If you are not sure what they mean, you may ask one short "
                     "clarifying question as \"Narrator:\"")
    if carrying is not None:
        # Without this the narrator cannot tell what the player actually
        # holds, so it went along with false claims ("I already got the
        # sweets" -> "the candy is in your possession now").
        shown = ", ".join(carrying[:25]) or "nothing"
        parts.append(f"Carrying  : {shown}  (everything they hold; if they claim to have "
                     f"something not listed, they do not -- say so)")

    if require_location_confirmation:
        parts.append(_section("location_confirmation").format(location_name=location_name))

    if protagonist_redirect:
        # PHASES.md Phase 12.4: only set when a player is embodying a
        # story-mode protagonist under a different name than the source
        # material's. This character's own NPC record was removed at
        # creation time (see NPCRepository.absorb_into_character), so this
        # is the only remaining place that original name could leak back
        # in -- other NPCs' extracted personality/goals/secrets text may
        # still mention it in prose the DM reads as context every turn.
        parts.append(protagonist_redirect)

    if time_context:
        parts.append(f"Time      : {time_context}")

    # Scene-setting vs action-resolution (PHASES.md Step 4 of the prompt
    # decomposition). Handing the model the full location description every
    # turn and asking it to narrate makes it re-establish the setting every
    # turn, whatever was actually asked -- measured on a deterministic
    # 28-turn replay (tools/replay_harness.py): 14 of 15 fired guards were
    # repetition, and seven consecutive DIFFERENT actions each opened with
    # the same paragraph about the same room. Once the player has already
    # been shown a place, the description becomes background for
    # consistency, plus an explicit instruction to answer only the action.
    if scene_established:
        parts += [
            "",
            _section("scene_established_header"),
            location_description or "(No description available)",
            _section("scene_established_footer"),
        ]
    else:
        parts += [
            "",
            _section("current_location_header"),
            location_description or "(No description available)",
        ]

    if available_exits:
        parts += [
            "",
            _section("exits_header"),
            _section("exits_intro"),
        ] + [f"  • {name}" for name in available_exits] + [
            _section("exits_footer"),
        ]

    if path_to_destination:
        parts += [
            "",
            _section("route_header"),
            _section("route_intro"),
            f"  {path_to_destination}",
            _section("route_footer"),
        ]

    if stationary_this_turn:
        parts.append(_section("stationary_this_turn").format(location_name=location_name))

    if condition_mechanics:
        parts += [
            "",
            _section("condition_mechanics_header"),
        ] + [f"  • {c}" for c in condition_mechanics]

    if dm_notes:
        parts += [
            "",
            _section("dm_notes_header"),
            dm_notes,
        ]

    if location_mechanics:
        parts += [
            "",
            _section("location_mechanics_header"),
        ] + [f"  • {m}" for m in location_mechanics]

    if entry_events:
        parts += [
            "",
            _section("entry_events_header"),
        ] + [f"  • {e}" for e in entry_events]

    if encounter_context:
        parts += [
            "",
            _section("encounter_header"),
            encounter_context,
        ]

    if world_events:
        parts += [
            "",
            _section("world_events_header"),
        ] + [f"  • {w}" for w in world_events]

    if party_present:
        parts += [
            "",
            _section("party_present_header"),
            _section("party_present_intro"),
        ] + [f"  • {p}" for p in party_present]

    # Always rendered, even when empty (PHASES.md Phase 43) -- this is the
    # ONLY grounding this engine gives the narrator for "who is physically
    # here" on an ordinary turn where the player doesn't name anyone
    # (NPC CONTEXT above only ever populates when detect_npcs matches a
    # name in the player's own action text). Confirmed live without this:
    # the model spontaneously narrated an NPC (Nenneke) as physically
    # present and speaking with zero grounding data involved at all, on a
    # turn that never mentioned her. An explicit "None" leaves no room for
    # the model to guess "maybe someone's here, we just weren't told" --
    # omitting the section entirely when empty would.
    parts += [
        "",
        _section("who_is_here_header"),
        _section("who_is_here_intro"),
    ] + ([f"  • {n}" for n in npcs_present] if npcs_present else [f"  {_section('who_is_here_empty')}"])

    parts += [
        "",
        _section("active_quests_header"),
        quests_str,
    ]
    # The single next global story beat (app/world/story_progress.py's
    # current_beat) -- the same one the Hint button surfaces on request.
    # Told to the model every turn (not just on Hint) so ordinary narration
    # can weave in WHY the character is doing what they're doing, instead
    # of only ever describing WHAT is in front of them. Confirmed live on a
    # large, geographically disjointed story-mode campaign: with only the
    # bare quest name list above, movement between areas read as
    # unmotivated -- nothing tied a new location back to the plot.
    if current_objective:
        parts += ["", _section("current_objective_header"), f"  {current_objective}"]
    if scene_staging and scene_staging.strip():
        # The look, sound and stakes of the beat the player is on (QuestStage.staging) -- dramatic direction, not secrets.
        parts += ["", _section("scene_staging_header"), scene_staging.strip()]
    parts += [
        "",
        _section("recent_events_header"),
        _section("recent_events_intro"),
        events_str,
    ]

    if memory_context:
        parts += ["", memory_context]

    if npc_context:
        parts += ["", npc_context]

    if spell_context:
        parts += ["", _section("spell_mechanics_header"), spell_context]

    if power_context:
        parts += ["", power_context]

    if item_context:
        parts += ["", item_context]

    if dice_results:
        parts += ["", _section("dice_results_header"), dice_results]
        dr_upper = dice_results.upper()
        if "FAILURE" in dr_upper or "FAILED" in dr_upper or "MISS" in dr_upper:
            parts.append(_section("dice_failure"))
        elif "SUCCESS" in dr_upper or "SAVED" in dr_upper or "HIT" in dr_upper:
            parts.append(_section("dice_success"))
        parts.append(_section("dice_no_invent"))

    if flee_context:
        parts += [
            "",
            _section("flee_header"),
            flee_context,
        ]

    if steal_context:
        parts += [
            "",
            _section("steal_header"),
            steal_context,
        ]

    if break_context:
        parts += [
            "",
            _section("break_header"),
            break_context,
        ]

    if barrier_context:
        parts += [
            "",
            _section("barrier_header"),
            barrier_context,
        ]

    if companion_context:
        parts += [
            "",
            _section("companion_header"),
            companion_context,
        ]

    # Pre-written narration + its reuse protocol, placed immediately before
    # the player's action and the closing reminder -- the same "LLMs attend
    # far more strongly to text right before generation" reasoning the
    # location_reminder below relies on. Absent entirely for any campaign
    # with no authored prose (every campaign predating --backfill-prose),
    # in which case the turn behaves exactly as it always did.
    if prewritten_prose:
        parts += ["", _section("prewritten_header"), _section("prewritten_intro"), ""]
        for slot, value in prewritten_prose.items():
            if isinstance(value, list):
                for i, variant in enumerate(value, 1):
                    parts.append(f"[{slot}_{i}] {variant}")
            else:
                parts.append(f"[{slot}] {value}")

    if support_context:
        parts += ["", "═══ THIS PLAYER NEEDS A HAND ═══", support_context]
    if book_dialogue and book_dialogue.strip():
        # The source novel's own lines for the exchange this action completes (QuestStage.book_dialogue):
        # placed right before the action so it is the freshest instruction when the reply is written.
        parts += ["", _section("book_dialogue_header"),
                  _section("book_dialogue_intro_script" if script_format else "book_dialogue_intro"), book_dialogue.strip()]
    parts += ["", _section("player_action_header"), player_action]

    if scene_resolves:
        # This action completes the current objective and the story jumps
        # forward (often to a new place) the instant this turn ends -- the
        # engine handles that move itself, right after your narration.
        # Bring the exchange to a clean, definitive close: give the other
        # person their final answer or reaction in full, land the beat.
        # Do NOT end on a question, a cliffhanger, or "what does X do
        # next?" -- there is no next moment with these people; the scene
        # is over.
        parts += ["", _section("scene_resolves")]

    if brief_reply:
        # A short remark to someone here ("Good job Paul"): without this a small model re-describes the whole room, lists
        # everyone in it and quotes the player back before the one line the player was waiting for.
        parts += ["", _section("brief_reply")]

    if group_reply:
        parts += ["", group_reply]

    if script_format:
        # Last of the reply instructions: the model writes "> narration" / "Name: words" and the engine writes the prose
        # (app/core/script_format.py), so who speaks each line is never guessed.
        parts += ["", _section("script_format")]
        _named = [v for v in (voices or []) if v.get("name")]
        if _named:
            parts += ["", "VOICES THAT ARE NOT IN THE ROOM (a radio, a speaker, a recording): you may give one of these a "
                      "\"Name: words\" line when the scene calls for it, even though nobody is physically there: "
                      + "; ".join(v["name"] + (f" ({v['about']})" if v.get("about") else "") for v in _named)
                      + ". Never invent any other speaker who is not here."]

    if stationary_this_turn:
        # Placed as the literal last thing before generation starts,
        # deliberately restating the same fact the GAME STATE block already
        # gave at the top -- LLMs attend far more strongly to text right
        # before they start generating than to something stated once near
        # the top of a long prompt ("lost in the middle"). Free (no extra
        # latency, no extra model call) and preventive rather than
        # reactive, unlike the drift guards in app/agents/narrator.py that
        # catch this after the fact -- meant to reduce how often those
        # guards need to fire at all, not replace them.
        parts += ["", _section("location_reminder").format(location_name=location_name)]

    # The reuse protocol goes LAST, after the action and the location
    # reminder, so it is the final thing read before generation starts.
    # Measured: with the protocol placed before the player action instead,
    # 12 of 28 real turns (43%) came back with no DECISION line at all --
    # the model simply wrote prose and ignored it, the same
    # instruction-following decay this codebase sees elsewhere once a
    # prompt passes ~2k tokens. Format instructions survive that decay far
    # better immediately before generation than several blocks earlier.
    if prewritten_prose:
        parts += ["", _section("prewritten_protocol")]

    return "\n".join(parts)
