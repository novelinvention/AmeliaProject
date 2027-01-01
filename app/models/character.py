"""Pydantic models for player characters, NPCs, items, and quests."""

from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Player character
# ---------------------------------------------------------------------------
class AttributeScores(BaseModel):
    STR: int = 10
    DEX: int = 10
    CON: int = 10
    INT: int = 10
    WIS: int = 10
    CHA: int = 10


class CharacterCreate(BaseModel):
    campaign_id: int
    name: str = Field(..., min_length=1, max_length=80)
    race: str = "Human"
    character_class: str = "Fighter"
    # Story-mode only: a book-specific display name for character_class's
    # archetype (e.g. "Sorceress" for the "Wizard" archetype), from a
    # campaign's own extracted campaign_classes (tools/import_adventure.py's
    # generate_story_character_classes, surfaced via GET /{campaign_id}/
    # character-options). Purely cosmetic -- character_class itself is
    # always the real archetype name every mechanical lookup (is_caster,
    # HIT_DICE, spell slots) keys off; this is never read by any of them.
    # None means "just show character_class as-is."
    class_display_name: str | None = None
    subclass: str = ""
    background: str = ""
    alignment: str = "True Neutral"
    personality_traits: str = ""
    ideals: str = ""
    bonds: str = ""
    flaws: str = ""
    attributes: AttributeScores = Field(default_factory=AttributeScores)
    use_standard_array: bool = False
    roll_stats: bool = False
    # Set only when creating a story-mode protagonist stand-in under a
    # different name than the one detected at import (PHASES.md Phase
    # 12.4) -- see Character.protagonist_source_name below.
    protagonist_source_name: str | None = None
    #: Sent by the page, not stored: a player creating a character is held to the seat rules (app/world/party.py).
    client_id: str | None = None
    # Starting level -- defaults to 1 for an ordinary new character. A
    # protagonist stand-in passes the suggested level derived from the
    # source NPC's HP (see level_from_npc_hp) instead, so a canonically
    # powerful character doesn't start as fragile as a fresh adventurer.
    level: int = Field(1, ge=1, le=20)


class Character(BaseModel):
    id: int
    campaign_id: int
    name: str
    race: str
    character_class: str
    class_display_name: str | None = None
    subclass: str
    level: int
    xp: int
    background: str
    alignment: str
    personality_traits: str
    ideals: str
    bonds: str
    flaws: str
    str_score: int
    dex_score: int
    con_score: int
    int_score: int
    wis_score: int
    cha_score: int
    hp: int
    max_hp: int
    temp_hp: int
    armor_class: int
    speed: int
    proficiency_bonus: int
    inspiration: int
    hit_dice: str
    death_saves: dict[str, int]
    conditions: list[str]
    features: list[str]
    proficiencies: list[str]
    languages: list[str]
    spells: dict[str, Any]
    currency: dict[str, int]
    current_location: str
    created_at: str
    claimed_by: str | None = None
    in_use: bool = False
    # If set, this character is a story-mode protagonist stand-in playing
    # under a different name than the source material's -- e.g. embodying
    # "Alden"'s narrative role while going by "Marcus" in this game. The
    # narrator uses this to tell the LLM to always address the character
    # by their actual `name`, never this original detected name (PHASES.md
    # Phase 12.4).
    protagonist_source_name: str | None = None
    # Active combat buffs (PHASES.md Phase 31), e.g. from a Potion of
    # Heroism: [{"name": str, "attack_bonus": int, "damage_bonus": int,
    # "ac_bonus": int, "damage_resistance_pct": int}]. Folded into combat
    # stats at Combatant.from_player construction time; cleared when the
    # encounter that granted them ends.
    active_effects: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# NPC
# ---------------------------------------------------------------------------
class NotableQuote(BaseModel):
    """A verbatim, cited line an NPC actually spoke somewhere in the source
    material (story-mode import only -- see story_chunk_extract.txt's QUOTE
    block). Tagged with the location it was said in so the narrator only
    ever surfaces it while that NPC is speaking in that same place,
    preserving story flow instead of a quote from one scene leaking into an
    unrelated one (app/agents/npc_agent.py's build_context_block). `used`
    is set once the narrator's response actually included this exact line
    (app/agents/narrator.py, post-generation) -- a used quote is never
    offered again, so each notable quote surfaces at most once per
    playthrough."""
    location: str = ""
    text: str = ""
    citation: str = ""
    used: bool = False


class NPCRelationship(BaseModel):
    """A researched or hand-authored fact about how this NPC relates to
    ANOTHER named NPC in the same cast -- distinct from the `relationships`
    DB column (app/world/reactions.py's npc_disposition action), which
    tracks the PARTY's own standing with one NPC, not how two NPCs relate
    to each other. Deliberately its own model with a mandatory `source`,
    same citation discipline as NotableQuote: a claim with no traceable
    origin is exactly the kind of thing this project has been burned by
    treating as fact before (see tools/import_adventure.py's grounding
    rules) -- `source` is either a location/page citation for something
    grounded in the imported book itself, or (for tools/import_adventure.py
    --research-relationships) the external reference the research pass
    drew it from, so a wrong or outdated claim is always traceable back to
    where it came from and can be corrected or removed.

    Surfaced by app/agents/npc_agent.py's _format_npc only when `npc`
    names someone ALSO physically present in the current scene -- a
    relationship to someone who isn't there yet has nothing useful to add
    to this turn's narration, and would risk leaking a spoiler about a
    character the player hasn't met."""
    npc: str = ""
    description: str = ""
    source: str = ""
    #: Optional, written by the importer's Cast Guide (`tools/cast_guide.py`) or
    #: hand-authored: family / partner / friend / mentor / protege / ally /
    #: colleague / superior / subordinate / rival / enemy / acquaintance /
    #: stranger.
    standing: str = ""
    #: What this NPC calls the other, as shown in the book's dialogue.
    address_as: str = ""
    #: True when the two already knew each other when the story opens.
    known_before_story: bool | None = None
    #: A relationship that forms during the story stays hidden until the
    #: campaign reaches this chapter (a `chapters:` title).
    since_chapter: str | None = None
    #: Later developments, each [{since_chapter, description, source}],
    #: shown once its chapter is reached. An optional `address_as` on one
    #: replaces the form of address from that chapter on ("XO" -> "Captain").
    later: list[dict[str, Any]] = []


class NPCCreate(BaseModel):
    campaign_id: int
    name: str = Field(..., min_length=1, max_length=80)
    #: A short third-person descriptor shown to the player IN PLACE of `name`
    #: until they learn the name -- "an old tinker", "a hooded brigand".
    #: MODULE MODE ONLY (a party of strangers); story mode always shows the
    #: name, since the protagonist knows their own world. Empty = always
    #: show the name (every NPC before this field existed, and the story-mode
    #: default). See app/world/npc_identity.py.
    appearance: str = ""
    #: True => the party already knows this NPC's name on sight (a public
    #: figure, someone from the protagonist's backstory). Only meaningful
    #: alongside `appearance` in module mode.
    known_from_start: bool = False
    race: str = "Human"
    npc_class: str = ""
    faction: str = ""
    alignment: str = "True Neutral"
    personality: dict[str, str] = Field(
        default_factory=lambda: {"traits": "", "ideals": "", "bonds": "", "flaws": ""}
    )
    goals: list[str] = []
    secrets: list[str] = []
    history: str = ""
    #: GM-only background/context, same "never shown to the player
    #: directly" discipline as a location's own dm_notes (see
    #: app.campaign_loader.loader._insert_location) -- confirmed real gap
    #: this closes: NPCCreate had no field for it at all, so an authored
    #: `dm_notes:` on an NPC (a hand-authored gold campaign's own way of
    #: recording things like "his operators: X, Y, Z" or "his real secret
    #: is...") was silently dropped at load time, invisible to everything
    #: including the narrator itself -- not merely hidden from the player,
    #: genuinely never read by anything. Surfaced by app/agents/
    #: npc_agent.py's _format_npc alongside Goals/Secrets, same "shapes
    #: behavior, never stated outright" rule (see narrator_system.txt).
    dm_notes: str = ""
    #: How this NPC talks -- word choice, rhythm, what they call people
    #: (the importer's Cast Guide, or hand-authored; `tools/cast_guide.py`).
    voice: str = ""
    hp: int = 10
    max_hp: int = 10
    armor_class: int = 10
    str_score: int = 10
    dex_score: int = 10
    con_score: int = 10
    int_score: int = 10
    wis_score: int = 10
    cha_score: int = 10
    challenge_rating: str = "0"
    location: str = ""
    currency: dict[str, int] = Field(
        default_factory=lambda: {"cp": 0, "sp": 0, "ep": 0, "gp": 0, "pp": 0}
    )
    notable_quotes: list[NotableQuote] = []
    #: Facts about how this NPC relates to OTHER named NPCs -- see
    #: NPCRelationship's own docstring for why this is a separate model
    #: from the `relationships` DB column, and how it differs from
    #: notable_quotes above (a relationship is a fact the narrator can
    #: draw on in prose; a notable_quote is a verbatim line). Empty for
    #: every NPC imported before this existed, and for most NPCs even
    #: after -- most characters don't need one, and inventing weak ones
    #: just to fill the field is exactly the wrong instinct here.
    known_relationships: list[NPCRelationship] = []
    #: Pre-written conversation lines (Phase 65), generated once at import
    #: time: greeting / farewell / busy / unknown_topic plus a `topics` map
    #: of topic-key -> line. Empty for every NPC imported before dialogue
    #: generation existed, which is the ordinary case, not an error.
    dialogue: dict[str, Any] = Field(default_factory=dict)
    #: Optional richer combat block for a named NPC who should fight as
    #: more than a CR-scaled generic swing -- a boss villain. Passthrough
    #: dict; the shape mirrors a data/bestiary.yaml entry's combat fields:
    #:   {attacks: [{name, attack_bonus, damage_dice, damage_type}],
    #:    traits: "...", damage_resistances: [...], damage_immunities: [...],
    #:    condition_immunities: [...], legendary_actions: [...],
    #:    lair_actions: [...]}
    #: Combatant.from_npc reads attacks[0] directly today; the rest travels
    #: with the campaign and feeds the combat narrator's context (full 5e
    #: resistance / multiattack / legendary-action math is not modelled
    #: yet). Empty for every ordinary NPC.
    combat_profile: dict[str, Any] = Field(default_factory=dict)
    # Story-mode-only chapter gate (see app/world/chapters.py): None means
    # "present from the start", same as every NPC before this field
    # existed. Set only for a character whose first real appearance is
    # late in the book (a rescuer, a new arrival) -- must exactly match one
    # of the campaign's `chapters:` list entries to have any effect.
    present_from_chapter: str | None = None
    # Finer-grained sibling to present_from_chapter, keyed to the global
    # quest-beat `order` value instead of a chapter title (see
    # app/world/chapters.py's npc_beat_gate_passes) -- None means "no
    # restriction," same as every NPC before this field existed.
    present_from_order: int | None = None
    # True only for a protagonist's pre-reveal alias NPC (see
    # tools/import_adventure.py's consolidate_protagonist_aliases) --
    # kept as its own record so other NPCs' triggers can still reference
    # the pre-reveal name, but absorbed alongside the real protagonist
    # NPC the moment a player's character embodies that identity (see
    # app/api/characters.py's absorb_npc_into_character), so it never
    # lingers as a second, separately-interactable copy of the player.
    # False for every ordinary NPC.
    is_protagonist_alias: bool = False
    # A story companion who stays physically with the protagonist as the
    # story moves, rather than being pinned to wherever they were first
    # introduced (see app/world/world_engine.py's relocate_traveling_npcs,
    # called from every real character-location update path). False for
    # every ordinary NPC -- must be set explicitly.
    travels_with_player: bool = False
    # Story-mode only: {chapter_title: location_id}, an NPC who's
    # genuinely in a different physical place each chapter per the source
    # text (tools/import_adventure.py's _merge_extracts builds this from
    # every chunk's own location mention). Synced forward into `location`
    # as the campaign's chapter advances (app/world/chapters.py's
    # sync_npc_locations_for_chapter) rather than read directly by
    # presence checks -- see that function's own docstring. Empty for
    # every NPC who only ever appears in one place.
    location_by_chapter: dict[str, str] = Field(default_factory=dict)
    # Story-mode only: every room the source text gives this NPC a scene
    # in, in first-seen order (tools/import_adventure.py's _merge_extracts
    # builds this). `location` above is just the spawn point (first
    # entry); the runtime pulls the NPC to whichever of these rooms the
    # player enters -- see app/world/world_engine.py's
    # place_scene_npcs_for_location. Empty for an NPC who only ever appears
    # in one place (their `location` covers it).
    scene_locations: list[str] = Field(default_factory=list)


class NPC(NPCCreate):
    id: int
    is_alive: bool
    created_at: str
    last_encountered: str | None


class NPCUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    race: str | None = None
    npc_class: str | None = None
    faction: str | None = None
    alignment: str | None = None
    personality: dict[str, str] | None = None
    goals: list[str] | None = None
    secrets: list[str] | None = None
    history: str | None = None
    hp: int | None = None
    max_hp: int | None = None
    armor_class: int | None = None
    str_score: int | None = None
    dex_score: int | None = None
    con_score: int | None = None
    int_score: int | None = None
    wis_score: int | None = None
    cha_score: int | None = None
    challenge_rating: str | None = None
    location: str | None = None
    currency: dict[str, int] | None = None
    is_alive: bool | None = None
    present_from_chapter: str | None = None
    present_from_order: int | None = None
    travels_with_player: bool | None = None
    location_by_chapter: dict[str, str] | None = None
    scene_locations: list[str] | None = None


# ---------------------------------------------------------------------------
# Quest
# ---------------------------------------------------------------------------
class QuestStage(BaseModel):
    description: str
    completed: bool = False
    dm_notes: str = ""
    #: Deterministic completion trigger (location / talked_to+topic /
    #: has_item / chapter). See app/world/story_progress.py. Empty means this
    #: stage does not auto-advance.
    advance_when: dict[str, Any] = {}
    #: Position in the campaign's single global story sequence. The hint shows
    #: only the earliest incomplete beat, so this is what lets quests
    #: interleave the way the source narrative actually does. None means
    #: "unordered" -- those sort after every ordered stage.
    order: int | None = None
    #: The chapter this beat belongs to. Completing it moves the campaign's
    #: chapter high-water mark. Chapters are narrative time, not place, so
    #: beats carry them -- see app/world/chapters.py's advance_to_chapter.
    chapter: str = ""
    #: The source book's own spoken lines for the exchange that completes this stage
    #: (`Speaker: "line"`, one per line, verbatim). When the player's action completes the stage, the
    #: narrator is told to have those characters say exactly these lines instead of inventing a reply
    #: or borrowing a line from some other moment. Empty means no such constraint.
    book_dialogue: str = ""
    #: People who walk out when this stage is done: `[{npc, to, text}]`. Each one standing in the player's room moves to
    #: location `to`, and `text` is narrated. See app/world/story_progress.py's apply_departures.
    departs: list[dict[str, Any]] = []
    #: Narrated word for word once this stage is done: what the exchange leads to (a crossing, a gift).
    then_tell: str = ""
    #: Where this stage carries the player (and whoever shares the room) once it is done: a ride, not a walk.
    move_to: str = ""
    #: Exchanges counted so far toward advance_when.min_exchanges (maintained by app/world/story_progress.py).
    exchanges: int = 0
    #: How to STAGE this beat (non-secret: the look, sound and stakes of the scene). Unlike dm_notes -- which never reach
    #: the narration -- this is given to the narrator while the beat is the current one, to be narrated in its own words.
    staging: str = ""


class QuestCreate(BaseModel):
    campaign_id: int
    name: str = Field(..., min_length=1)
    description: str = ""
    stages: list[QuestStage] = []
    rewards: dict[str, Any] = {}
    giver_npc_id: int | None = None


class Quest(BaseModel):
    id: int
    campaign_id: int
    name: str
    description: str
    status: str
    discovered: bool = True
    stages: list[QuestStage]
    current_stage: int
    rewards: dict[str, Any]
    world_consequences: str = ""
    giver_npc_id: int | None = None
    created_at: str
    completed_at: str | None


class QuestUpdate(BaseModel):
    name: str | None = Field(None, min_length=1)
    description: str | None = None
    status: str | None = None
    discovered: bool | None = None
    stages: list[QuestStage] | None = None
    current_stage: int | None = None
    rewards: dict[str, Any] | None = None
    giver_npc_id: int | None = None


# ---------------------------------------------------------------------------
# Item
# ---------------------------------------------------------------------------
class ItemCreate(BaseModel):
    campaign_id: int
    name: str = Field(..., min_length=1)
    description: str = ""
    item_type: str = "misc"
    properties: dict[str, Any] = {}
    weight: float = 0.0
    value_cp: int = 0
    owner_type: str = "none"
    owner_id: int | None = None
    quantity: int = 1
    is_magical: bool = False
    attunement_required: bool = False


class Item(ItemCreate):
    id: int
    is_equipped: bool
    created_at: str


class ItemUpdate(BaseModel):
    name: str | None = Field(None, min_length=1)
    description: str | None = None
    item_type: str | None = None
    properties: dict[str, Any] | None = None
    weight: float | None = None
    value_cp: int | None = None
    quantity: int | None = None
    is_magical: bool | None = None
    attunement_required: bool | None = None
