"""SQLite schema definition — all CREATE TABLE statements."""

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

-- Phase 2 additions ----------------------------------------------------------

CREATE TABLE IF NOT EXISTS npc_pending_questions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    character_id INTEGER REFERENCES player_characters(id),
    npc_id       INTEGER NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
    question     TEXT    NOT NULL DEFAULT '',
    location     TEXT    NOT NULL DEFAULT '',
    strikes      INTEGER NOT NULL DEFAULT 0,
    status       TEXT    NOT NULL DEFAULT 'open',
    created      TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_npc_pending_questions_npc ON npc_pending_questions(npc_id, status);

CREATE TABLE IF NOT EXISTS npc_encounters (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_id       INTEGER NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
    character_id INTEGER REFERENCES player_characters(id),
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    description  TEXT    NOT NULL DEFAULT '',
    sentiment    TEXT    NOT NULL DEFAULT 'neutral',
    timestamp    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_npc_encounters_npc ON npc_encounters(npc_id);
CREATE INDEX IF NOT EXISTS idx_npc_encounters_campaign ON npc_encounters(campaign_id);

-- Why an NPC's mood towards a character moved (app/world/attitude.py), one row per change of level.
CREATE TABLE IF NOT EXISTS npc_mood_changes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_id       INTEGER NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
    character_id INTEGER NOT NULL,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    from_level   INTEGER NOT NULL,
    to_level     INTEGER NOT NULL,
    source       TEXT    NOT NULL DEFAULT '',
    action       TEXT    NOT NULL DEFAULT '',
    excerpt      TEXT    NOT NULL DEFAULT '',
    reason       TEXT    NOT NULL DEFAULT '',
    timestamp    TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_npc_mood_changes_npc ON npc_mood_changes(npc_id, character_id);

-- What each NPC remembers about a character (app/world/memory.py).
CREATE TABLE IF NOT EXISTS npc_memories (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_id       INTEGER NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
    character_id INTEGER NOT NULL,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    kind         TEXT    NOT NULL DEFAULT 'said',
    what         TEXT    NOT NULL,
    importance   INTEGER NOT NULL DEFAULT 1,
    place        TEXT    NOT NULL DEFAULT '',
    timestamp    TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(npc_id, character_id, what)
);

CREATE TABLE IF NOT EXISTS npc_knowledge (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_id      INTEGER NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    key         TEXT    NOT NULL,
    value       TEXT    NOT NULL,
    learned_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(npc_id, key)
);

CREATE TABLE IF NOT EXISTS session_summaries (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER NOT NULL UNIQUE REFERENCES sessions(id) ON DELETE CASCADE,
    campaign_id      INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    summary_text     TEXT    NOT NULL DEFAULT '',
    key_events       TEXT    NOT NULL DEFAULT '[]',
    npcs_encountered TEXT    NOT NULL DEFAULT '[]',
    quests_advanced  TEXT    NOT NULL DEFAULT '[]',
    created_at       TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS memories (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    session_id   INTEGER REFERENCES sessions(id),
    memory_type  TEXT    NOT NULL DEFAULT 'event',
    content      TEXT    NOT NULL,
    importance   INTEGER NOT NULL DEFAULT 5,
    vector_id    TEXT    DEFAULT NULL,
    discovered   INTEGER NOT NULL DEFAULT 1,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_memories_campaign ON memories(campaign_id);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(campaign_id, memory_type);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_vector_id ON memories(vector_id) WHERE vector_id IS NOT NULL;

-- End Phase 2 ----------------------------------------------------------------

CREATE TABLE IF NOT EXISTS campaigns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    description TEXT    NOT NULL DEFAULT '',
    setting     TEXT    NOT NULL DEFAULT 'Forgotten Realms',
    tone        TEXT    NOT NULL DEFAULT 'serious',
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    is_active   INTEGER NOT NULL DEFAULT 0,
    settings    TEXT    NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS player_characters (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id       INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    name              TEXT    NOT NULL,
    race              TEXT    NOT NULL DEFAULT 'Human',
    character_class   TEXT    NOT NULL DEFAULT 'Fighter',
    class_display_name TEXT   DEFAULT NULL,
    subclass          TEXT    NOT NULL DEFAULT '',
    level             INTEGER NOT NULL DEFAULT 1,
    xp                INTEGER NOT NULL DEFAULT 0,
    background        TEXT    NOT NULL DEFAULT '',
    alignment         TEXT    NOT NULL DEFAULT 'True Neutral',
    personality_traits TEXT   NOT NULL DEFAULT '',
    ideals            TEXT    NOT NULL DEFAULT '',
    bonds             TEXT    NOT NULL DEFAULT '',
    flaws             TEXT    NOT NULL DEFAULT '',
    str_score         INTEGER NOT NULL DEFAULT 10,
    dex_score         INTEGER NOT NULL DEFAULT 10,
    con_score         INTEGER NOT NULL DEFAULT 10,
    int_score         INTEGER NOT NULL DEFAULT 10,
    wis_score         INTEGER NOT NULL DEFAULT 10,
    cha_score         INTEGER NOT NULL DEFAULT 10,
    hp                INTEGER NOT NULL DEFAULT 10,
    max_hp            INTEGER NOT NULL DEFAULT 10,
    temp_hp           INTEGER NOT NULL DEFAULT 0,
    armor_class       INTEGER NOT NULL DEFAULT 10,
    speed             INTEGER NOT NULL DEFAULT 30,
    proficiency_bonus INTEGER NOT NULL DEFAULT 2,
    inspiration       INTEGER NOT NULL DEFAULT 0,
    hit_dice          TEXT    NOT NULL DEFAULT '1d8',
    death_saves       TEXT    NOT NULL DEFAULT '{"successes":0,"failures":0}',
    conditions        TEXT    NOT NULL DEFAULT '[]',
    active_effects    TEXT    NOT NULL DEFAULT '[]',
    features          TEXT    NOT NULL DEFAULT '[]',
    proficiencies     TEXT    NOT NULL DEFAULT '[]',
    languages         TEXT    NOT NULL DEFAULT '["Common"]',
    spells            TEXT    NOT NULL DEFAULT '{}',
    currency          TEXT    NOT NULL DEFAULT '{"cp":0,"sp":0,"ep":0,"gp":0,"pp":0}',
    current_location  TEXT    NOT NULL DEFAULT 'Starting Area',
    claimed_by        TEXT    DEFAULT NULL,
    claimed_at        TEXT    DEFAULT NULL,
    joined_at         TEXT    DEFAULT NULL,
    last_player       TEXT    DEFAULT NULL,
    protagonist_source_name TEXT DEFAULT NULL,
    created_at        TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS npcs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id      INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    name             TEXT    NOT NULL,
    appearance       TEXT    NOT NULL DEFAULT '',
    known_from_start INTEGER NOT NULL DEFAULT 0,
    race             TEXT    NOT NULL DEFAULT 'Human',
    npc_class        TEXT    NOT NULL DEFAULT '',
    faction          TEXT    NOT NULL DEFAULT '',
    alignment        TEXT    NOT NULL DEFAULT 'True Neutral',
    personality      TEXT    NOT NULL DEFAULT '{"traits":"","ideals":"","bonds":"","flaws":""}',
    goals            TEXT    NOT NULL DEFAULT '[]',
    secrets          TEXT    NOT NULL DEFAULT '[]',
    relationships    TEXT    NOT NULL DEFAULT '{}',
    history          TEXT    NOT NULL DEFAULT '',
    dm_notes         TEXT    NOT NULL DEFAULT '',
    voice            TEXT    NOT NULL DEFAULT '',
    hp               INTEGER NOT NULL DEFAULT 10,
    max_hp           INTEGER NOT NULL DEFAULT 10,
    armor_class      INTEGER NOT NULL DEFAULT 10,
    str_score        INTEGER NOT NULL DEFAULT 10,
    dex_score        INTEGER NOT NULL DEFAULT 10,
    con_score        INTEGER NOT NULL DEFAULT 10,
    int_score        INTEGER NOT NULL DEFAULT 10,
    wis_score        INTEGER NOT NULL DEFAULT 10,
    cha_score        INTEGER NOT NULL DEFAULT 10,
    challenge_rating TEXT    NOT NULL DEFAULT '0',
    is_alive         INTEGER NOT NULL DEFAULT 1,
    location         TEXT    NOT NULL DEFAULT '',
    currency         TEXT    NOT NULL DEFAULT '{"cp":0,"sp":0,"ep":0,"gp":0,"pp":0}',
    notable_quotes   TEXT    NOT NULL DEFAULT '[]',
    known_relationships TEXT NOT NULL DEFAULT '[]',
    dialogue         TEXT    NOT NULL DEFAULT '{}',
    present_from_chapter TEXT DEFAULT NULL,
    present_from_order INTEGER DEFAULT NULL,
    is_protagonist_alias INTEGER NOT NULL DEFAULT 0,
    travels_with_player INTEGER NOT NULL DEFAULT 0,
    location_by_chapter TEXT NOT NULL DEFAULT '{}',
    scene_locations  TEXT    NOT NULL DEFAULT '[]',
    -- Optional richer combat block for a named NPC who fights as more than
    -- a CR-scaled generic attack (a boss villain). JSON:
    --   {attacks:[{name,attack_bonus,damage_dice,damage_type}],
    --    traits:"...", damage_resistances:[], damage_immunities:[],
    --    condition_immunities:[], legendary_actions:[], lair_actions:[]}
    -- Combatant.from_npc uses attacks[0] directly; the rest travels with
    -- the campaign and feeds the combat narrator (not yet full 5e math).
    combat_profile   TEXT    NOT NULL DEFAULT '{}',
    is_combat_temp   INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT    NOT NULL DEFAULT (datetime('now')),
    last_encountered TEXT    DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id    INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    session_number INTEGER NOT NULL DEFAULT 1,
    started_at     TEXT    NOT NULL DEFAULT (datetime('now')),
    ended_at       TEXT    DEFAULT NULL,
    summary        TEXT    NOT NULL DEFAULT '',
    is_active      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    character_id INTEGER REFERENCES player_characters(id),
    event_type   TEXT    NOT NULL,
    description  TEXT    NOT NULL,
    data         TEXT    NOT NULL DEFAULT '{}',
    location_id  TEXT    DEFAULT NULL,
    timestamp    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS idx_events_campaign ON events(campaign_id);

CREATE TABLE IF NOT EXISTS quests (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id         INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    name                TEXT    NOT NULL,
    description         TEXT    NOT NULL DEFAULT '',
    status              TEXT    NOT NULL DEFAULT 'active',
    discovered          INTEGER NOT NULL DEFAULT 1,
    stages              TEXT    NOT NULL DEFAULT '[]',
    current_stage       INTEGER NOT NULL DEFAULT 0,
    rewards             TEXT    NOT NULL DEFAULT '{}',
    world_consequences  TEXT    NOT NULL DEFAULT '',
    giver_npc_id        INTEGER REFERENCES npcs(id),
    created_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    completed_at        TEXT    DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS locations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id   INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    location_id   TEXT    NOT NULL,
    name          TEXT    NOT NULL,
    description   TEXT    NOT NULL DEFAULT '',
    location_type TEXT    NOT NULL DEFAULT 'room',
    connections   TEXT    NOT NULL DEFAULT '{}',
    state         TEXT    NOT NULL DEFAULT '{}',
    region        TEXT    NOT NULL DEFAULT '',
    is_visited    INTEGER NOT NULL DEFAULT 0,
    map_data      TEXT    NOT NULL DEFAULT '',
    created_at    TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(campaign_id, location_id)
);

CREATE TABLE IF NOT EXISTS items (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id         INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    name                TEXT    NOT NULL,
    description         TEXT    NOT NULL DEFAULT '',
    item_type           TEXT    NOT NULL DEFAULT 'misc',
    properties          TEXT    NOT NULL DEFAULT '{}',
    weight              REAL    NOT NULL DEFAULT 0.0,
    value_cp            INTEGER NOT NULL DEFAULT 0,
    owner_type          TEXT    NOT NULL DEFAULT 'none',
    owner_id            INTEGER DEFAULT NULL,
    quantity            INTEGER NOT NULL DEFAULT 1,
    is_magical          INTEGER NOT NULL DEFAULT 0,
    attunement_required INTEGER NOT NULL DEFAULT 0,
    is_equipped         INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_items_owner ON items(owner_type, owner_id);

CREATE TABLE IF NOT EXISTS combat_encounters (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    campaign_id        INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    participants       TEXT    NOT NULL DEFAULT '[]',
    initiative_order   TEXT    NOT NULL DEFAULT '[]',
    current_turn_index INTEGER NOT NULL DEFAULT 0,
    round_number       INTEGER NOT NULL DEFAULT 1,
    is_active          INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS world_state (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    key         TEXT    NOT NULL,
    value       TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(campaign_id, key)
);

-- A dedicated, append-only record of every Arch action actually applied
-- (app/api/arch.py) -- deliberately separate from `events` (that table's
-- session_id is NOT NULL and it's the in-fiction story log; this is a
-- meta/admin log of database edits, not something that happened in the
-- story). Logged tool/args/target capture exactly what call was made;
-- success/error/entity capture exactly what happened, including why a
-- failed action failed -- both proposed and confirmed actions that were
-- actually applied get a row here, success or failure alike.
CREATE TABLE IF NOT EXISTS arch_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id  INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    character_id INTEGER REFERENCES player_characters(id),
    tool         TEXT    NOT NULL,
    args         TEXT    NOT NULL DEFAULT '{}',
    target       TEXT    DEFAULT NULL,
    summary      TEXT    NOT NULL DEFAULT '',
    success      INTEGER NOT NULL,
    error        TEXT    DEFAULT NULL,
    entity       TEXT    DEFAULT NULL,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_arch_log_campaign ON arch_log(campaign_id);
"""
