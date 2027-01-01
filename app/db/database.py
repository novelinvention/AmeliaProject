"""Async SQLite database connection and lifecycle management."""

from __future__ import annotations
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import AsyncIterator

import aiosqlite

from app.config import get_config
from app.db.schema import SCHEMA_SQL
from app.core.text import coerce_personality, coerce_str_list

logger = logging.getLogger(__name__)

_db_path: str | None = None


def _connect(path: str) -> aiosqlite.Connection:
    """aiosqlite.connect(), transparently enabling URI mode for `file:` paths
    (e.g. a shared-cache in-memory DB: "file:name?mode=memory&cache=shared").
    Plain filesystem paths are unaffected."""
    return aiosqlite.connect(path, uri=path.startswith("file:"))


def init_db_path() -> str:
    cfg = get_config()
    path = Path(cfg.database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


async def init_database() -> None:
    """Create all tables and apply incremental migrations."""
    path = init_db_path()
    global _db_path
    _db_path = path

    async with _connect(path) as db:
        await db.executescript(SCHEMA_SQL)
        await _run_migrations(db)
        await db.commit()
    logger.info("Database initialised at %s", path)


async def _run_migrations(db: aiosqlite.Connection) -> None:
    """Idempotent schema migrations for iterative development."""
    # Ensure only one campaign is active (older rows defaulted is_active=1 for all)
    async with db.execute("SELECT COUNT(*) FROM campaigns WHERE is_active = 1") as cur:
        row = await cur.fetchone()
    if row and row[0] > 1:
        logger.info("Normalising active campaign — keeping most recent, deactivating others")
        async with db.execute(
            "SELECT id FROM campaigns WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ) as cur:
            keep = await cur.fetchone()
        if keep:
            await db.execute(
                "UPDATE campaigns SET is_active = 0 WHERE id != ?", (keep[0],)
            )

    # Phase 2→3: fix session_summaries column names
    async with db.execute("PRAGMA table_info(session_summaries)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    if "summary" in cols and "summary_text" not in cols:
        logger.info("Migrating session_summaries to new column layout")
        await db.execute("ALTER TABLE session_summaries RENAME TO _ss_old")
        await db.execute("""
            CREATE TABLE session_summaries (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id       INTEGER NOT NULL UNIQUE REFERENCES sessions(id) ON DELETE CASCADE,
                campaign_id      INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
                summary_text     TEXT    NOT NULL DEFAULT '',
                key_events       TEXT    NOT NULL DEFAULT '[]',
                npcs_encountered TEXT    NOT NULL DEFAULT '[]',
                quests_advanced  TEXT    NOT NULL DEFAULT '[]',
                created_at       TEXT    NOT NULL DEFAULT (datetime('now'))
            )
        """)
        await db.execute("""
            INSERT INTO session_summaries
                (session_id, campaign_id, summary_text, created_at)
            SELECT session_id, campaign_id, summary, generated_at FROM _ss_old
        """)
        await db.execute("DROP TABLE _ss_old")

    # Add quests.discovered for pre-existing databases (default 1 preserves
    # current visibility for quests already in play; new imports can opt a
    # quest into hidden-until-revealed via discovered: false in the YAML).
    async with db.execute("PRAGMA table_info(quests)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    if "discovered" not in cols:
        logger.info("Adding quests.discovered column")
        await db.execute(
            "ALTER TABLE quests ADD COLUMN discovered INTEGER NOT NULL DEFAULT 1"
        )

    # Add npcs.currency for the item/loot system (Phase 5) -- named NPCs and
    # materialized bestiary monsters can now carry money, same JSON-blob
    # shape already used by player_characters.currency.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    if "currency" not in cols:
        logger.info("Adding npcs.currency column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN currency TEXT NOT NULL "
            "DEFAULT '{\"cp\":0,\"sp\":0,\"ep\":0,\"gp\":0,\"pp\":0}'"
        )

    # Add npcs.dialogue -- pre-written per-NPC lines generated once at
    # import time (Phase 65), so ordinary conversation turns can be served
    # from authored text instead of regenerated. Measured motivation: of 28
    # turns in one replay, 19 regenerated and every one of them gave the
    # same reason -- authored LOCATION prose contains no people by
    # construction, so it can never answer an action aimed at a person.
    if "dialogue" not in cols:
        logger.info("Adding npcs.dialogue column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN dialogue TEXT NOT NULL DEFAULT '{}'"
        )

    # Add player_characters.claimed_by/claimed_at -- lets the app track
    # which browser session currently has a character open, so two players
    # can't pick the same character at once and in-game characters can't be
    # deleted out from under whoever is playing them.
    async with db.execute("PRAGMA table_info(player_characters)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    if "claimed_by" not in cols:
        logger.info("Adding player_characters.claimed_by/claimed_at columns")
        await db.execute("ALTER TABLE player_characters ADD COLUMN claimed_by TEXT DEFAULT NULL")
        await db.execute("ALTER TABLE player_characters ADD COLUMN claimed_at TEXT DEFAULT NULL")

    # When the player now in this seat sat down (app/world/party.py: who leads with no protagonist).
    async with db.execute("PRAGMA table_info(player_characters)") as cur:
        have = {r[1] for r in await cur.fetchall()}
    for column, kind in (("joined_at", "TEXT DEFAULT NULL"), ("last_player", "TEXT DEFAULT NULL")):
        if column not in have:
            await db.execute(f"ALTER TABLE player_characters ADD COLUMN {column} {kind}")

    # Add player_characters.protagonist_source_name (PHASES.md Phase 12.4)
    # -- set only when a player accepts the auto-suggested "play as the
    # story's protagonist" character but renames it away from the detected
    # name (e.g. keeps playing Alden's narrative role but goes by
    # "Marcus"). The narrator uses this to tell the LLM to always address
    # the character by its actual name, never the name other extracted
    # NPC/quest/lore text may still refer to them by.
    if "protagonist_source_name" not in cols:
        logger.info("Adding player_characters.protagonist_source_name column")
        await db.execute(
            "ALTER TABLE player_characters ADD COLUMN protagonist_source_name TEXT DEFAULT NULL"
        )

    # Add memories.discovered (PHASES.md Phase 13.2) -- lore previously had
    # no "known to the player yet" concept at all; retrieve_lore now only
    # returns discovered=1 rows. Defaults to 1 so this migration doesn't
    # retroactively hide any lore already sitting in an existing campaign --
    # only newly-imported lore the importer's discovery-classification pass
    # explicitly marks discovered: false starts out hidden.
    async with db.execute("PRAGMA table_info(memories)") as cur:
        mem_cols = {row[1] for row in await cur.fetchall()}
    if "discovered" not in mem_cols:
        logger.info("Adding memories.discovered column")
        await db.execute("ALTER TABLE memories ADD COLUMN discovered INTEGER NOT NULL DEFAULT 1")

    # Repair npcs.personality/goals/secrets rows written before the loader
    # coerced these fields -- the adventure importer (tools/
    # import_adventure.py) has always emitted them as flowing prose
    # strings, not the structured dict/list shape the NPC model requires,
    # so any campaign imported before this fix has rows that 500 the
    # moment anything reads them back (NPC listing, combat, narrator NPC
    # context all go through the same Pydantic validation).
    async with db.execute(
        "SELECT id, personality, goals, secrets FROM npcs"
    ) as cur:
        npc_rows = await cur.fetchall()
    repaired = 0
    for npc_id, personality_raw, goals_raw, secrets_raw in npc_rows:
        try:
            personality_val = json.loads(personality_raw)
            goals_val = json.loads(goals_raw)
            secrets_val = json.loads(secrets_raw)
        except json.JSONDecodeError:
            personality_val, goals_val, secrets_val = None, None, None
        needs_fix = (
            not isinstance(personality_val, dict)
            or not isinstance(goals_val, list)
            or not isinstance(secrets_val, list)
        )
        if needs_fix:
            await db.execute(
                "UPDATE npcs SET personality = ?, goals = ?, secrets = ? WHERE id = ?",
                (
                    json.dumps(coerce_personality(personality_val)),
                    json.dumps(coerce_str_list(goals_val)),
                    json.dumps(coerce_str_list(secrets_val)),
                    npc_id,
                ),
            )
            repaired += 1
    if repaired:
        logger.info("Repaired personality/goals/secrets shape on %d npcs row(s)", repaired)

    # Add events.location_id -- the character's current_location at the
    # moment each action/narration was logged. Lets get_recent_events()
    # tell the LLM which history entries happened at a DIFFERENT location
    # than the character is in right now, instead of only stating the
    # current location once and hoping the model weighs it over a dozen
    # same-looking history lines from elsewhere -- confirmed live to
    # snowball: one hallucinated re-entry into an already-left location
    # becomes a "recent event" that reinforces the next hallucination.
    async with db.execute("PRAGMA table_info(events)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    if "location_id" not in cols:
        logger.info("Adding events.location_id column")
        await db.execute("ALTER TABLE events ADD COLUMN location_id TEXT DEFAULT NULL")

    # Dedup quests: the loader previously used a plain INSERT with no guard,
    # so reloading the same template re-inserted every quest again. Keep the
    # oldest row per (campaign_id, name) -- it's the one future INSERT OR
    # IGNORE reloads will treat as authoritative -- then enforce uniqueness
    # going forward so this can't recur.
    await db.execute("""
        DELETE FROM quests WHERE id NOT IN (
            SELECT MIN(id) FROM quests GROUP BY campaign_id, name
        )
    """)
    await db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_quests_campaign_name ON quests(campaign_id, name)"
    )

    # Dedup npcs: `_insert_npc` had the exact same unguarded-INSERT bug as
    # quests above, so every reload of a campaign's template re-inserted
    # every NPC again -- found live with 14 named NPCs each sitting at 6
    # duplicate rows in one campaign, and confirmed present in others too.
    # Unlike quests, other tables hold real foreign references to specific
    # npc rows (npc_encounters, npc_knowledge, quests.giver_npc_id, and
    # npc-owned items), and duplicate NPC rows caused the NPC encounter
    # recorder to log the *same* encounter once per matching duplicate --
    # so this needs to repoint real data onto one surviving row per
    # (campaign_id, name), not just delete extras the way quests could.
    async with db.execute(
        "SELECT campaign_id, name, MIN(id) AS canonical_id, COUNT(*) AS cnt "
        "FROM npcs GROUP BY campaign_id, name HAVING cnt > 1"
    ) as cur:
        dup_groups = await cur.fetchall()

    npcs_removed = 0
    for group in dup_groups:
        # init_database()'s connection doesn't set row_factory (unlike
        # get_db()), so rows here are plain tuples -- positional, not
        # dict-style, matching every other query already in this function.
        campaign_id, name, canonical_id = group[0], group[1], group[2]
        async with db.execute(
            "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? AND id != ?",
            (campaign_id, name, canonical_id),
        ) as cur2:
            dup_ids = [r[0] for r in await cur2.fetchall()]
        if not dup_ids:
            continue
        placeholders = ",".join("?" * len(dup_ids))

        # npc_encounters: repoint onto the canonical id, then drop the
        # exact-duplicate rows that repointing creates (recorded once per
        # duplicate NPC match at the same moment -- same npc/session/
        # description/timestamp).
        await db.execute(
            f"UPDATE npc_encounters SET npc_id = ? WHERE npc_id IN ({placeholders})",
            (canonical_id, *dup_ids),
        )
        await db.execute(
            """DELETE FROM npc_encounters WHERE npc_id = ? AND id NOT IN (
                   SELECT MIN(id) FROM npc_encounters
                   GROUP BY npc_id, session_id, description, timestamp
               )""",
            (canonical_id,),
        )

        # npc_memories is unique per person and wording: move what does not collide; the rest goes with the duplicate.
        await db.execute(
            f"UPDATE OR IGNORE npc_memories SET npc_id = ? WHERE npc_id IN ({placeholders})",
            (canonical_id, *dup_ids),
        )

        # npc_knowledge has UNIQUE(npc_id, key) -- a blind repoint could
        # collide if two duplicate NPCs both learned the same key, so this
        # goes row by row: keep the canonical's existing value on conflict,
        # drop the duplicate.
        async with db.execute(
            f"SELECT id, key FROM npc_knowledge WHERE npc_id IN ({placeholders})",
            dup_ids,
        ) as cur3:
            knowledge_rows = await cur3.fetchall()
        for kr_id, kr_key in knowledge_rows:
            async with db.execute(
                "SELECT 1 FROM npc_knowledge WHERE npc_id = ? AND key = ?",
                (canonical_id, kr_key),
            ) as cur4:
                exists = await cur4.fetchone()
            if exists:
                await db.execute("DELETE FROM npc_knowledge WHERE id = ?", (kr_id,))
            else:
                await db.execute(
                    "UPDATE npc_knowledge SET npc_id = ? WHERE id = ?",
                    (canonical_id, kr_id),
                )

        # quests.giver_npc_id and npc-owned items are plain references with
        # no cascade -- repoint before the duplicate rows are removed below.
        await db.execute(
            f"UPDATE quests SET giver_npc_id = ? WHERE giver_npc_id IN ({placeholders})",
            (canonical_id, *dup_ids),
        )
        await db.execute(
            f"UPDATE items SET owner_id = ? WHERE owner_type = 'npc' AND owner_id IN ({placeholders})",
            (canonical_id, *dup_ids),
        )

        await db.execute(f"DELETE FROM npcs WHERE id IN ({placeholders})", dup_ids)
        npcs_removed += len(dup_ids)

    if npcs_removed:
        logger.info("Deduplicated %d duplicate npc row(s)", npcs_removed)

    await db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_npcs_campaign_name ON npcs(campaign_id, name)"
    )

    # Repair NPCs imported with 0 (or negative) hp that were never marked
    # dead -- the loader now sets is_alive from hp at import time, but this
    # fixes already-imported rows from before that existed. Confirmed live:
    # Ivanlen Ulilen and Halumir Elarmon (both written up in their own campaign as
    # already-deceased on arrival, hp: 0) showed up alive and present in the
    # player-facing "who's here" panel.
    async with db.execute(
        "SELECT id FROM npcs WHERE hp <= 0 AND is_alive = 1"
    ) as cur:
        dead_on_arrival = [row[0] for row in await cur.fetchall()]
    if dead_on_arrival:
        placeholders = ",".join("?" * len(dead_on_arrival))
        await db.execute(
            f"UPDATE npcs SET is_alive = 0 WHERE id IN ({placeholders})",
            dead_on_arrival,
        )
        logger.info("Marked %d already-imported zero-hp npc row(s) as dead", len(dead_on_arrival))

    # Add npcs.notable_quotes -- story-mode-only (tools/import_adventure.py's
    # story_chunk_extract prompt): verbatim, cited quotes an NPC actually
    # spoke somewhere in the source material, each tagged with the location
    # it was said in so the narrator can surface it only when that NPC is
    # speaking in that same place, preserving story flow instead of a quote
    # from one scene leaking into an unrelated one.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols = {row[1] for row in await cur.fetchall()}
    if "notable_quotes" not in npc_cols:
        logger.info("Adding npcs.notable_quotes column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN notable_quotes TEXT NOT NULL DEFAULT '[]'"
        )

    # Add player_characters.active_effects (PHASES.md Phase 31) -- combat
    # buffs from potions/spells (attack_bonus/damage_bonus/ac_bonus/
    # damage_resistance_pct, cleared when the encounter that granted them
    # ends). Previously every potion effect besides plain healing only
    # ever printed a flavor message with no real stat change.
    async with db.execute("PRAGMA table_info(player_characters)") as cur:
        pc_cols = {row[1] for row in await cur.fetchall()}
    if "active_effects" not in pc_cols:
        logger.info("Adding player_characters.active_effects column")
        await db.execute(
            "ALTER TABLE player_characters ADD COLUMN active_effects TEXT NOT NULL DEFAULT '[]'"
        )

    # Add npcs.present_from_chapter -- story-mode-only chapter gate (see
    # app/world/chapters.py): an NPC who only enters the story late (a
    # rescuer, a new arrival) shouldn't be flagged "physically here" the
    # moment the player first reaches their assigned location, only once
    # the campaign's story-progress marker has reached the named chapter.
    # NULL (the default) means "no restriction, present from the start",
    # so every existing campaign/NPC is completely unaffected until an
    # import explicitly sets this. Confirmed real: an example novel' naval
    # officer (present only in the story's final chapter) previously had no
    # way to express that other than mislocating him, which just moved the
    # bug rather than fixing it.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols2 = {row[1] for row in await cur.fetchall()}
    if "present_from_chapter" not in npc_cols2:
        logger.info("Adding npcs.present_from_chapter column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN present_from_chapter TEXT DEFAULT NULL"
        )

    # Add npcs.present_from_order -- story-mode-only BEAT gate (see
    # app/world/chapters.py's npc_beat_gate_passes), a finer-grained
    # sibling to present_from_chapter. Confirmed real: a strict per-
    # location movement lock keyed to quest-beat order can deadlock a
    # linear map outright (a location needed by an earlier beat can sit
    # physically AFTER one only a later beat needs), so movement itself
    # stays gated by chapter only -- this gates NPC presence/engagement
    # instead, at the finer beat-order granularity, without ever
    # touching movement or risking that same deadlock. NULL (the
    # default) means "no restriction," so every existing campaign/NPC is
    # unaffected until an import explicitly sets this.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols3 = {row[1] for row in await cur.fetchall()}
    if "present_from_order" not in npc_cols3:
        logger.info("Adding npcs.present_from_order column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN present_from_order INTEGER DEFAULT NULL"
        )

    # Add npcs.is_protagonist_alias -- story-mode only. Confirmed real:
    # consolidate_protagonist_aliases (tools/import_adventure.py) already
    # keeps a protagonist's pre-reveal alias ("Valish Outsider") as its
    # own NPC record, deliberately separate from the real, revealed
    # protagonist NPC ("Alden") -- other NPCs' quest/dialogue triggers
    # still reference the alias by its pre-reveal name, and merging
    # straight into the protagonist would make those triggers
    # unsatisfiable (a player character can't be a valid talked_to
    # target for themselves). But nothing then stopped the alias from
    # showing up as a separate, walk-up-and-interact-with NPC standing
    # in the same room as the player -- who is that exact person. This
    # flag lets absorb_npc_into_character (app/api/characters.py) sweep
    # up every alias alongside the canonical protagonist NPC the moment
    # a player's character embodies that identity, using the SAME
    # absorb_into_character delete this project already trusts for "an
    # NPC record and a player character can't both represent one
    # person" -- rather than adding a second, parallel "hide this from
    # the room" mechanism. 0/False (the default) means "not an alias,"
    # so every existing NPC/campaign is unaffected until an import
    # explicitly sets this.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols4 = {row[1] for row in await cur.fetchall()}
    if "is_protagonist_alias" not in npc_cols4:
        logger.info("Adding npcs.is_protagonist_alias column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN is_protagonist_alias INTEGER NOT NULL DEFAULT 0"
        )

    # Add npcs.travels_with_player -- a story companion who's meant to stay
    # physically with the protagonist across the whole book, not pinned to
    # wherever they were first introduced (today's only behavior: every
    # NPC's `location` is a single fixed field, and the importer's own
    # multi-chunk merge logic explicitly collapses a character mentioned
    # across many scenes down to just their earliest one). Every real
    # character-location update path (app/world/world_engine.py's
    # move_character and its improvised-location counterpart, and
    # app/agents/narrator.py's chapter-transition relocate_to) now also
    # relocates every travels_with_player NPC in the campaign to the same
    # destination, via the shared app/world/world_engine.py
    # relocate_traveling_npcs helper -- so ordinary location-equality
    # presence checks everywhere else (npc_agent.py, theft.py, breakage.py,
    # list_at_location, module_document.py) stay correct with no changes of
    # their own. 0/False (the default) means "stays where placed," same as
    # every NPC before this field existed -- must be set explicitly (hand-
    # authored YAML or the API) for a companion to follow the player.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols5 = {row[1] for row in await cur.fetchall()}
    if "travels_with_player" not in npc_cols5:
        logger.info("Adding npcs.travels_with_player column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN travels_with_player INTEGER NOT NULL DEFAULT 0"
        )

    # Add npcs.location_by_chapter -- story-mode only. A per-chapter
    # {chapter_title: location_id} timeline for an NPC who's genuinely in a
    # different physical place each chapter per the source text (a
    # traveling companion appearing across many book scenes), built by
    # tools/import_adventure.py's _merge_extracts from every chunk's own
    # `location:` mention instead of collapsing them all down to just the
    # earliest one the way the plain `location` field always has. Synced
    # forward into `location` by app/world/chapters.py's
    # sync_npc_locations_for_chapter whenever the campaign's chapter
    # high-water mark advances, so the ordinary location-equality presence
    # checks everywhere else (npc_agent.py, theft.py, breakage.py,
    # list_at_location, module_document.py) stay correct with no changes
    # of their own -- same reasoning as travels_with_player's
    # relocate_traveling_npcs just above. '{}' (the default) means "no
    # timeline," so every existing NPC/campaign is unaffected.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols6 = {row[1] for row in await cur.fetchall()}
    if "location_by_chapter" not in npc_cols6:
        logger.info("Adding npcs.location_by_chapter column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN location_by_chapter TEXT NOT NULL DEFAULT '{}'"
        )

    # Add npcs.scene_locations -- story-mode only. Every room the source
    # text gives this NPC a scene in, in first-seen order (built by
    # tools/import_adventure.py's _merge_extracts). `location` is just the
    # spawn point (the first entry); app/world/world_engine.py's
    # place_scene_npcs_for_location moves the NPC to whichever of these
    # rooms the player walks into, so a character with a later scene
    # elsewhere (Corvin -- contract in his chamber, recovery in the
    # guardhouse) is present in BOTH instead of pinned to one. '[]' (the
    # default) means "single-location NPC," so every existing NPC/campaign
    # is unaffected.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols7 = {row[1] for row in await cur.fetchall()}
    if "scene_locations" not in npc_cols7:
        logger.info("Adding npcs.scene_locations column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN scene_locations TEXT NOT NULL DEFAULT '[]'"
        )

    # Add npcs.is_combat_temp -- 1 for a bestiary monster row materialized
    # only so a fight's generic creatures can be looted/targeted
    # (app/combat/manager.py's _materialize_monsters). These aren't real
    # cast members; once dead they're swept when the party leaves the
    # room (app/world/world_engine.py's move_character) so the "In This
    # Room" panel and the npcs table don't accumulate "thug (2)", "thug
    # (3)" corpses forever. 0 (the default) for every authored NPC.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols8 = {row[1] for row in await cur.fetchall()}
    if "is_combat_temp" not in npc_cols8:
        logger.info("Adding npcs.is_combat_temp column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN is_combat_temp INTEGER NOT NULL DEFAULT 0"
        )

    # Add player_characters.class_display_name -- story-mode only. A
    # book-specific display name for this character's mechanical class
    # archetype (tools/import_adventure.py's generate_story_character_classes,
    # surfaced via GET /{campaign_id}/character-options), shown to the
    # player instead of the bare archetype name. `character_class` itself
    # is deliberately left untouched by this feature and stays whatever
    # is_caster()/HIT_DICE/spell slot tables actually key off (e.g.
    # "Wizard") -- this column is purely cosmetic, never read by any
    # mechanical lookup. NULL (the default) means "just show
    # character_class as-is," so every existing character is unaffected.
    async with db.execute("PRAGMA table_info(player_characters)") as cur:
        pc_cols2 = {row[1] for row in await cur.fetchall()}
    if "class_display_name" not in pc_cols2:
        logger.info("Adding player_characters.class_display_name column")
        await db.execute(
            "ALTER TABLE player_characters ADD COLUMN class_display_name TEXT DEFAULT NULL"
        )

    # Add npcs.combat_profile -- an optional richer combat block for a
    # named boss NPC (attacks/traits/resistances/legendary actions), so a
    # unique villain like Strahd fights as more than a CR-scaled generic
    # attack and that data travels inside the campaign. '{}' (the default)
    # for every existing NPC -- Combatant.from_npc falls back to cr_stats().
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols9 = {row[1] for row in await cur.fetchall()}
    if "combat_profile" not in npc_cols9:
        logger.info("Adding npcs.combat_profile column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN combat_profile TEXT NOT NULL DEFAULT '{}'"
        )

    # npcs.appearance / known_from_start -- progressive name disclosure in
    # MODULE mode: the party sees "an old tinker" until they learn the name.
    # '' / 0 (the defaults) for every existing NPC == show the name always,
    # which is also the permanent story-mode behaviour.
    if "appearance" not in npc_cols9:
        logger.info("Adding npcs.appearance column")
        await db.execute("ALTER TABLE npcs ADD COLUMN appearance TEXT NOT NULL DEFAULT ''")
    if "known_from_start" not in npc_cols9:
        logger.info("Adding npcs.known_from_start column")
        await db.execute("ALTER TABLE npcs ADD COLUMN known_from_start INTEGER NOT NULL DEFAULT 0")

    # Add npcs.known_relationships -- facts about how this NPC relates to
    # OTHER named NPCs in the same cast (app.models.character.
    # NPCRelationship), distinct from the `relationships` column above
    # (the PARTY's own disposition toward one NPC, not NPC-to-NPC).
    # Surfaced by app/agents/npc_agent.py's _format_npc only when the
    # named other NPC is also physically present in the scene. '[]' (the
    # default) for every existing NPC -- nothing changes for a campaign
    # that never populates it.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols10 = {row[1] for row in await cur.fetchall()}
    if "known_relationships" not in npc_cols10:
        logger.info("Adding npcs.known_relationships column")
        await db.execute(
            "ALTER TABLE npcs ADD COLUMN known_relationships TEXT NOT NULL DEFAULT '[]'"
        )

    # Add npcs.dm_notes -- confirmed real gap: NPCCreate had NO field for
    # this at all, so an authored `dm_notes:` on an NPC (a hand-authored
    # gold campaign's own way of recording GM-only background -- "his
    # operators: X, Y, Z", a hidden motive) was silently dropped at load
    # time. Not merely hidden from the player like a location's own
    # dm_notes -- genuinely never read by anything, including the
    # narrator. Confirmed on real data: 25 of a modern-thriller campaign's 34 NPCs,
    # and 7 of an example campaign's, had authored dm_notes sitting
    # completely inert. '' (the default) for every existing NPC.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols11 = {row[1] for row in await cur.fetchall()}
    if "dm_notes" not in npc_cols11:
        logger.info("Adding npcs.dm_notes column")
        await db.execute("ALTER TABLE npcs ADD COLUMN dm_notes TEXT NOT NULL DEFAULT ''")

    # Add npcs.voice -- how the NPC talks (word choice, rhythm, what they
    # call people), written by the importer's Cast Guide from the NPC's own
    # lines in the book, or hand-authored (`tools/cast_guide.py`). Shown to the
    # narrator as a Voice line. '' (the default) for every existing NPC.
    async with db.execute("PRAGMA table_info(npcs)") as cur:
        npc_cols12 = {row[1] for row in await cur.fetchall()}
    if "voice" not in npc_cols12:
        logger.info("Adding npcs.voice column")
        await db.execute("ALTER TABLE npcs ADD COLUMN voice TEXT NOT NULL DEFAULT ''")


@asynccontextmanager
async def get_db() -> AsyncIterator[aiosqlite.Connection]:
    """Yield an open database connection with row_factory set."""
    path = _db_path or init_db_path()
    async with _connect(path) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON")
        yield db
