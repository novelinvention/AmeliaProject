"""Repository for player characters, NPCs, items, and quests."""

from __future__ import annotations
import json
from datetime import datetime, timezone
from typing import Any

import aiosqlite

# How long a character claim survives with no heartbeat before it's treated
# as abandoned (e.g. a browser tab was closed without a clean disconnect).
# The SSE endpoint heartbeats every 20s (events.py:_KEEPALIVE_INTERVAL), so
# this tolerates one missed beat without freeing the character too eagerly.
CLAIM_STALE_SECONDS = 45


def _claim_is_active(claimed_by: str | None, claimed_at: str | None) -> bool:
    if not claimed_by or not claimed_at:
        return False
    try:
        claimed_dt = datetime.fromisoformat(claimed_at).replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    now = datetime.now(timezone.utc)
    return (now - claimed_dt).total_seconds() < CLAIM_STALE_SECONDS

from app.models.character import (
    Character, CharacterCreate,
    NPC, NPCCreate, NPCUpdate,
    Quest, QuestCreate, QuestStage, QuestUpdate,
    Item, ItemCreate, ItemUpdate,
)
from app.core.rules import starting_hp, proficiency_bonus, HIT_DICE
from app.core.dice import ability_modifier
from app.core.spells import init_spell_state
from app.core.advancement import hp_gain_for_level


class CharacterRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: CharacterCreate) -> Character:
        attrs = data.attributes
        con_mod = ability_modifier(attrs.CON)
        level = data.level
        hp = starting_hp(data.character_class, attrs.CON)
        if level > 1:
            hp += hp_gain_for_level(data.character_class, attrs.CON) * (level - 1)
        prof_bonus = proficiency_bonus(level)
        hit_dice = HIT_DICE.get(data.character_class.lower(), "1d8")

        # Base AC: 10 + DEX mod (no armour)
        ac = 10 + ability_modifier(attrs.DEX)

        spell_state = init_spell_state(data.character_class, level)

        # Place the character at the campaign's starting location.
        # Prefer a world_state key set by the template loader; fall back to
        # the first location row; final fallback is the legacy sentinel.
        async with self.db.execute(
            "SELECT value FROM world_state WHERE campaign_id = ? AND key = 'starting_location'",
            (data.campaign_id,),
        ) as cur:
            ws_row = await cur.fetchone()

        if ws_row:
            starting_location = ws_row["value"]
        else:
            async with self.db.execute(
                "SELECT location_id FROM locations WHERE campaign_id = ? ORDER BY id LIMIT 1",
                (data.campaign_id,),
            ) as cur:
                loc_row = await cur.fetchone()
            starting_location = loc_row["location_id"] if loc_row else "Starting Area"

        async with self.db.execute(
            """INSERT INTO player_characters
               (campaign_id, name, race, character_class, class_display_name, subclass,
                background, alignment,
                personality_traits, ideals, bonds, flaws,
                str_score, dex_score, con_score, int_score, wis_score, cha_score,
                hp, max_hp, armor_class, proficiency_bonus, hit_dice, spells,
                current_location, protagonist_source_name, level)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data.campaign_id, data.name, data.race, data.character_class,
                data.class_display_name, data.subclass, data.background, data.alignment,
                data.personality_traits, data.ideals, data.bonds, data.flaws,
                attrs.STR, attrs.DEX, attrs.CON, attrs.INT, attrs.WIS, attrs.CHA,
                hp, hp, ac, prof_bonus, hit_dice, json.dumps(spell_state),
                starting_location, data.protagonist_source_name, level,
            ),
        ) as cur:
            char_id = cur.lastrowid

        await self.db.commit()
        return await self.get(char_id)

    async def get(self, character_id: int) -> Character | None:
        async with self.db.execute(
            "SELECT * FROM player_characters WHERE id = ?", (character_id,)
        ) as cur:
            row = await cur.fetchone()
        return _row_to_character(row) if row else None

    async def list_for_campaign(self, campaign_id: int) -> list[Character]:
        async with self.db.execute(
            "SELECT * FROM player_characters WHERE campaign_id = ? ORDER BY name",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_character(r) for r in rows]

    async def get_protagonist(self, campaign_id: int, source_name: str) -> Character | None:
        """The player character (if any) currently embodying the campaign's
        detected protagonist -- found by protagonist_source_name rather
        than by current display name, since a player may have renamed away
        from it (app/agents/narrator.py's redirect note handles that case
        for narration; this is the same field used to survive a rename for
        lookup purposes). Used by get_protagonist_suggestion to offer the
        role again once whoever is playing them stops (claim goes stale or
        is released) -- not a one-time-only offer tied to the now-deleted
        NPC record."""
        async with self.db.execute(
            "SELECT * FROM player_characters WHERE campaign_id = ? AND protagonist_source_name = ?",
            (campaign_id, source_name),
        ) as cur:
            row = await cur.fetchone()
        return _row_to_character(row) if row else None

    async def delete(self, character_id: int) -> None:
        """Remove a character. Historical events/NPC-encounter rows are kept
        for the session record but detached (character_id set to NULL)
        rather than deleted, since those tables have no ON DELETE CASCADE
        for this column and the log itself still has value. The character's
        own items are removed since they have no meaning without an owner.
        """
        await self.db.execute(
            "UPDATE events SET character_id = NULL WHERE character_id = ?",
            (character_id,),
        )
        await self.db.execute(
            "UPDATE npc_encounters SET character_id = NULL WHERE character_id = ?",
            (character_id,),
        )
        await self.db.execute("DELETE FROM npc_mood_changes WHERE character_id = ?", (character_id,))
        await self.db.execute(
            "DELETE FROM items WHERE owner_type = 'player' AND owner_id = ?",
            (character_id,),
        )
        await self.db.execute(
            "DELETE FROM player_characters WHERE id = ?", (character_id,)
        )
        await self.db.commit()

    async def update_hp(self, character_id: int, hp: int, temp_hp: int | None = None) -> None:
        if temp_hp is not None:
            await self.db.execute(
                "UPDATE player_characters SET hp = ?, temp_hp = ? WHERE id = ?",
                (hp, temp_hp, character_id),
            )
        else:
            await self.db.execute(
                "UPDATE player_characters SET hp = ? WHERE id = ?", (hp, character_id)
            )
        await self.db.commit()

    async def add_active_effect(self, character_id: int, effect: dict[str, Any]) -> None:
        """Append a combat buff (PHASES.md Phase 31) -- e.g. from a
        Potion of Heroism. Cleared wholesale by clear_active_effects when
        the encounter that granted it ends."""
        char = await self.get(character_id)
        if not char:
            return
        effects = char.active_effects + [effect]
        await self.db.execute(
            "UPDATE player_characters SET active_effects = ? WHERE id = ?",
            (json.dumps(effects), character_id),
        )
        await self.db.commit()

    async def remove_active_effect_by_name(self, character_id: int, name: str) -> None:
        """Drop every active_effects entry with this exact `name` -- unlike
        clear_active_effects (which wipes the whole list), this leaves any
        OTHER buff untouched. Used by Arch's toggle_god_mode(enabled=False)
        to turn god mode back off without also clearing an unrelated
        combat buff the character happens to be carrying."""
        char = await self.get(character_id)
        if not char:
            return
        effects = [e for e in char.active_effects if e.get("name") != name]
        await self.db.execute(
            "UPDATE player_characters SET active_effects = ? WHERE id = ?",
            (json.dumps(effects), character_id),
        )
        await self.db.commit()

    async def clear_active_effects(self, character_id: int) -> None:
        await self.db.execute(
            "UPDATE player_characters SET active_effects = '[]' WHERE id = ?",
            (character_id,),
        )
        await self.db.commit()

    async def list_at_location(self, campaign_id: int, location_id: str) -> list[Character]:
        """Player characters currently standing at a location -- mirrors
        NPCRepository.list_at_location's shape. Used by Arch's
        delete_location safety guard: refuse to delete a location a real
        player is standing in rather than silently stranding them."""
        async with self.db.execute(
            "SELECT * FROM player_characters WHERE campaign_id = ? AND current_location = ? "
            "ORDER BY name",
            (campaign_id, location_id),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_character(r) for r in rows]

    _STAT_COLUMNS = {
        "str_score", "dex_score", "con_score", "int_score", "wis_score", "cha_score",
        "hp", "max_hp",
    }

    async def update_stats(self, character_id: int, **fields: int) -> Character | None:
        """Arch's own narrow stats-update path -- there is no general
        PATCH for a player character elsewhere in this codebase (only the
        three single-field /hp, /currency, /location endpoints in
        app/api/characters.py, none of which touch ability scores). Only
        `_STAT_COLUMNS` may be set here; the caller (app/api/arch.py) is
        responsible for clamping hp to [0, max_hp] and ability scores to
        [1, 30] BEFORE calling this -- this method trusts its caller the
        same way NPCRepository.update trusts Pydantic validation upstream
        of it, it does not re-derive the clamp itself."""
        fields = {k: v for k, v in fields.items() if k in self._STAT_COLUMNS and v is not None}
        if not fields:
            return await self.get(character_id)
        set_clauses = [f"{col} = ?" for col in fields]
        params: list[Any] = list(fields.values())
        params.append(character_id)
        await self.db.execute(
            f"UPDATE player_characters SET {', '.join(set_clauses)} WHERE id = ?", params
        )
        await self.db.commit()
        return await self.get(character_id)

    async def update_location(self, character_id: int, location: str) -> None:
        await self.db.execute(
            "UPDATE player_characters SET current_location = ? WHERE id = ?",
            (location, character_id),
        )
        await self.db.commit()

    async def respawn(self, character_id: int, starting_location: str) -> None:
        """Reset a single defeated (0 HP) character to full HP at the
        campaign's starting location. User's explicit call: a defeated
        character wakes back up at the start, healed -- but since a
        campaign can be shared by more than one player, this must NOT
        touch the campaign's world state, other characters, or anything
        this character has done (unlike restart_campaign, which wipes the
        whole instance). Same field reset restart_campaign applies per
        character (app/campaign_loader/loader.py), scoped here to one row.
        """
        await self.db.execute(
            """UPDATE player_characters
               SET hp = max_hp,
                   temp_hp = 0,
                   death_saves = '{"successes":0,"failures":0}',
                   conditions = '[]',
                   current_location = ?
               WHERE id = ?""",
            (starting_location, character_id),
        )
        # Companions are brought along as they are when walking in: waking up somewhere is arriving there too.
        from app.world.world_engine import place_scene_npcs_for_location, relocate_traveling_npcs
        async with self.db.execute("SELECT campaign_id FROM player_characters WHERE id = ?", (character_id,)) as cur:
            row = await cur.fetchone()
        if row:
            await relocate_traveling_npcs(self.db, row[0], starting_location)
            await place_scene_npcs_for_location(self.db, row[0], starting_location)
        await self.db.commit()

    async def update_conditions(self, character_id: int, conditions: list[str]) -> None:
        await self.db.execute(
            "UPDATE player_characters SET conditions = ? WHERE id = ?",
            (json.dumps(conditions), character_id),
        )
        await self.db.commit()

    async def update_xp(self, character_id: int, xp: int) -> None:
        await self.db.execute(
            "UPDATE player_characters SET xp = ? WHERE id = ?", (xp, character_id)
        )
        await self.db.commit()

    async def get_spell_state(self, character_id: int) -> dict:
        async with self.db.execute(
            "SELECT spells FROM player_characters WHERE id = ?", (character_id,)
        ) as cur:
            row = await cur.fetchone()
        return json.loads(row["spells"] or "{}") if row else {}

    async def set_spell_state(self, character_id: int, spell_state: dict) -> None:
        await self.db.execute(
            "UPDATE player_characters SET spells = ? WHERE id = ?",
            (json.dumps(spell_state), character_id),
        )
        await self.db.commit()

    async def update_currency(self, character_id: int, delta: dict[str, int]) -> None:
        """Add (or subtract) amounts from character currency. Values are clamped to >= 0."""
        async with self.db.execute(
            "SELECT currency FROM player_characters WHERE id = ?", (character_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return
        current: dict[str, int] = json.loads(row["currency"] or "{}")
        for key, amount in delta.items():
            if key in current:
                current[key] = max(0, current[key] + amount)
        await self.db.execute(
            "UPDATE player_characters SET currency = ? WHERE id = ?",
            (json.dumps(current), character_id),
        )
        await self.db.commit()

    async def set_currency(self, character_id: int, currency: dict[str, int]) -> None:
        """Overwrite a character's currency outright (mirrors
        NPCRepository.set_currency). Needed for an exact-price shop
        transaction (app/api/characters.py's buy/sell endpoints):
        update_currency's per-denomination delta can't safely deduct an
        exact price that has to "break" a higher denomination (e.g.
        paying a 50cp price out of a purse holding only a single 1gp
        coin) -- the caller converts to a flat total via currency_to_cp,
        adjusts it, and converts back via cp_to_currency (app/core/rules.py)
        before calling this."""
        await self.db.execute(
            "UPDATE player_characters SET currency = ? WHERE id = ?",
            (json.dumps(currency), character_id),
        )
        await self.db.commit()

    async def claim(self, character_id: int, client_id: str) -> bool:
        """Claim a character for this browser session. Succeeds if nobody
        currently holds it, the same client_id already holds it (e.g. a
        page refresh), or the existing claim has gone stale (no heartbeat
        within CLAIM_STALE_SECONDS -- most likely a closed tab that never
        got to disconnect cleanly). Returns False if someone else's claim
        is still active -- the caller must not let the player in."""
        async with self.db.execute(
            "SELECT claimed_by, claimed_at FROM player_characters WHERE id = ?",
            (character_id,),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return False
        if row["claimed_by"] and row["claimed_by"] != client_id and _claim_is_active(
            row["claimed_by"], row["claimed_at"]
        ):
            return False
        await self.db.execute(
            "UPDATE player_characters SET claimed_by = ?, claimed_at = datetime('now') WHERE id = ?",
            (client_id, character_id),
        )
        await self.db.commit()
        return True

    async def release(self, character_id: int, client_id: str) -> None:
        """Release a claim -- only if it's still held by this client_id, so
        this can't clobber a newer claim taken by someone else in the
        meantime (e.g. a delayed disconnect signal arriving after a stale
        claim was already reclaimed)."""
        await self.db.execute(
            "UPDATE player_characters SET claimed_by = NULL, claimed_at = NULL "
            "WHERE id = ? AND claimed_by = ?",
            (character_id, client_id),
        )
        await self.db.commit()

    async def touch_claim(self, character_id: int, client_id: str) -> None:
        """Refresh the claim heartbeat -- called periodically by the SSE
        connection that's actively playing this character, so the claim
        doesn't go stale while the tab is genuinely still open."""
        await self.db.execute(
            "UPDATE player_characters SET claimed_at = datetime('now') "
            "WHERE id = ? AND claimed_by = ?",
            (character_id, client_id),
        )
        await self.db.commit()

    async def level_up(self, character_id: int, hp_gain: int) -> Character | None:
        """Increment level, update proficiency, add HP, return updated character."""
        char = await self.get(character_id)
        if not char or char.level >= 20:
            return char
        new_level = char.level + 1
        new_prof = proficiency_bonus(new_level)
        new_max_hp = char.max_hp + hp_gain
        new_hp = char.hp + hp_gain
        await self.db.execute(
            """UPDATE player_characters
               SET level = ?, proficiency_bonus = ?, max_hp = ?, hp = ?
               WHERE id = ?""",
            (new_level, new_prof, new_max_hp, new_hp, character_id),
        )
        await self.db.commit()
        return await self.get(character_id)


class NPCRepository:
    _JSON_FIELDS = {"personality", "goals", "secrets", "currency", "location_by_chapter", "scene_locations", "combat_profile"}

    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: NPCCreate) -> NPC:
        async with self.db.execute(
            """INSERT INTO npcs
               (campaign_id, name, appearance, known_from_start,
                race, npc_class, faction, alignment,
                personality, goals, secrets, history, dm_notes, voice,
                hp, max_hp, armor_class,
                str_score, dex_score, con_score, int_score, wis_score, cha_score,
                challenge_rating, location, currency, notable_quotes,
                known_relationships,
                present_from_chapter, present_from_order, is_protagonist_alias,
                travels_with_player, location_by_chapter, scene_locations,
                combat_profile)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data.campaign_id, data.name, data.appearance, int(data.known_from_start),
                data.race, data.npc_class,
                data.faction, data.alignment,
                json.dumps(data.personality), json.dumps(data.goals),
                json.dumps(data.secrets), data.history, data.dm_notes, data.voice,
                data.hp, data.max_hp, data.armor_class,
                data.str_score, data.dex_score, data.con_score,
                data.int_score, data.wis_score, data.cha_score,
                data.challenge_rating, data.location, json.dumps(data.currency),
                json.dumps([q.model_dump() for q in data.notable_quotes]),
                json.dumps([r.model_dump() for r in data.known_relationships]),
                data.present_from_chapter, data.present_from_order,
                int(data.is_protagonist_alias), int(data.travels_with_player),
                json.dumps(data.location_by_chapter),
                json.dumps(data.scene_locations),
                json.dumps(data.combat_profile),
            ),
        ) as cur:
            npc_id = cur.lastrowid
        await self.db.commit()
        return await self.get(npc_id)

    async def get(self, npc_id: int) -> NPC | None:
        async with self.db.execute("SELECT * FROM npcs WHERE id = ?", (npc_id,)) as cur:
            row = await cur.fetchone()
        return _row_to_npc(row) if row else None

    async def get_by_name(self, campaign_id: int, name: str) -> NPC | None:
        async with self.db.execute(
            "SELECT * FROM npcs WHERE campaign_id = ? AND name = ?", (campaign_id, name)
        ) as cur:
            row = await cur.fetchone()
        return _row_to_npc(row) if row else None

    async def list_for_campaign(self, campaign_id: int) -> list[NPC]:
        async with self.db.execute(
            "SELECT * FROM npcs WHERE campaign_id = ? ORDER BY name", (campaign_id,)
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_npc(r) for r in rows]

    async def list_protagonist_aliases(self, campaign_id: int) -> list[NPC]:
        """Every NPC record flagged as a pre-reveal alias of this
        campaign's protagonist (see NPCCreate.is_protagonist_alias). Used
        by absorb_npc_into_character to sweep up every alias alongside
        the canonical protagonist NPC in one step."""
        async with self.db.execute(
            "SELECT * FROM npcs WHERE campaign_id = ? AND is_protagonist_alias = 1 ORDER BY name",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_npc(r) for r in rows]

    async def list_at_location(self, campaign_id: int, location_id: str) -> list[NPC]:
        """NPCs physically at a location, dead or alive -- the player-facing
        "who's here" panel needs to keep showing a body after an NPC dies,
        not just living NPCs, so the party can tell a corpse is still there.

        Story-mode chapter gate (app/world/chapters.py) still applies on
        top of that: an NPC whose present_from_chapter the campaign hasn't
        reached yet shouldn't appear here at all, alive or dead -- they
        haven't entered the story yet, there's no corpse to show either."""
        async with self.db.execute(
            "SELECT * FROM npcs WHERE campaign_id = ? AND location = ? ORDER BY name",
            (campaign_id, location_id),
        ) as cur:
            rows = await cur.fetchall()
        npcs = [_row_to_npc(r) for r in rows]
        from app.world.chapters import filter_present_npcs
        return await filter_present_npcs(self.db, campaign_id, npcs)

    async def update_hp(self, npc_id: int, hp: int) -> None:
        alive = 1 if hp > 0 else 0
        await self.db.execute(
            "UPDATE npcs SET hp = ?, is_alive = ? WHERE id = ?", (hp, alive, npc_id)
        )
        await self.db.commit()

    async def mark_quote_used(self, npc_id: int, location: str, text: str) -> None:
        """Flip a single notable_quotes entry to used=True, matched by
        (location, text) -- called once, post-generation, only when the
        narrator's actual response included this exact offered line (see
        app/agents/narrator.py). A used quote is never offered again by
        app/agents/npc_agent.py's build_context_block."""
        npc = await self.get(npc_id)
        if not npc:
            return
        quotes = [q.model_dump() for q in npc.notable_quotes]
        changed = False
        for q in quotes:
            if q.get("location") == location and q.get("text") == text and not q.get("used"):
                q["used"] = True
                changed = True
                break
        if changed:
            await self.db.execute(
                "UPDATE npcs SET notable_quotes = ? WHERE id = ?",
                (json.dumps(quotes), npc_id),
            )
            await self.db.commit()

    async def absorb_into_character(self, npc_id: int) -> None:
        """Remove this NPC's row because a player is now embodying them as
        their player character (PHASES.md Phase 12.4 protagonist stand-in).

        Required, not optional, once a player takes this identity: leaving
        the NPC row in place while a player also embodies it gives the DM
        two competing sources of truth for the same character, and other
        NPCs' dialogue generation would keep drawing on the stale NPC
        record -- confirmed live, other NPCs addressed the absent
        NPC-record version in third person instead of the player directly.

        `quests.giver_npc_id` has no ON DELETE behavior in the schema, so it
        must be cleared first or the delete raises a foreign-key violation
        under enforced FK constraints. `npc_encounters`/`npc_knowledge` both
        cascade on delete already -- fine to lose, they're historical log
        rows about an NPC that no longer exists as a separate entity.
        """
        await self.db.execute(
            "UPDATE quests SET giver_npc_id = NULL WHERE giver_npc_id = ?", (npc_id,)
        )
        await self.db.execute("DELETE FROM npcs WHERE id = ?", (npc_id,))
        await self.db.commit()

    async def mark_encountered(self, npc_id: int) -> None:
        await self.db.execute(
            "UPDATE npcs SET last_encountered = datetime('now') WHERE id = ?", (npc_id,)
        )
        await self.db.commit()

    async def update_currency(self, npc_id: int, delta: dict[str, int]) -> None:
        """Add (or subtract) amounts from an NPC's currency. Clamped to >= 0."""
        async with self.db.execute(
            "SELECT currency FROM npcs WHERE id = ?", (npc_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return
        current: dict[str, int] = json.loads(row["currency"] or "{}")
        for key, amount in delta.items():
            current[key] = max(0, current.get(key, 0) + amount)
        await self.db.execute(
            "UPDATE npcs SET currency = ? WHERE id = ?",
            (json.dumps(current), npc_id),
        )
        await self.db.commit()

    async def set_currency(self, npc_id: int, currency: dict[str, int]) -> None:
        """Overwrite an NPC's currency outright (used when materializing
        starting gold from campaign YAML or bestiary loot)."""
        await self.db.execute(
            "UPDATE npcs SET currency = ? WHERE id = ?",
            (json.dumps(currency), npc_id),
        )
        await self.db.commit()

    async def update(self, npc_id: int, data: NPCUpdate) -> NPC | None:
        fields = data.model_dump(exclude_unset=True)
        if not fields:
            return await self.get(npc_id)
        if "is_alive" in fields:
            fields["is_alive"] = int(fields["is_alive"])
        if "travels_with_player" in fields:
            fields["travels_with_player"] = int(fields["travels_with_player"])
        set_clauses = []
        params: list[Any] = []
        for col, val in fields.items():
            set_clauses.append(f"{col} = ?")
            params.append(json.dumps(val) if col in self._JSON_FIELDS else val)
        params.append(npc_id)
        await self.db.execute(
            f"UPDATE npcs SET {', '.join(set_clauses)} WHERE id = ?", params
        )
        await self.db.commit()
        return await self.get(npc_id)

    async def delete(self, npc_id: int) -> None:
        """Remove an NPC. `quests.giver_npc_id` has no ON DELETE clause (see
        schema.py), so it must be detached first or the delete raises an
        IntegrityError under PRAGMA foreign_keys=ON -- same reasoning already
        applied by the NPC-dedup migration in database.py. The NPC's own
        items have no real FK (owner_type/owner_id is a polymorphic pair)
        and are removed since they have no meaning without an owner.
        npc_encounters/npc_knowledge cascade automatically via real FKs."""
        await self.db.execute(
            "UPDATE quests SET giver_npc_id = NULL WHERE giver_npc_id = ?", (npc_id,)
        )
        await self.db.execute(
            "DELETE FROM items WHERE owner_type = 'npc' AND owner_id = ?", (npc_id,)
        )
        await self.db.execute("DELETE FROM npcs WHERE id = ?", (npc_id,))
        await self.db.commit()


class ItemRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: ItemCreate) -> Item:
        async with self.db.execute(
            """INSERT INTO items
               (campaign_id, name, description, item_type, properties,
                weight, value_cp, owner_type, owner_id, quantity,
                is_magical, attunement_required)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data.campaign_id, data.name, data.description, data.item_type,
                json.dumps(data.properties), data.weight, data.value_cp,
                data.owner_type, data.owner_id, data.quantity,
                int(data.is_magical), int(data.attunement_required),
            ),
        ) as cur:
            item_id = cur.lastrowid
        await self.db.commit()
        return await self.get(item_id)

    async def get(self, item_id: int) -> Item | None:
        async with self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)) as cur:
            row = await cur.fetchone()
        return _row_to_item(row) if row else None

    async def list_for_owner(self, owner_type: str, owner_id: int) -> list[Item]:
        async with self.db.execute(
            "SELECT * FROM items WHERE owner_type = ? AND owner_id = ? ORDER BY name",
            (owner_type, owner_id),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_item(r) for r in rows]

    async def count_non_currency_for_owner(self, owner_type: str, owner_id: int) -> int:
        """How many "real" (non-coin) items an owner is carrying -- the
        count app/core/items.py's MAX_INVENTORY_ITEMS caps. A coin purse
        doesn't take up a slot the way a sword does."""
        async with self.db.execute(
            "SELECT COUNT(*) FROM items WHERE owner_type = ? AND owner_id = ? AND item_type != 'currency'",
            (owner_type, owner_id),
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else 0

    async def list_for_campaign(self, campaign_id: int) -> list[Item]:
        """Every item in a campaign regardless of owner -- used by the
        item-hallucination guard (app/agents/narrator.py's
        detect_item_hallucination) to check a claimed find/pickup against
        every real item on file, not just ones at a specific owner/location."""
        async with self.db.execute(
            "SELECT * FROM items WHERE campaign_id = ? ORDER BY name",
            (campaign_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_item(r) for r in rows]

    async def transfer(self, item_id: int, new_owner_type: str, new_owner_id: int) -> None:
        await self.db.execute(
            "UPDATE items SET owner_type = ?, owner_id = ? WHERE id = ?",
            (new_owner_type, new_owner_id, item_id),
        )
        await self.db.commit()

    async def update_properties(self, item_id: int, properties: dict[str, Any]) -> None:
        """Overwrite an item's free-form properties JSON blob (used e.g. to
        flag {'broken': true} when it's destroyed)."""
        await self.db.execute(
            "UPDATE items SET properties = ? WHERE id = ?",
            (json.dumps(properties), item_id),
        )
        await self.db.commit()

    async def equip(self, item_id: int) -> None:
        await self.db.execute(
            "UPDATE items SET is_equipped = 1 WHERE id = ?", (item_id,)
        )
        await self.db.commit()

    async def unequip(self, item_id: int) -> None:
        await self.db.execute(
            "UPDATE items SET is_equipped = 0 WHERE id = ?", (item_id,)
        )
        await self.db.commit()

    async def consume(self, item_id: int) -> None:
        """Decrement quantity by 1; delete the row when it reaches zero."""
        async with self.db.execute(
            "SELECT quantity FROM items WHERE id = ?", (item_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return
        new_qty = row["quantity"] - 1
        if new_qty <= 0:
            await self.db.execute("DELETE FROM items WHERE id = ?", (item_id,))
        else:
            await self.db.execute(
                "UPDATE items SET quantity = ? WHERE id = ?", (new_qty, item_id)
            )
        await self.db.commit()

    async def resolve_location_row_id(self, campaign_id: int, location_id: str) -> int | None:
        """Map a location's YAML slug (e.g. 'croaker_cave') to its integer
        `locations.id` row, which is what item ownership actually points at
        for owner_type='location' (items.owner_id is INTEGER; location slugs
        are not)."""
        async with self.db.execute(
            "SELECT id FROM locations WHERE campaign_id = ? AND location_id = ?",
            (campaign_id, location_id),
        ) as cur:
            row = await cur.fetchone()
        return row["id"] if row else None

    async def list_at_location(self, campaign_id: int, location_id: str) -> list[Item]:
        """Items lying on the ground at a location (owner_type='location')."""
        row_id = await self.resolve_location_row_id(campaign_id, location_id)
        if row_id is None:
            return []
        return await self.list_for_owner("location", row_id)

    async def get_equipped_for_owner(self, owner_type: str, owner_id: int) -> list[Item]:
        async with self.db.execute(
            "SELECT * FROM items WHERE owner_type = ? AND owner_id = ? AND is_equipped = 1",
            (owner_type, owner_id),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_item(r) for r in rows]

    async def delete(self, item_id: int) -> None:
        await self.db.execute("DELETE FROM items WHERE id = ?", (item_id,))
        await self.db.commit()

    async def update(self, item_id: int, data: ItemUpdate) -> Item | None:
        fields = data.model_dump(exclude_unset=True)
        if not fields:
            return await self.get(item_id)
        if "is_magical" in fields:
            fields["is_magical"] = int(fields["is_magical"])
        if "attunement_required" in fields:
            fields["attunement_required"] = int(fields["attunement_required"])
        set_clauses = []
        params: list[Any] = []
        for col, val in fields.items():
            set_clauses.append(f"{col} = ?")
            params.append(json.dumps(val) if col == "properties" else val)
        params.append(item_id)
        await self.db.execute(
            f"UPDATE items SET {', '.join(set_clauses)} WHERE id = ?", params
        )
        await self.db.commit()
        return await self.get(item_id)


class QuestRepository:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def create(self, data: QuestCreate) -> Quest:
        async with self.db.execute(
            """INSERT INTO quests (campaign_id, name, description, stages, rewards, giver_npc_id)
               VALUES (?,?,?,?,?,?)""",
            (
                data.campaign_id, data.name, data.description,
                json.dumps([s.model_dump() for s in data.stages]),
                json.dumps(data.rewards),
                data.giver_npc_id,
            ),
        ) as cur:
            quest_id = cur.lastrowid
        await self.db.commit()
        return await self.get(quest_id)

    async def get(self, quest_id: int) -> Quest | None:
        async with self.db.execute("SELECT * FROM quests WHERE id = ?", (quest_id,)) as cur:
            row = await cur.fetchone()
        return _row_to_quest(row) if row else None

    async def list_for_campaign(
        self,
        campaign_id: int,
        status: str | None = None,
        discovered_only: bool = True,
    ) -> list[Quest]:
        """List quests for a campaign.

        discovered_only=True (default, used by the player-facing Quests panel)
        excludes quests the party hasn't learned about yet (discovered=0) --
        see `reveal_quest` reactions in app/world/reactions.py for how a quest
        becomes discovered during play. Pass False for admin/debug tooling
        that needs to see the full quest list regardless of discovery state.
        """
        clauses = ["campaign_id = ?"]
        params: list[Any] = [campaign_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        if discovered_only:
            clauses.append("discovered = 1")

        async with self.db.execute(
            f"SELECT * FROM quests WHERE {' AND '.join(clauses)} ORDER BY status, created_at",
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_quest(r) for r in rows]

    async def complete(self, quest_id: int) -> None:
        """Force a quest complete regardless of its own stage progress --
        used both by the manual admin endpoint (POST /api/quests/{id}/
        complete) and by an item's completes_quests effect (app/combat/
        manager.py's _resolve_curse_cure, e.g. a curse-breaking scroll).

        Also marks every stage `completed` and current_stage past the
        end, not just `status` -- confirmed real via a live report: a
        curse-cure item finished "The Curse of Princess Wenotor" this way,
        but its own stages (`Accept the contract from Corvin` x2) still
        showed unchecked in the Quests panel, since only `status` was
        ever touched here -- unlike advance_story's own all_done path,
        which always marks every prior stage complete on the way there.
        A quest left in that split state (status says done, its own
        checkboxes disagree) reads as broken even though nothing is
        actually still blocking it.
        """
        async with self.db.execute(
            "SELECT stages FROM quests WHERE id = ?", (quest_id,),
        ) as cur:
            row = await cur.fetchone()
        if row:
            try:
                stages = json.loads(row["stages"] or "[]")
            except (TypeError, ValueError):
                stages = []
            for stage in stages:
                if isinstance(stage, dict):
                    stage["completed"] = True
            await self.db.execute(
                "UPDATE quests SET stages = ?, current_stage = ? WHERE id = ?",
                (json.dumps(stages), len(stages), quest_id),
            )
        await self.db.execute(
            "UPDATE quests SET status = 'completed', completed_at = datetime('now') WHERE id = ?",
            (quest_id,),
        )
        await self.db.commit()

    async def fail(self, quest_id: int, reason: str = "") -> None:
        """`reason` (if given) is stored in `world_consequences` -- an
        existing schema column that nothing else populates -- so a
        player-facing quest journal can show *why* a quest failed, not
        just that it did."""
        if reason:
            await self.db.execute(
                "UPDATE quests SET status = 'failed', world_consequences = ? WHERE id = ?",
                (reason, quest_id),
            )
        else:
            await self.db.execute(
                "UPDATE quests SET status = 'failed' WHERE id = ?", (quest_id,)
            )
        await self.db.commit()

    _JSON_FIELDS = {"rewards", "stages"}

    async def update(self, quest_id: int, data: QuestUpdate) -> Quest | None:
        # model_dump() recursively converts nested QuestStage models to
        # dicts, so `stages` (like `rewards`) just needs a plain json.dumps.
        fields = data.model_dump(exclude_unset=True)
        if not fields:
            return await self.get(quest_id)
        if "discovered" in fields:
            fields["discovered"] = int(fields["discovered"])
        set_clauses = []
        params: list[Any] = []
        for col, val in fields.items():
            set_clauses.append(f"{col} = ?")
            params.append(json.dumps(val) if col in self._JSON_FIELDS else val)
        params.append(quest_id)
        await self.db.execute(
            f"UPDATE quests SET {', '.join(set_clauses)} WHERE id = ?", params
        )
        await self.db.commit()
        return await self.get(quest_id)

    async def delete(self, quest_id: int) -> None:
        await self.db.execute("DELETE FROM quests WHERE id = ?", (quest_id,))
        await self.db.commit()


# ---------------------------------------------------------------------------
# Row converters
# ---------------------------------------------------------------------------
def _row_to_character(row: aiosqlite.Row) -> Character:
    return Character(
        id=row["id"],
        campaign_id=row["campaign_id"],
        name=row["name"],
        race=row["race"],
        character_class=row["character_class"],
        class_display_name=(
            row["class_display_name"] if "class_display_name" in row.keys() else None
        ),
        subclass=row["subclass"],
        level=row["level"],
        xp=row["xp"],
        background=row["background"],
        alignment=row["alignment"],
        personality_traits=row["personality_traits"],
        ideals=row["ideals"],
        bonds=row["bonds"],
        flaws=row["flaws"],
        str_score=row["str_score"],
        dex_score=row["dex_score"],
        con_score=row["con_score"],
        int_score=row["int_score"],
        wis_score=row["wis_score"],
        cha_score=row["cha_score"],
        hp=row["hp"],
        max_hp=row["max_hp"],
        temp_hp=row["temp_hp"],
        armor_class=row["armor_class"],
        speed=row["speed"],
        proficiency_bonus=row["proficiency_bonus"],
        inspiration=row["inspiration"],
        hit_dice=row["hit_dice"],
        death_saves=json.loads(row["death_saves"]),
        conditions=json.loads(row["conditions"]),
        active_effects=json.loads(row["active_effects"]),
        features=json.loads(row["features"]),
        proficiencies=json.loads(row["proficiencies"]),
        languages=json.loads(row["languages"]),
        spells=json.loads(row["spells"]),
        currency=json.loads(row["currency"]),
        current_location=row["current_location"],
        created_at=row["created_at"],
        claimed_by=row["claimed_by"],
        in_use=_claim_is_active(row["claimed_by"], row["claimed_at"]),
        protagonist_source_name=row["protagonist_source_name"],
    )


def _row_to_npc(row: aiosqlite.Row) -> NPC:
    return NPC(
        id=row["id"],
        campaign_id=row["campaign_id"],
        name=row["name"],
        appearance=(row["appearance"] if "appearance" in row.keys() else ""),
        known_from_start=(
            bool(row["known_from_start"]) if "known_from_start" in row.keys() else False
        ),
        race=row["race"],
        npc_class=row["npc_class"],
        faction=row["faction"],
        alignment=row["alignment"],
        personality=json.loads(row["personality"]),
        goals=json.loads(row["goals"]),
        secrets=json.loads(row["secrets"]),
        relationships=json.loads(row["relationships"]),
        history=row["history"],
        dm_notes=(row["dm_notes"] if "dm_notes" in row.keys() else ""),
        voice=(row["voice"] if "voice" in row.keys() else ""),
        hp=row["hp"],
        max_hp=row["max_hp"],
        armor_class=row["armor_class"],
        str_score=row["str_score"],
        dex_score=row["dex_score"],
        con_score=row["con_score"],
        int_score=row["int_score"],
        wis_score=row["wis_score"],
        cha_score=row["cha_score"],
        challenge_rating=row["challenge_rating"],
        is_alive=bool(row["is_alive"]),
        location=row["location"],
        currency=json.loads(row["currency"]),
        notable_quotes=json.loads(row["notable_quotes"]),
        known_relationships=(
            json.loads(row["known_relationships"]) if "known_relationships" in row.keys() else []
        ),
        # Older rows predate the column (added by an additive migration),
        # and sqlite3.Row has no .get -- so probe keys() rather than
        # assuming it exists.
        dialogue=(json.loads(row["dialogue"]) if "dialogue" in row.keys() else {}),
        present_from_chapter=row["present_from_chapter"],
        present_from_order=(row["present_from_order"] if "present_from_order" in row.keys() else None),
        is_protagonist_alias=(
            bool(row["is_protagonist_alias"]) if "is_protagonist_alias" in row.keys() else False
        ),
        travels_with_player=(
            bool(row["travels_with_player"]) if "travels_with_player" in row.keys() else False
        ),
        location_by_chapter=(
            json.loads(row["location_by_chapter"])
            if "location_by_chapter" in row.keys() and row["location_by_chapter"]
            else {}
        ),
        scene_locations=(
            json.loads(row["scene_locations"])
            if "scene_locations" in row.keys() and row["scene_locations"]
            else []
        ),
        combat_profile=(
            json.loads(row["combat_profile"])
            if "combat_profile" in row.keys() and row["combat_profile"]
            else {}
        ),
        created_at=row["created_at"],
        last_encountered=row["last_encountered"],
    )


def _row_to_item(row: aiosqlite.Row) -> Item:
    return Item(
        id=row["id"],
        campaign_id=row["campaign_id"],
        name=row["name"],
        description=row["description"],
        item_type=row["item_type"],
        properties=json.loads(row["properties"]),
        weight=row["weight"],
        value_cp=row["value_cp"],
        owner_type=row["owner_type"],
        owner_id=row["owner_id"],
        quantity=row["quantity"],
        is_magical=bool(row["is_magical"]),
        attunement_required=bool(row["attunement_required"]),
        is_equipped=bool(row["is_equipped"]),
        created_at=row["created_at"],
    )


def _row_to_quest(row: aiosqlite.Row) -> Quest:
    stages_raw = json.loads(row["stages"])
    return Quest(
        id=row["id"],
        campaign_id=row["campaign_id"],
        name=row["name"],
        description=row["description"],
        status=row["status"],
        discovered=bool(row["discovered"]),
        stages=[QuestStage(**s) for s in stages_raw],
        current_stage=row["current_stage"],
        rewards=json.loads(row["rewards"]),
        world_consequences=row["world_consequences"],
        giver_npc_id=row["giver_npc_id"],
        created_at=row["created_at"],
        completed_at=row["completed_at"],
    )
