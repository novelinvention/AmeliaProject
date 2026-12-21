"""ReactionEngine — data-driven world consequences (schema v2 `reactions:`).

A reaction fires when a deterministic game event matches its `when` trigger:

    when: "npc_death:dororric_calillen"          NPC died in combat
    when: "quest_complete:find_the_cure"   quest fully completed
    when: "enter_location:croaker_cave"    a PC entered the location
    when: "npc_conversation:dororric_calillen"   a PC's action named this (living)
                                            NPC -- fired every turn the NPC
                                            agent detects them addressed
                                            (PHASES.md Phase 13.1), not just
                                            once; reactions with once: true
                                            (the default) still only fire
                                            once regardless
    when: "encounter_resolved:inn_brawl"   a location encounter's
                                            alt_approach was resolved
                                            successfully (app/api/combat.py's
                                            attempt-alt-approach) -- the
                                            non-combat counterpart to
                                            npc_death, for a reaction that
                                            should fire either way an
                                            encounter ends (e.g. guards
                                            arriving after a brawl,
                                            regardless of whether it was
                                            talked down or fought)

Its `then` list executes immediately, no LLM involved:

    - {type: lore,            key: ..., value: ...}      → new lore memory
    - {type: world_event,     effect: ...}               → narrated next turn
    - {type: schedule_event,  in_days: N, effect: ...}   → added to the timeline
    - {type: npc_move,        npc: <name>, to: <loc_id>} → NPC relocates
    any effect may add  if_npc_at: {npc: <name>, location: <loc_id>}  → runs only while that NPC is at that place
    a reaction may add  topic: [words]  → (npc_conversation) fires only if the player's words contain one of them
    - {type: location_text,   location: <loc_id>, description: ..., prose: {look: ..., ambient: [...]}}  → a room reads differently from now on
    - {type: attune,          amount: N}                 → raises the suit's hidden Attunement gauge (app/world/powers.py)
    - {type: unlock_power,    power: <ability id>}       → a suit ability comes online
    - {type: damage_system,   system: <id>, amount: N}   → life-support integrity falls (and with it what it powers)
    - {type: repair_system,   system: <id>, amount: N}
    - {type: fire_power,      power: <ability id>}       → the suit AI uses an ability on the player's behalf (cost paid)
    - {type: spawn_item,      location: <loc_id>, name: ..., description: ...}
                                                          → an item appears on the floor of that room (evidence the
                                                            story puts there when it reaches a chapter)
    - {type: npc_disposition, npc: <name>, change: ...}  → attitude toward party
    - {type: reveal_quest,    quest: <name>}              → quest becomes
      visible in the Quests panel (quests default to discovered: true unless
      a campaign explicitly sets discovered: false to hide them until this
      action fires — see app/campaign_loader/loader.py's _insert_quest)
    - {type: reveal_lore,     key: <lore key>}            → lore memory
      becomes retrievable (lore defaults to discovered: true unless a
      campaign explicitly sets discovered: false -- PHASES.md Phase 13.2;
      see app/campaign_loader/loader.py's _insert_lore and
      app/memory/campaign_memory.py's retrieve_lore)

State lives in world_state key 'reactions' (with fired flags) and
'pending_world_events' (drained by the narrator each turn).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import WorldStateRepository

logger = logging.getLogger(__name__)


async def npc_condition_holds(db, campaign_id: int, cond: Any) -> bool:
    """An effect's optional `if_npc_at: {npc: <name>, location: <loc_id>}`: true when there is no condition, or when that NPC
    is at that place right now (so a reaction can narrate or move people only if an earlier reaction put them there)."""
    if not isinstance(cond, dict):
        return True
    async with db.execute("SELECT location FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                          (campaign_id, str(cond.get("npc", "")).strip())) as cur:
        row = await cur.fetchone()
    return bool(row) and str(row["location"] or "").strip().lower() == str(cond.get("location", "")).strip().lower()


def make_trigger(kind: str, subject: str) -> str:
    """Build a canonical trigger string: make_trigger('npc_death', 'Dororric Calillen')."""
    slug = subject.strip().lower().replace(" ", "_").replace("-", "_").replace("'", "")
    return f"{kind}:{slug}"


async def set_location_text(db, campaign_id: int, action: dict[str, Any]) -> bool:
    """`type: location_text` -- a room reads differently once something has happened in it. `location`: the room id;
    `description`: its new description (optional); `prose`: {slot: text} to replace pre-written slots (look, arrival, ambient...
    a list for ambient), a slot set to an empty value is removed. Anything not named is left alone."""
    import json as _json
    loc = str(action.get("location", "")).strip()
    if not loc:
        return False
    async with db.execute("SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?", (campaign_id, loc)) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    try:
        state = _json.loads(row["state"] or "{}")
    except (TypeError, ValueError):
        state = {}
    prose = action.get("prose")
    if isinstance(prose, dict):
        cur_prose = state.get("prose") if isinstance(state.get("prose"), dict) else {}
        for slot, text in prose.items():
            if text in (None, "", []):
                cur_prose.pop(str(slot), None)
            else:
                cur_prose[str(slot)] = text
        state["prose"] = cur_prose
    desc = str(action.get("description", "")).strip()
    if desc:
        await db.execute("UPDATE locations SET description = ?, state = ? WHERE campaign_id = ? AND location_id = ?",
                         (desc, _json.dumps(state), campaign_id, loc))
    else:
        await db.execute("UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
                         (_json.dumps(state), campaign_id, loc))
    return True


async def spawn_item(db, campaign_id: int, location_id: str, name: str, description: str = "") -> bool:
    """Put one item on the floor of a room (once: an item of that name already there is left alone). Runs on the
    caller's connection and does not commit. Returns True if a new item was made."""
    if not (location_id and name):
        return False
    async with db.execute("SELECT id FROM locations WHERE campaign_id = ? AND location_id = ?",
                          (campaign_id, location_id)) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    async with db.execute("SELECT 1 FROM items WHERE campaign_id = ? AND name = ? AND owner_type = 'location' AND owner_id = ?",
                          (campaign_id, name, row["id"])) as cur:
        if await cur.fetchone():
            return False
    await db.execute(
        "INSERT INTO items (campaign_id, name, description, item_type, properties, owner_type, owner_id, quantity) "
        "VALUES (?, ?, ?, 'misc', '{\"evidence\": true}', 'location', ?, 1)", (campaign_id, name, description, row["id"]))
    return True


class ReactionEngine:
    """Stateless service — reaction state lives in world_state per campaign."""

    async def fire(self, campaign_id: int, trigger: str, text: str = "") -> list[dict[str, Any]]:
        """Fire all unfired reactions matching *trigger*. Returns those fired. `text` is the player's words behind the
        trigger (used by a reaction's optional `topic: [words]`, which fires it only if one of the words is in `text`)."""
        async with get_db() as db:
            ws = WorldStateRepository(db)
            raw = await ws.get(campaign_id, "reactions")
        if not raw:
            return []
        try:
            reactions = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Campaign %d has malformed reactions JSON", campaign_id)
            return []

        trigger = trigger.strip().lower()
        fired: list[dict[str, Any]] = []
        changed = False

        for reaction in reactions:
            if not isinstance(reaction, dict) or reaction.get("fired"):
                continue
            if str(reaction.get("when", "")).strip().lower() != trigger:
                continue
            topic = reaction.get("topic")
            if topic and not any(str(w).lower() in (text or "").lower() for w in topic):
                continue

            logger.info("Campaign %d reaction fired: %s (on %s)",
                        campaign_id, reaction.get("id", "?"), trigger)
            for action in reaction.get("then", []):
                try:
                    await self._execute(campaign_id, {**action, "_trigger": trigger})
                except Exception as exc:
                    logger.warning("Reaction action failed (%s): %s", action, exc)

            if reaction.get("once", True):
                reaction["fired"] = True
                changed = True
            fired.append(reaction)

        if changed:
            async with get_db() as db:
                await WorldStateRepository(db).set(
                    campaign_id, "reactions", json.dumps(reactions)
                )
        return fired

    # ------------------------------------------------------------------
    # Action executors
    # ------------------------------------------------------------------

    async def _execute(self, campaign_id: int, action: dict[str, Any]) -> None:
        kind = str(action.get("type", "")).strip().lower()

        async with get_db() as db:
            if not await npc_condition_holds(db, campaign_id, action.get("if_npc_at")):
                return

        if kind == "lore":
            key = action.get("key", "reaction_lore")
            content = str(action.get("value", "")).strip()
            if content:
                async with get_db() as db:
                    await db.execute(
                        """INSERT OR IGNORE INTO memories
                           (campaign_id, memory_type, content, importance, vector_id)
                           VALUES (?, 'lore', ?, 8, ?)""",
                        (campaign_id, content, f"c{campaign_id}_reaction_{key}"),
                    )
                    await db.commit()

        elif kind == "world_event":
            effect = str(action.get("effect", "")).strip()
            if effect:
                await self.queue_world_event(campaign_id, effect)

        elif kind == "schedule_event":
            effect = str(action.get("effect", "")).strip()
            in_days = int(action.get("in_days", 1) or 1)
            in_minutes = action.get("in_minutes")
            if not effect:
                return
            async with get_db() as db:
                ws = WorldStateRepository(db)
                clock_raw = await ws.get(campaign_id, "game_clock")
                current_day = 1
                if clock_raw:
                    try:
                        current_day = int(json.loads(clock_raw).get("day", 1))
                    except (json.JSONDecodeError, ValueError):
                        pass
                timeline_raw = await ws.get(campaign_id, "timeline")
                try:
                    timeline = json.loads(timeline_raw) if timeline_raw else []
                except json.JSONDecodeError:
                    timeline = []
                if in_minutes:
                    # a countdown measured in game minutes (an ordinary action costs 10)
                    from app.world.clock import total_minutes, _parse_clock
                    now = total_minutes(_parse_clock(clock_raw))
                    timeline.append({
                        "id":         action.get("id", f"reaction_scheduled_{len(timeline) + 1}"),
                        "trigger_at": now + int(in_minutes),
                        "effect":     effect,
                        "fired":      False,
                    })
                else:
                    timeline.append({
                        "id":          action.get("id", f"reaction_scheduled_{len(timeline) + 1}"),
                        "trigger_day": current_day + in_days,
                        "effect":      effect,
                        "fired":       False,
                    })
                await ws.set(campaign_id, "timeline", json.dumps(timeline))

        elif kind in ("attune", "unlock_power", "damage_system", "repair_system", "fire_power"):
            # app/world/powers.py -- the suit's hidden gauge, unlocks, damage and automatic powers
            from app.world import powers
            async with get_db() as db:
                await powers.apply_reaction(db, campaign_id, action)

        elif kind == "spawn_item":
            async with get_db() as db:
                await spawn_item(db, campaign_id, str(action.get("location", "")).strip(),
                                 str(action.get("name", "")).strip(), str(action.get("description", "")).strip())
                await db.commit()

        elif kind == "location_text":
            async with get_db() as db:
                await set_location_text(db, campaign_id, action)
                await db.commit()

        elif kind == "npc_move":
            npc_name = str(action.get("npc", "")).strip()
            to_loc = str(action.get("to", "")).strip()
            if npc_name and to_loc:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE npcs SET location = ? WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                        (to_loc, campaign_id, npc_name),
                    )
                    await db.commit()

        elif kind == "npc_death":
            # A death the story dictates off-screen -- e.g. a captive left
            # as bait, killed by the monster a corridor away. Records the
            # death so the "who's here" panel, quest gating and narration
            # all agree the NPC is gone; does NOT re-fire the npc_death
            # trigger (a scripted death has no combat behind it, and
            # chaining risks a self-referential reaction loop).
            npc_name = str(action.get("npc", "")).strip()
            if npc_name:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE npcs SET is_alive = 0 "
                        "WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                        (campaign_id, npc_name),
                    )
                    await db.commit()

        elif kind == "npc_disposition":
            npc_name = str(action.get("npc", "")).strip()
            change = str(action.get("change", "")).strip()
            if npc_name and change:
                async with get_db() as db:
                    async with db.execute(
                        "SELECT id, relationships FROM npcs "
                        "WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                        (campaign_id, npc_name),
                    ) as cur:
                        row = await cur.fetchone()
                    if row:
                        try:
                            rels = json.loads(row["relationships"] or "{}")
                        except json.JSONDecodeError:
                            rels = {}
                        from app.world.attitude import attitude_for_npc, record_change, set_mood_level
                        async with db.execute("SELECT id FROM player_characters WHERE campaign_id = ?",
                                              (campaign_id,)) as cur:
                            chars = [c["id"] for c in await cur.fetchall()]
                        before = {c: (await attitude_for_npc(db, row["id"], c))["level"] for c in chars}
                        rels["party"] = change
                        await db.execute(
                            "UPDATE npcs SET relationships = ? WHERE id = ?",
                            (json.dumps(rels), row["id"]),
                        )
                        trig = str(action.get("_trigger") or "").replace(":", ": ").replace("_", " ")
                        for c in chars:
                            after = (await attitude_for_npc(db, row["id"], c))["level"]
                            await set_mood_level(db, row["id"], c, level=after)
                            if after != before[c]:
                                await record_change(db, campaign_id, row["id"], c, before[c], after, {
                                    "source": "story",
                                    "reason": f"The story changed their attitude to: {change}"
                                              + (f" (after: {trig})" if trig else "")})
                        await db.commit()

        elif kind == "reveal_quest":
            quest_name = str(action.get("quest", "")).strip()
            if quest_name:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE quests SET discovered = 1 "
                        "WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                        (campaign_id, quest_name),
                    )
                    await db.commit()

        elif kind == "reveal_lore":
            # Mirrors reveal_quest exactly, one table over (PHASES.md Phase
            # 13.2). Lore rows are identified by vector_id
            # (f"c{campaign_id}_lore_{key}", set in _insert_lore) rather
            # than content text, since lore -- unlike quest names -- was
            # never guaranteed unique or stable enough to match on safely.
            lore_key = str(action.get("key", "")).strip()
            if lore_key:
                async with get_db() as db:
                    await db.execute(
                        "UPDATE memories SET discovered = 1 "
                        "WHERE campaign_id = ? AND vector_id = ?",
                        (campaign_id, f"c{campaign_id}_lore_{lore_key}"),
                    )
                    await db.commit()

        else:
            logger.warning("Unknown reaction action type: %r", kind)

    # ------------------------------------------------------------------
    # Pending world events (drained by the narrator)
    # ------------------------------------------------------------------

    async def queue_world_event(self, campaign_id: int, effect: str) -> None:
        """Queue a consequence to be narrated on the player's NEXT turn
        (drained by drain_world_events, already wired into
        app/agents/narrator.py's process_action). Public -- besides the
        "world_event" reaction action type above, app/api/combat.py's
        combat_action also calls this directly once a fight concludes, to
        surface an encounter's authored `outcomes` text (decisive_win/
        loss_or_flight), which used to be loaded into the DB and then
        never read by anything at runtime."""
        async with get_db() as db:
            ws = WorldStateRepository(db)
            raw = await ws.get(campaign_id, "pending_world_events")
            try:
                events = json.loads(raw) if raw else []
            except json.JSONDecodeError:
                events = []
            events.append(effect)
            await ws.set(campaign_id, "pending_world_events", json.dumps(events))

    async def drain_world_events(self, campaign_id: int) -> list[str]:
        """Return and clear queued world events. Called by the narrator each turn."""
        async with get_db() as db:
            ws = WorldStateRepository(db)
            raw = await ws.get(campaign_id, "pending_world_events")
            if not raw:
                return []
            try:
                events = json.loads(raw)
            except json.JSONDecodeError:
                events = []
            await ws.set(campaign_id, "pending_world_events", "[]")
        return [e for e in events if e]
