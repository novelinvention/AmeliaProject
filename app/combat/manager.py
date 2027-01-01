"""CombatManager — orchestrates turn-based combat encounters.

Responsibilities:
- Roll initiative and build initiative order
- Validate it is the correct combatant's turn
- Resolve player attack / non-attack actions mechanically
- Auto-resolve NPC turns with simple AI (target lowest-HP player)
- Track HP, conditions, death saves
- Award XP when all enemies are defeated
- Persist state after every action via CombatRepository
"""

from __future__ import annotations
import logging
from typing import Any, AsyncIterator

from app.combat.encounter import (
    Combatant,
    EncounterState,
    TurnResult,
    cr_xp,
)
from app.core.dice import ability_modifier, parse_roll
from app.core.rules import (
    make_attack,
    apply_damage,
    apply_healing,
    roll_initiative,
    death_save,
)
from app.db.database import get_db
from app.db.repositories.combat import CombatRepository
from app.db.repositories.campaign import SessionRepository
from app.db.repositories.character import (
    CharacterRepository, NPCRepository, ItemRepository, QuestRepository,
)
from app.db.repositories.world import LocationRepository
from app.core.advancement import level_for_xp
from app.core.items import COMBAT_BUFF_EFFECTS, roll_potion_effect

logger = logging.getLogger(__name__)


def _slug_words(text: str) -> set[str]:
    import re
    return {w for w in re.split(r"[^a-z0-9]+", (text or "").lower()) if len(w) >= 3}


def _creature_spec_is_the_participant(spec: dict, participant_words: set[str]) -> bool:
    """True when a `creatures:` entry names the same beast as the
    encounter's npc_participant -- the creature ref or its display name
    shares a significant word with the participant name ("wraith" in "The
    Wraith"). A named human leader plus anonymous minions ("Pockmarked
    Man" + "thug") shares nothing and is left alone."""
    if not participant_words:
        return False
    spec_words = _slug_words(spec.get("ref", "")) | _slug_words(spec.get("name", ""))
    return bool(spec_words & participant_words)


async def _raise_if_no_combat_location(db, campaign_id: int, location_id: str) -> None:
    """Neutral ground -- e.g. the universal trading post (see
    app/campaign_loader/loader.py's _inject_trading_post, which sets
    state.no_combat on its own location) -- refuses to let a fight start
    at all, regardless of which of CombatManager's two start paths is
    used. Server-side, so it holds no matter what the frontend shows."""
    loc = await LocationRepository(db).get(campaign_id, location_id)
    if loc and loc.get("state", {}).get("no_combat"):
        raise ValueError(f"Combat cannot happen here -- {loc.get('name', location_id)} is neutral ground.")


def weaken_monsters(monsters, spec: dict) -> None:
    """Scale each monster's hit points down to `hp_pct` percent (at least 1) and cut its attack bonus by `attack_penalty`."""
    pct = max(1, min(100, int(spec.get("hp_pct", 100))))
    penalty = max(0, int(spec.get("attack_penalty", 0)))
    for m in monsters:
        m.max_hp = max(1, m.max_hp * pct // 100)
        m.hp = max(1, min(m.max_hp, m.hp * pct // 100))
        m.attack_bonus = m.attack_bonus - penalty


async def _nonlethal_story(campaign_id: int) -> bool:
    """The campaign's yaml says `nonlethal_combat: true`. Never raises."""
    try:
        import yaml
        from pathlib import Path
        from app.config import get_config
        from app.world.scene_art import get_campaign_template_name
        async with get_db() as db:
            template = await get_campaign_template_name(db, campaign_id)
        if not template:
            return False
        data = yaml.safe_load((Path(get_config().campaigns_path) / template / "campaign.yaml").read_text(encoding="utf-8")) or {}
        return bool(data.get("nonlethal_combat"))
    except Exception:
        return False


class CombatManager:
    """Stateless service — all state lives in the DB."""

    # ------------------------------------------------------------------
    # Start / retrieve
    # ------------------------------------------------------------------

    async def start(
        self,
        session_id: int,
        campaign_id: int,
        character_id: int,
        enemy_npc_ids: list[int],
    ) -> tuple[EncounterState, list[TurnResult]]:
        """Roll initiative, create the encounter in DB, return initial state
        plus any leading NPC turns resolved before the player's first turn
        (empty if a player went first)."""
        async with get_db() as db:
            char_repo = CharacterRepository(db)
            npc_repo  = NPCRepository(db)

            character = await char_repo.get(character_id)
            if not character:
                raise ValueError(f"Character {character_id} not found")
            if character.hp <= 0:
                # _gather_party always includes the initiator unconditionally
                # (only *other* co-located party members are filtered by
                # hp > 0) -- an unconscious character could start, and fully
                # participate in, a brand new fight. Phase 28 made combat
                # correctly end in defeat the moment every player is
                # unconscious, but nothing stopped the player from just
                # starting another encounter immediately afterward with the
                # same 0-HP character. Confirmed real: reported live.
                raise ValueError(
                    f"{character.name} is unconscious (0 HP) and cannot start a fight. "
                    f"Rest or get healed first."
                )
            await _raise_if_no_combat_location(db, campaign_id, character.current_location)

            npcs = []
            for npc_id in enemy_npc_ids:
                npc = await npc_repo.get(npc_id)
                if npc and npc.is_alive:
                    npcs.append(npc)
            from app.world.bestiary import get_campaign_bestiary, get_monster
            campaign_bestiary = await get_campaign_bestiary(db, campaign_id)

        if not npcs:
            raise ValueError("No living NPCs specified for encounter")

        # Build combatant list — every co-located party member joins initiative
        from app.world import party as seats
        async with get_db() as db:      # one fight at a time, where the story is
            if len(await seats.active_players(db, campaign_id)) > 1 and await CombatRepository(db).get_active(session_id):
                raise ValueError("A fight is already going on. Wait for it to end.")
        party = await self._gather_party(campaign_id, character)
        player_combatants = await self._build_player_combatants(party)
        npc_combatants = [
            Combatant.from_npc(npc, bestiary_entry=get_monster(npc.name, campaign_bestiary))
            for npc in npcs
        ]

        # Roll initiative for everyone
        for pc in player_combatants:
            pc.initiative = roll_initiative(pc.dex_score)
        for nc in npc_combatants:
            nc.initiative = roll_initiative(nc.dex_score)

        all_combatants = player_combatants + npc_combatants

        # Sort by initiative desc; break ties by DEX score
        all_combatants.sort(key=lambda c: (c.initiative, c.dex_score), reverse=True)
        initiative_order = [c.combatant_id for c in all_combatants]

        state = EncounterState(
            encounter_id=0,
            session_id=session_id,
            campaign_id=campaign_id,
            round_number=1,
            current_turn_index=0,
            is_active=True,
            combatants=all_combatants,
            initiative_order=initiative_order,
        )

        async with get_db() as db:
            repo = CombatRepository(db)
            enc_id = await repo.create(session_id, campaign_id, state)
            # Also log in events
            await SessionRepository(db).log_event(
                session_id, campaign_id, "combat_start",
                f"Combat started: {character.name} vs "
                + ", ".join(n.name for n in npcs),
                character_id,
            )

        state.encounter_id = enc_id
        try:                      # the player picked this fight, so an earlier forced one excuses nothing
            from app.world.witness import clear_story_fight
            await clear_story_fight(campaign_id, character_id)
        except Exception:
            logger.warning("could not clear the story-fight mark", exc_info=True)

        # If initiative rolled an NPC to go first, resolve their turn (and
        # any further consecutive NPC turns) right now -- otherwise the
        # encounter starts already stuck on a turn no one can ever advance:
        # the player is correctly refused ("not your turn") for a turn
        # that's not theirs, and nothing else was ever wired to resolve a
        # leading NPC turn that happens before any player has acted yet.
        # Confirmed live: an encounter starting on an NPC's turn never
        # progressed no matter what the player clicked.
        leading_results: list[TurnResult] = []
        await self._auto_resolve_npc_turns(state, leading_results, character_id)
        await self._save_state(state)
        return state, leading_results

    async def start_from_bestiary(
        self,
        session_id: int,
        campaign_id: int,
        character_id: int,
        encounter: dict,
    ) -> tuple[EncounterState, list[TurnResult]]:
        """Start combat from a location `encounters:` block using bestiary monsters
        and/or a single named NPC participant (story-mode protagonist-involved
        death scenes -- see story_chunk_extract.txt's npc_participant field).

        Each bestiary monster combatant is given a real npcs-table row (and
        any loot/currency the bestiary defines for it materialized as real
        items) the moment it enters combat, so it can be looted, remembered,
        and individually targeted after the fight instead of vanishing as a
        disposable db_id=0 entity. A named npc_participant already has a
        real row -- never re-materialized, just revived to full HP if the
        source material's depicted death (or an earlier fight) had already
        left them not-alive. That revive is deliberate: the "fate" the
        importer recorded is the book's own outcome, but this encounter is
        the player's live chance to fight the scene out and decide the real
        outcome themselves -- the same "this campaign's actual state wins
        over what the source material says should happen" principle
        app/agents/narrator.py's system prompt applies to narration, applied
        here on the combat side instead.
        """
        from app.world.bestiary import (
            get_campaign_bestiary, get_monster, make_encounter_combatants,
        )

        async with get_db() as db:
            character = await CharacterRepository(db).get(character_id)
            if not character:
                raise ValueError(f"Character {character_id} not found")
            campaign_bestiary = await get_campaign_bestiary(db, campaign_id)
            if character.hp <= 0:
                # Same reasoning as CombatManager.start().
                raise ValueError(
                    f"{character.name} is unconscious (0 HP) and cannot start a fight. "
                    f"Rest or get healed first."
                )
            await _raise_if_no_combat_location(db, campaign_id, character.current_location)

        npc_combatant = None
        participant_name = encounter.get("npc_participant")
        if participant_name:
            async with get_db() as db:
                npc_repo = NPCRepository(db)
                npc_row = await npc_repo.get_by_name(campaign_id, participant_name)
                if npc_row:
                    if not npc_row.is_alive or npc_row.hp <= 0:
                        await npc_repo.update_hp(npc_row.id, npc_row.max_hp)
                        npc_row = await npc_repo.get(npc_row.id)
                    # A named boss (Strahd) with no combat_profile of their
                    # own still fights right if the campaign/SRD bestiary has
                    # a matching entry -- resolve it by name so from_npc can
                    # borrow its attack.
                    _boss_entry = get_monster(npc_row.name, campaign_bestiary)
                    npc_combatant = Combatant.from_npc(npc_row, bestiary_entry=_boss_entry)
                else:
                    logger.warning(
                        "Encounter npc_participant %r not found in campaign %s -- skipping",
                        participant_name, campaign_id,
                    )

        # An import that gives an encounter BOTH a monster-race
        # npc_participant AND a `creatures` entry naming that same creature
        # (confirmed real: "Wraith" NPC + creatures:[1x wraith]) would
        # otherwise spawn the beast twice -- once as the authored NPC, once
        # as a generic bestiary copy. Drop the generic copy: the NPC row is
        # the richer, targetable, loot-bearing one. Matched by the
        # creature ref/name appearing as a word in the participant name (or
        # vice versa) -- so "wraith" ~ "The Wraith" collapses, but a named
        # human leader with anonymous back-up ("Pockmarked Man" + 2x thug)
        # does not.
        enc_for_creatures = encounter
        if npc_combatant is not None:
            pn = _slug_words(participant_name)
            kept_specs = [
                spec for spec in (encounter.get("creatures") or [])
                if not _creature_spec_is_the_participant(spec, pn)
            ]
            if len(kept_specs) != len(encounter.get("creatures") or []):
                enc_for_creatures = {**encounter, "creatures": kept_specs}

        monsters = make_encounter_combatants(enc_for_creatures, extra=campaign_bestiary)

        if not monsters and not npc_combatant:
            raise ValueError("Encounter has no resolvable creatures")

        # An ally standing here can weaken what the player faces (an encounter's `weakened_by`): the engine fights with
        # the player alone, so this is how a companion helps (e.g. a drone that throttles the machines' power).
        spec = encounter.get("weakened_by") or {}
        if spec.get("npc"):
            async with get_db() as db:
                helper = await NPCRepository(db).get_by_name(campaign_id, spec["npc"])
            if helper and helper.is_alive and helper.hp > 0 and helper.location == character.current_location:
                weaken_monsters(monsters, spec)

        await self._materialize_monsters(campaign_id, character.current_location, monsters)

        if npc_combatant:
            monsters = monsters + [npc_combatant]

        # Every co-located party member joins initiative
        from app.world import party as seats
        async with get_db() as db:      # one fight at a time, where the story is
            if len(await seats.active_players(db, campaign_id)) > 1 and await CombatRepository(db).get_active(session_id):
                raise ValueError("A fight is already going on. Wait for it to end.")
        party = await self._gather_party(campaign_id, character)
        player_combatants = await self._build_player_combatants(party)
        for pc in player_combatants:
            pc.initiative = roll_initiative(pc.dex_score)
        for mc in monsters:
            mc.initiative = roll_initiative(mc.dex_score)

        all_combatants = player_combatants + monsters
        all_combatants.sort(key=lambda c: (c.initiative, c.dex_score), reverse=True)

        state = EncounterState(
            encounter_id=0,
            session_id=session_id,
            campaign_id=campaign_id,
            round_number=1,
            current_turn_index=0,
            is_active=True,
            combatants=all_combatants,
            initiative_order=[c.combatant_id for c in all_combatants],
        )

        async with get_db() as db:
            repo = CombatRepository(db)
            enc_id = await repo.create(session_id, campaign_id, state)
            await SessionRepository(db).log_event(
                session_id, campaign_id, "combat_start",
                f"Encounter: {character.name} vs "
                + ", ".join(m.name for m in monsters),
                character_id,
            )

        state.encounter_id = enc_id
        if not encounter.get("dynamic"):      # "dynamic" = an NPC provoked into attacking: that one is on the player
            try:
                from app.world.witness import mark_story_fight
                await mark_story_fight(campaign_id, character_id, [m.name for m in monsters])
            except Exception:
                logger.warning("could not mark the story fight", exc_info=True)

        # Same reasoning as CombatManager.start(): a scripted encounter
        # (e.g. a bandit ambush) can just as easily roll an NPC to go
        # first, and needs the same leading-NPC-turn resolution or the
        # fight never progresses.
        leading_results: list[TurnResult] = []
        await self._auto_resolve_npc_turns(state, leading_results, character_id)
        await self._save_state(state)
        return state, leading_results

    async def _materialize_monsters(
        self, campaign_id: int, location: str, monsters: list[Combatant]
    ) -> None:
        """Give each bestiary Combatant a real npcs row, plus its loot/
        currency as real `items` rows, replacing the shared db_id=0
        placeholder with the new row's id."""
        from app.models.character import NPCCreate, ItemCreate
        from app.db.repositories.character import ItemRepository
        from app.agents.genre_classifier import get_campaign_genre

        async with get_db() as db:
            # The generic 5e bestiary is fantasy kit -- swords, scimitars,
            # crossbows. On a modern/sci-fi/horror campaign an anonymous
            # mook dropping a "Scimitar" and a "Light Crossbow" is pure
            # immersion break (confirmed live: Sam Reed looting scimitars
            # off ISIS shooters in the diner firefight). Suppress bestiary
            # weapon/armor/gear loot for those genres -- currency still
            # drops, and a hand-authored encounter with its OWN loot list
            # is unaffected because that goes through a different path.
            _bestiary_loot_ok = (await get_campaign_genre(db, campaign_id)) == "fantasy"
            npc_repo = NPCRepository(db)
            item_repo = ItemRepository(db)
            used_ids: set[int] = set()
            for mc in monsters:
                # npcs has a real (campaign_id, name) unique constraint --
                # correct for rejecting a genuinely duplicate player-authored
                # NPC (see app/api/characters.py's update/create 409
                # handling), but wrong here: this campaign alone has three
                # separate wraith+wolves encounters (crypt/crypts/
                # harrow_crypt) plus repeated bandit encounters, and each
                # fight's monsters are independent instances, not the same
                # entity reappearing. Confirmed live: every encounter after
                # the first same-named one crashed with a raw
                # sqlite3.IntegrityError (500), permanently blocking that
                # location's fight from ever starting. Disambiguate instead
                # of colliding -- "wraith (2)", "wraith (3)", etc.
                name = mc.name
                suffix = 2
                reused = None
                while True:
                    async with db.execute(
                        "SELECT id, is_alive, is_combat_temp FROM npcs WHERE campaign_id = ? AND name = ? COLLATE NOCASE",
                        (campaign_id, name),
                    ) as cur:
                        row = await cur.fetchone()
                    if not row:
                        break
                    # A living scratch foe left from an earlier try at this same fight (the player lost or fled and
                    # the encounter was offered again): it is the same enemy, so it fights again, restored. A fresh
                    # "(2)" copy would leave the first one standing in the room, never in the fight and not hostile.
                    if row["is_combat_temp"] and row["is_alive"] and row["id"] not in used_ids:
                        reused = row["id"]
                        break
                    name = f"{mc.name} ({suffix})"
                    suffix += 1
                if reused is not None:
                    used_ids.add(reused)
                    await db.execute("UPDATE npcs SET hp = ?, max_hp = ?, location = ? WHERE id = ?",
                                     (mc.hp, mc.max_hp, location, reused))
                    mc.name = name
                    mc.db_id = reused
                    mc.pending_loot = []
                    mc.pending_currency = {}
                    continue
                npc = await npc_repo.create(NPCCreate(
                    campaign_id=campaign_id,
                    name=name,
                    hp=mc.hp,
                    max_hp=mc.max_hp,
                    armor_class=mc.ac,
                    challenge_rating=mc.cr,
                    location=location,
                    currency=mc.pending_currency,
                ))
                mc.name = name
                mc.db_id = npc.id
                # Flag it as combat-scratch (not a real cast member) so a
                # dead one gets swept when the party leaves the room --
                # NPCCreate has no field for this and adding one would
                # ripple through every create path, so set it directly.
                await db.execute(
                    "UPDATE npcs SET is_combat_temp = 1 WHERE id = ?", (npc.id,)
                )
                for item in (mc.pending_loot if _bestiary_loot_ok else []):
                    await item_repo.create(ItemCreate(
                        campaign_id=campaign_id,
                        name=item.get("name", "Unknown Item"),
                        description=item.get("description", ""),
                        item_type=item.get("item_type", "misc"),
                        properties=item.get("properties", {}),
                        weight=float(item.get("weight", 0.0)),
                        value_cp=int(item.get("value_cp", 0)),
                        owner_type="npc",
                        owner_id=npc.id,
                        quantity=int(item.get("quantity", 1)),
                        is_magical=bool(item.get("is_magical", False)),
                        attunement_required=bool(item.get("attunement_required", False)),
                    ))
                mc.pending_loot = []
                mc.pending_currency = {}
            await db.commit()

    async def _gather_party(self, campaign_id: int, initiator: Any) -> list[Any]:
        """All conscious player characters at the initiator's location.

        The initiator is always first so downstream code that assumes
        'the player' (e.g. XP award anchor) keeps working.
        """
        async with get_db() as db:
            all_chars = await CharacterRepository(db).list_for_campaign(campaign_id)
        party = [initiator]
        for c in all_chars:
            if (
                c.id != initiator.id
                and c.in_use
                and c.current_location == initiator.current_location
                and c.hp > 0
            ):
                party.append(c)
        return party

    async def _build_player_combatants(self, party: list[Any]) -> list[Combatant]:
        """Combatant.from_player() for each party member, with their
        currently-equipped items loaded so attack/damage/AC reflect real
        gear (and exclude anything broken) instead of hardcoded defaults.
        Also loads every owned item (PHASES.md Phase 32) so an equipped
        ammo weapon (bow/crossbow/sling) can find a real, owned ammunition
        stack to fire from -- fixing a real, previously silent gap: ranged
        weapons fired with no ammunition concept at all, for free, forever."""
        from app.db.repositories.character import ItemRepository
        combatants = []
        async with get_db() as db:
            item_repo = ItemRepository(db)
            for pc in party:
                equipped = await item_repo.get_equipped_for_owner("player", pc.id)
                owned = await item_repo.list_for_owner("player", pc.id)
                combatants.append(Combatant.from_player(pc, equipped, owned))
        return combatants

    async def get_state(self, encounter_id: int) -> EncounterState | None:
        async with get_db() as db:
            state = await CombatRepository(db).get(encounter_id)
        return await self._sync_players(state)

    async def get_active(self, session_id: int) -> EncounterState | None:
        async with get_db() as db:
            state = await CombatRepository(db).get_active(session_id)
        return await self._sync_players(state)

    async def _sync_players(self, state: EncounterState | None) -> EncounterState | None:
        """The character sheet is the truth for a player's HP: a potion or a heal used mid-fight writes there, and the
        fight's own copy must not write the old number back over it."""
        if not state or not state.is_active:
            return state
        current = state.current_combatant
        async with get_db() as db:
            repo = CharacterRepository(db)
            for c in state.combatants:
                if c.combatant_type != "player":
                    continue
                char = await repo.get(c.db_id)
                if char and (char.hp, char.temp_hp) != (c.hp, c.temp_hp):
                    c.hp, c.temp_hp = char.hp, char.temp_hp
                    if c.hp > 0:
                        self._wake(c)
        self._keep_turn(state, current)
        return state

    @staticmethod
    def _wake(c: Combatant) -> None:
        c.is_conscious = True
        c.conditions = [x for x in c.conditions if x != "unconscious"]

    @staticmethod
    def _keep_turn(state: EncounterState, current: Combatant | None) -> None:
        """Who is up does not change because the list of people who can act did."""
        live = [cid for cid in state.initiative_order if state._get(cid) and state._get(cid).is_conscious]
        if current and current.combatant_id in live:
            state.current_turn_index = live.index(current.combatant_id)

    async def _withdraw(self, state: EncounterState, leaver: Combatant) -> int | None:
        """One player gets out of a fight that goes on for the others. Returns another player still fighting, or
        None (and changes nothing) when nobody would be left, which ends the fight instead."""
        absent = await self._absent_players(state)
        stays = next((c for c in state.combatants if c.combatant_type == "player" and c is not leaver
                      and c.is_conscious and c.db_id not in absent), None)
        if not stays:
            return None
        if state.current_combatant is leaver:
            state.advance_turn()
        current = state.current_combatant
        state.combatants.remove(leaver)
        state.initiative_order.remove(leaver.combatant_id)
        self._keep_turn(state, current)
        async with get_db() as db:
            await CharacterRepository(db).clear_active_effects(leaver.db_id)
        return stays.db_id

    async def _revive_left_behind(self, state: EncounterState) -> None:
        """A fight that ends by getting away: a companion who was knocked down does not stay at 0 for good."""
        from app.world import party as seats
        await seats.revive_downed(state.campaign_id,
                                  [c.db_id for c in state.combatants if c.combatant_type == "player"])

    async def _drink_potion(self, state: EncounterState, actor: Combatant, target: Combatant, item_id: int,
                            item_name: str, props: dict[str, Any]) -> TurnResult:
        """A potion used as the turn: on yourself, or on the ally picked as the target."""
        effect = roll_potion_effect(props)
        before = target.hp
        who = "themself" if target is actor else target.name
        note = f"{actor.name} uses {item_name} on {who}."
        if effect["effect_type"] == "heal":
            target.hp = min(target.max_hp, target.hp + effect["amount"])
            if target.hp > 0:
                self._wake(target)
            note += f" {target.name} recovers {target.hp - before} HP."
        elif effect["effect_type"] in COMBAT_BUFF_EFFECTS:
            self._apply_power_effects(state, target, None,
                                      [{"kind": "buff", **COMBAT_BUFF_EFFECTS[effect["effect_type"]]}])
        async with get_db() as db:
            await ItemRepository(db).consume(item_id)
        return TurnResult(
            actor_name=actor.name, actor_type="player", action_type="use_item", target_name=target.name, hit=None,
            critical=False, fumble=False, attack_roll=None, attack_vs_ac=None, damage=0, target_hp_before=before,
            target_hp_after=target.hp, target_died=False, target_unconscious=False, power_note=note)

    # ------------------------------------------------------------------
    # Player action
    # ------------------------------------------------------------------

    async def resolve_player_action(
        self,
        encounter_id: int,
        character_id: int,
        action_type: str,
        target_id: str | None = None,
        weapon_dice: str | None = None,
        item_id: int | None = None,
        item_name: str | None = None,
        item_properties: dict[str, Any] | None = None,
        power_effects: list[dict[str, Any]] | None = None,
        power_note: str = "",
    ) -> tuple[list[TurnResult], dict[str, Any]]:
        """Resolve the player's action and all subsequent NPC turns.

        `power_effects` are the stun / buff effects of a suit power already paid for by the endpoint (the attack
        effect of a power arrives as an ordinary "attack" with its own dice instead); `power_note` is what the
        narrator is told it did. Returns (list[TurnResult], xp_info_dict).
        """
        async with get_db() as db:
            state = await CombatRepository(db).get(encounter_id)
        if not state or not state.is_active:
            raise ValueError("No active encounter found")
        await self._sync_players(state)

        absent = await self._absent_players(state)
        absent.discard(character_id)
        skipped: list[TurnResult] = []
        if state.current_combatant and state.current_combatant.db_id in absent \
                and state.current_combatant.combatant_type == "player":
            await self._auto_resolve_npc_turns(state, skipped, character_id)
            await self._save_state(state)

        current = state.current_combatant
        if not current or current.combatant_type != "player":
            raise ValueError("It is not the player's turn")
        if current.db_id != character_id:
            raise ValueError(f"It is {current.name}'s turn")

        player_combatant = current
        aimed_at = state._get(target_id) if target_id else None
        if (aimed_at and aimed_at.combatant_type == "player" and aimed_at is not player_combatant
                and action_type not in ("help", "use_item")):
            raise ValueError("Players cannot attack each other.")     # no PvP (ENHANCEMENTS_BACKLOG.md)
        results: list[TurnResult] = list(skipped)
        xp_info: dict[str, Any] = {"xp_gained": 0, "new_xp": 0, "level_up": False}

        # ── Disengage: break off from the fight ────────────────────────
        # 5e Disengage means your withdrawal draws no opportunity attacks
        # -- so unlike fleeing by narration (resolve_flee, where every
        # enemy gets a free swing), this ends the encounter cleanly. It
        # still costs the whole turn and yields no XP (the enemies were
        # evaded, not beaten); the threat remains at the location.
        player_combatant.conditions = [c for c in player_combatant.conditions if c != "dodging"]   # its turn again
        if action_type == "disengage":
            stays = await self._withdraw(state, player_combatant)
            if stays is not None:
                results.append(TurnResult(
                    actor_name=player_combatant.name, actor_type="player", action_type="disengage",
                    target_name=None, hit=None, critical=False, fumble=False, attack_roll=None, attack_vs_ac=None,
                    damage=0, target_hp_before=0, target_hp_after=0, target_died=False, target_unconscious=False,
                    power_note=f"{player_combatant.name} breaks off from the fight and pulls back. "
                               "The others fight on."))
                xp_info = await self._auto_resolve_npc_turns(state, results, stays, xp_info)
                await self._save_state(state)
                await self._fire_death_reactions(state, results)
                return results, xp_info
            await self._revive_left_behind(state)
            state.is_active = False
            await self._save_state(state)
            await self._clear_player_buffs(state)
            return [TurnResult(
                actor_name=player_combatant.name, actor_type="player",
                action_type="disengage", target_name=None, hit=None,
                critical=False, fumble=False, attack_roll=None, attack_vs_ac=None,
                damage=0, target_hp_before=0, target_hp_after=0,
                target_died=False, target_unconscious=False,
                combat_over=True, victor="disengaged",
            )], xp_info

        # ── Suit power: buffs on the player, stuns on the target ────────
        if power_effects:
            self._apply_power_effects(state, player_combatant, target_id, power_effects)

        # A story in which nobody dies (`nonlethal_combat: true` in its campaign.yaml): a plain attack knocks out.
        if action_type == "attack" and await _nonlethal_story(state.campaign_id):
            action_type = "attack_nonlethal"

        # ── Execute player action ──────────────────────────────────────
        # A combatant with Extra Attack (attacks_per_turn > 1) resolves
        # more than one TurnResult for a single "attack" action.
        if action_type == "power":
            target = state._get(target_id) if target_id else None
            action_results = [TurnResult(
                actor_name=player_combatant.name, actor_type="player", action_type="power",
                target_name=target.name if target else None, hit=None, critical=False, fumble=False,
                attack_roll=None, attack_vs_ac=None, damage=0, target_hp_before=0, target_hp_after=0,
                target_died=False, target_unconscious=False, power_note=power_note)]
        elif (action_type == "use_item" and item_id and (item_properties or {}).get("item_type") == "potion"
                and not item_properties.get("cures_creature_name_contains")):
            drinker = aimed_at if aimed_at and aimed_at.combatant_type == "player" else player_combatant
            action_results = [await self._drink_potion(state, player_combatant, drinker, item_id, item_name,
                                                       item_properties)]
            self._keep_turn(state, player_combatant)
        elif action_type in ("dodge", "help"):
            ally = aimed_at if aimed_at and aimed_at.combatant_type == "player" else None
            ally = ally if ally is not player_combatant else None
            ally = ally or next((c for c in state.living_players
                                 if c is not player_combatant and c.is_conscious), None)
            if action_type == "dodge":
                player_combatant.conditions.append("dodging")
                note = f"{player_combatant.name} dodges: attacks against them are harder until their next turn."
            elif ally and ally.is_conscious:
                ally.conditions = [c for c in ally.conditions if c != "helped"] + ["helped"]
                note = f"{player_combatant.name} helps {ally.name}, who has the advantage on their next attack."
            else:
                note = f"{player_combatant.name} looks for someone to help, but there is nobody."
            action_results = self._execute_action(state, player_combatant, action_type, target_id)
            action_results[-1].power_note = note
        else:
            action_results = self._execute_action(state, player_combatant, action_type,
                                                   target_id, weapon_dice, item_name, item_properties)
        results.extend(action_results)
        result = action_results[-1]

        # Curse-breaking item consequences (PHASES.md Phase 40) -- happens
        # regardless of whether this ends combat this turn (other enemies,
        # e.g. wolves alongside the wraith, may still be fighting).
        for r in action_results:
            if r.cured_target_name:
                await self._resolve_curse_cure(state, item_id, item_properties, character_id)

        # Persist HP changes to DB
        await self._persist_hp_changes(state)

        # Advance turn
        state.advance_turn()

        # Check end-of-combat
        if state.is_over:
            # A subdued (nonlethally-defeated) npc target stays is_alive=
            # True -- see _resolve_attack's own "attack_nonlethal" branch
            # and EncounterState.is_over's docstring -- so living_enemies
            # alone (is_alive-based) can't tell "the player won" from "the
            # enemy is still alive and conscious" anymore. Consciousness
            # is the real signal on both sides now, matching is_over.
            enemies_defeated = not any(c.is_conscious for c in state.living_enemies)
            result.combat_over = True
            result.victor = "players" if enemies_defeated else "enemies"
            state.is_active = False
            await self._save_state(state)
            await self._clear_player_buffs(state)
            if enemies_defeated:
                xp_info = await self._award_xp(state, character_id)
            else:
                result.respawned_players, result.respawn_location_name, \
                    result.respawn_choice_pending = await self._respawn_defeated_players(state)
            await self._fire_death_reactions(state, results)
            return results, xp_info

        # ── Auto-resolve NPC turns ─────────────────────────────────────
        xp_info = await self._auto_resolve_npc_turns(state, results, character_id, xp_info)

        await self._save_state(state)
        await self._fire_death_reactions(state, results)
        return results, xp_info

    async def join(self, encounter_id: int, character_id: int) -> EncounterState:
        """A player who is where a fight is going on, and not in it, steps into it at their own place in the order."""
        from app.world import party as seats
        state = await self.get_state(encounter_id)
        if not state or not state.is_active:
            raise ValueError("That fight is over.")
        async with get_db() as db:
            character = await CharacterRepository(db).get(character_id)
            where = await seats.fight_location(db, [c.to_dict() for c in state.combatants])
        if not character or character.campaign_id != state.campaign_id:
            raise ValueError("Character not found.")
        if any(c.combatant_type == "player" and c.db_id == character_id for c in state.combatants):
            raise ValueError("You are already in this fight.")
        if character.hp <= 0:
            raise ValueError(f"{character.name} is unconscious and cannot join a fight.")
        if not where or character.current_location != where:
            raise ValueError("You are not where the fighting is.")
        current = state.current_combatant
        joiner = (await self._build_player_combatants([character]))[0]
        joiner.initiative = roll_initiative(joiner.dex_score)
        at = next((i for i, cid in enumerate(state.initiative_order)
                   if (state._get(cid).initiative, state._get(cid).dex_score) < (joiner.initiative, joiner.dex_score)),
                  len(state.initiative_order))
        state.combatants.append(joiner)
        state.initiative_order.insert(at, joiner.combatant_id)
        if current:             # it is still the same combatant's turn
            live = [cid for cid in state.initiative_order if state._get(cid).is_conscious]
            state.current_turn_index = live.index(current.combatant_id)
        await self._save_state(state)
        async with get_db() as db:
            await SessionRepository(db).log_event(
                state.session_id, state.campaign_id, "combat_start", f"{character.name} joins the fight", character_id)
        return state

    async def _absent_players(self, state: EncounterState) -> set[int]:
        """Characters in this fight that nobody is playing, when somebody else in it is being played. With no one
        claimed at all (the project's own tools) nobody counts as absent."""
        fighting = {c.db_id for c in state.combatants if c.combatant_type == "player"}
        async with get_db() as db:
            here = {c.id for c in await CharacterRepository(db).list_for_campaign(state.campaign_id) if c.in_use}
        return fighting - here if fighting & here else set()

    async def skip_absent_turn(self, encounter_id: int) -> None:
        """Do not let a fight wait on a player who has left."""
        state = await self.get_state(encounter_id)
        current = state.current_combatant if state and state.is_active else None
        if not current or current.combatant_type != "player" or current.db_id not in await self._absent_players(state):
            return
        here = next(c.db_id for c in state.combatants
                    if c.combatant_type == "player" and c.db_id != current.db_id)
        await self._auto_resolve_npc_turns(state, [], here)
        await self._save_state(state)

    def _apply_power_effects(self, state: EncounterState, actor: Combatant, target_id: str | None,
                             effects: list[dict[str, Any]]) -> None:
        """A suit power's stun and buff effects, on the live combatants. A buff lasts for the rest of this fight
        (combatants are rebuilt for the next one); `rounds` on a stun counts the enemy turns it loses."""
        for e in effects:
            kind = e.get("kind")
            if kind == "buff":
                actor.ac += int(e.get("ac_bonus", 0))
                actor.attack_bonus += int(e.get("attack_bonus", 0))
                dmg = int(e.get("damage_bonus", 0))
                if dmg:
                    actor.damage_dice = f"{actor.damage_dice}+{dmg}"
                actor.damage_resistance_pct = max(actor.damage_resistance_pct, int(e.get("damage_resistance_pct", 0)))
            elif kind == "stun":
                tgt = state._get(target_id) if target_id else None
                if tgt and tgt.combatant_type == "npc" and tgt.is_conscious:
                    rounds = max(1, int(e.get("rounds", 1)))
                    tgt.conditions = [c for c in tgt.conditions if not str(c).startswith("stunned")]
                    tgt.conditions.append(f"stunned:{rounds}")

    async def _auto_resolve_npc_turns(
        self,
        state: EncounterState,
        results: list[TurnResult],
        character_id: int,
        xp_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve NPC turns in place until it's a player's turn or combat
        ends. Appends each turn's TurnResult to `results`. Shared by
        resolve_player_action (after the player's own turn) and by
        start/start_from_bestiary (when initiative rolls an NPC to act
        first, before any player has ever taken a turn) -- confirmed live
        to otherwise soft-lock an encounter permanently: nothing else ever
        resolved a leading NPC turn, since this loop previously only ran
        as a side effect of a successful player action. A player correctly
        rejected with "It is not the player's turn" had no way to make
        the encounter progress at all."""
        xp_info = xp_info or {"xp_gained": 0, "new_xp": 0, "level_up": False}
        absent = await self._absent_players(state)
        while state.is_active:
            next_combatant = state.current_combatant
            if next_combatant is None:
                break
            if next_combatant.combatant_type == "player":
                if next_combatant.db_id in absent:      # its player has left: the turn passes
                    state.advance_turn()
                    continue
                break  # back to player
            if not next_combatant.is_conscious:
                state.advance_turn()
                continue

            stun = next((c for c in next_combatant.conditions if str(c).startswith("stunned")), None)
            if stun:
                # a suit power stunned it (app/world/powers.py): it loses this turn, and one stun round is spent
                rounds = int(stun.split(":")[1]) if ":" in stun and stun.split(":")[1].isdigit() else 1
                next_combatant.conditions = [c for c in next_combatant.conditions if c != stun]
                if rounds > 1:
                    next_combatant.conditions.append(f"stunned:{rounds - 1}")
                npc_action_results = [TurnResult(
                    actor_name=next_combatant.name, actor_type="npc", action_type="stunned", target_name=None,
                    hit=None, critical=False, fumble=False, attack_roll=None, attack_vs_ac=None, damage=0,
                    target_hp_before=0, target_hp_after=0, target_died=False, target_unconscious=False,
                    power_note=f"{next_combatant.name} is stunned and loses its turn.")]
            else:
                targets = [p for p in state.living_players if p.db_id not in absent] or state.living_players
                npc_action_results = self._execute_action(
                    state, next_combatant, "attack",
                    target_id=targets[0].combatant_id if targets else None,
                )
            results.extend(npc_action_results)
            npc_result = npc_action_results[-1]
            await self._persist_hp_changes(state)
            state.advance_turn()

            if state.is_over:
                npc_result.combat_over = True
                npc_result.victor = "players" if not state.living_enemies else "enemies"
                state.is_active = False
                await self._clear_player_buffs(state)
                if not state.living_enemies:
                    xp_info = await self._award_xp(state, character_id)
                else:
                    npc_result.respawned_players, npc_result.respawn_location_name, \
                        npc_result.respawn_choice_pending = await self._respawn_defeated_players(state)
                break
        return xp_info

    async def _resolve_curse_cure(
        self,
        state: EncounterState,
        item_id: int | None,
        item_properties: dict[str, Any] | None,
        character_id: int,
    ) -> None:
        """Real consequences of a curse-breaking item resolving successfully
        (PHASES.md Phase 40, user's idea): consume the item, optionally
        spawn the restored NPC the item's own properties describe, and
        complete whichever quests it names. Fully campaign-agnostic --
        every specific (whether an NPC even appears, what it's called,
        which quests finish) comes entirely from `item_properties`
        (authored per-campaign in campaign.yaml, same as weapon/armor
        stats); this engine has no business knowing what a "wraith" is or
        which quests any given campaign has. A campaign that doesn't set
        `cured_form_name`/`completes_quests` on the item just gets the
        combat resolution (target removed, no attack) with no further
        side effect -- both are opt-in, not required.
        """
        props = item_properties or {}
        cured_form_name = props.get("cured_form_name")
        completes_quests = props.get("completes_quests") or []

        async with get_db() as db:
            if item_id:
                await ItemRepository(db).consume(item_id)

            if cured_form_name:
                from app.models.character import NPCCreate
                char = await CharacterRepository(db).get(character_id)
                location = char.current_location if char else ""
                await NPCRepository(db).create(NPCCreate(
                    campaign_id=state.campaign_id,
                    name=cured_form_name,
                    race="Human",
                    hp=10, max_hp=10, armor_class=10,
                    challenge_rating="0",
                    location=location,
                    history=props.get("cured_form_description", ""),
                ))

            if completes_quests:
                quest_repo = QuestRepository(db)
                quests = await quest_repo.list_for_campaign(state.campaign_id, discovered_only=False)
                for q in quests:
                    if q.name in completes_quests and q.status not in ("completed", "failed"):
                        await quest_repo.complete(q.id)

    async def _respawn_defeated_players(
        self, state: EncounterState
    ) -> tuple[list[str], str | None, list[dict]]:
        """When the party loses (combat just ended with living enemies still
        remaining), handle every defeated (0 HP) player instead of leaving
        them at 0 HP indefinitely -- confirmed real, reported bug: nothing
        previously stopped a defeated character from continuing to move,
        search, and talk indefinitely with zero acknowledgment of being
        incapacitated (only *starting a new fight* was blocked, by the
        unrelated guard in start()/start_from_bestiary()). No death-save
        mechanic exists in this engine (PHASES.md Phase 28) -- "defeated"
        always means this, immediately, not a slow bleed-out to actually die.

        Two real wake-up locations can exist (app/world/chapters.py's
        get_respawn_candidates): the current chapter's own starting
        location, and the campaign's absolute starting location (e.g. to go
        buy ammunition -- user's explicit ask). When both exist and differ,
        this does NOT pick one: it stages a `respawn_choice_pending_
        {character_id}` world_state entry and returns the character in
        `pending` instead of respawning them, leaving them at 0 HP/
        unconscious until app/api/characters.py's respawn-choice endpoint
        resolves it. app/agents/narrator.py's process_action and
        app/api/world.py's /move both refuse further action for a character
        with a pending choice, so this can't reopen the same "wanders
        around defeated forever" bug this method exists to prevent -- it
        just moves the healing/relocating a few clicks later than before,
        gated on the player's own pick instead of skipped past.

        When only one real destination exists (no chapters configured, the
        story hasn't advanced past chapter 0, or both candidates happen to
        be the same location), there's no real choice to offer -- respawn
        immediately, exactly as before.

        Deliberately scoped to only this one character's row -- a shared
        campaign can have other players elsewhere mid-story, so this must
        never touch campaign-wide world state, unlike restart_campaign
        (which the user explicitly asked NOT to trigger here for exactly
        that reason).

        Returns (immediately_respawned_names, their_location_display_name,
        pending_choice_dicts).
        """
        defeated = [c for c in state.combatants
                    if c.combatant_type == "player" and c.hp <= 0]
        if not defeated:
            return [], None, []

        from app.db.repositories.world import WorldStateRepository
        from app.world.chapters import get_respawn_candidates
        import json

        respawned_names: list[str] = []
        location_name: str | None = None
        pending: list[dict] = []

        async with get_db() as db:
            fallen = await CharacterRepository(db).get(defeated[0].db_id)
            candidates = await get_respawn_candidates(
                db, state.campaign_id, fell_at=getattr(fallen, "current_location", None))
            chapter_id = candidates["chapter_location_id"]
            chapter_name = candidates["chapter_location_name"]
            campaign_id_loc = candidates["campaign_location_id"]
            campaign_name = candidates["campaign_location_name"]
            char_repo = CharacterRepository(db)
            ws_repo = WorldStateRepository(db)

            offers_real_choice = (
                chapter_id and campaign_id_loc and chapter_id != campaign_id_loc
            )
            fallback_location = chapter_id or campaign_id_loc
            fallback_name = chapter_name if chapter_id else campaign_name

            if not offers_real_choice and not fallback_location:
                logger.warning(
                    "No starting_location recorded for campaign %d -- cannot respawn %s",
                    state.campaign_id, [c.name for c in defeated],
                )
                return [], None, []

            for c in defeated:
                if offers_real_choice:
                    await ws_repo.set(
                        state.campaign_id, f"respawn_choice_pending_{c.db_id}",
                        json.dumps({
                            "chapter_location_id": chapter_id,
                            "chapter_location_name": chapter_name,
                            "campaign_location_id": campaign_id_loc,
                            "campaign_location_name": campaign_name,
                        }),
                    )
                    pending.append({
                        "character_id": c.db_id,
                        "character_name": c.name,
                        "chapter_location_name": chapter_name,
                        "campaign_location_name": campaign_name,
                    })
                else:
                    await char_repo.respawn(c.db_id, fallback_location)
                    c.hp = c.max_hp
                    c.conditions = []
                    c.is_conscious = True
                    respawned_names.append(c.name)
                    location_name = fallback_name

        return respawned_names, location_name, pending

    async def _fire_death_reactions(
        self, state: EncounterState, results: list[TurnResult]
    ) -> None:
        """Fire npc_death reactions for every NPC that died this resolution,
        and unconditionally record a lore memory for named NPCs (real npcs
        table rows, db_id != 0) so future mentions of them anywhere in the
        campaign are grounded in the fact that they're dead -- this doesn't
        depend on the campaign author having authored an npc_death reaction.
        Since Phase 5, bestiary-sourced monsters also get a real npcs row
        the moment combat starts, so this now covers them too, not just
        campaign-authored NPCs.

        Also fires npc_captured for every NPC knocked unconscious via a
        nonlethal attack this resolution (target_unconscious, not
        target_died -- see _resolve_attack's "attack_nonlethal" branch) --
        the campaign-agnostic counterpart, for the reactions a "subdued,
        not killed" story branch needs (e.g. relocating a captured NPC to
        wherever they're interrogated next -- see
        apply_delayed_arrivals/arrives_after's own docstring for the
        symmetric "arrives after" mechanism this pairs with). Deliberately
        NOT recording a death memory, dropping loot, or failing dependent
        quests for a capture -- none of those are true when the NPC is
        still alive.
        """
        named_combatants = {
            c.name: c for c in state.combatants
            if c.combatant_type == "npc" and c.db_id
        }
        for r in results:
            if r.target_name not in named_combatants:
                continue
            combatant = named_combatants[r.target_name]

            if r.target_unconscious and not r.target_died:
                try:
                    from app.world.reactions import ReactionEngine, make_trigger
                    await ReactionEngine().fire(
                        state.campaign_id, make_trigger("npc_captured", r.target_name)
                    )
                except Exception as exc:
                    logger.warning("npc_captured reaction error: %s", exc)
                continue

            if not r.target_died:
                continue

            try:
                from app.world.reactions import ReactionEngine, make_trigger
                await ReactionEngine().fire(
                    state.campaign_id, make_trigger("npc_death", r.target_name)
                )
            except Exception as exc:
                logger.warning("npc_death reaction error: %s", exc)

            try:
                await self._record_death_memory(state.campaign_id, combatant)
            except Exception as exc:
                logger.warning("Death memory record error: %s", exc)

            # everyone else in the room saw the player's character kill them
            try:
                await self._record_kill_witnesses(state, r, combatant)
            except Exception as exc:
                logger.warning("Kill witness record error: %s", exc)

            try:
                await self._drop_items_on_death(state.campaign_id, combatant)
            except Exception as exc:
                logger.warning("Item-drop-on-death error: %s", exc)

            try:
                await self._fail_dependent_quests(state.campaign_id, combatant, r)
            except Exception as exc:
                logger.warning("Dependent-quest-failure error: %s", exc)

    async def _fail_dependent_quests(
        self, campaign_id: int, combatant: Any, turn_result: TurnResult
    ) -> None:
        """A quest whose only giver just died can never be turned in --
        left alone it would just sit at status='active' forever with no
        signal to anyone that it's actually dead. Fail it outright
        (absolute: a real, queryable DB state, not a silent hang) and, if
        the player already knew about the quest, record why in
        world_consequences and push a line into this turn's
        quest_consequences so it reaches both the combat narrator's hints
        (obvious in the moment) and the raw API response (obvious even if
        the LLM narration doesn't mention it). A quest the player never
        discovered fails just as silently as it would have stayed hidden
        forever -- no spoiler for content they never found."""
        from app.db.repositories.character import QuestRepository

        async with get_db() as db:
            quest_repo = QuestRepository(db)
            async with db.execute(
                "SELECT id, name, discovered FROM quests "
                "WHERE campaign_id = ? AND giver_npc_id = ? AND status = 'active'",
                (campaign_id, combatant.db_id),
            ) as cur:
                quests = await cur.fetchall()

            for q in quests:
                reason = f"{combatant.name}, the only one who could give or receive this quest, is dead."
                await quest_repo.fail(q["id"], reason=reason)
                if q["discovered"]:
                    turn_result.quest_consequences.append(
                        f'QUEST FAILED: "{q["name"]}" -- {reason} '
                        f"State this plainly; it can never be completed now."
                    )

    async def _drop_items_on_death(self, campaign_id: int, combatant: Any) -> None:
        """Everything the dead NPC/monster owned becomes findable -- dropped
        to the ground at their location (owner_type='location'), not
        deleted and not auto-given to the killer. A coin purse always
        drops too, its value scaled by the kill's max HP rather than
        whatever currency the bestiary/campaign happened to author (see
        loot_cp_for_hp's docstring) -- so it's never empty, and a tougher
        enemy is always worth more."""
        from app.db.repositories.character import ItemRepository, NPCRepository
        from app.models.character import ItemCreate
        from app.core.rules import loot_cp_for_hp

        async with get_db() as db:
            npc_repo = NPCRepository(db)
            item_repo = ItemRepository(db)
            npc = await npc_repo.get(combatant.db_id)
            if not npc:
                return
            location_row_id = await item_repo.resolve_location_row_id(campaign_id, npc.location)
            if location_row_id is None:
                return

            owned_items = await item_repo.list_for_owner("npc", npc.id)
            for item in owned_items:
                await item_repo.transfer(item.id, "location", location_row_id)

            total_cp = loot_cp_for_hp(combatant.max_hp)
            await item_repo.create(ItemCreate(
                campaign_id=campaign_id,
                name=f"{npc.name}'s Coin Purse",
                description="A small pouch of coins.",
                item_type="currency",
                value_cp=total_cp,
                owner_type="location",
                owner_id=location_row_id,
            ))
            await npc_repo.set_currency(
                npc.id, {"cp": 0, "sp": 0, "ep": 0, "gp": 0, "pp": 0}
            )

    async def _record_kill_witnesses(self, state: EncounterState, result: TurnResult, victim: Any) -> None:
        """When a player's character kills a named NPC in combat, every other living NPC in that room
        remembers it (app/world/witness.py) and reacts in character from then on."""
        if result.actor_type != "player":
            return
        killer = next((c for c in state.combatants if c.combatant_type == "player" and c.name == result.actor_name), None)
        if not killer or not killer.db_id:
            return
        from app.world.witness import record_witnessed_event, story_fight_enemies
        forced = await story_fight_enemies(state.campaign_id, killer.db_id)
        if victim.name.lower() in {f.lower() for f in forced}:
            return                # the story forced this fight: bystanders do not hold the kill against the player
        async with get_db() as db:
            async with db.execute("SELECT current_location FROM player_characters WHERE id = ?", (killer.db_id,)) as cur:
                row = await cur.fetchone()
            if not row:
                return
            async with db.execute(
                "SELECT name FROM npcs WHERE campaign_id = ? AND location = ? AND is_alive = 1 AND id != ?",
                (state.campaign_id, row["current_location"], victim.db_id),
            ) as cur:
                witnesses = [r["name"] for r in await cur.fetchall()]
        enemies = {c.name for c in state.combatants if c.combatant_type == "npc"}
        witnesses = [w for w in witnesses if w not in enemies]
        await record_witnessed_event(
            state.campaign_id, killer.db_id, state.session_id, killer.name, "kill",
            [victim.name], witnesses, f"killed {victim.name} in combat")

    async def _record_death_memory(self, campaign_id: int, combatant: Any) -> None:
        content = f"{combatant.name} is dead — killed in combat."
        vector_id = f"c{campaign_id}_npc_death_{combatant.db_id}"
        async with get_db() as db:
            await db.execute(
                """INSERT OR IGNORE INTO memories
                   (campaign_id, memory_type, content, importance, vector_id)
                   VALUES (?, 'lore', ?, 8, ?)""",
                (campaign_id, content, vector_id),
            )
            await db.commit()

    # ------------------------------------------------------------------
    # End encounter manually
    # ------------------------------------------------------------------

    async def end_encounter(
        self, encounter_id: int, character_id: int
    ) -> dict[str, Any]:
        async with get_db() as db:
            state = await CombatRepository(db).get(encounter_id)
            if not state:
                raise ValueError("Encounter not found")
            state.is_active = False
            await CombatRepository(db).save(state)

        await self._clear_player_buffs(state)
        return {"encounter_id": encounter_id, "message": "Encounter ended"}

    async def resolve_flee(
        self, session_id: int, character_id: int
    ) -> dict[str, Any] | None:
        """Resolve an attempt to leave an active encounter without defeating
        the enemies. Every conscious, living enemy gets one free attack
        against the fleeing character -- leaving a fight without disengaging
        is what actually happens in 5e, and it gives NPCs a real (if
        one-time) consequence for the party walking away instead of no
        pursuit at all and no cost either.

        If the character survives, the encounter ends immediately (no XP --
        the enemies weren't defeated, just evaded) and the caller is free to
        apply the character's move. If the attacks drop them to 0 HP, they
        can't get away; the encounter stays active and the caller should not
        apply the move.

        Returns None if there's no active encounter for this session, or the
        given character isn't a living participant in it (nothing to
        resolve -- the caller's normal movement logic should just proceed).
        """
        async with get_db() as db:
            state = await CombatRepository(db).get_active(session_id)
        if not state or not state.is_active:
            return None
        await self._sync_players(state)

        fleeing = next(
            (c for c in state.combatants
             if c.combatant_type == "player" and c.db_id == character_id),
            None,
        )
        if not fleeing or not fleeing.is_conscious:
            return None

        attacks: list[dict[str, Any]] = []
        for enemy in state.combatants:
            if enemy.combatant_type != "npc" or not enemy.is_alive or not enemy.is_conscious:
                continue
            atk = make_attack(
                attack_mod=enemy.attack_bonus,
                target_ac=fleeing.effective_ac,
                damage_dice=enemy.damage_dice,
            )
            hit: dict[str, Any] = {"attacker": enemy.name, "hit": atk.hit,
                                    "critical": atk.critical, "damage": 0}
            if atk.hit:
                result = apply_damage(fleeing.hp, fleeing.max_hp, atk.damage_total, fleeing.temp_hp)
                fleeing.hp = result["hp"]
                fleeing.temp_hp = result["temp_hp"]
                hit["damage"] = atk.damage_total
            attacks.append(hit)
            if fleeing.hp <= 0:
                break  # down -- no point piling on further opportunity attacks

        unconscious = fleeing.hp <= 0
        if unconscious:
            fleeing.is_conscious = False
            if "unconscious" not in fleeing.conditions:
                fleeing.conditions.append("unconscious")

        await self._persist_hp_changes(state)

        fled = not unconscious
        stays, after = None, []
        if fled:
            stays = await self._withdraw(state, fleeing)
            if stays is None:
                await self._revive_left_behind(state)
                state.is_active = False
                await self._save_state(state)
                await self._clear_player_buffs(state)
            else:
                results: list[TurnResult] = []
                await self._auto_resolve_npc_turns(state, results, stays)
                after = [f"{r.actor_name} swings at {r.target_name} and {'hits' if r.hit else 'misses'}."
                         for r in results if r.action_type == "attack" and r.target_name]
                await self._save_state(state)

        return {
            "fled": fled,
            "fight_continues": stays is not None,
            "after": after,
            "attacks": attacks,
            "hp_after": fleeing.hp,
            "max_hp": fleeing.max_hp,
            "unconscious": unconscious,
            "encounter_id": state.encounter_id,
        }

    # ------------------------------------------------------------------
    # Internal — action resolution
    # ------------------------------------------------------------------

    def _execute_action(
        self,
        state: EncounterState,
        actor: Combatant,
        action_type: str,
        target_id: str | None = None,
        weapon_dice: str | None = None,
        item_name: str | None = None,
        item_properties: dict[str, Any] | None = None,
    ) -> list[TurnResult]:
        """Always returns a list -- a combatant with attacks_per_turn > 1
        (5e's Extra Attack, app.core.rules.attacks_per_turn) resolves that
        many attack rolls for a single "attack" action, each a separate
        TurnResult so hints/narration describe every swing. Stops early if
        the target goes down mid-sequence rather than "attacking" a corpse
        for the remaining swings.

        "attack_nonlethal" is the SRD's own rule (PHB, "Knocking a
        Creature Out"): a melee attacker who reduces a creature to 0 HP
        can choose to knock it out instead of killing it, no save
        involved. Added so a campaign's authored merciful_or_partial_win
        encounter outcome (confirmed real: corvins_outburst's own "If
        Corvin is subdued but not killed, he is arrested and
        imprisoned...") has a way to actually happen -- before this,
        _resolve_attack always killed an npc target outright at 0 HP,
        with no in-game path to that authored branch at all.

        "attack_dual" is opt-in two-weapon fighting (user ask: Alden,
        with his Silver Sword AND Steel Sword both equipped, "needs to be
        able to do two attacks"). Resolves the normal attack(s) exactly
        like "attack", then -- only if the fight is still going and a
        real off-hand weapon is equipped (Combatant.off_hand_weapon_name,
        see app.core.items.off_hand_equipped_weapon) -- one extra swing
        with that second weapon. Silently no-ops the extra swing (falls
        back to the plain "attack" behaviour) for anyone with no eligible
        second weapon equipped, so sending this action_type is always
        safe rather than needing the client to know in advance who
        qualifies."""
        if action_type in ("attack", "attack_nonlethal", "attack_dual"):
            nonlethal = action_type == "attack_nonlethal"
            dual = action_type == "attack_dual"
            results: list[TurnResult] = []
            for _ in range(max(1, actor.attacks_per_turn)):
                result = self._resolve_attack(state, actor, target_id, weapon_dice, nonlethal=nonlethal)
                results.append(result)
                if result.target_died or result.target_unconscious or result.target_name == "(no target)":
                    break
            last = results[-1]
            if dual and actor.off_hand_weapon_name and not (
                last.target_died or last.target_unconscious or last.target_name == "(no target)"
            ):
                results.append(self._resolve_attack(state, actor, target_id, None, off_hand=True))
            return results
        if action_type == "use_item":
            return [self._resolve_use_item(state, actor, target_id, item_name, item_properties)]
        # Non-attack actions — just return a descriptive result
        return [TurnResult(
            actor_name=actor.name,
            actor_type=actor.combatant_type,
            action_type=action_type,
            target_name=None,
            hit=None,
            critical=False,
            fumble=False,
            attack_roll=None,
            attack_vs_ac=None,
            damage=0,
            target_hp_before=0,
            target_hp_after=0,
            target_died=False,
            target_unconscious=False,
        )]

    def _resolve_attack(
        self,
        state: EncounterState,
        actor: Combatant,
        target_id: str | None,
        weapon_dice: str | None,
        nonlethal: bool = False,
        off_hand: bool = False,
    ) -> TurnResult:
        # Pick target
        if actor.combatant_type == "npc":
            side = [c for c in state.living_players if c.is_conscious]
        else:
            side = [c for c in state.living_enemies if c.is_conscious]
        target = state._get(target_id) if target_id else None
        # A supplied target that is already down (0 HP / knocked out but
        # still is_alive after a nonlethal takedown) is NOT a valid attack
        # -- fall back to the lowest-HP combatant still standing. Without
        # this, a client that keeps sending the first initiative slot
        # (often a downed enemy) burns every turn hitting a body while the
        # real threats grind the player down: an unbreakable combat loop
        # (confirmed live: the plane-takedown fight ran 39 rounds, three
        # escorts untouched at full HP the whole time).
        if target is None or not target.is_alive or not target.is_conscious:
            target = min(side, key=lambda c: c.hp) if side else None

        if not target or not target.is_alive:
            return TurnResult(
                actor_name=actor.name, actor_type=actor.combatant_type,
                action_type="attack", target_name="(no target)",
                hit=False, critical=False, fumble=False,
                attack_roll=None, attack_vs_ac=None, damage=0,
                target_hp_before=0, target_hp_after=0,
                target_died=False, target_unconscious=False,
            )

        # SRD "Knocking a Creature Out" is a MELEE option only. A Subdue
        # (nonlethal) attack from a gun/bow wielder is resolved as a pulled
        # melee strike -- fist or the butt of the weapon -- so NO round is
        # spent and the ammo checks below are skipped entirely.
        subdue_strike = nonlethal and (actor.weapon_ranged or bool(actor.ammo_type))

        if off_hand:
            # The extra swing of an opt-in "attack_dual" (two-weapon-
            # fighting) action -- always the character's own off-hand
            # weapon (app.core.items.off_hand_equipped_weapon), always
            # melee, never ammo-gated. _execute_action only ever reaches
            # here when Combatant.off_hand_weapon_name is already set, so
            # the "1d1" fallback below is belt-and-suspenders, not a real
            # path.
            attack_mod = (
                actor.off_hand_attack_bonus
                if actor.off_hand_attack_bonus is not None
                else actor.attack_bonus
            )
            damage_dice = weapon_dice or actor.off_hand_damage_dice or "1d1"
        elif subdue_strike:
            attack_mod = (
                actor.nonlethal_attack_bonus
                if actor.nonlethal_attack_bonus is not None
                else actor.attack_bonus
            )
            # nonlethal deals NORMAL weapon damage (5e just knocks out at 0
            # HP instead of killing). Prefer the pre-computed melee/bludgeon
            # dice; fall back to the primary weapon's own dice -- NOT "1d1"
            # -- for a combatant serialised before nonlethal_damage_dice
            # existed, so an in-progress fight still hits for real.
            damage_dice = weapon_dice or actor.nonlethal_damage_dice or actor.damage_dice or "1d1"
        else:
            # Ammunition (PHASES.md Phase 32): actor.ammo_type is only ever
            # set (Combatant.from_player) when the equipped weapon needs a
            # separate ammunition item. No real ammo owned -> the attack
            # cannot happen at all, full stop.
            if actor.ammo_type and actor.ammo_count <= 0:
                return TurnResult(
                    actor_name=actor.name, actor_type=actor.combatant_type,
                    action_type="attack", target_name="(out of ammo)",
                    hit=False, critical=False, fumble=False,
                    attack_roll=None, attack_vs_ac=None, damage=0,
                    target_hp_before=target.hp, target_hp_after=target.hp,
                    target_died=False, target_unconscious=False,
                )
            if actor.ammo_type:
                actor.ammo_count -= 1
            attack_mod = actor.attack_bonus
            damage_dice = weapon_dice or actor.damage_dice

        helped = "helped" in actor.conditions
        if helped:
            actor.conditions = [c for c in actor.conditions if c != "helped"]
        atk = make_attack(
            attack_mod=attack_mod,
            target_ac=target.effective_ac,
            damage_dice=damage_dice,
            advantage=helped,
            disadvantage="dodging" in target.conditions,
        )

        hp_before = target.hp
        hp_after = target.hp
        died = False
        unconscious = False
        damage_total = 0

        if atk.hit:
            # Active damage-resistance buff (PHASES.md Phase 31), e.g. a
            # Potion of Resistance -- simplified flat reduction, not
            # SRD-accurate per-damage-type resistance.
            damage_total = atk.damage_total
            if target.damage_resistance_pct:
                damage_total = max(0, damage_total - (damage_total * target.damage_resistance_pct) // 100)
            # Arch's "god mode" (app/combat/encounter.py's Combatant.invulnerable) --
            # a full negation, checked after resistance so an invulnerable
            # target's damage always lands at exactly 0 regardless of any
            # other buff/debuff math above.
            if target.invulnerable:
                damage_total = 0
            hp_result = apply_damage(target.hp, target.max_hp, damage_total, target.temp_hp)
            target.hp = hp_result["hp"]
            target.temp_hp = hp_result["temp_hp"]
            hp_after = target.hp
            if target.hp <= 0:
                if target.combatant_type == "npc" and not nonlethal:
                    target.is_alive = False
                    target.is_conscious = False
                    died = True
                else:
                    # Both the always-nonlethal player case and a
                    # deliberately nonlethal attack on an npc land here:
                    # is_alive stays True (captured/knocked out, not
                    # killed) -- see PHB "Knocking a Creature Out" and
                    # _execute_action's own docstring for why this exists.
                    target.is_conscious = False
                    unconscious = True
                target.conditions = [c for c in target.conditions if c != "unconscious"]
                if unconscious:
                    target.conditions.append("unconscious")

        # Raw dice detail for the optional "dice log" pane. dmg_roll is a
        # RollResult on a hit (its dice_groups already hold the crit-doubled
        # dice), None on a miss.
        dmg_roll = atk.damage_roll if atk.hit else None
        dice_faces = [face for group in (dmg_roll.dice_groups if dmg_roll else []) for face in group]
        rolled_total = (dmg_roll.natural + dmg_roll.modifier) if dmg_roll else None

        return TurnResult(
            actor_name=actor.name,
            actor_type=actor.combatant_type,
            action_type="attack",
            target_name=target.name,
            hit=atk.hit,
            critical=atk.critical,
            fumble=atk.fumble,
            attack_roll=atk.attack_roll,
            attack_vs_ac=target.effective_ac,
            damage=damage_total,
            target_hp_before=hp_before,
            target_hp_after=hp_after,
            target_died=died,
            target_unconscious=unconscious,
            weapon_name=(
                actor.off_hand_weapon_name if off_hand
                else actor.nonlethal_weapon_name if subdue_strike
                else actor.weapon_name
            ),
            damage_type=(
                actor.off_hand_damage_type if off_hand
                else "bludgeoning" if subdue_strike
                else actor.damage_type
            ),
            weapon_ranged=(False if (subdue_strike or off_hand) else actor.weapon_ranged),
            nonlethal_attack=nonlethal,
            off_hand_attack=off_hand,
            attack_d20=atk.d20,
            attack_mod=atk.attack_modifier,
            damage_dice_notation=damage_dice,
            damage_dice_rolls=dice_faces,
            damage_flat_bonus=(dmg_roll.modifier if dmg_roll else 0),
            damage_before_reduction=(
                rolled_total if rolled_total is not None and rolled_total != damage_total else None
            ),
        )

    def _resolve_use_item(
        self,
        state: EncounterState,
        actor: Combatant,
        target_id: str | None,
        item_name: str | None,
        item_properties: dict[str, Any] | None,
    ) -> TurnResult:
        """A curse-breaking item used against a target (PHASES.md Phase 40
        -- user's idea: let a campaign-authored "reverse the curse" item
        actually work as an in-combat action instead of only existing as
        unplayable quest text). Fully generic and campaign-agnostic: which
        item does this, what it targets, and what the target becomes are
        all read from the item's own `properties` (authored per-campaign
        in campaign.yaml, the same place weapon/armor stats already live)
        -- this engine has no business knowing what a "wraith" or any
        other campaign's specific cursed creature is.

        Only actually does anything when the item's own properties declare
        `cures_creature_name_contains` and the target's name contains that
        substring (case-insensitive) -- matched by name rather than a
        stored bestiary ref, since none exists on Combatant, and repeated
        same-type encounters can carry a disambiguating suffix (e.g.
        Phase 39's "(2)"/"(3)" collision fix) or a campaign's own reskin
        name. Using it on anything else (wrong target, no target) just
        fizzles -- deliberately not a free attack substitute.
        """
        target = state._get(target_id) if target_id else None
        props = item_properties or {}
        cures_substring = props.get("cures_creature_name_contains")

        if (
            not target or not target.is_alive or not cures_substring
            or cures_substring.lower() not in target.name.lower()
        ):
            return TurnResult(
                actor_name=actor.name, actor_type=actor.combatant_type,
                action_type="use_item", target_name=target.name if target else None,
                hit=None, critical=False, fumble=False,
                attack_roll=None, attack_vs_ac=None, damage=0,
                target_hp_before=target.hp if target else 0,
                target_hp_after=target.hp if target else 0,
                target_died=False, target_unconscious=False,
                cure_item_name=item_name,
            )

        # Cured, not killed: is_alive=False is what actually stops the
        # target taking further turns and lets living_enemies/is_over
        # correctly recognise the fight is won (both check Combatant.
        # is_alive, not any TurnResult field) -- but target_died stays
        # False so CombatManager._fire_death_reactions' death pipeline
        # (loot drop, a death memory, dependent-quest failure) never runs;
        # the real consequences (spawn whatever NPC the item's properties
        # say the target becomes, complete whichever quests it names) are
        # handled separately by resolve_player_action, right after this
        # returns, entirely from the item's own data.
        hp_before = target.hp
        target.is_alive = False
        target.is_conscious = False
        target.hp = 0

        return TurnResult(
            actor_name=actor.name,
            actor_type=actor.combatant_type,
            action_type="use_item",
            target_name=target.name,
            hit=True,
            critical=False,
            fumble=False,
            attack_roll=None,
            attack_vs_ac=None,
            damage=0,
            target_hp_before=hp_before,
            target_hp_after=0,
            target_died=False,
            target_unconscious=False,
            cured_target_name=target.name,
            cure_item_name=item_name,
            cured_form_name=props.get("cured_form_name"),
        )

    # ------------------------------------------------------------------
    # Internal — persistence helpers
    # ------------------------------------------------------------------

    async def _save_state(self, state: EncounterState) -> None:
        async with get_db() as db:
            await CombatRepository(db).save(state)

    async def _clear_player_buffs(self, state: EncounterState) -> None:
        """Combat buffs (PHASES.md Phase 31 -- e.g. a Potion of Heroism)
        last "until the end of the encounter" -- called at every place
        this manager marks an encounter inactive (natural end, an NPC's
        turn ending it, manual End Combat, and a successful flee)."""
        async with get_db() as db:
            char_repo = CharacterRepository(db)
            for c in state.combatants:
                if c.combatant_type == "player":
                    await char_repo.clear_active_effects(c.db_id)

    async def _persist_hp_changes(self, state: EncounterState) -> None:
        """Write combatant HP (and, for players, depleted ammunition --
        PHASES.md Phase 32) changes back to their source tables."""
        async with get_db() as db:
            for c in state.combatants:
                if c.combatant_type == "player":
                    await db.execute(
                        "UPDATE player_characters SET hp = ?, temp_hp = ? WHERE id = ?",
                        (c.hp, c.temp_hp, c.db_id),
                    )
                    ammo_stacks = list(getattr(c, "ammo_stacks", None) or [])
                    if ammo_stacks:
                        # Spend the post-combat remainder back across every
                        # real stack in order; empty ones are deleted, not
                        # left at 0 (ItemRepository.consume's convention).
                        remaining = max(0, c.ammo_count)
                        for stack in ammo_stacks:
                            stack_id, stack_qty = stack[0], stack[1]
                            keep = min(stack_qty, remaining)
                            remaining -= keep
                            if keep > 0:
                                await db.execute(
                                    "UPDATE items SET quantity = ? WHERE id = ?",
                                    (keep, stack_id),
                                )
                            else:
                                await db.execute(
                                    "DELETE FROM items WHERE id = ?", (stack_id,)
                                )
                    elif c.ammo_item_id is not None:
                        # Legacy path: encounter saved before ammo_stacks.
                        if c.ammo_count > 0:
                            await db.execute(
                                "UPDATE items SET quantity = ? WHERE id = ?",
                                (c.ammo_count, c.ammo_item_id),
                            )
                        else:
                            await db.execute(
                                "DELETE FROM items WHERE id = ?", (c.ammo_item_id,)
                            )
                else:
                    await db.execute(
                        "UPDATE npcs SET hp = ?, is_alive = ? WHERE id = ?",
                        (c.hp, int(c.is_alive), c.db_id),
                    )
            await db.commit()
        await self._save_state(state)

    async def _award_xp(
        self, state: EncounterState, character_id: int
    ) -> dict[str, Any]:
        """Split defeated-enemy XP evenly among all participating players.

        The returned dict describes the requesting character's share
        (xp_gained, new_xp, level_up); other party members are updated too.

        "Defeated" means no longer able to fight -- killed OR knocked
        unconscious via a nonlethal attack (which stays is_alive=True,
        see _resolve_attack) -- not just killed. 5e awards full XP for a
        nonlethal takedown the same as a kill; before this, subduing every
        enemy in a fight silently granted zero XP.
        """
        total_xp = sum(
            cr_xp(c.cr)
            for c in state.combatants
            if c.combatant_type == "npc" and not c.is_conscious
        )
        if total_xp <= 0:
            return {"xp_gained": 0, "new_xp": 0, "level_up": False}

        player_ids = [c.db_id for c in state.combatants if c.combatant_type == "player"]
        share = max(1, total_xp // max(1, len(player_ids)))

        result = {"xp_gained": share, "new_xp": share, "level_up": False}
        async with get_db() as db:
            char_repo = CharacterRepository(db)
            for pid in player_ids:
                char = await char_repo.get(pid)
                if not char:
                    continue
                old_level = char.level
                new_xp = char.xp + share
                await char_repo.update_xp(pid, new_xp)
                level_up = level_for_xp(new_xp) > old_level
                if pid == character_id:
                    result = {"xp_gained": share, "new_xp": new_xp, "level_up": level_up}

        logger.info(
            "Awarded %d XP each to %d character(s) (%d total)",
            share, len(player_ids), total_xp,
        )
        return result
