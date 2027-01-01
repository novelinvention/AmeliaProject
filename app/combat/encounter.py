"""Combat encounter data classes — pure Python, no DB or LLM references."""

from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from typing import Any


# ---------------------------------------------------------------------------
# XP by Challenge Rating (SRD 5e)
# ---------------------------------------------------------------------------
_CR_XP: dict[str, int] = {
    "0": 10, "1/8": 25, "1/4": 50, "1/2": 100,
    "1": 200, "2": 450, "3": 700, "4": 1100,
    "5": 1800, "6": 2300, "7": 2900, "8": 3900,
    "9": 5000, "10": 5900, "11": 7200, "12": 8400,
    "13": 10000, "14": 11500, "15": 13000, "16": 15000,
    "17": 18000, "18": 20000, "19": 22000, "20": 25000,
}

# Attack bonus / damage by CR (DMG guidelines, simplified)
_CR_STATS: dict[str, dict[str, Any]] = {
    "0":   {"attack_bonus": 2,  "damage_dice": "1d4",    "save_dc": 10},
    "1/8": {"attack_bonus": 3,  "damage_dice": "1d6",    "save_dc": 11},
    "1/4": {"attack_bonus": 4,  "damage_dice": "1d6+2",  "save_dc": 11},
    "1/2": {"attack_bonus": 4,  "damage_dice": "1d8+2",  "save_dc": 12},
    "1":   {"attack_bonus": 5,  "damage_dice": "1d8+3",  "save_dc": 13},
    "2":   {"attack_bonus": 5,  "damage_dice": "1d8+4",  "save_dc": 13},
    "3":   {"attack_bonus": 6,  "damage_dice": "1d10+4", "save_dc": 14},
    "4":   {"attack_bonus": 6,  "damage_dice": "1d10+5", "save_dc": 14},
    "5":   {"attack_bonus": 7,  "damage_dice": "2d6+5",  "save_dc": 15},
    "6":   {"attack_bonus": 8,  "damage_dice": "2d8+5",  "save_dc": 15},
    "7":   {"attack_bonus": 8,  "damage_dice": "2d8+6",  "save_dc": 15},
    "8":   {"attack_bonus": 8,  "damage_dice": "2d8+6",  "save_dc": 16},
    "9":   {"attack_bonus": 9,  "damage_dice": "3d8+6",  "save_dc": 16},
    "10":  {"attack_bonus": 9,  "damage_dice": "3d8+6",  "save_dc": 16},
}


def cr_xp(cr: str) -> int:
    """XP value for a given CR string."""
    return _CR_XP.get(cr.strip(), 0)


def cr_stats(cr: str) -> dict[str, Any]:
    """Combat stats for a given CR."""
    # For CR > 10, scale up linearly from CR 10 baseline
    if cr.strip() in _CR_STATS:
        return _CR_STATS[cr.strip()]
    try:
        cr_int = int(cr)
        bonus = min(9 + (cr_int - 10) // 2, 14)
        dice_sides = min(6 + (cr_int - 10) * 2, 20)
        mod = min(6 + cr_int - 10, 15)
        return {
            "attack_bonus": bonus,
            "damage_dice": f"2d{dice_sides}+{mod}",
            "save_dc": min(16 + (cr_int - 10) // 3, 22),
        }
    except (ValueError, TypeError):
        return _CR_STATS["1"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Combatant:
    combatant_id: str           # "player_1" or "npc_5"
    combatant_type: str         # "player" or "npc"
    db_id: int
    name: str
    hp: int
    max_hp: int
    temp_hp: int
    ac: int
    initiative: int
    dex_score: int
    str_score: int
    attack_bonus: int
    damage_dice: str
    conditions: list[str] = field(default_factory=list)
    is_alive: bool = True
    is_conscious: bool = True
    cr: str = "0"
    # Transient instantiation-time loot template for bestiary monsters that
    # don't have a real npcs-table row yet -- consumed once (materialized
    # into real `items` rows + npcs.currency) by CombatManager.
    # start_from_bestiary right after it creates that row, then cleared.
    # Always empty for players and already-persistent named NPCs.
    pending_loot: list[dict[str, Any]] = field(default_factory=list)
    pending_currency: dict[str, int] = field(default_factory=dict)
    # 5e's Extra Attack (Fighter/Barbarian/Paladin/Ranger/Monk at level 5+):
    # how many attack rolls a single "attack" action resolves. Always 1 for
    # NPCs -- a bestiary monster's "Multiattack" trait is flavor text only,
    # not mechanically enforced (see app/world/bestiary.py); only players
    # get this from Combatant.from_player, via app.core.rules.attacks_per_turn.
    attacks_per_turn: int = 1
    # Flat damage reduction from an active buff (e.g. a Potion of
    # Resistance), PHASES.md Phase 31 -- simplified, not SRD-accurate
    # per-damage-type resistance (halves whichever damage type), applied
    # in CombatManager._resolve_attack when this combatant is the target.
    damage_resistance_pct: int = 0
    # Arch's "god mode" (see app/api/arch.py's toggle_god_mode): True if any
    # active_effects entry carries {"invulnerable": true}. Folded in here
    # the same way damage_resistance_pct is, and checked immediately
    # alongside it at the damage-application call site in
    # app/combat/manager.py -- a full damage negation rather than a
    # percentage reduction, but otherwise riding the exact same pipeline.
    invulnerable: bool = False
    # Ammunition (PHASES.md Phase 32): set only when the equipped weapon's
    # resolved properties declare an `ammo_type` (bows/crossbows/slings --
    # app.core.items.WEAPON_CATALOG). ammo_item_id is the specific real
    # `items` row CombatManager._persist_hp_changes writes the depleted
    # count back to; None means either no ammo weapon equipped, or one is
    # equipped but the character owns none of the matching ammunition at
    # all (ammo_count stays 0 either way, which is what actually blocks
    # firing in _resolve_attack).
    ammo_type: str | None = None
    ammo_count: int = 0
    ammo_item_id: int | None = None
    # Every real `items` row backing this combatant's ammunition, as
    # [[item_id, quantity], ...] in the order it should be spent (a split
    # "Pistol Rounds x26" + "x20" stack is both entries, 46 rounds total).
    # ammo_count is their sum; CombatManager._persist_hp_changes writes the
    # post-combat remainder back across them, deleting any that empty. Older
    # saved encounters have [] here and fall back to the single ammo_item_id.
    ammo_stacks: list = field(default_factory=list)
    # Identity of the currently-equipped weapon (app.core.items.
    # effective_weapon_identity), for combat narration to name-check
    # ("using their Pistol") instead of inferring purely from genre
    # context. Only ever set by Combatant.from_player when given real
    # equipped_items -- an NPC/monster (Combatant.from_npc) uses abstract
    # CR-derived stats, not a real equipped weapon item, so there is
    # nothing real to report; stays None there, and narration for an NPC
    # attacker keeps today's exact wording.
    weapon_name: str | None = None
    damage_type: str | None = None
    # Whether the currently-equipped weapon is ranged (app.core.items.
    # effective_weapon_identity) -- carried through to TurnResult so a MISS
    # can be narrated as a shot going wide instead of melee-only language
    # like "a parry" or "a dodge" (see TurnResult.to_narration_hint).
    weapon_ranged: bool = False
    # Melee/unarmed stats a nonlethal ("Subdue") attack uses instead of the
    # primary weapon when that weapon is ranged -- SRD "Knocking a Creature
    # Out" is melee-only, so a gun-wielder pulls the blow with a strike and
    # spends no round. Set only by Combatant.from_player with real gear;
    # nonlethal_weapon_name is None for a bare unarmed strike.
    nonlethal_attack_bonus: int | None = None
    nonlethal_damage_dice: str | None = None
    nonlethal_weapon_name: str | None = None
    # Stats of a second, off-hand weapon (app.core.items.
    # off_hand_equipped_weapon) -- set only when the character has TWO
    # eligible one-handed melee weapons equipped (e.g. Alden's Silver
    # Sword + Steel Sword), so an opt-in "attack_dual" action can resolve
    # one extra attack with it after the normal attack(s). None/None/None
    # for anyone with only one weapon (or a two-handed/ranged primary,
    # which leaves no hand free for a second) -- CombatManager checks
    # off_hand_weapon_name before ever attempting the extra swing.
    off_hand_attack_bonus: int | None = None
    off_hand_damage_dice: str | None = None
    off_hand_weapon_name: str | None = None
    off_hand_damage_type: str | None = None

    @property
    def effective_ac(self) -> int:
        return self.ac

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Combatant":
        return cls(**d)

    @classmethod
    def from_player(
        cls, character: Any, equipped_items: list[Any] | None = None,
        owned_items: list[Any] | None = None,
    ) -> "Combatant":
        """equipped_items are the character's currently-equipped `items` rows
        (Item objects). When given, attack/damage/AC are computed fresh from
        whichever equipped weapon/armor isn't broken (see app/core/items.py
        effective_attack_stats/effective_ac) -- a broken or stolen weapon
        stops contributing, and an unequipped/broken armor no longer
        inflates AC. Omitting it (None) falls back to the old
        unarmed-STR-only / persisted-armor_class behavior, which existing
        callers that don't have items loaded still get.
        owned_items (PHASES.md Phase 32) are ALL of the character's items,
        equipped or not -- used to find a real ammunition stack matching
        the equipped weapon's required ammo_type (bows/crossbows/slings).
        Omitting it means no ammo is ever found, so an ammo weapon will
        correctly report 0 rounds available rather than firing for free."""
        from app.core.dice import ability_modifier
        from app.core.rules import attacks_per_turn as _attacks_per_turn

        ammo_type: str | None = None
        ammo_count = 0
        ammo_item_id: int | None = None
        ammo_stacks: list = []
        weapon_name: str | None = None
        damage_type: str | None = None
        weapon_ranged = False

        nonlethal_atk_mod: int | None = None
        nonlethal_dice: str | None = None
        nonlethal_name: str | None = None

        off_hand_atk_mod: int | None = None
        off_hand_dice: str | None = None
        off_hand_name: str | None = None
        off_hand_damage_type: str | None = None

        if equipped_items is not None:
            from app.core.items import (
                effective_attack_stats, effective_ac, equipped_weapon_ammo_type,
                effective_weapon_identity, melee_equipped_items,
                select_equipped_weapon, off_hand_equipped_weapon,
            )
            # owned_items is passed through so a ranged weapon with no
            # ammunition left is skipped in favour of another equipped
            # weapon (a melee sidearm, or a still-loaded gun) -- the party
            # auto-switches instead of firing an empty weapon for 0 damage.
            atk_mod, damage_dice = effective_attack_stats(
                character.str_score, character.dex_score,
                character.proficiency_bonus, equipped_items, owned_items,
            )
            ac = effective_ac(character.dex_score, equipped_items)
            ammo_type = equipped_weapon_ammo_type(equipped_items, owned_items)
            weapon_name, damage_type, weapon_ranged = effective_weapon_identity(
                equipped_items, owned_items,
            )
            # The melee fallback a Subdue attack uses (SRD: nonlethal is
            # melee-only, so a gun is never fired). Priority:
            #   1. an equipped melee weapon, at its own damage
            #   2. else the ranged weapon used as a bludgeon -- a rifle butt
            #      / pistol-whip hits about as hard as the weapon itself, so
            #      it keeps its damage dice (as bludgeoning), just no round
            #   3. else a bare unarmed strike
            # Nonlethal never means less damage -- 5e deals normal weapon
            # damage and simply knocks out at 0 HP instead of killing.
            _melee_gear = melee_equipped_items(equipped_items)
            _melee_name = effective_weapon_identity(_melee_gear, owned_items)[0]
            if _melee_name:
                nonlethal_atk_mod, nonlethal_dice = effective_attack_stats(
                    character.str_score, character.dex_score,
                    character.proficiency_bonus, _melee_gear, owned_items,
                )
                nonlethal_name = _melee_name
            elif weapon_name and weapon_ranged:
                nonlethal_atk_mod, nonlethal_dice = atk_mod, damage_dice
                nonlethal_name = f"the butt of their {weapon_name}"
            else:
                nonlethal_atk_mod, nonlethal_dice = effective_attack_stats(
                    character.str_score, character.dex_score,
                    character.proficiency_bonus, [], owned_items,
                )
                nonlethal_name = None
            # Opt-in two-weapon fighting (see off_hand_attack_bonus's own
            # field comment): a second one-handed melee weapon, distinct
            # from whichever one select_equipped_weapon already picked as
            # the primary. (None, None) whenever the primary is two-handed/
            # ranged or no eligible second weapon is equipped.
            _primary_item, _ = select_equipped_weapon(equipped_items, owned_items)
            _off_item, _off_props = off_hand_equipped_weapon(equipped_items, _primary_item)
            if _off_item is not None:
                off_hand_atk_mod, off_hand_dice = effective_attack_stats(
                    character.str_score, character.dex_score,
                    character.proficiency_bonus, [_off_item], owned_items,
                )
                off_hand_name = _off_item.name
                off_hand_damage_type = _off_props.get("damage_type") if _off_props else None
            if ammo_type and owned_items:
                for it in owned_items:
                    # item_type == "ammunition" matters, not just the
                    # ammo_type key alone -- the weapon itself also carries
                    # an ammo_type (declaring what it *needs*), which would
                    # otherwise match itself as if it were its own arrow
                    # supply. Confirmed real while writing this feature's
                    # own test. Every matching stack is tracked, not just
                    # the first -- ammo_count is their sum.
                    props = it.properties or {}
                    if (it.item_type == "ammunition" and props.get("ammo_type") == ammo_type
                            and it.quantity > 0):
                        ammo_stacks.append([it.id, it.quantity])
                ammo_count = sum(q for _, q in ammo_stacks)
                ammo_item_id = ammo_stacks[0][0] if ammo_stacks else None
        else:
            atk_mod = ability_modifier(character.str_score) + character.proficiency_bonus
            damage_dice = "1d8"
            ac = character.armor_class

        # Active combat buffs (PHASES.md Phase 31) -- e.g. a Potion of
        # Heroism's attack_bonus/damage_bonus, stacked on top of gear.
        damage_bonus_total = 0
        damage_resistance_pct = 0
        invulnerable = False
        for buff in getattr(character, "active_effects", None) or []:
            atk_mod += int(buff.get("attack_bonus", 0))
            if nonlethal_atk_mod is not None:
                nonlethal_atk_mod += int(buff.get("attack_bonus", 0))
            if off_hand_atk_mod is not None:
                off_hand_atk_mod += int(buff.get("attack_bonus", 0))
            damage_bonus_total += int(buff.get("damage_bonus", 0))
            ac += int(buff.get("ac_bonus", 0))
            damage_resistance_pct = max(damage_resistance_pct, int(buff.get("damage_resistance_pct", 0)))
            invulnerable = invulnerable or bool(buff.get("invulnerable", False))
        if damage_bonus_total:
            damage_dice = f"{damage_dice}+{damage_bonus_total}"
            if nonlethal_dice:
                nonlethal_dice = f"{nonlethal_dice}+{damage_bonus_total}"
            if off_hand_dice:
                off_hand_dice = f"{off_hand_dice}+{damage_bonus_total}"

        return cls(
            combatant_id=f"player_{character.id}",
            combatant_type="player",
            db_id=character.id,
            name=character.name,
            hp=character.hp,
            max_hp=character.max_hp,
            temp_hp=character.temp_hp,
            ac=ac,
            initiative=0,
            dex_score=character.dex_score,
            str_score=character.str_score,
            attack_bonus=atk_mod,
            damage_dice=damage_dice,
            attacks_per_turn=_attacks_per_turn(character.character_class, character.level),
            damage_resistance_pct=damage_resistance_pct,
            invulnerable=invulnerable,
            ammo_type=ammo_type,
            ammo_count=ammo_count,
            ammo_item_id=ammo_item_id,
            ammo_stacks=ammo_stacks,
            weapon_name=weapon_name,
            damage_type=damage_type,
            weapon_ranged=weapon_ranged,
            nonlethal_attack_bonus=nonlethal_atk_mod,
            nonlethal_damage_dice=nonlethal_dice,
            nonlethal_weapon_name=nonlethal_name,
            off_hand_attack_bonus=off_hand_atk_mod,
            off_hand_damage_dice=off_hand_dice,
            off_hand_weapon_name=off_hand_name,
            off_hand_damage_type=off_hand_damage_type,
        )

    @classmethod
    def from_npc(cls, npc: Any, bestiary_entry: dict | None = None) -> "Combatant":
        """Build a combatant for a named NPC.

        Primary attack: the NPC's own `combat_profile.attacks[0]` if it has
        one (a boss villain authored with a real stat block), else a matching
        `bestiary_entry`'s `attacks[0]` (the encounter's npc_participant
        resolved against the campaign/SRD bestiary -- e.g. Strahd -> a
        campaign `strahd` entry), else the CR-scaled generic swing (the old
        behaviour, still right for an ordinary NPC that only has hp/ac/cr).
        """
        cr = str(getattr(npc, "challenge_rating", "1") or "1")
        stats = cr_stats(cr)

        profile = getattr(npc, "combat_profile", None) or {}
        atk_source = (profile.get("attacks") or [None])[0]
        if atk_source is None and bestiary_entry:
            atk_source = (bestiary_entry.get("attacks") or [None])[0]

        if isinstance(atk_source, dict):
            attack_bonus = int(atk_source.get("attack_bonus", stats["attack_bonus"]))
            damage_dice = str(atk_source.get("damage_dice") or stats["damage_dice"])
            damage_type = atk_source.get("damage_type")
        else:
            attack_bonus, damage_dice, damage_type = (
                stats["attack_bonus"], stats["damage_dice"], None,
            )

        # An authored attack marked `ranged: true` is a weapon the narration names and treats as a shot.
        ranged = isinstance(atk_source, dict) and bool(atk_source.get("ranged"))

        return cls(
            combatant_id=f"npc_{npc.id}",
            combatant_type="npc",
            db_id=npc.id,
            name=npc.name,
            hp=npc.hp,
            max_hp=npc.max_hp,
            temp_hp=0,
            ac=npc.armor_class,
            initiative=0,
            dex_score=getattr(npc, "dex_score", 10),
            str_score=getattr(npc, "str_score", 10),
            attack_bonus=attack_bonus,
            weapon_name=str(atk_source.get("name") or "") if ranged else None,
            weapon_ranged=ranged,
            damage_dice=damage_dice,
            damage_type=damage_type,
            cr=cr,
        )


@dataclass
class EncounterState:
    encounter_id: int
    session_id: int
    campaign_id: int
    round_number: int
    current_turn_index: int
    is_active: bool
    combatants: list[Combatant]
    initiative_order: list[str]   # combatant_ids ordered by initiative desc

    @property
    def current_combatant(self) -> Combatant | None:
        live_order = [cid for cid in self.initiative_order
                      if self._get(cid) and self._get(cid).is_conscious]
        if not live_order:
            return None
        idx = self.current_turn_index % len(live_order)
        return self._get(live_order[idx])

    @property
    def living_enemies(self) -> list[Combatant]:
        return [c for c in self.combatants if c.combatant_type == "npc" and c.is_alive]

    @property
    def living_players(self) -> list[Combatant]:
        return [c for c in self.combatants if c.combatant_type == "player" and c.is_alive]

    @property
    def is_over(self) -> bool:
        """A dropped-to-0-HP player becomes is_conscious=False but stays
        is_alive=True (no death-save mechanic is wired up anywhere in
        CombatManager -- death_save is imported but never called) --
        living_players alone doesn't change, so the fight was never
        detected as over. Worse: an unconscious combatant is excluded
        from live_order (current_combatant/advance_turn), so the
        NPC-auto-resolve loop's "stop at the player's turn" condition can
        never fire again once every player is unconscious -- confirmed
        live to spin for thousands of rounds, NPCs endlessly "attacking"
        a target that can never again become the current turn, with no
        way to stop except this check. Treat "no conscious player left"
        the same as "no living player left" -- the party's defeat,
        exactly symmetric with the existing "no living enemy left"
        victory check just below it.

        living_enemies alone has the exact same gap on the OTHER side once
        a nonlethal ("subdue") attack exists (CombatManager._resolve_attack):
        a subdued NPC stays is_alive=True (captured, not killed), so
        living_enemies still counts them and the fight would never be
        detected as won -- same "no CONSCIOUS combatant left on that side"
        check, now applied symmetrically to both."""
        return (
            not any(c.is_conscious for c in self.living_enemies)
            or not any(c.is_conscious for c in self.living_players)
        )

    def _get(self, combatant_id: str) -> Combatant | None:
        return next((c for c in self.combatants if c.combatant_id == combatant_id), None)

    def advance_turn(self) -> None:
        """Move current_turn_index to next conscious combatant."""
        live_order = [cid for cid in self.initiative_order
                      if self._get(cid) and self._get(cid).is_conscious]
        if not live_order:
            return
        self.current_turn_index = (self.current_turn_index + 1) % len(live_order)
        # Check if we wrapped around — new round
        if self.current_turn_index == 0:
            self.round_number += 1

    def to_db_dict(self) -> dict[str, Any]:
        return {
            "participants": json.dumps([c.to_dict() for c in self.combatants]),
            "initiative_order": json.dumps(self.initiative_order),
            "current_turn_index": self.current_turn_index,
            "round_number": self.round_number,
            "is_active": int(self.is_active),
        }

    @classmethod
    def from_row(cls, row: Any) -> "EncounterState":
        combatants = [Combatant.from_dict(d)
                      for d in json.loads(row["participants"] or "[]")]
        return cls(
            encounter_id=row["id"],
            session_id=row["session_id"],
            campaign_id=row["campaign_id"],
            round_number=row["round_number"],
            current_turn_index=row["current_turn_index"],
            is_active=bool(row["is_active"]),
            combatants=combatants,
            initiative_order=json.loads(row["initiative_order"] or "[]"),
        )

    def to_api_dict(self) -> dict[str, Any]:
        current = self.current_combatant
        return {
            "encounter_id": self.encounter_id,
            "session_id": self.session_id,
            "campaign_id": self.campaign_id,
            "round_number": self.round_number,
            "current_turn": current.combatant_id if current else None,
            "current_turn_name": current.name if current else None,
            "is_active": self.is_active,
            "is_over": self.is_over,
            "initiative_order": self.initiative_order,
            "combatants": [c.to_dict() for c in self.combatants],
        }


@dataclass
class TurnResult:
    """Mechanical outcome of one combat turn, ready for LLM narration."""
    actor_name: str
    actor_type: str             # "player" or "npc"
    action_type: str            # "attack", "dodge", etc.
    target_name: str | None
    hit: bool | None
    critical: bool
    fumble: bool
    attack_roll: int | None
    attack_vs_ac: int | None
    damage: int
    target_hp_before: int
    target_hp_after: int
    target_died: bool
    target_unconscious: bool
    conditions_applied: list[str] = field(default_factory=list)
    # A suit power used instead of a plain attack (app/world/powers.py), or an enemy that lost its turn to one:
    # the one-line authoritative description the narrator is given. Used when action_type is "power" or "stunned".
    power_note: str = ""
    combat_over: bool = False
    victor: str | None = None   # "players" or "enemies"
    # Deterministic, non-negotiable story fallout from this turn (e.g. a
    # quest whose only giver just died) -- see CombatManager._fail_dependent_quests.
    # Fed straight into the narration hints alongside hit/miss/death so the
    # LLM can't omit it, and surfaced separately in the API response so the
    # frontend doesn't depend on the LLM having mentioned it either.
    quest_consequences: list[str] = field(default_factory=list)
    # Names of players defeated (0 HP) this turn who were immediately woken
    # back up at the campaign's starting location, fully healed -- see
    # CombatManager._respawn_defeated_players. Same "structural, not
    # narration-dependent" pattern as quest_consequences: a defeated
    # character continuing to wander at 0 HP indefinitely with no
    # acknowledgment was a real, reported bug, so this can't be left to
    # depend on the LLM's prose actually mentioning it.
    respawned_players: list[str] = field(default_factory=list)
    # Display name of where they woke up -- given to the narrator so it
    # describes the real starting location instead of inventing a
    # plausible-sounding but ungrounded one (confirmed live: without this,
    # the model narrated waking up "at the entrance of the cavern", which
    # isn't anywhere real in the campaign).
    respawn_location_name: str | None = None
    # Defeated (0 HP) players who were NOT immediately respawned because
    # more than one real wake-up location exists (the current chapter's
    # start vs. the campaign's own start, e.g. to go resupply ammo) --
    # user's explicit ask: let the player pick, rather than always forcing
    # the chapter-start choice CombatManager._respawn_defeated_players used
    # to make unconditionally. Each entry: {"character_id", "character_name",
    # "chapter_location_name", "campaign_location_name"}. The character
    # stays at 0 HP/unconscious (never healed or moved) until
    # app/api/characters.py's respawn-choice endpoint resolves this --
    # app/agents/narrator.py's process_action and app/api/world.py's /move
    # both refuse further action for this character while it's set, so a
    # defeated character can't just keep playing at 0 HP with the choice
    # never made (the exact Phase 37 bug, reopened if this were skipped).
    respawn_choice_pending: list[dict] = field(default_factory=list)
    # Set when a "use_item" action resolves a curse-breaking item (e.g. a
    # Remove Curse scroll, PHASES.md Phase 40 -- a generic mechanism, not
    # tied to any one campaign's monster) against a valid target instead
    # of an ordinary attack -- the target is gone as a combat threat
    # (Combatant.is_alive set False by CombatManager._resolve_use_item, the
    # same signal an ordinary kill uses for is_over/living_enemies), but
    # deliberately NOT via target_died=True: that flag drives
    # _fire_death_reactions' death pipeline (loot drop, a death memory,
    # dependent-quest failure), all wrong for a creature that was cured,
    # not killed. Every piece of what actually happened here -- the item's
    # own name, what the target becomes -- comes from the item's own data
    # (set by CombatManager._resolve_use_item from the item's properties,
    # authored per-campaign), never hardcoded here: this engine has no
    # business knowing what a "wraith" or any other campaign's specific
    # cursed creature is.
    cured_target_name: str | None = None
    cure_item_name: str | None = None
    cured_form_name: str | None = None
    # The attacker's equipped weapon (app.core.items.effective_weapon_identity,
    # via Combatant.weapon_name/damage_type) -- set only for a player
    # attacker with a real equipped weapon; None for an NPC/monster
    # attacker (no real equipped-weapon concept) or an unarmed player.
    # weapon_name is surfaced in to_narration_hint() below so combat
    # narration can name-check it ("using their Pistol") instead of
    # inferring purely from genre context; damage_type is carried here for
    # future use but not currently added to the hint text itself.
    weapon_name: str | None = None
    damage_type: str | None = None
    # Carried alongside weapon_name/damage_type (Combatant.weapon_ranged)
    # so to_narration_hint's own MISS text can tell the narrator whether
    # this was a ranged attack -- see that method's own comment for the
    # real bug this closes (a firearm miss narrated as "a parry").
    weapon_ranged: bool = False
    # This attack was a Subdue (nonlethal) swing -- the blow is pulled to
    # knock the target out, not kill (SRD "Knocking a Creature Out"), and
    # a gun-wielder strikes rather than fires, spending no round. Surfaced
    # in to_narration_hint so the prose describes a restrained strike.
    nonlethal_attack: bool = False
    # This was the extra off-hand swing of an opt-in two-weapon-fighting
    # ("attack_dual") action -- the second weapon (Combatant.
    # off_hand_weapon_name), thrown in after the normal attack(s) rather
    # than replacing them. Surfaced in to_narration_hint so the prose
    # describes a second strike from the other hand, not a repeat swing
    # of the same weapon.
    off_hand_attack: bool = False
    # Raw dice detail for the optional player-facing "dice log" pane (the
    # combat narrator itself never sees numbers -- see COMBAT_NARRATOR_SYSTEM
    # -- so this is surfaced separately in the API response, not via
    # to_narration_hint). All None/empty for a non-attack action.
    attack_d20: int | None = None            # the natural d20 face
    attack_mod: int | None = None            # bonus added to that d20
    damage_dice_notation: str | None = None  # e.g. "2d6" (or "2d6+1")
    damage_dice_rolls: list = field(default_factory=list)  # each die face, crit-doubled
    damage_flat_bonus: int = 0
    damage_before_reduction: int | None = None  # set only when a buff/resistance cut it

    def to_narration_hint(self) -> str:
        """One-line mechanical summary passed to the LLM as context."""
        if self.action_type in ("power", "stunned"):
            return self.power_note or f"{self.actor_name} uses the suit."
        if self.action_type == "use_item":
            item_label = self.cure_item_name or "the item"
            if self.cured_target_name:
                revealed = f" Revealed: {self.cured_form_name}." if self.cured_form_name else ""
                return (
                    f"{self.actor_name} uses {item_label} on {self.cured_target_name}! "
                    f"The curse breaks -- {self.cured_target_name} is cured, not killed, "
                    f"and takes no further part in this fight.{revealed}"
                )
            return (
                f"{self.actor_name} tries to use {item_label} on "
                f"{self.target_name or 'a target'}, but nothing happens here."
            )
        if self.action_type == "attack":
            if self.target_name == "(out of ammo)":
                return (f"{self.actor_name} tries to fire but has no ammunition left -- "
                        f"the attack does not happen.")
            if self.target_name == "(no target)":
                return f"{self.actor_name} has no valid target to attack."
            # Only ever set for a player attacker with a real equipped
            # weapon (Combatant.from_player) -- an NPC/monster attacker has
            # no real weapon-identity concept, so this stays empty and the
            # sentence reads exactly as it did before this field existed.
            weapon_clause = f" using their {self.weapon_name}" if self.weapon_name else ""
            # Explicit, so the system prompt's ranged-vs-melee miss rule
            # has something concrete to key off instead of guessing from
            # the weapon's name alone (which the model may not reliably
            # recognize as ranged, e.g. an imported or renamed weapon).
            ranged_note = " [RANGED ATTACK]" if self.weapon_ranged else ""
            if self.weapon_ranged and self.damage_type == "ballistic":
                ranged_note += " [FIRES BULLETS, not energy bolts]"
            # A Subdue swing: the blow is deliberately pulled to knock the
            # target out, not kill -- a restrained strike, never a shot.
            nl_note = " [NONLETHAL — pulling the blow to subdue, not kill]" if self.nonlethal_attack else ""
            oh_note = " [OFF-HAND — a second strike, from the other weapon]" if self.off_hand_attack else ""
            if self.hit is False:
                return (f"{self.actor_name} attacked {self.target_name}{weapon_clause}{ranged_note}{nl_note}{oh_note} "
                        f"(roll {self.attack_roll} vs AC {self.attack_vs_ac}) — MISSED.")
            label = "CRITICAL HIT" if self.critical else "HIT"
            result = (f"{self.actor_name} attacked {self.target_name}{weapon_clause}{ranged_note}{nl_note}{oh_note} "
                      f"(roll {self.attack_roll} vs AC {self.attack_vs_ac}) — {label}, "
                      f"{self.damage} damage "
                      f"(HP: {self.target_hp_before}→{self.target_hp_after})")
            if self.target_died:
                result += ". Target DIED."
            elif self.target_unconscious:
                result += ". Target fell UNCONSCIOUS."
            if self.respawned_players:
                where = f" at {self.respawn_location_name}" if self.respawn_location_name else ""
                result += (
                    f" DEFEATED: {', '.join(self.respawned_players)} immediately "
                    f"wake up{where}, wounds fully healed."
                )
            if self.respawn_choice_pending:
                names = ", ".join(p["character_name"] for p in self.respawn_choice_pending)
                result += (
                    f" DEFEATED: {names} drop, unconscious, and must choose where to wake up "
                    f"before the story can continue -- do NOT narrate them as already awake, "
                    f"healed, or anywhere specific yet."
                )
            return result
        if self.power_note and self.action_type in ("disengage", "dodge", "help", "use_item"):
            return self.power_note
        if self.action_type == "disengage":
            return (f"{self.actor_name} disengages and breaks contact -- pulling back "
                    f"out of the fight cleanly, drawing no parting blows. The encounter ends; "
                    f"the enemies do not pursue.")
        return f"{self.actor_name} used {self.action_type}."
