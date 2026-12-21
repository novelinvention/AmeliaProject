"""SpellAgent — detects spell casting in player actions, validates slots, deducts.

Runs between the rules check and prompt assembly in NarratorAgent.process_action().
Returns a SpellResult that gets included in the narrator prompt as mechanical context.
"""

from __future__ import annotations
import json
import logging
from dataclasses import dataclass
from typing import Any

from app.core.spells import (
    detect_spell,
    can_cast,
    spend_slot,
    normalise_spell_state,
    SPELL_DB,
)
from app.core.dice import ability_modifier, parse_roll
from app.core.rules import make_attack
from app.db.database import get_db

logger = logging.getLogger(__name__)


@dataclass
class SpellResult:
    slug: str
    display_name: str
    spell_level: int
    school: str
    has_slot: bool          # False means the character tried but had no slot
    attack_roll: int | None
    attack_hit: bool | None
    save_ability: str | None
    save_dc: int | None
    damage_dice: str | None
    is_healing: bool
    # Real HP actually restored (PHASES.md Phase 31) -- previously this
    # whole agent rolled a real attack and deducted a real spell slot but
    # NEVER applied any HP change for a healing spell, leaving the
    # narrator to describe healing that never happened to anyone's actual
    # HP. None for a non-healing spell or a failed cast (no slot).
    healed_amount: int | None = None

    def to_context_block(self) -> str:
        lines = [f"[SPELL: {self.display_name} (Level {self.spell_level}, {self.school})]"]
        if not self.has_slot:
            lines.append("  ⚠ No spell slot available — the character cannot cast this spell.")
            return "\n".join(lines)
        if self.attack_roll is not None:
            hit = "HIT" if self.attack_hit else "MISS"
            lines.append(f"  Spell attack: {self.attack_roll} → {hit}")
        if self.save_ability and self.save_dc:
            lines.append(f"  Save: DC {self.save_dc} {self.save_ability}")
        if self.healed_amount is not None:
            lines.append(f"  Healing: {self.healed_amount} HP actually restored — narrate exactly this amount.")
        elif self.damage_dice:
            verb = "Healing" if self.is_healing else "Damage"
            lines.append(f"  {verb} dice: {self.damage_dice}")

        # Authoritative SRD mechanics — narrate these exactly, do not invent
        try:
            from app.core.srd import spell_context
            srd_block = spell_context(self.slug)
            if srd_block:
                lines.append("  SRD reference (authoritative — narrate these mechanics exactly):")
                lines.extend(f"    {ln}" for ln in srd_block.split("\n"))
        except Exception:
            pass
        return "\n".join(lines)


class SpellAgent:
    """Stateless — all state lives in the DB."""

    async def process_action(
        self,
        campaign_id: int,
        character_id: int,
        player_action: str,
        character: Any,
    ) -> SpellResult | None:
        """Detect a spell cast in the action, validate slot, deduct if available."""
        # Magic is a fantasy-only feature (app/core/genre_catalog.py already
        # keeps a non-fantasy campaign's class dropdown from ever offering a
        # caster class) -- this is the mechanical half of that same
        # guarantee, a defense-in-depth backstop for a campaign/character
        # that predates the class restriction or was hand-authored around
        # it. Checked before detect_spell() even runs so a coincidental
        # spell-name match in ordinary prose can't do anything either.
        from app.agents.genre_classifier import get_campaign_genre
        async with get_db() as db:
            genre = await get_campaign_genre(db, campaign_id)
        if genre != "fantasy":
            return None

        detected = detect_spell(player_action)
        if not detected:
            return None

        slug, data = detected
        spell_level = data["level"]
        display_name = slug.replace("_", " ").title()

        # Load spell state
        async with get_db() as db:
            async with db.execute(
                "SELECT spells FROM player_characters WHERE id = ?",
                (character_id,),
            ) as cur:
                row = await cur.fetchone()

        if not row:
            return None

        raw = json.loads(row["spells"] or "{}")
        spell_state = normalise_spell_state(raw, character.character_class, character.level)

        # Cantrips never cost a slot
        if spell_level == 0:
            result = self._build_result(slug, data, spell_state, character, has_slot=True)
            await self._apply_healing(result, character, character_id)
            return result

        if not can_cast(spell_state, spell_level):
            return self._build_result(slug, data, spell_state, character, has_slot=False)

        # Deduct the slot and persist
        spend_slot(spell_state, spell_level)
        async with get_db() as db:
            await db.execute(
                "UPDATE player_characters SET spells = ? WHERE id = ?",
                (json.dumps(spell_state), character_id),
            )
            await db.commit()

        result = self._build_result(slug, data, spell_state, character, has_slot=True)
        await self._apply_healing(result, character, character_id)
        return result

    async def _apply_healing(self, result: SpellResult, character: Any, character_id: int) -> None:
        """A successfully-cast healing spell (cure_wounds, healing_word,
        ...) previously only ever rolled a real attack (for the rare
        attack-based ones) and deducted a real slot -- the actual healing
        was never applied to anyone's HP, leaving the narrator to describe
        a recovery that never happened in the game state. Real 5e rule:
        healed = dice + spellcasting ability modifier."""
        if not (result.has_slot and result.is_healing and result.damage_dice):
            return
        cast_ability = _spellcasting_ability(character.character_class)
        score = getattr(character, f"{cast_ability.lower()}_score", 10)
        cast_mod = ability_modifier(score)
        rolled = parse_roll(f"{result.damage_dice}+{cast_mod}").total
        new_hp = min(character.max_hp, character.hp + max(0, rolled))
        healed = new_hp - character.hp
        async with get_db() as db:
            await db.execute(
                "UPDATE player_characters SET hp = ? WHERE id = ?",
                (new_hp, character_id),
            )
            await db.commit()
        result.healed_amount = healed

    def _build_result(
        self, slug: str, data: dict, spell_state: dict, character: Any, has_slot: bool
    ) -> SpellResult:
        spell_level = data["level"]
        display_name = slug.replace("_", " ").title()

        attack_roll = None
        attack_hit = None
        save_dc = None

        if has_slot:
            # Determine spellcasting ability (simplified: INT for Wizard, WIS for Cleric/Druid,
            # CHA for Bard/Sorcerer/Warlock/Paladin, else INT)
            cast_ability = _spellcasting_ability(character.character_class)
            score = getattr(character, f"{cast_ability.lower()}_score", 10)
            cast_mod = ability_modifier(score)
            spell_atk = cast_mod + character.proficiency_bonus
            save_dc = 8 + cast_mod + character.proficiency_bonus

            if data.get("requires_attack"):
                result = make_attack(spell_atk, target_ac=13, damage_dice=data.get("damage_dice") or "1d4")
                attack_roll = result.attack_roll
                attack_hit = result.hit
                save_dc = None  # attack-based spell, no save

        return SpellResult(
            slug=slug,
            display_name=display_name,
            spell_level=spell_level,
            school=data.get("school", ""),
            has_slot=has_slot,
            attack_roll=attack_roll,
            attack_hit=attack_hit,
            save_ability=data.get("save_ability") if has_slot else None,
            save_dc=save_dc if has_slot and data.get("save_ability") else None,
            damage_dice=data.get("damage_dice"),
            is_healing=data.get("is_healing", False),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CAST_ABILITIES: dict[str, str] = {
    "Wizard": "INT", "Artificer": "INT",
    "Cleric": "WIS", "Druid": "WIS", "Ranger": "WIS", "Monk": "WIS",
    "Bard": "CHA", "Sorcerer": "CHA", "Warlock": "CHA",
    "Paladin": "CHA",
}

def _spellcasting_ability(character_class: str) -> str:
    return _CAST_ABILITIES.get(character_class, "INT")
