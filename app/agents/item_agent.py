"""Item Agent — detects item usage in player actions and applies mechanical effects."""

from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.core.items import (
    detect_item_action,
    find_item_in_action,
    infer_item_properties,
    calc_ac_from_armor,
    calc_shield_bonus,
    roll_potion_effect,
)
from app.db.database import get_db

logger = logging.getLogger(__name__)


_CONSUMABLE_TYPES = frozenset({"consumable", "food", "drink", "scroll", "potion", "ammunition"})
_CONSUMABLE_WORDS = re.compile(r"\b(?:ration|food|meal|bread|snack|bandage|medkit|syringe|stim|pill|tablet|salve|ointment|"
                               r"elixir|tonic|draught|flask of|vial|scroll|ammo|ammunition|arrow|bolt|grenade|flare|"
                               r"patch|injector|dose|battery|cell|canister|tank)s?\b", re.I)


def is_used_up_by_use(item: dict, item_type: str, props: dict) -> bool:
    """True for things that are spent when used (food, medicine, ammunition, a power cell), false for a tool or device."""
    if props.get("consumable") is True or props.get("consumable") is False:
        return bool(props["consumable"])
    return item_type in _CONSUMABLE_TYPES or bool(_CONSUMABLE_WORDS.search(item.get("name", "") or ""))


@dataclass
class ItemResult:
    item_name: str
    action_type: str      # "use" | "equip" | "unequip"
    item_type: str        # "weapon" | "armor" | "potion" | "misc"
    success: bool
    hp_change: int = 0
    new_ac: int | None = None
    damage_dice: str | None = None
    message: str = ""

    def to_context_block(self) -> str:
        lines = [f"═══ ITEM ACTION ═══",
                 f"Item: {self.item_name}  Action: {self.action_type.upper()}"]
        if self.hp_change:
            sign = "+" if self.hp_change > 0 else ""
            lines.append(f"HP Change   : {sign}{self.hp_change}")
        if self.new_ac is not None:
            lines.append(f"New AC      : {self.new_ac}")
        if self.damage_dice:
            lines.append(f"Weapon Dice : {self.damage_dice}")
        if self.message:
            lines.append(f"Note        : {self.message}")
        return "\n".join(lines)


class ItemAgent:
    """Detects item interactions in player actions and applies mechanical effects."""

    async def process_action(
        self,
        campaign_id: int,
        character_id: int,
        player_action: str,
        character: Any,
    ) -> ItemResult | None:
        action_type = detect_item_action(player_action)
        if not action_type:
            return None

        async with get_db() as db:
            from app.db.repositories.character import ItemRepository
            items_orm = await ItemRepository(db).list_for_owner("player", character_id)

        if not items_orm:
            return None

        items = [i.model_dump() for i in items_orm]
        item = find_item_in_action(player_action, items)
        if not item:
            return None

        # Resolve item properties — stored ones take precedence; fall back to catalog inference
        props: dict[str, Any] = item.get("properties") or {}
        if not props:
            props = infer_item_properties(item["name"], item.get("item_type", "misc"))

        resolved_type = props.get("item_type") or item.get("item_type") or "misc"

        try:
            if action_type == "use":
                return await self._handle_use(character_id, item, props, resolved_type, character)
            if action_type == "equip":
                return await self._handle_equip(character_id, item, props, resolved_type, character)
            if action_type == "unequip":
                return await self._handle_unequip(character_id, item, props, resolved_type)
        except Exception as exc:
            logger.warning("ItemAgent effect error for '%s': %s", item["name"], exc)

        return None

    # ------------------------------------------------------------------
    # Effect handlers
    # ------------------------------------------------------------------

    async def _handle_use(
        self, character_id: int, item: dict, props: dict, item_type: str, character: Any
    ) -> ItemResult:
        if item_type == "potion":
            effect = roll_potion_effect(props)
            hp_change = 0
            if effect["effect_type"] == "heal":
                new_hp = min(character.max_hp, character.hp + effect["amount"])
                hp_change = new_hp - character.hp
                async with get_db() as db:
                    from app.db.repositories.character import CharacterRepository, ItemRepository
                    await CharacterRepository(db).update_hp(character_id, new_hp)
                    await ItemRepository(db).consume(item["id"])
            else:
                # Non-healing potions: consume but no HP change
                async with get_db() as db:
                    from app.db.repositories.character import ItemRepository
                    await ItemRepository(db).consume(item["id"])

            return ItemResult(
                item_name=item["name"],
                action_type="use",
                item_type="potion",
                success=True,
                hp_change=hp_change,
                message=(
                    f"Rolled {props.get('dice', '?')}: "
                    f"{effect['effect_type']} {effect['amount']}"
                    if effect["dice"] != "—" else effect["effect_type"]
                ),
            )

        # Only things that are used up are used up. A tool, key or device used in an action stays in the pack
        # (using a multi-tool used to delete it).
        if is_used_up_by_use(item, item_type, props):
            async with get_db() as db:
                from app.db.repositories.character import ItemRepository
                await ItemRepository(db).consume(item["id"])

        return ItemResult(
            item_name=item["name"],
            action_type="use",
            item_type=item_type,
            success=True,
            message="Item used.",
        )

    async def _handle_equip(
        self, character_id: int, item: dict, props: dict, item_type: str, character: Any
    ) -> ItemResult:
        result = ItemResult(
            item_name=item["name"],
            action_type="equip",
            item_type=item_type,
            success=True,
        )

        async with get_db() as db:
            from app.db.repositories.character import ItemRepository, CharacterRepository
            item_repo = ItemRepository(db)
            char_repo = CharacterRepository(db)

            await item_repo.equip(item["id"])

            if item_type == "armor":
                if props.get("is_bonus"):
                    # Shield: add bonus to current AC
                    bonus = calc_shield_bonus(props)
                    new_ac = character.armor_class + bonus
                else:
                    new_ac = calc_ac_from_armor(props, character.dex_score)
                await db.execute(
                    "UPDATE player_characters SET armor_class = ? WHERE id = ?",
                    (new_ac, character_id),
                )
                await db.commit()
                result.new_ac = new_ac
                result.message = f"AC is now {new_ac}"

            elif item_type == "weapon":
                result.damage_dice = props.get("damage_dice")
                dmg = props.get("damage_dice", "1d6")
                dtype = props.get("damage_type", "")
                result.message = f"Wielding {item['name']} ({dmg} {dtype})"

            else:
                result.message = f"{item['name']} equipped."

        return result

    async def _handle_unequip(
        self, character_id: int, item: dict, props: dict, item_type: str
    ) -> ItemResult:
        async with get_db() as db:
            from app.db.repositories.character import ItemRepository
            await ItemRepository(db).unequip(item["id"])

        return ItemResult(
            item_name=item["name"],
            action_type="unequip",
            item_type=item_type,
            success=True,
            message=f"{item['name']} unequipped.",
        )
