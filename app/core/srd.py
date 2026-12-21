"""SRD data lookups — conditions and spells from data/*.yaml.

Rule mechanics come from these files, not from model recall: a 7B model
hallucinates spell ranges, damage dice, and condition effects, so agents look
facts up here and pass them to the narrator as authoritative context.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data")

_lock = threading.Lock()
_conditions: dict[str, dict] | None = None
_spells: dict[str, dict] | None = None


def _slug(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_").replace("'", "")


def _load(filename: str) -> dict[str, dict]:
    path = _DATA_DIR / filename
    if not path.exists():
        logger.warning("SRD data file not found: %s", path)
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_conditions() -> dict[str, dict]:
    global _conditions
    with _lock:
        if _conditions is None:
            _conditions = _load("conditions.yaml")
            logger.info("SRD conditions loaded: %d", len(_conditions))
        return _conditions


def load_spells() -> dict[str, dict]:
    global _spells
    with _lock:
        if _spells is None:
            _spells = _load("spells.yaml")
            logger.info("SRD spells loaded: %d", len(_spells))
        return _spells


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------

def get_condition(name: str) -> dict[str, Any] | None:
    """Look up a condition. 'Exhaustion 3' matches 'exhaustion'."""
    conditions = load_conditions()
    key = _slug(name)
    if key in conditions:
        return conditions[key]
    # Strip trailing level digits: "exhaustion_3" → "exhaustion"
    base = key.rstrip("_0123456789")
    return conditions.get(base)


def get_spell(name: str) -> dict[str, Any] | None:
    spells = load_spells()
    key = _slug(name)
    if key in spells:
        return spells[key]
    for ref, spell in spells.items():
        if _slug(spell.get("name", "")) == key:
            return spell
    return None


# ---------------------------------------------------------------------------
# Narrator context helpers
# ---------------------------------------------------------------------------

def conditions_context(condition_names: list[str]) -> list[str]:
    """One authoritative mechanics line per recognized active condition."""
    lines = []
    for name in condition_names:
        cond = get_condition(name)
        if cond:
            lines.append(f"{cond['name'].upper()}: {cond['effects']}")
    return lines


def spell_context(spell_name: str) -> str:
    """Compact one-block mechanics summary for a spell, or '' if unknown."""
    spell = get_spell(spell_name)
    if not spell:
        return ""
    level = spell.get("level", 0)
    level_str = "Cantrip" if level == 0 else f"Level {level}"
    parts = [
        f"{spell['name']} ({level_str} {spell.get('school', '')})",
        f"Cast: {spell.get('casting_time', '1 action')} | Range: {spell.get('range', '—')} | Duration: {spell.get('duration', '—')}",
    ]
    if spell.get("attack"):
        parts.append(f"Attack: {spell['attack']}")
    if spell.get("save"):
        parts.append(f"Save: {spell['save']}")
    if spell.get("damage"):
        parts.append(f"Damage: {spell['damage']}")
    if spell.get("description"):
        parts.append(f"Mechanics: {spell['description']}")
    return "\n".join(parts)
