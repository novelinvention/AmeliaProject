"""Deterministic D&D 5e dice system.

Supports full dice notation: NdS, NdS+M, NdS-M, NdS+NdS, etc.
"""

from __future__ import annotations
import random
import re
from dataclasses import dataclass, field


@dataclass
class RollResult:
    notation: str
    dice_groups: list[list[int]] = field(default_factory=list)
    modifier: int = 0
    total: int = 0
    natural: int = 0  # raw sum before modifier
    is_critical: bool = False
    is_fumble: bool = False

    def describe(self) -> str:
        # One die and nothing added: "[7] = 7" says the number twice, so say it once.
        if self.modifier == 0 and len(self.dice_groups) == 1 and len(self.dice_groups[0]) == 1:
            return f"{self.notation.strip()}: **{self.total}**"
        parts = []
        for group in self.dice_groups:
            parts.append(f"[{', '.join(str(d) for d in group)}]")
        base = " + ".join(parts)
        if self.modifier > 0:
            return f"{base} + {self.modifier} = **{self.total}**"
        if self.modifier < 0:
            return f"{base} - {abs(self.modifier)} = **{self.total}**"
        return f"{base} = **{self.total}**"


_DICE_PATTERN = re.compile(
    r"(?:(\d+)d(\d+))|([+-]\d+)$",
    re.IGNORECASE,
)

_FULL_NOTATION = re.compile(
    r"^\s*(\d+)d(\d+)\s*([+-]\s*\d+)?\s*$",
    re.IGNORECASE,
)

# Same shape, but not anchored at the end — tolerates trailing descriptive
# text some LLM-produced notations include (e.g. "1d6+2 slashing",
# "2d8 fire damage"). Only the leading dice expression is parsed; anything
# after it is ignored rather than raising.
_LEADING_NOTATION = re.compile(
    r"^\s*(\d+)d(\d+)\s*([+-]\s*\d+)?",
    re.IGNORECASE,
)


def roll_dice(sides: int, count: int = 1, rng: random.Random | None = None) -> list[int]:
    """Roll `count` dice each with `sides` faces. Returns individual results."""
    if sides < 1:
        raise ValueError(f"Dice must have at least 1 side, got {sides}")
    if count < 1:
        raise ValueError(f"Must roll at least 1 die, got {count}")
    r = rng or random
    return [r.randint(1, sides) for _ in range(count)]


def parse_roll(notation: str, rng: random.Random | None = None) -> RollResult:
    """Parse and evaluate a dice notation string (e.g. '2d6+3', '1d20', '4d8-1').

    Tolerant of trailing descriptive text some LLM-produced notations include
    (e.g. "1d6+2 slashing") -- only the leading dice expression is used.
    """
    cleaned = notation.strip().replace(" ", "")
    m = _FULL_NOTATION.match(cleaned) or _LEADING_NOTATION.match(cleaned)
    if not m:
        raise ValueError(f"Cannot parse dice notation: {notation!r}")

    count = int(m.group(1))
    sides = int(m.group(2))
    mod_str = m.group(3) or "0"
    modifier = int(mod_str.replace(" ", "")) if mod_str != "0" else 0

    results = roll_dice(sides, count, rng)
    natural = sum(results)
    total = natural + modifier

    is_critical = sides == 20 and count == 1 and results[0] == 20
    is_fumble = sides == 20 and count == 1 and results[0] == 1

    return RollResult(
        notation=notation,
        dice_groups=[results],
        modifier=modifier,
        total=total,
        natural=natural,
        is_critical=is_critical,
        is_fumble=is_fumble,
    )


def ability_check(score: int, dc: int, proficient: bool = False,
                  proficiency_bonus: int = 2, advantage: bool = False,
                  disadvantage: bool = False, rng: random.Random | None = None) -> dict:
    """Roll an ability check against a DC. Returns detailed result."""
    modifier = ability_modifier(score)
    total_mod = modifier + (proficiency_bonus if proficient else 0)

    if advantage and not disadvantage:
        rolls = roll_dice(20, 2, rng)
        d20 = max(rolls)
    elif disadvantage and not advantage:
        rolls = roll_dice(20, 2, rng)
        d20 = min(rolls)
    else:
        rolls = roll_dice(20, 1, rng)
        d20 = rolls[0]

    total = d20 + total_mod
    return {
        "rolls": rolls,
        "d20": d20,
        "modifier": total_mod,
        "total": total,
        "dc": dc,
        "success": total >= dc,
        "critical_success": d20 == 20,
        "critical_failure": d20 == 1,
    }


def ability_modifier(score: int) -> int:
    """Standard D&D 5e ability modifier formula."""
    return (score - 10) // 2


def roll_4d6_drop_lowest(rng: random.Random | None = None) -> int:
    """Roll 4d6, drop the lowest — standard D&D 5e ability score generation."""
    results = roll_dice(6, 4, rng)
    return sum(sorted(results)[1:])


def generate_ability_scores(rng: random.Random | None = None) -> dict[str, int]:
    """Generate a full set of 6 ability scores using 4d6-drop-lowest."""
    attrs = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]
    return {attr: roll_4d6_drop_lowest(rng) for attr in attrs}


STANDARD_ARRAY = [15, 14, 13, 12, 10, 8]
