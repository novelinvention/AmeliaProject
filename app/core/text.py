"""Small, dependency-free text-normalization helpers shared by the campaign
loader and the DB migration that repairs data written before these existed.

The adventure importer (tools/import_adventure.py) emits `personality:`,
`goals:`, and `secrets:` as flowing prose (a single string) rather than the
structured dict/list shape the NPC model expects -- these coerce either
shape into the one Pydantic (and the DB round-trip) actually requires,
without losing any of the source text.
"""

from __future__ import annotations
import re
from typing import Any

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def coerce_str_list(value: Any) -> list[str]:
    """A YAML/JSON value into list[str]. Already-correct lists pass through
    unchanged; a prose string is split into sentence-like items so nothing
    is silently collapsed into one giant list entry."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.strip():
        parts = [p.strip() for p in _SENTENCE_SPLIT.split(value.strip()) if p.strip()]
        return parts or [value.strip()]
    return []


def coerce_personality(value: Any) -> dict[str, str]:
    """A YAML/JSON value into the {traits, ideals, bonds, flaws} dict shape.
    A prose string (the importer's actual output today) becomes the
    `traits` entry verbatim -- it isn't cleanly separable into the other
    three buckets, so nothing is invented and nothing is dropped."""
    base = {"traits": "", "ideals": "", "bonds": "", "flaws": ""}
    if isinstance(value, dict):
        return {k: str(value.get(k, "")) for k in base}
    if isinstance(value, str) and value.strip():
        base["traits"] = value.strip()
    return base


def join_names(names: list[str]) -> str:
    """People or things read aloud: "A", "A and B", "A, B, and C"."""
    names = [str(n) for n in names if n]
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]
