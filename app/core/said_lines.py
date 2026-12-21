"""Characters do not say the same sentence twice.

The narrator only sees the last few exchanges, so a small model falls back on the same stock sentence turn after turn.
The sentences each person has said are kept (world state, the last KEEP per person) and one that comes back word for word
is taken out of the new line. Short ones ("Aye, Captain.") may repeat, and so may the book's own lines.
"""
from __future__ import annotations

import json
import re

from app.db.database import get_db
from app.db.repositories.world import WorldStateRepository

KEY = "said_lines"
KEEP = 40
MIN_WORDS = 5


def plain(sentence: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (sentence or "").lower().replace("'", "").replace("’", "")))


def sentences(words: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", (words or "").strip()) if s]


def without_said(words: str, said: set[str]) -> str:
    """`words` minus the sentences in `said`."""
    return " ".join(s for s in sentences(words) if len(plain(s).split()) < MIN_WORDS or plain(s) not in said)


async def recent(campaign_id: int) -> dict[str, list[str]]:
    async with get_db() as db:
        raw = await WorldStateRepository(db).get(campaign_id, KEY)
    try:
        return json.loads(raw) if raw else {}
    except ValueError:
        return {}


async def remember(campaign_id: int, lines: list[tuple[str, str]], shown: str) -> None:
    """Keep the sentences of `lines` ((speaker, words)) that really are in the text the player was `shown`."""
    text = f" {plain(shown)} "
    said = await recent(campaign_id)
    changed = False
    for speaker, words in lines:
        for s in sentences(words):
            key = plain(s)
            if len(key.split()) >= MIN_WORDS and f" {key} " in text and key not in said.get(speaker, []):
                said[speaker] = (said.get(speaker, []) + [key])[-KEEP:]
                changed = True
    if changed:
        async with get_db() as db:
            await WorldStateRepository(db).set(campaign_id, KEY, json.dumps(said))
            await db.commit()
