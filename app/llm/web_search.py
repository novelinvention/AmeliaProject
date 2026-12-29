"""Minimal, no-API-key web lookup for Arch's `web_search` meta-tool
(app/api/arch.py) -- lets the small local gameplay model look something
up when it doesn't recognize a name/reference in a player's request,
either to understand unusual phrasing or to pull in real details for
something it's about to create/edit.

Uses DuckDuckGo's free Instant Answer API. No signup, no key -- but a
real, documented limitation: it's a Wikipedia-style topic lookup, not
general web search. It answers well for a specific named person/place/
thing ("the wizard") and returns nothing for slang, vague phrases, or even
fairly specific but non-Wikipedia-indexed terms ("Klingon disruptor"
returns nothing, confirmed while building this). Callers must treat an
empty result as a normal, expected outcome, not an error -- see
`instant_answer`'s own return contract below.

Player-typed text (or a query derived from it) leaves the local network
for this call, sent to DuckDuckGo, and only after the player has seen the query and allowed it -- the one deliberate exception to
this app's otherwise fully local/offline design (local Ollama models,
local SQLite, no other outbound calls anywhere else in app/). Only ever
triggered when the model itself proposes a `web_search` action and the
player allows that request (app/world/web_search_gate.py, app/api/arch.py).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_ENDPOINT = "https://api.duckduckgo.com/"
_TIMEOUT = 8.0
_MAX_RELATED = 3


async def instant_answer(query: str) -> dict[str, Any] | None:
    """One lookup against DuckDuckGo's Instant Answer API. Returns
    {"heading": str, "text": str, "related": [str, ...]} on a real hit,
    or None -- for "nothing found" (very common, not a failure) AND for
    any network/timeout error alike, since the caller's only reasonable
    response to either is the same: tell the model/player nothing useful
    turned up, never raise into the request."""
    from app.world.web_search_gate import enabled
    query = query.strip()
    if not query or not enabled():     # the master switch, checked again at the only place that sends
        return None
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_ENDPOINT, params={
                "q": query, "format": "json", "no_html": 1, "skip_disambig": 1,
            })
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        logger.warning("Web search failed for %r", query, exc_info=True)
        return None

    heading = str(data.get("Heading") or "").strip()
    text = str(data.get("AbstractText") or "").strip()
    related = [
        str(t.get("Text", "")).strip()
        for t in (data.get("RelatedTopics") or [])
        if isinstance(t, dict) and t.get("Text")
    ][:_MAX_RELATED]

    if not heading and not text and not related:
        return None
    return {"heading": heading, "text": text, "related": related}


def format_for_prompt(query: str, result: dict[str, Any] | None) -> str:
    """Plain-text block for the web_search_followup prompt section --
    honest about a miss rather than pretending nothing was asked."""
    if result is None:
        return f'Searched for "{query}" -- nothing useful came back.'
    lines = [f'Search results for "{query}":']
    if result["heading"]:
        lines.append(f"- {result['heading']}")
    if result["text"]:
        lines.append(f"- {result['text']}")
    for rel in result["related"]:
        lines.append(f"- {rel}")
    return "\n".join(lines)
