"""Vehicle-scene detection for the "eliminate vehicle scenes" load-template
option (app/campaign_loader/loader.py's analyze_vehicle_scenes /
_collapse_vehicle_scenes). Classifies which of a campaign's locations
represent being inside a moving vehicle (a car, a plane cabin, a train
car, a boat...) during transit rather than a real physical destination,
so "walk out, get in the car, arrive at the warehouse" can be collapsed
into a single direct connection instead of forcing the player to
explicitly pass through a scene that's pure travel time.

A single, cheap LLM scan of just the campaign's location ids/names
(no descriptions -- transit scenes are almost always self-evident from
their name alone) -- same "LLM only classifies, the actual game logic
stays deterministic" split as app/agents/genre_classifier.py.
"""

from __future__ import annotations
import json
import logging
from typing import Any

from app.llm.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

_PROMPT = load_prompt("vehicle_scene_classifier.txt")


def _extract_json(text: str) -> str:
    """Pull the {...} JSON object out of a response that may have stray
    prose around it -- local models don't always emit pure JSON even when
    explicitly asked to."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    return text[start:end + 1]


async def classify_vehicle_locations(locations: list[dict[str, Any]]) -> set[str]:
    """Location ids the LLM judges to represent being inside a moving
    vehicle in transit, decided from each location's id/name alone.
    Empty set on any classification failure or when there are no
    locations at all -- fails open to "collapse nothing" rather than risk
    mangling the map on a malformed or missing response.
    """
    candidates = [loc for loc in locations if loc.get("id")]
    if not candidates:
        return set()

    try:
        from app.config import get_config
        from app.llm.client import OllamaClient

        cfg = get_config()
        llm = OllamaClient(cfg.ollama)

        listing = "\n".join(
            f"- {loc['id']}: {loc.get('name', loc['id'])}" for loc in candidates
        )
        prompt = _PROMPT.format(locations=listing)
        response = await llm.chat(
            [{"role": "user", "content": prompt}], temperature=0.0,
        )
        parsed = json.loads(_extract_json(response))
        ids = parsed.get("vehicle_location_ids", [])
        if not isinstance(ids, list):
            return set()
        valid_ids = {loc["id"] for loc in candidates}
        result = {i for i in ids if isinstance(i, str) and i in valid_ids}
        if result:
            logger.info("Vehicle-scene classification: %s", sorted(result))
        return result
    except Exception as exc:
        logger.warning("Vehicle-scene classification failed (%s); collapsing nothing", exc)
        return set()
