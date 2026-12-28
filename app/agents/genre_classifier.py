"""One-shot campaign genre classification.

app/core/loot.py's procedural loot templates are hardcoded per genre
(fantasy/sci-fi/horror/modern) since a name-based weapon/armor catalog can never
be exhaustive across settings (see app/core/items.py's own generic-weapon
fallback for the combat-side version of the same problem). Campaign YAML
carries no explicit genre field, so this does a single, cheap LLM scan of
the campaign's own text at load time to pick the right template set --
matching this project's "LLM only narrates/classifies, the actual game
math stays deterministic" rule (see app/core/loot.py's module docstring).
The caller (app/campaign_loader/loader.py) caches the result in campaign
settings so a restart reuses the same answer instead of re-asking.
"""

from __future__ import annotations
import json
import logging
from typing import Any

from app.llm.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

VALID_GENRES = ("fantasy", "historical", "childrens", "sci-fi", "horror", "modern")
DEFAULT_GENRE = "fantasy"

_PROMPT = load_prompt("genre_classifier.txt")


def _extract_json(text: str) -> str:
    """Pull the {...} JSON object out of a response that may have stray
    prose around it -- local models don't always emit pure JSON even when
    explicitly asked to."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    return text[start:end + 1]


async def classify_campaign_genre(campaign_data: dict[str, Any]) -> str:
    """Return "fantasy", "sci-fi", "horror", or "modern" for this
    campaign's loot flavor, from its name/description/setting/tone and a
    few sample
    locations. Falls back to "fantasy" (this engine's original, only
    genre for a long time) on any classification failure -- a wrong guess
    only affects flavor text on generated loot, never combat correctness
    (app/core/items.py's generic weapon/armor fallback guarantees that),
    so failing safe here costs nothing beyond a possibly-mismatched item
    name.
    """
    try:
        from app.config import get_config
        from app.llm.client import OllamaClient

        cfg = get_config()
        llm = OllamaClient(cfg.ollama)

        locations = campaign_data.get("locations") or []
        loc_summary = "; ".join(
            f"{loc.get('name', loc.get('id', '?'))}: {(loc.get('description') or '')[:120]}"
            for loc in locations[:3]
        ) or "(none)"

        prompt = _PROMPT.format(
            name=campaign_data.get("name", "Unnamed"),
            description=(campaign_data.get("description") or "")[:400],
            setting=(campaign_data.get("setting") or "")[:400],
            tone=campaign_data.get("tone", ""),
            locations=loc_summary,
        )
        # No timeout override -- falls through to OllamaClient's own
        # configured default (cfg.ollama.timeout, 180s). Confirmed real:
        # this call's own hardcoded 30s was too short for a cold-start
        # local model load (gemma4:e2b took 75.8s end-to-end on a real
        # campaign when not already resident in memory), and the resulting
        # httpx.ReadTimeout silently fell through to DEFAULT_GENRE
        # ("fantasy") below -- permanently cached in campaign settings by
        # the caller, so a genuinely modern/sci-fi/horror campaign stayed
        # mislabeled "fantasy" for its whole lifetime (trading post flavor,
        # loot templates, narration) even though the model classifies it
        # correctly given enough time.
        response = await llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        parsed = json.loads(_extract_json(response))
        genre = str(parsed.get("genre", "")).strip().lower()
        if genre in VALID_GENRES:
            logger.info("Campaign genre classified as %r (%s)",
                        genre, parsed.get("reasoning", ""))
            return genre
        logger.warning("Genre classifier returned unrecognised genre %r; defaulting to %s",
                        genre, DEFAULT_GENRE)
    except Exception as exc:
        logger.warning("Genre classification failed (%s); defaulting to %s", exc, DEFAULT_GENRE)
    return DEFAULT_GENRE


async def get_campaign_genre(db, campaign_id: int) -> str:
    """Read the already-resolved genre cached in campaign settings (set
    once at campaign-creation time by app/campaign_loader/loader.py's
    _resolve_campaign_genre, which runs unconditionally for every
    campaign, not just ones with a trading post). Never re-classifies --
    a cheap read, safe to call on every narration/combat turn, unlike
    classify_campaign_genre which makes a real LLM call. Falls back to
    DEFAULT_GENRE if a campaign somehow has no cached value (shouldn't
    happen for any campaign created after genre resolution shipped, but
    failing safe here costs nothing -- same reasoning as
    classify_campaign_genre's own fallback)."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return DEFAULT_GENRE
    settings = json.loads(row["settings"] or "{}")
    return settings.get("genre") or DEFAULT_GENRE
