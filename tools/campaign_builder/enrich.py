"""Stage 8: the importer's own passes over a built campaign. Each is optional; a failure leaves a gap, no more."""
from __future__ import annotations

from typing import Callable


def make_enrich(model: str, url: str, say: Callable[[str], None] = print) -> Callable[[dict], None]:
    import import_adventure as ia

    def enrich(campaign: dict) -> None:
        try:
            ia.generate_location_prose_batched(campaign, model, url)
        except Exception as exc:
            say(f"  location prose skipped: {exc}")
        try:
            hook = ia.generate_story_hook(campaign, model, url)
            if hook:
                campaign["story_hook"] = hook
        except Exception as exc:
            say(f"  story hook skipped: {exc}")

    return enrich
